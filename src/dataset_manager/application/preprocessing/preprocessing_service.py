from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from dataset_manager.application.ports.project_repository import ProjectRepository
from dataset_manager.application.ports.scan_cache_reader import ScanCacheReader
from dataset_manager.application.ports.dataset_scanner import DatasetScanner
from dataset_manager.application.ports.json_writer import JsonWriter
from dataset_manager.application.preprocessing.models import (
    OperationType, ProcessingConfig, ProcessingProgress, ProcessingResult,
    ProcessingRecord, ProcessingScope, ScopePreview,
)
from dataset_manager.application.preprocessing.operation_catalog import (
    OutputMode,
    operation_spec,
)
from dataset_manager.application.preprocessing.processing_scope import (
    build_preview, select_records,
)
from dataset_manager.application.preprocessing.record_provider import ProcessingRecordProvider
from dataset_manager.application.preprocessing.ports import (
    AnnotationCropEnginePort,
    AugmentationEnginePort,
    BlankDetectorPort,
    ConversionEnginePort,
    CropEnginePort,
    DatasetSplitEnginePort,
    LabelSplitEnginePort,
    LabelRenameEnginePort,
    PreprocessingDependencies,
)

ProgressCallback = Callable[[ProcessingProgress], None]
CancelCallback = Callable[[], bool]


class PreprocessingService:
    def __init__(
        self,
        repository: ProjectRepository,
        cache_reader: ScanCacheReader,
        dependencies: PreprocessingDependencies,
        crop_engine: CropEnginePort | None = None,
        annotation_crop_engine: AnnotationCropEnginePort | None = None,
        dataset_split_engine: DatasetSplitEnginePort | None = None,
        augmentation_engine: AugmentationEnginePort | None = None,
        conversion_engine: ConversionEnginePort | None = None,
        label_split_engine: LabelSplitEnginePort | None = None,
        label_rename_engine: LabelRenameEnginePort | None = None,
        blank_detector: BlankDetectorPort | None = None,
        json_store: JsonWriter | None = None,
        source_scanner: DatasetScanner | None = None,
    ) -> None:
        self._crop = crop_engine or dependencies.crop
        self._annotation_crop = annotation_crop_engine or dependencies.annotation_crop
        self._dataset_split = dataset_split_engine or dependencies.dataset_split
        self._augmentation = augmentation_engine or dependencies.augmentation
        self._conversion = conversion_engine or dependencies.conversion
        self._label_split = label_split_engine or dependencies.label_split
        self._label_rename = label_rename_engine or dependencies.label_rename
        self._blank_detector = blank_detector or dependencies.blank_detector
        self._json_store = json_store or dependencies.json_writer
        self._records = ProcessingRecordProvider(
            repository, cache_reader, source_scanner
        )

    def preview(
        self,
        project_id: str,
        dataset_id: str,
        scope: ProcessingScope,
        source_root: str | None = None,
    ) -> ScopePreview:
        project, dataset, records = self._records.context(project_id, dataset_id)
        if not dataset.active_scan_id:
            raise ValueError("数据集尚未完成完整扫描")
        selected_root = self._records.validate_source_root(source_root, dataset.root_path)
        records, _ = self._records.source_records(project, dataset, records, selected_root)
        return build_preview(records, scope)

    def execute(
        self,
        config: ProcessingConfig,
        progress: ProgressCallback | None = None,
        is_cancelled: CancelCallback | None = None,
    ) -> ProcessingResult:
        project, dataset, records = self._records.context(
            config.project_id, config.dataset_id
        )
        source_root = self._records.validate_source_root(
            config.source_root, dataset.root_path
        )
        records, source_categories = self._records.source_records(
            project, dataset, records, source_root
        )
        spec = operation_spec(config.operation)
        spec.validate_scope(config.scope)
        selected_records = select_records(records, config.scope)
        cancelled = is_cancelled or (lambda: False)
        if config.operation is OperationType.LABEL_RENAME:
            return self._execute_label_rename_in_place(
                config, source_root, records, selected_records, progress, cancelled
            )
        if config.operation is OperationType.DELETE_UNANNOTATED:
            return self._execute_delete_unannotated_in_place(
                source_root, records, selected_records, progress, cancelled
            )
        if config.operation is OperationType.DELETE_BLANK:
            if config.blank_image is None:
                raise ValueError("缺少空白图片识别配置")
            return self._execute_delete_blank_in_place(
                config, source_root, records, selected_records, progress, cancelled
            )
        selected = self._assign_output_stems(selected_records)
        if spec.output_mode is OutputMode.OPTIONAL_SOURCE:
            # An explicit output directory takes priority. Leaving it blank keeps
            # the convenient source-root behavior without overwriting source files.
            output_root = (
                self._validate_output(
                    Path(config.output_root), Path(dataset.root_path), source_root
                )
                if config.output_root.strip()
                else source_root.resolve()
            )
        else:
            if not config.output_root.strip():
                raise ValueError("必须指定输出目录")
            output_root = self._validate_output(
                Path(config.output_root), Path(dataset.root_path), source_root
            )
        final_directory = self._result_directory(
            output_root, config.operation, config.result_name
        )
        temporary = output_root / f".{final_directory.name}.{uuid4().hex}.tmp"
        temporary.mkdir(parents=False, exist_ok=False)
        result = ProcessingResult(
            output_directory=str(final_directory),
            input_images=len(records),
            selected_images=len(selected),
            skipped=len(records) - len(selected),
        )
        try:
            if config.operation is OperationType.CONVERSION:
                self._execute_conversion(
                    config, dataset, source_root, source_categories, selected, temporary,
                    result, progress, cancelled,
                )
            elif config.operation is OperationType.DATASET_SPLIT:
                self._execute_dataset_split(
                    config, source_root, selected, temporary,
                    result, progress, cancelled,
                )
            else:
                self._execute_per_record(
                    config, source_root, selected, temporary,
                    result, progress, cancelled,
                )
            if cancelled():
                result.cancelled = True
                raise _Cancelled
            manifest = {
                "schema_version": 1,
                "input_project_id": project.id,
                "input_project_name": project.name,
                "input_dataset_id": dataset.id,
                "input_dataset_name": dataset.name,
                "operation": config.operation.value,
                "scope": config.scope.value,
                "parameters": config.parameters(),
                "output_path": str(final_directory),
                "input_images": result.input_images,
                "selected_images": result.selected_images,
                "succeeded": result.succeeded,
                "failed": result.failed,
                "skipped": result.skipped,
                "generated_images": result.generated_images,
                "generated_annotations": result.generated_annotations,
                "deleted_images": result.deleted_images,
                "deleted_annotations": result.deleted_annotations,
                "warnings": result.warnings,
                "completed_at": datetime.now().astimezone().isoformat(),
                "complete": True,
            }
            self._json_store.write(temporary / "result_manifest.json", manifest)
            os.replace(temporary, final_directory)
            self._emit(progress, len(selected), len(selected), result, "完成", "处理完成")
            return result
        except _Cancelled:
            result.cancelled = True
            shutil.rmtree(temporary, ignore_errors=True)
            return result
        except Exception:
            shutil.rmtree(temporary, ignore_errors=True)
            raise

    def _execute_per_record(
        self, config, source_root, selected, temporary, result, progress, cancelled
    ) -> None:
        def process(record):
            if cancelled():
                raise InterruptedError("任务已取消")
            if config.operation is OperationType.CROP:
                if config.crop is None:
                    raise ValueError("缺少裁剪配置")
                output = self._crop.process(
                    record, str(source_root), temporary, config.crop, cancelled
                )
            elif config.operation is OperationType.ANNOTATION_CROP:
                if config.annotation_crop is None:
                    raise ValueError("缺少标注区域裁剪配置")
                output = self._annotation_crop.process(
                    record, str(source_root), temporary,
                    config.annotation_crop, cancelled,
                )
            elif config.operation is OperationType.AUGMENTATION:
                if config.augmentation is None:
                    raise ValueError("缺少增强配置")
                output = self._augmentation.process(
                    record, str(source_root), temporary, config.augmentation, cancelled
                )
            elif config.operation is OperationType.LABEL_SPLIT:
                if config.label_split is None:
                    raise ValueError("缺少标签分割配置")
                output = self._label_split.process(
                    record, str(source_root), temporary, config.label_split, cancelled
                )
            else:
                raise ValueError(f"未知处理类型: {config.operation}")
            if cancelled():
                raise InterruptedError("任务已取消")
            return output

        worker_count = min(config.worker_count, max(1, len(selected)))
        executor = ThreadPoolExecutor(
            max_workers=worker_count,
            thread_name_prefix="dataset-preprocess",
        )
        futures = {executor.submit(process, record): record for record in selected}
        processed = 0
        try:
            for future in as_completed(futures):
                record = futures[future]
                if cancelled():
                    raise _Cancelled
                processed += 1
                try:
                    generated_images, generated_json, extra_skipped = future.result()
                    result.succeeded += 1
                    result.generated_images += generated_images
                    result.generated_annotations += generated_json
                    result.skipped += extra_skipped
                    if record.has_json and not record.annotation_valid:
                        result.warnings.append(
                            f"无效 JSON 未同步处理: {Path(record.annotation_path).name}"
                        )
                except InterruptedError as error:
                    raise _Cancelled from error
                except Exception as error:
                    result.failed += 1
                    result.warnings.append(
                        f"{Path(record.image_path).name}: {type(error).__name__}: {error}"
                    )
                self._emit(
                    progress, len(selected), processed, result,
                    Path(record.image_path).name, f"并行处理中（{worker_count} 线程）",
                )
        finally:
            if cancelled():
                for future in futures:
                    future.cancel()
            executor.shutdown(wait=True, cancel_futures=True)

    def _execute_conversion(
        self, config, dataset, source_root, source_categories,
        selected, temporary, result, progress, cancelled
    ) -> None:
        if cancelled():
            raise _Cancelled
        if config.conversion is None:
            raise ValueError("缺少格式转换配置")
        def report(processed: int, current: str) -> None:
            result.succeeded = processed
            self._emit(progress, len(selected), processed, result, current, "处理中")

        try:
            generated_images, generated_annotations, warnings = self._conversion.process_all(
                selected,
                str(source_root),
                temporary,
                dataset.task_type,
                source_categories,
                config.conversion,
                cancelled,
                report,
            )
        except InterruptedError as error:
            raise _Cancelled from error
        result.generated_images = generated_images
        result.generated_annotations = generated_annotations
        result.succeeded = len(selected)
        result.warnings.extend(warnings)
        self._emit(progress, len(selected), len(selected), result, "格式转换", "处理中")

    def _execute_dataset_split(
        self, config, source_root, selected, temporary, result, progress, cancelled
    ) -> None:
        if config.dataset_split is None:
            raise ValueError("缺少数据集比例划分配置")
        assignments = self._dataset_split.assign(
            selected, config.dataset_split, str(source_root)
        )

        def process(split_record):
            split, record = split_record
            copied_images, copied_json = self._dataset_split.copy_record(
                split, record, str(source_root), temporary, cancelled
            )
            return split, record, copied_images, copied_json

        worker_count = min(config.worker_count, max(1, len(assignments)))
        with ThreadPoolExecutor(
            max_workers=worker_count, thread_name_prefix="dataset-split"
        ) as executor:
            futures = {
                executor.submit(process, assignment): assignment
                for assignment in assignments
            }
            processed = 0
            for future in as_completed(futures):
                if cancelled():
                    for pending in futures:
                        pending.cancel()
                    raise _Cancelled
                split, record = futures[future]
                processed += 1
                try:
                    _, _, copied_images, copied_json = future.result()
                    result.succeeded += 1
                    result.generated_images += copied_images
                    result.generated_annotations += copied_json
                except InterruptedError as error:
                    raise _Cancelled from error
                except Exception as error:
                    result.failed += 1
                    result.warnings.append(
                        f"{Path(record.image_path).name}: "
                        f"{type(error).__name__}: {error}"
                    )
                self._emit(
                    progress, len(assignments), processed, result,
                    f"{split}/{Path(record.image_path).name}",
                    f"并行复制中（{worker_count} 线程）",
                )

    def _execute_label_rename_in_place(
        self, config, source_root, records, selected, progress, cancelled
    ) -> ProcessingResult:
        if config.label_rename is None:
            raise ValueError("缺少批量标签重命名配置")
        result = ProcessingResult(
            output_directory=str(source_root),
            input_images=len(records),
            selected_images=len(selected),
            skipped=len(records) - len(selected),
        )

        def validated(processed: int, current: str) -> None:
            self._emit(progress, len(selected), processed, result, current, "校验 JSON")

        try:
            modified_files, modified_shapes = self._label_rename.rename_in_place(
                selected, config.label_rename, cancelled, validated
            )
        except InterruptedError:
            result.cancelled = True
            return result
        result.succeeded = len(selected)
        result.generated_annotations = modified_files
        result.modified_shapes = modified_shapes
        if modified_shapes == 0:
            result.warnings.append(
                f"没有找到精确标签：{config.label_rename.source_label}"
            )
        self._emit(
            progress, len(selected), len(selected), result,
            f"修改 {modified_shapes} 个 shape", "原数据写入完成",
        )
        return result

    def _execute_delete_unannotated_in_place(
        self, source_root, records, selected, progress, cancelled
    ) -> ProcessingResult:
        """按当前扫描结果事务性删除无 JSON 图片，不再次检查 JSON。"""
        root = Path(source_root).expanduser().resolve()
        result = ProcessingResult(
            output_directory=str(root),
            input_images=len(records),
            selected_images=len(selected),
            skipped=len(records) - len(selected),
        )
        staging = Path(tempfile.mkdtemp(prefix=".dataset_manager_delete_", dir=root))
        staged: list[tuple[Path, Path]] = []
        try:
            for index, record in enumerate(selected, start=1):
                if cancelled():
                    raise _Cancelled
                source_path = Path(record.image_path).expanduser()
                source_is_symlink = source_path.is_symlink()
                image = source_path.resolve()
                if (
                    not image.is_relative_to(root)
                    or not image.is_file()
                    or source_is_symlink
                ):
                    result.skipped += 1
                    result.warnings.append(
                        f"已跳过（文件不存在、超出目录或为链接）：{image.name}"
                    )
                else:
                    staged_path = staging / f"{index:08d}{image.suffix}"
                    os.replace(image, staged_path)
                    staged.append((staged_path, image))
                    result.succeeded += 1
                self._emit(
                    progress, len(selected), index, result, image.name,
                    "暂存待删除图片",
                )
            if cancelled():
                raise _Cancelled
            shutil.rmtree(staging)
            result.deleted_images = len(staged)
            self._emit(
                progress, len(selected), len(selected), result,
                f"删除 {result.deleted_images} 张图片", "原目录清理完成",
            )
            return result
        except _Cancelled:
            self._restore_staged_images(staged)
            shutil.rmtree(staging, ignore_errors=True)
            result.succeeded = 0
            result.deleted_images = 0
            result.cancelled = True
            return result
        except Exception:
            self._restore_staged_images(staged)
            shutil.rmtree(staging, ignore_errors=True)
            raise

    def _execute_delete_blank_in_place(
        self, config, source_root, records, selected, progress, cancelled
    ) -> ProcessingResult:
        """识别空载图片，并事务性删除图片及其配对 JSON。"""
        root = Path(source_root).expanduser().resolve()
        result = ProcessingResult(
            output_directory=str(root),
            input_images=len(records),
            selected_images=len(selected),
            skipped=len(records) - len(selected),
        )
        staging = Path(tempfile.mkdtemp(
            prefix=".dataset_manager_blank_delete_", dir=root
        ))
        staged: list[tuple[Path, Path]] = []
        staged_images = 0
        staged_annotations = 0
        json_cache: dict[Path, list[Path]] = {}

        def inspect(record):
            if cancelled():
                raise InterruptedError("任务已取消")
            source_path = Path(record.image_path).expanduser()
            source_is_symlink = source_path.is_symlink()
            image = source_path.resolve()
            if (
                not image.is_relative_to(root)
                or not image.is_file()
                or source_is_symlink
            ):
                return image, None, "文件不存在、超出目录或为链接"
            analysis = self._blank_detector.analyze(
                image, config.blank_image.min_laplacian_area
            )
            return image, analysis, None

        try:
            worker_count = min(config.worker_count, max(1, len(selected)))
            executor = ThreadPoolExecutor(
                max_workers=worker_count,
                thread_name_prefix="dataset-blank-scan",
            )
            futures = {executor.submit(inspect, record): record for record in selected}
            processed = 0
            abort = False
            try:
                for future in as_completed(futures):
                    if cancelled():
                        raise _Cancelled
                    record = futures[future]
                    processed += 1
                    try:
                        image, analysis, unsafe_reason = future.result()
                    except InterruptedError as error:
                        raise _Cancelled from error
                    except Exception as error:
                        image = Path(record.image_path).expanduser().resolve()
                        result.failed += 1
                        result.warnings.append(
                            f"{image.name}: {type(error).__name__}: {error}"
                        )
                        self._emit(
                            progress, len(selected), processed, result, image.name,
                            f"空白识别失败（{worker_count} 线程）",
                        )
                        continue
                    if unsafe_reason is not None:
                        result.skipped += 1
                        result.warnings.append(
                            f"已跳过（{unsafe_reason}）：{image.name}"
                        )
                        self._emit(
                            progress, len(selected), processed, result, image.name,
                            "复核图片路径",
                        )
                        continue
                    if analysis.has_board:
                        result.skipped += 1
                        status = (
                            "有效图片，保留"
                            f"（边缘连通域={analysis.laplacian_max_area}，"
                            f"{worker_count} 线程）"
                        )
                    else:
                        annotations = self._corresponding_json_files(image, json_cache)
                        unsafe_annotation = next((
                            annotation for annotation in annotations
                            if (
                                annotation.is_symlink()
                                or not annotation.resolve().is_relative_to(root)
                                or not annotation.resolve().is_file()
                            )
                        ), None)
                        if unsafe_annotation is not None:
                            result.skipped += 1
                            result.warnings.append(
                                f"已跳过空白图（配对 JSON 不安全）：{image.name}"
                            )
                            self._emit(
                                progress, len(selected), processed, result, image.name,
                                "配对 JSON 复核失败",
                            )
                            continue
                        image_stage = staging / f"{processed:08d}_image{image.suffix}"
                        os.replace(image, image_stage)
                        staged.append((image_stage, image))
                        staged_images += 1
                        for annotation_index, annotation in enumerate(
                            annotations, start=1
                        ):
                            resolved_annotation = annotation.resolve()
                            annotation_stage = staging / (
                                f"{processed:08d}_annotation_"
                                f"{annotation_index:03d}.json"
                            )
                            os.replace(resolved_annotation, annotation_stage)
                            staged.append((annotation_stage, resolved_annotation))
                            staged_annotations += 1
                        result.succeeded += 1
                        status = (
                            "空白图片，已暂存"
                            f"（原因={analysis.reason}，边缘连通域="
                            f"{analysis.laplacian_max_area}，{worker_count} 线程）"
                        )
                    self._emit(
                        progress, len(selected), processed, result, image.name, status
                    )
            except Exception:
                abort = True
                raise
            finally:
                if abort or cancelled():
                    for future in futures:
                        future.cancel()
                executor.shutdown(wait=True, cancel_futures=True)
            if cancelled():
                raise _Cancelled
            shutil.rmtree(staging)
            result.deleted_images = staged_images
            result.deleted_annotations = staged_annotations
            self._emit(
                progress, len(selected), len(selected), result,
                f"删除 {staged_images} 张空白图片及 {staged_annotations} 个 JSON",
                "原目录清理完成",
            )
            return result
        except _Cancelled:
            self._restore_staged_images(staged)
            shutil.rmtree(staging, ignore_errors=True)
            result.succeeded = 0
            result.deleted_images = 0
            result.deleted_annotations = 0
            result.cancelled = True
            return result
        except Exception:
            self._restore_staged_images(staged)
            shutil.rmtree(staging, ignore_errors=True)
            raise

    @staticmethod
    def _restore_staged_images(staged: list[tuple[Path, Path]]) -> None:
        errors: list[str] = []
        for staged_path, original in reversed(staged):
            try:
                if staged_path.exists():
                    original.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(staged_path, original)
            except OSError as error:
                errors.append(f"{original}: {error}")
        if errors:
            raise OSError("删除回滚失败：" + "; ".join(errors))

    @staticmethod
    def _corresponding_json_files(
        image: Path, cache: dict[Path, list[Path]]
    ) -> list[Path]:
        parent = image.parent.resolve()
        annotations = cache.get(parent)
        if annotations is None:
            annotations = sorted(
                (
                    path for path in parent.iterdir()
                    if path.is_file() and path.suffix.casefold() == ".json"
                ),
                key=lambda path: path.name.casefold(),
            )
            cache[parent] = annotations
        matches: list[Path] = []
        for annotation in annotations:
            if annotation.stem.casefold() == image.stem.casefold():
                matches.append(annotation)
                continue
            try:
                with annotation.open("r", encoding="utf-8-sig") as stream:
                    document = json.load(stream)
                declared = document.get("imagePath") if isinstance(document, dict) else None
                if not isinstance(declared, str) or not declared.strip():
                    continue
                declared_path = Path(declared.replace("\\", "/"))
                if declared_path.name.casefold() == image.name.casefold():
                    matches.append(annotation)
                    continue
                candidate = (
                    declared_path if declared_path.is_absolute()
                    else annotation.parent / declared_path
                )
                if os.path.normcase(str(candidate.resolve())) == os.path.normcase(str(image)):
                    matches.append(annotation)
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                continue
        return matches

    @staticmethod
    def _assign_output_stems(records: list[ProcessingRecord]) -> list[ProcessingRecord]:
        """Preserve source names and add only a short numeric suffix on collisions."""
        groups: dict[str, list[ProcessingRecord]] = {}
        for record in records:
            base = Path(record.image_path).stem[:180]
            groups.setdefault(base.casefold(), []).append(record)
        reserved = set(groups)
        used: set[str] = set()
        names: dict[str, str] = {}
        for group in groups.values():
            ordered = sorted(
                group, key=lambda item: str(Path(item.image_path).resolve()).casefold()
            )
            base = Path(ordered[0].image_path).stem[:180]
            for index, record in enumerate(ordered):
                candidate = base
                if index:
                    suffix = 2
                    candidate = f"{base}_{suffix}"
                    while candidate.casefold() in reserved or candidate.casefold() in used:
                        suffix += 1
                        candidate = f"{base}_{suffix}"
                used.add(candidate.casefold())
                names[str(Path(record.image_path).resolve()).casefold()] = candidate
        return [
            replace(
                record,
                output_stem=names[str(Path(record.image_path).resolve()).casefold()],
            )
            for record in records
        ]

    @staticmethod
    def _validate_output(output_root: Path, *source_roots: Path) -> Path:
        if not str(output_root).strip():
            raise ValueError("必须指定输出目录")
        output = output_root.expanduser().resolve()
        for source_root in source_roots:
            source = source_root.expanduser().resolve()
            if output == source or output.is_relative_to(source):
                raise ValueError("输出目录不能是处理数据目录或其子目录")
        output.mkdir(parents=True, exist_ok=True)
        try:
            with tempfile.NamedTemporaryFile(dir=output, prefix=".write_test_", delete=True):
                pass
        except OSError as error:
            raise ValueError(f"输出目录不可写: {error}") from error
        return output

    @staticmethod
    def _next_result_directory(output_root: Path, operation: OperationType) -> Path:
        prefix = {
            OperationType.CROP: "Crop",
            OperationType.ANNOTATION_CROP: "AnnotationCrop",
            OperationType.DATASET_SPLIT: "DatasetSplit",
            OperationType.AUGMENTATION: "Augmentation",
            OperationType.LABEL_SPLIT: "LabelSplit",
            OperationType.LABEL_RENAME: "LabelRename",
            OperationType.CONVERSION: "Conversion",
            OperationType.DELETE_UNANNOTATED: "DeleteUnannotated",
            OperationType.DELETE_BLANK: "DeleteBlank",
        }[operation]
        date = datetime.now().strftime("%Y%m%d")
        for index in range(1, 10000):
            candidate = output_root / f"{prefix}_{date}_{index:03d}"
            if not candidate.exists():
                return candidate
        raise FileExistsError("无法分配新的结果目录名称")

    @classmethod
    def _result_directory(
        cls, output_root: Path, operation: OperationType, requested_name: str | None
    ) -> Path:
        if requested_name is None or not requested_name.strip():
            return cls._next_result_directory(output_root, operation)
        name = requested_name.strip()
        invalid_characters = set('<>:"/\\|?*')
        reserved = {
            "CON", "PRN", "AUX", "NUL",
            *(f"COM{index}" for index in range(1, 10)),
            *(f"LPT{index}" for index in range(1, 10)),
        }
        if (
            name in {".", ".."}
            or name != requested_name
            or name.endswith((".", " "))
            or any(character in invalid_characters or ord(character) < 32 for character in name)
            or name.split(".", 1)[0].upper() in reserved
        ):
            raise ValueError("结果目录名称包含 Windows 不允许的字符或保留名称")
        candidate = output_root / name
        if candidate.exists():
            raise FileExistsError(f"结果目录已存在，禁止覆盖: {candidate}")
        return candidate

    @staticmethod
    def _emit(progress, total, processed, result, current, status) -> None:
        if progress is not None:
            progress(ProcessingProgress(
                total=total,
                processed=processed,
                succeeded=result.succeeded,
                failed=result.failed,
                skipped=result.skipped,
                current_file=current,
                status=status,
            ))


class _Cancelled(Exception):
    pass
