from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from dataset_manager.application.model_testing.labelme_builder import LabelMeDocumentBuilder
from dataset_manager.application.model_testing.evaluation import compare_with_file
from dataset_manager.application.model_testing.models import (
    ModelTestConfig, ModelTestProgress, ModelTestResult, ModelType,
)
from dataset_manager.application.model_testing.prediction_executor import PredictionExecutor
from dataset_manager.application.model_testing.result_committer import ModelResultCommitter
from dataset_manager.application.model_testing.runner import ModelRunner
from dataset_manager.application.model_testing.review import REVIEW_FILENAME, review_document
from dataset_manager.application.model_testing.visualization import VisualizationRenderer
from dataset_manager.application.ports.json_writer import JsonWriter
from dataset_manager.application.ports.project_repository import ProjectRepository
from dataset_manager.application.ports.scan_cache_reader import ScanCacheReader


class ModelTestService:
    """Orchestrates model testing without owning inference or output adapters."""

    def __init__(
        self,
        repository: ProjectRepository,
        cache_reader: ScanCacheReader,
        runner: ModelRunner,
        json_writer: JsonWriter,
        visualization_renderer: VisualizationRenderer,
    ) -> None:
        self._repository = repository
        self._cache_reader = cache_reader
        self._predictor = PredictionExecutor(runner)
        self._labelme_builder = LabelMeDocumentBuilder()
        self._visualization_renderer = visualization_renderer
        self._json_writer = json_writer
        self._committer = ModelResultCommitter(json_writer, visualization_renderer)

    def save_review(self, path: Path, items: list[dict]) -> None:
        self._json_writer.write(path, review_document(items))

    def execute(
        self,
        config: ModelTestConfig,
        progress: Callable[[ModelTestProgress], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> ModelTestResult:
        _, dataset_root, records = self._validate(config)
        pending: list[tuple[Path, dict[str, Any]]] = []
        pending_visualizations: list[tuple[Path, str, dict[str, Any]]] = []
        review_items: list[dict[str, Any]] = []
        visualization_root = (
            Path(config.visualization_output).expanduser().resolve()
            if config.generate_visualizations else None
        )
        succeeded = failed = skipped = skipped_empty = 0
        cancelled = False
        loaded = False
        failure_messages: list[str] = []
        evaluation_messages: list[str] = []
        evaluation_details: list[str] = []
        evaluated = evaluation_skipped = evaluation_tp = evaluation_fp = evaluation_fn = 0
        truth_root = Path(config.truth_directory).expanduser().resolve() if config.truth_directory else None
        repeated_failure: tuple[str, int] | None = None
        for batch_start in range(0, len(records), config.batch_size):
            if is_cancelled is not None and is_cancelled():
                cancelled = True
                break
            batch_records = records[batch_start:batch_start + config.batch_size]
            states: list[tuple[str, Path, bool, bool]] = []
            inference_positions: list[int] = []
            inference_paths: list[str] = []
            for position, record in enumerate(batch_records):
                image_path = str(Path(record["image_path"]).resolve())
                annotation_path = self._annotation_target(record, image_path)
                should_annotate = (
                    not annotation_path.exists() or config.overwrite_existing
                )
                requires_inference = (
                    should_annotate or config.generate_visualizations or truth_root is not None
                )
                states.append((
                    image_path, annotation_path, should_annotate, requires_inference
                ))
                if requires_inference:
                    inference_positions.append(position)
                    inference_paths.append(image_path)

            outcomes: dict[int, dict[str, Any] | Exception] = {}
            if inference_paths:
                if not loaded:
                    try:
                        self._predictor.load(config)
                    except Exception as error:
                        raise RuntimeError(
                            f"模型加载失败：{type(error).__name__}: {error}"
                        ) from error
                    loaded = True
                batch_outcomes = self._predictor.predict_many(
                    inference_paths, config, is_cancelled
                )
                outcomes.update(zip(inference_positions, batch_outcomes))
            if is_cancelled is not None and is_cancelled():
                cancelled = True
                break

            for position, state in enumerate(states):
                image_path, annotation_path, should_annotate, requires_inference = state
                if not should_annotate:
                    skipped += 1
                if requires_inference:
                    outcome = outcomes[position]
                    try:
                        if isinstance(outcome, Exception):
                            raise outcome
                        prediction = outcome
                        annotation = self._labelme_builder.build(
                            image_path, prediction, config.model_type
                        )
                        auto_counts = None
                        if truth_root is not None:
                            try:
                                relative = Path(image_path).relative_to(dataset_root)
                                truth_path = truth_root / relative.with_suffix(".json")
                                tp, fp, fn = compare_with_file(
                                    annotation, truth_path, Path(image_path), config.match_iou
                                )
                                evaluated += 1
                                evaluation_tp += tp
                                evaluation_fp += fp
                                evaluation_fn += fn
                                auto_counts = {"tp": tp, "fp": fp, "fn": fn}
                                if fp or fn:
                                    evaluation_details.append(
                                        f"{relative}: 正确 {tp}，误检 {fp}，漏检 {fn}"
                                    )
                            except (OSError, ValueError, KeyError, TypeError) as error:
                                evaluation_skipped += 1
                                evaluation_messages.append(
                                    f"{Path(image_path).name}: {type(error).__name__}: {error}"
                                )
                        if should_annotate:
                            if config.skip_empty_annotations and not annotation["shapes"]:
                                skipped_empty += 1
                            else:
                                pending.append((annotation_path, annotation))
                        if visualization_root is not None:
                            target = self._visualization_renderer.target(
                                image_path, dataset_root, visualization_root
                            )
                            pending_visualizations.append((target, image_path, prediction))
                            review_items.append({
                                "image_path": image_path,
                                "visualization_path": str(target),
                                "predictions": len(annotation["shapes"]),
                                "false_positives": 0,
                                "false_negatives": 0,
                                "reviewed": False,
                                "automatic_evaluation": auto_counts,
                            })
                        succeeded += 1
                        repeated_failure = None
                    except Exception as error:
                        failed += 1
                        signature = f"{type(error).__name__}: {error}"
                        failure_messages.append(f"{Path(image_path).name}: {signature}")
                        if (
                            repeated_failure is not None
                            and repeated_failure[0] == signature
                        ):
                            repeated_failure = (signature, repeated_failure[1] + 1)
                        else:
                            repeated_failure = (signature, 1)
                        if succeeded == 0 and repeated_failure[1] >= 3:
                            raise RuntimeError(
                                "连续 3 张图片推理失败，任务已停止。原因："
                                f"{signature}"
                            ) from error
                if progress is not None:
                    progress(ModelTestProgress(
                        batch_start + position + 1,
                        len(records), succeeded, failed, skipped, image_path,
                    ))

        if cancelled or (is_cancelled is not None and is_cancelled()):
            return ModelTestResult(
                len(records), succeeded, failed, 0, skipped, cancelled=True,
                failure_messages=tuple(failure_messages[:20]),
            )
        if failed and succeeded == 0:
            raise RuntimeError(
                "所有待处理图片均推理失败。首个错误：" + failure_messages[0]
            )
        review_path = visualization_root / REVIEW_FILENAME if visualization_root else None
        annotation_count = len(pending)
        if review_path is not None:
            pending.append((review_path, review_document(review_items)))
        self._committer.commit(pending, pending_visualizations)
        return ModelTestResult(
            len(records), succeeded, failed, annotation_count, skipped, cancelled=False,
            failure_messages=tuple(failure_messages[:20]),
            generated_visualizations=len(pending_visualizations),
            visualization_output=str(visualization_root) if visualization_root else "",
            skipped_empty_annotations=skipped_empty,
            review_path=str(review_path) if review_path else "",
            evaluated_images=evaluated,
            evaluation_tp=evaluation_tp,
            evaluation_fp=evaluation_fp,
            evaluation_fn=evaluation_fn,
            evaluation_skipped=evaluation_skipped,
            evaluation_messages=tuple(evaluation_messages[:20]),
            evaluation_details=tuple(evaluation_details[:20]),
        )

    def _validate(
        self, config: ModelTestConfig
    ) -> tuple[Path, Path, list[dict[str, Any]]]:
        model_path = Path(config.model_path).expanduser().resolve()
        if not model_path.is_file():
            raise ValueError("请选择存在的模型文件")
        if config.model_type not in {
            ModelType.YOLO_DETECTION, ModelType.YOLO_SEGMENTATION,
        }:
            raise ValueError("当前仅支持生成检测框或分割多边形 LabelMe 标注")
        if config.image_width < 32 or config.image_height < 32:
            raise ValueError("模型输入宽高不能小于 32")
        if config.image_width > 8192 or config.image_height > 8192:
            raise ValueError("模型输入宽高不能大于 8192")
        if not 0.0 <= config.confidence <= 1.0 or not 0.0 <= config.iou_threshold <= 1.0:
            raise ValueError("置信度和 IoU 阈值必须在 0 到 1 之间")
        if config.max_detections < 1:
            raise ValueError("最大目标数必须大于 0")
        if config.batch_size < 1 or config.batch_size > 64:
            raise ValueError("批量大小必须在 1 到 64 之间")
        if config.tile_rows < 1 or config.tile_rows > 100:
            raise ValueError("裁剪行数必须在 1 到 100 之间")
        if config.tile_columns < 1 or config.tile_columns > 100:
            raise ValueError("裁剪列数必须在 1 到 100 之间")
        if not 0.0 < config.match_iou <= 1.0:
            raise ValueError("匹配 IoU 阈值必须大于 0 且不超过 1")
        if config.truth_directory and not Path(config.truth_directory).expanduser().is_dir():
            raise ValueError("人工标注目录不存在")
        dataset = self._repository.get(config.project_id).find_dataset(config.dataset_id)
        dataset_root = Path(dataset.root_path).expanduser().resolve()
        if config.generate_visualizations:
            if not config.visualization_output.strip():
                raise ValueError("请选择带框结果图的输出目录")
            output_root = Path(config.visualization_output).expanduser().resolve()
            if output_root == dataset_root or output_root.is_relative_to(dataset_root):
                raise ValueError("带框结果图必须保存到原数据集根目录之外")
        if dataset.active_scan_id is None:
            raise ValueError("数据集尚未完成扫描")
        cache = self._cache_reader.read(dataset.id, dataset.active_scan_id)
        raw_records = cache.get("records")
        if not isinstance(raw_records, list):
            raise ValueError("扫描缓存 records 字段损坏")
        records = sorted(
            (
                record for record in raw_records
                if isinstance(record, dict)
                and isinstance(record.get("image_path"), str)
                and Path(record["image_path"]).is_file()
            ),
            key=lambda record: str(record["image_path"]).casefold(),
        )
        if not records:
            raise ValueError("当前数据集没有可测试的图片")
        return model_path, dataset_root, records

    @staticmethod
    def _annotation_target(record: dict[str, Any], image_path: str) -> Path:
        annotation_path = record.get("annotation_path")
        if isinstance(annotation_path, str) and annotation_path.strip():
            return Path(annotation_path).resolve()
        return Path(image_path).with_suffix(".json")
