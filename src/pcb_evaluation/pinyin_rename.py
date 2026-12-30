"""Plan and apply coordinated filename changes for registered LabelMe data."""

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import os
from pathlib import Path, PureWindowsPath
import re
from uuid import uuid4

from .dataset_catalog import scan_labelme
from .file_io import file_version, is_link, read_json, write_json
from .progress import measured
from .tasks import check_cancelled


HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]+")
SAFE_STEM = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]*")


@dataclass(frozen=True)
class RenameSource:
    image: Path
    annotation: Path | None
    stem: str = ""
    image_version: tuple = ()
    annotation_version: tuple = ()
    reason: str = ""


@dataclass(frozen=True)
class RenameRow:
    source: RenameSource
    image: Path | None = None
    annotation: Path | None = None
    image_path: str = ""
    reason: str = ""


def pinyin_stem(stem, transliterate):
    converted = HAN.sub(lambda match: "_".join(transliterate(match[0])), stem)
    if HAN.search(converted):
        return ""
    return re.sub(r"[^a-zA-Z0-9]+", "_", converted).strip("_").lower()


def path_key(path):
    return os.path.abspath(path).casefold()


def ambiguity_reason(sample):
    for issue in sample.pairing_issues:
        if issue["type"] == "duplicate_annotation":
            return f"重复标注，已跳过。\n{issue['detail']}"
    return "标注配对有异常，请先处理配对异常。"


def source_version(root, path):
    if path.resolve(strict=True) != path or not path.is_relative_to(root) or is_link(path.lstat()) or not path.is_file():
        raise ValueError(f"文件位置已变化或为链接：{path}")
    return tuple(file_version(path))


def target_dirs(source, image_root, annotation_root):
    expected = annotation_root / source.image.parent.relative_to(image_root)
    return {source.image.parent, expected, source.annotation.parent if source.annotation else expected}


def occupied_stems(sources, image_root, annotation_root):
    directories = {directory for source in sources for directory in target_dirs(source, image_root, annotation_root)}
    keys = set()
    for directory in directories:
        if directory.is_dir():
            keys.update(path_key(path.with_suffix("")) for path in directory.iterdir())
    return keys


def valid_stem(stem, source):
    suffix_length = max(len(source.image.suffix), len(source.annotation.suffix) if source.annotation else 0)
    return (len(stem) + suffix_length <= 255 and SAFE_STEM.fullmatch(stem)
            and not PureWindowsPath(stem).is_reserved())


@dataclass(frozen=True)
class RenamePreview:
    root: Path
    image_root: Path
    annotation_root: Path
    current: Path | None
    sources: tuple[RenameSource, ...]
    occupied: set[str]
    referenced_images: set[str]
    existing_images: set[str]

    def rows(self, whole_dataset, names):
        used = self.occupied.copy()
        rows = []
        for source in self.sources:
            if not whole_dataset and source.image != self.current:
                continue
            if source.reason:
                rows.append(RenameRow(source, reason=source.reason))
                continue
            stem = names.get(source.image, source.stem)
            if not valid_stem(stem, source):
                rows.append(RenameRow(source, reason="请输入有效的英文字母、数字、下划线或连字符文件名。"))
                continue
            directories = target_dirs(source, self.image_root, self.annotation_root)
            candidate = stem
            number = 1
            while True:
                image = source.image.with_name(candidate + source.image.suffix)
                keys = {path_key(directory / candidate) for directory in directories}
                if used.isdisjoint(keys) and path_key(image) not in self.referenced_images:
                    break
                number += 1
                candidate = f"{stem}_{number}"
            if not valid_stem(candidate, source):
                rows.append(RenameRow(source, reason="避重后的文件名过长，请缩短拼音名称。"))
                continue
            used.update(keys)
            annotation = source.annotation.with_name(candidate + source.annotation.suffix) if source.annotation else None
            rows.append(RenameRow(source, image, annotation))

        images = self.existing_images | {path_key(row.image) for row in rows if row.image}
        for index, row in enumerate(rows):
            if row.annotation:
                relative = Path(os.path.relpath(row.image, row.annotation.parent))
                alternate = path_key(self.image_root / relative)
                # LabelMe pairing also tries imagePath from the configured image root.
                image_path = str(row.image) if alternate != path_key(row.image) and alternate in images else relative.as_posix()
                rows[index] = replace(row, image_path=image_path)
        return rows


def prepare_pinyin_rename(dataset, current, *, cancel=None, progress=None, workers=4):
    try:
        from pypinyin import lazy_pinyin
    except ImportError as error:
        raise ValueError("缺少拼音转换组件，请运行 setup_environment.bat 更新依赖。") from error

    references = set()
    scan = scan_labelme(dataset, cancel, progress=progress, workers=workers, image_references=references)
    root, image_root, annotation_root = dataset.directories()
    sources = []
    for sample in scan.samples:
        check_cancelled(cancel)
        image = root / sample.image
        if not HAN.search(image.stem):
            continue
        annotation = root / sample.annotation if sample.annotation else None
        if sample.ambiguous:
            sources.append(RenameSource(image, annotation, reason=ambiguity_reason(sample)))
            continue
        try:
            image_version = source_version(root, image)
            annotation_version = source_version(root, annotation) if annotation else ()
            stem = pinyin_stem(image.stem, lazy_pinyin)
            sources.append(RenameSource(image, annotation, stem, image_version, annotation_version))
        except (OSError, ValueError) as error:
            sources.append(RenameSource(image, annotation, reason=str(error)))

    occupied = occupied_stems((source for source in sources if not source.reason), image_root, annotation_root)
    return RenamePreview(root, image_root, annotation_root, root / current if current else None, tuple(sources),
                         occupied, references, {path_key(root / sample.image) for sample in scan.samples})


def rename_without_overwrite(source, target):
    if os.name == "nt":
        source.rename(target)
    else:
        os.link(source, target)
        try:
            source.unlink()
        except OSError:
            target.unlink()
            raise


def commit_rename(row, root):
    source = row.source
    if source_version(root, source.image) != source.image_version:
        raise ValueError("图片在预览后已变化，请重新预览。")
    if not source.annotation:
        rename_without_overwrite(source.image, row.image)
        return

    if source_version(root, source.annotation) != source.annotation_version:
        raise ValueError("标注 JSON 在预览后已变化，请重新预览。")
    document = read_json(source.annotation)
    if not isinstance(document, dict) or not isinstance(document.get("shapes"), list):
        raise ValueError("标注 JSON 格式已变化，请重新预览。")
    write_json(row.annotation, {**document, "imagePath": row.image_path}, overwrite=False)
    moved = False
    try:
        rename_without_overwrite(source.image, row.image)
        moved = True
        if source_version(root, source.annotation) != source.annotation_version:
            raise ValueError("标注 JSON 在改名期间已变化。")
        source.annotation.unlink()
    except (OSError, ValueError) as error:
        try:
            if moved:
                rename_without_overwrite(row.image, source.image)
            row.annotation.unlink()
        except OSError as rollback_error:
            raise OSError(f"{error}\n回退失败：{rollback_error}。请核对原路径和目标路径。") from error
        raise


def apply_pinyin_rename(dataset, rows, log_dir, *, cancel=None, progress=None, workers=4):
    ready = [row.source for row in rows if row.image and not row.reason]
    references = set()
    scan = scan_labelme(dataset, cancel, workers=workers, image_references=references)
    root, image_root, annotation_root = dataset.directories()
    samples = {root / sample.image: sample for sample in scan.samples}
    image_keys = {path_key(image) for image in samples}
    occupied = occupied_stems(ready, image_root, annotation_root)
    results = []
    for row in measured(rows, progress):
        if row.reason or row.image is None:
            results.append(row)
            continue
        if cancel is not None and cancel.is_set():
            results.append(replace(row, reason="任务已取消，未改名。"))
            continue
        source = row.source
        sample = samples.get(source.image)
        try:
            if sample and sample.ambiguous:
                raise ValueError(ambiguity_reason(sample))
            annotation = root / sample.annotation if sample and sample.annotation else None
            if sample is None or source.annotation != annotation:
                raise ValueError("图片或标注配对在预览后已变化，请重新预览。")
            directories = target_dirs(source, image_root, annotation_root)
            keys = {path_key(directory / row.image.stem) for directory in directories}
            if not occupied.isdisjoint(keys) or path_key(row.image) in references:
                raise FileExistsError("目标名称在预览后已被占用，请重新预览。")
            if row.annotation:
                alternate = path_key(image_root / row.image_path)
                if alternate != path_key(row.image) and alternate in image_keys:
                    raise ValueError("目标 imagePath 出现多个候选图片，请重新预览。")
            commit_rename(row, root)
            occupied.update(keys)
            results.append(row)
        except (OSError, ValueError, RecursionError) as error:
            results.append(replace(row, reason=str(error)))

    log = None
    log_error = ""
    if log_dir is not None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        path = log_dir / f"pinyin-{timestamp}-{uuid4().hex[:8]}.json"
        try:
            write_json(path, {"report_type": "pcb-pinyin-rename", "dataset": str(root), "items": [
                {"image": str(row.source.image), "annotation": str(row.source.annotation or ""),
                 "new_image": str(row.image or ""), "new_annotation": str(row.annotation or ""),
                 "imagePath": row.image_path, "status": "skipped" if row.reason else "renamed", "detail": row.reason}
                for row in results
            ]}, overwrite=False)
            log = path
        except (OSError, ValueError) as error:
            log_error = str(error)
    return results, log, log_error
