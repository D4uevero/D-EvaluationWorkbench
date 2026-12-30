"""Preprocessing that publishes reusable datasets and records sample origins."""

from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
from shutil import copy2
from tempfile import NamedTemporaryFile, TemporaryDirectory
from uuid import uuid4

from PIL import Image

from .crop_geometry import CropGeometry, rectangle_bounds
from .dataset_catalog import Dataset, scan_labelme, shape_points
from .file_io import file_version, read_json, write_json
from .grid import IMAGE_SUFFIXES
from .ok_samples import recycle_file
from .paths import allocate_image_name
from .progress import data_worker_map, measured
from .tasks import check_cancelled
from .training_export import copy_image, source_file
from .training_transforms import augment, augmentation_recipes, parse_rectangles, save_processed_image
from .xanylabeling import paired_image, rectangle_shape


@contextmanager
def result_directory(destination, title, *sources):
    destination = Path(destination).resolve()
    if any(destination.is_relative_to(Path(source).resolve()) for source in sources):
        raise ValueError("请选择数据集目录以外的输出位置。")
    destination.mkdir(parents=True, exist_ok=True)
    final = destination / f"{title}-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"
    with TemporaryDirectory(prefix=".pcb-", dir=destination) as staging:
        output = Path(staging) / "result"
        output.mkdir()
        yield output, final
        output.rename(final)


ANNOTATED_BATCH = "有标注"
OK_CANDIDATE_BATCH = "待筛选 OK"


@dataclass(frozen=True)
class AnnotationBatchResult:
    directory: Path
    annotated: Dataset | None
    ok_candidates: Dataset | None
    annotated_count: int
    ok_count: int
    issues: list[dict]
    renamed: dict[str, str]


class AnnotationBatchCollision(ValueError):
    def __init__(self, root, conflicts, flatten):
        self.flatten = flatten
        self.rows = [
            (str(root / sample.image), str(target), str(root / sample.annotation) if sample.annotation else "")
            for group in conflicts for sample, target in group
        ]
        layout = "平铺输出" if flatten else "保留子目录"
        super().__init__(f"{layout}发现 {len(conflicts):,} 组文件名冲突。")


def export_annotation_batches(dataset, destination, cancel=None, *, flatten=False, rename_conflicts=False,
                              include_annotated=True, include_ok=True, progress=None, phase=None, workers=4):
    """Copy unambiguous pairs and unlabelled images into independent output batches."""
    enabled = {ANNOTATED_BATCH: include_annotated, OK_CANDIDATE_BATCH: include_ok}
    if not any(enabled.values()):
        raise ValueError("请至少选择一个导出批次。")
    _, image_root, _ = dataset.directories()
    scan = scan_labelme(dataset, cancel, progress=progress, workers=workers)
    missing = {issue["file"] for issue in scan.issues if issue["type"] == "missing_annotation"}
    issues = [issue for issue in scan.issues if issue["type"] != "missing_annotation"]
    planned = []
    by_stem = defaultdict(list)
    for sample in scan.samples:
        check_cancelled(cancel)
        if sample.ambiguous or (sample.shapes is None and sample.image not in missing):
            continue
        batch = ANNOTATED_BATCH if sample.shapes else OK_CANDIDATE_BATCH
        if enabled[batch]:
            relative = (scan.root / sample.image).relative_to(image_root)
            target = Path(batch) / (relative.name if flatten else relative)
            planned.append((sample, target))
            by_stem[target.with_suffix("").as_posix().casefold()].append((sample, target))

    conflicts = [
        group for group in by_stem.values()
        if len(group) > 1 and (flatten or any(sample.annotation for sample, _ in group))
    ]
    if conflicts and not (flatten and rename_conflicts):
        raise AnnotationBatchCollision(scan.root, conflicts, flatten)

    # Reserve original names across both batches before assigning numbered output names.
    used = set(by_stem)
    renamed_targets = {}
    for group in conflicts:
        for sample, target in group[1:]:
            check_cancelled(cancel)
            renamed_targets[sample.image] = allocate_image_name(target, used)

    if phase is not None:
        phase("正在复制图片和标注…")
    records = []
    renamed = {}
    counts = dict.fromkeys(enabled, 0)
    with result_directory(destination, "标注分批", scan.root) as (stage, final):
        for batch, include in enabled.items():
            if include:
                (stage / batch).mkdir()
        for sample, target in measured(planned, progress):
            check_cancelled(cancel)
            source = source_file(scan.root, sample.image, IMAGE_SUFFIXES)
            if sample.image in renamed_targets:
                target = renamed_targets[sample.image]
                renamed[str(source)] = target.as_posix()
            image_version = file_version(source)
            output = stage / target
            annotation = None
            label_path = None
            if sample.annotation:
                annotation = source_file(scan.root, sample.annotation, {".json"})
                annotation_version = file_version(annotation)
                raw = read_json(annotation)
                if (not isinstance(raw, dict) or raw.get("shapes") != sample.shapes
                        or not paired_image(raw, [source.name])):
                    raise ValueError(f"标注已发生变化，请重新扫描：{annotation}")
                label_path = output.with_suffix(".json")

            output.parent.mkdir(parents=True, exist_ok=True)
            copy_image(source, output)
            if annotation is not None:
                update_image_path = output.name != source.name or raw.get("imagePath") not in (None, output.name)
                if "pcb_origin_image" in raw or update_image_path:
                    raw.pop("pcb_origin_image", None)
                    if update_image_path:
                        raw["imagePath"] = output.name
                    write_json(label_path, raw)
                else:
                    copy2(annotation, label_path)
                if file_version(annotation) != annotation_version:
                    raise ValueError(f"复制期间标注已发生变化：{annotation}")
            if file_version(source) != image_version:
                raise ValueError(f"复制期间原图已发生变化：{source}")

            batch = target.parts[0]
            counts[batch] += 1
            records.append({"image": target.as_posix(), "annotation": label_path.relative_to(stage).as_posix()
                            if label_path else None, "source_image": str(source), "batch": batch,
                            "source_annotation": str(annotation) if annotation else None,
                            "origin_image": sample.origin or str(source)})
        check_cancelled(cancel)
        write_json(stage / "result_manifest.json", {"workbench_result": "annotation_batches", "version": 1,
                                                   "flatten": flatten, "samples": records, "issues": issues})

    annotated_count, ok_count = counts[ANNOTATED_BATCH], counts[OK_CANDIDATE_BATCH]
    annotated = Dataset.from_paths(final / ANNOTATED_BATCH, f"{final.name} / {ANNOTATED_BATCH}") if annotated_count else None
    ok_candidates = Dataset.from_paths(final / OK_CANDIDATE_BATCH, f"{final.name} / {OK_CANDIDATE_BATCH}") if ok_count else None
    return AnnotationBatchResult(final, annotated, ok_candidates, annotated_count, ok_count, issues, renamed)


@dataclass(frozen=True)
class LabelOutput:
    name: str
    retain: str
    directory: str = ""


class CategoryFolders:
    def __init__(self):
        self.mapping = {}
        self.used = set()

    def name(self, label):
        if label not in self.mapping:
            clean = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", label.strip()).rstrip(". ") or "_空标签"
            if re.fullmatch(r"CON|PRN|AUX|NUL|COM[0-9¹²³]|LPT[0-9¹²³]", clean.split(".")[0], re.IGNORECASE):
                clean = "_" + clean
            stem = clean[:100]
            candidate = stem
            number = 2
            while candidate.casefold() in self.used:
                candidate = f"{stem}_{number}"
                number += 1
            self.used.add(candidate.casefold())
            self.mapping[label] = candidate
        return self.mapping[label]


def label_groups(shapes, separator, output):
    """Split labels and group the resulting shapes by their output directory."""
    groups = {}
    for shape in shapes:
        label = shape["label"]
        before, delimiter, after = label.partition(separator)
        names = {"before": (before.strip() or label) if delimiter else label,
                 "after": (after.strip() or label) if delimiter else label, "both": label, "": None}
        groups.setdefault(names[output.directory], []).append({**shape, "label": names[output.retain]})
    return groups or {None: []}


def roi_bounds(shape, size, padding):
    points = shape_points(shape)
    if not points:
        raise ValueError("ROI 坐标无效。")
    if shape.get("shape_type") == "circle" and len(points) == 2:
        (cx, cy), (ex, ey) = points
        radius = math.hypot(ex - cx, ey - cy)
        left, top, right, bottom = cx - radius, cy - radius, cx + radius, cy + radius
    else:
        left, top, right, bottom = rectangle_bounds(points)
    width, height = size
    return (max(0, math.floor(left) - padding), max(0, math.floor(top) - padding),
            min(width, math.ceil(right) + padding), min(height, math.ceil(bottom) + padding))


def open_record(root, sample):
    path = source_file(root, sample.image, IMAGE_SUFFIXES)
    annotation = source_file(root, sample.annotation, {".json"})
    revisions = file_version(path), file_version(annotation)
    raw = read_json(annotation)
    if not isinstance(raw, dict) or not isinstance(raw.get("shapes"), list) or not paired_image(raw, [path.name]):
        raise ValueError("JSON 已发生变化或指向其他图片，请重新扫描。")
    if raw.get("pcb_preannotation_pending"):
        raise ValueError("请先确认待复核标注。")
    return path, annotation, raw, revisions


def preprocess_dataset(dataset, destination, operation, cancel=None, *, progress=None, rows=2, columns=3,
                       padding=0, keep_empty=True, separator=";", outputs=(), augmentation=None, workers=4):
    titles = {"grid": "网格裁剪", "roi": "ROI裁剪", "labels": "标签拆分", "augment": "图像增强"}
    if operation not in titles:
        raise ValueError("未知预处理操作。")
    if rows < 1 or columns < 1 or padding < 0:
        raise ValueError("网格行列数必须大于零，外扩像素不能为负数。")
    if operation == "labels" and (not separator or not outputs or any(
        choice.name not in {"before", "after"} or choice.retain not in {"before", "after", "both"}
        or choice.directory not in {"", "before", "after"} for choice in outputs
    ) or len({choice.name for choice in outputs}) != len(outputs)):
        raise ValueError("请填写分隔符并选择有效的标签拆分配置。")
    if operation == "augment" and augmentation is None:
        raise ValueError("请选择图像增强操作。")
    choices = {choice.name: choice for choice in outputs}
    scan = scan_labelme(dataset, cancel, workers=workers)
    issues = list(scan.issues)
    records = []
    used = set()
    folders = CategoryFolders()
    geometry = CropGeometry()
    parts = tuple(choices) if operation == "labels" else ("data",)

    with result_directory(destination, titles[operation], scan.root) as (stage, final):
        for part in parts:
            (stage / part).mkdir()
        for sample in measured(scan.samples, progress, total=len(scan.samples)):
            check_cancelled(cancel)
            if sample.pending_review:
                issues.append({"type": "pending_preannotation", "file": sample.image, "detail": "请先确认模型预标注"})
                continue
            if sample.shapes is None or sample.ambiguous:
                continue
            try:
                source, annotation, raw, revisions = open_record(scan.root, sample)
                shapes = raw["shapes"]
                if any(not isinstance(shape, dict) or not isinstance(shape.get("label"), str)
                       or not shape["label"].strip() for shape in shapes):
                    raise ValueError("存在空标签或无效标注。")
                with Image.open(source) as image:
                    size = image.size
                    plans = []
                    rel = Path(sample.image)
                    if operation == "grid":
                        for row, column, x, y, width, height in geometry.grid_windows(*size, rows, columns):
                            clipped = geometry.crop_shapes(shapes, x, y, width, height)
                            if keep_empty or clipped:
                                window = (x, y, x + width, y + height)
                                plans.append(("data", rel.with_stem(f"{rel.stem}_r{row + 1}c{column + 1}"),
                                              clipped, window, None, None))
                    elif operation == "roi":
                        for index, shape in enumerate(shapes, 1):
                            window = roi_bounds(shape, size, padding)
                            if window[0] >= window[2] or window[1] >= window[3]:
                                continue
                            category = folders.name(shape["label"])
                            name = Path(category) / rel.with_name(f"{rel.stem}_{index}.png")
                            plans.append(("data", name, None, window, shape["label"], None))
                    elif operation == "labels":
                        for part, choice in choices.items():
                            for category, group in label_groups(shapes, separator, choice).items():
                                name = Path(folders.name(category)) / rel if category is not None else rel
                                plans.append((part, name, group, None, category, None))
                    else:
                        boxes = parse_rectangles(raw, size)
                        plans.append(("data", rel, shapes, None, None, None))
                        for index, effects, seed in augmentation_recipes(augmentation, sample.image):
                            name = rel.with_stem(f"{rel.stem}_a{index}")
                            plans.append(("data", name, shapes, None, None, (boxes, effects, seed)))
                    if any(plan[3] or plan[5] for plan in plans):
                        image.load()
            except (OSError, ValueError, OverflowError, RecursionError, Image.DecompressionBombError) as error:
                issues.append({"type": "preprocessing_error", "file": sample.image, "detail": str(error)})
                continue
            # The lazy PIL decoder is needed for grids, ROIs and augmentation. Reopen for
            # publication so a read or write failure cannot publish a partial result.
            with Image.open(source) as image:
                for part, name, selected, window, category, recipe in plans:
                    check_cancelled(cancel)
                    target = allocate_image_name(Path(part) / name, used)
                    path = stage / target
                    path.parent.mkdir(parents=True, exist_ok=True)
                    result_size = size
                    if window:
                        with image.crop(window) as cropped:
                            save_processed_image(cropped.convert("RGB") if cropped.mode == "CMYK" and
                                                 path.suffix.lower() == ".png" else cropped, path)
                            result_size = cropped.size
                    elif recipe:
                        boxes, effects, seed = recipe
                        transformed, mapped = augment(image, boxes, effects, seed)
                        result_size = transformed.size
                        selected = [{**shape, "points": rectangle_shape(
                            box.label, (box.left, box.top, box.right, box.bottom)
                        )["points"]} for shape, box in zip(shapes, mapped)]
                        try:
                            save_processed_image(transformed, path)
                        finally:
                            if transformed is not image:
                                transformed.close()
                    else:
                        copy_image(source, path)
                    origin = sample.origin or str(source)
                    label_path = path.with_suffix(".json") if selected is not None else None
                    if label_path:
                        document = {**raw, "shapes": selected, "imagePath": path.name,
                                    "imageWidth": result_size[0], "imageHeight": result_size[1]}
                        document.pop("imageData", None)
                        document.pop("pcb_origin_image", None)
                        write_json(label_path, document)
                    records.append({"image": target.as_posix(), "annotation": label_path.relative_to(stage).as_posix()
                                    if label_path else None, "source_image": str(source), "origin_image": origin,
                                    "source_annotation": str(annotation), "window": window, "category": category,
                                    "operations": recipe[1] if recipe else []})
            if (file_version(source), file_version(annotation)) != revisions:
                raise ValueError(f"处理期间原图或标注已变化：{sample.image}")
        check_cancelled(cancel)
        write_json(stage / "result_manifest.json", {"workbench_result": operation, "version": 1,
                                                   "samples": records, "issues": issues, "categories": folders.mapping})
    kind = "classification" if operation == "roi" else "labelme"
    datasets = [Dataset.from_paths(final / part, f"{final.name} / {part}", kind=kind) for part in parts
                if any(row["image"].startswith(f"{part}/") for row in records)]
    return final, datasets, len(records), issues


def rename_labels(dataset, old, new, cancel=None, *, progress=None):
    """Validate all targets and roll back writes on commit failure."""
    if not old.strip() or not new.strip() or old == new:
        raise ValueError("请填入两个不同的非空标签。")
    scan = scan_labelme(dataset, cancel)
    changes = []
    count = 0
    for sample in measured(scan.samples, progress, total=len(scan.samples)):
        check_cancelled(cancel)
        if sample.ambiguous or not sample.shapes:
            continue
        if not any(isinstance(shape, dict) and shape.get("label") == old for shape in sample.shapes):
            continue
        path = source_file(scan.root, sample.annotation, {".json"})
        original = path.read_bytes()
        raw = json.loads(original.decode("utf-8-sig"))
        if not isinstance(raw, dict) or raw.get("shapes") != sample.shapes:
            raise ValueError(f"标注已发生变化，请重试：{path}")
        changed = deepcopy(raw)
        for shape in changed["shapes"]:
            if isinstance(shape, dict) and shape.get("label") == old:
                shape["label"] = new
                count += 1
        changes.append((path, original, changed))
    committed = []
    check_cancelled(cancel)
    try:
        for path, original, changed in changes:
            if path.read_bytes() != original:
                raise ValueError(f"标注已发生变化，请重试：{path}")
            write_json(path, changed)
            committed.append((path, original))
    except Exception as error:
        failures = []
        for path, original in reversed(committed):
            try:
                restore_annotation(path, original)
            except OSError as failure:
                failures.append(f"{path}：{failure}")
        if failures:
            raise OSError(f"{error}\n以下标注无法回滚：\n" + "\n".join(failures)) from error
        raise
    return len(changes), count


def restore_annotation(path, content):
    temporary = None
    try:
        with NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        os.replace(temporary, path)
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class CleanupCandidate:
    image: str
    annotation: str | None
    reason: str
    versions: tuple
    image_size: tuple[int, int] | None = None
    outlines: tuple[tuple[tuple[int, int], ...], ...] = ()


def cleanup_candidates(dataset, mode, minimum_area, cancel=None, *, progress=None, workers=4):
    scan = scan_labelme(dataset, cancel, workers=workers)
    detector = None
    if mode == "blank":
        from .pcb_blank_detector import PcbBlankDetector

        detector = PcbBlankDetector()
    issues = []
    missing = {item["file"] for item in scan.issues if item["type"] == "missing_annotation"}

    def inspect(sample):
        check_cancelled(cancel)
        if sample.ambiguous or (detector is None and sample.image not in missing):
            return None, None
        try:
            path = source_file(scan.root, sample.image, IMAGE_SUFFIXES)
            version = file_version(path)
            reason = "缺少配对 JSON"
            result = None
            if detector is not None:
                result = detector.analyze(path, minimum_area)
                if result.has_board:
                    return None, None
                if result.reason == "no_pcb_region":
                    reason = "待复核：未定位到 PCB 区域"
                else:
                    reason = f"待复核：PCB 区域纹理偏低，最大边缘连通域面积 {result.laplacian_max_area}"
            annotation = source_file(scan.root, sample.annotation, {".json"}) if sample.annotation else None
            return CleanupCandidate(
                sample.image, sample.annotation, reason,
                (version, file_version(annotation) if annotation else None),
                image_size=result.image_size if result is not None else None,
                outlines=result.outlines if result is not None else (),
            ), None
        except (OSError, ValueError, RuntimeError) as error:
            return None, f"{sample.image}：{error}"

    candidates = []
    with data_worker_map(workers) as process:
        for candidate, error in measured(process(inspect, scan.samples), progress, total=len(scan.samples)):
            if candidate:
                candidates.append(candidate)
            if error:
                issues.append(error)
    return candidates, issues


def recycle_candidates(dataset, candidates, cancel=None, *, progress=None):
    recycled, issues = recycle_candidate_images(dataset, candidates, cancel, progress=progress)
    return len(recycled), issues


def recycle_candidate_images(dataset, candidates, cancel=None, *, progress=None):
    """Return the images actually recycled so the review can retain unfinished entries."""
    scan = scan_labelme(dataset, cancel)
    by_image = {sample.image: sample for sample in scan.samples}
    recycled = []
    issues = []
    for candidate in measured(candidates, progress, total=len(candidates)):
        if cancel is not None and cancel.is_set():
            issues.append("已停止回收，余下候选保留在原目录。")
            break
        sample = by_image.get(candidate.image)
        if not sample or sample.ambiguous or sample.annotation != candidate.annotation:
            issues.append(f"{candidate.image}：配对已变化，请重新检查。")
            continue
        try:
            image = source_file(scan.root, candidate.image, IMAGE_SUFFIXES)
            annotation = source_file(scan.root, candidate.annotation, {".json"}) if candidate.annotation else None
            if (file_version(image), file_version(annotation) if annotation else None) != candidate.versions:
                raise ValueError("文件已变化，请重新检查。")
            recycle_file(image)
            recycled.append(candidate.image)
            if annotation:
                recycle_file(annotation)
        except (OSError, ValueError) as error:
            issues.append(f"{candidate.image}：{error}")
    return recycled, issues
