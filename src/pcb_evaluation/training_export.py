"""Export a saved split manifest as a YOLO detection dataset."""

from collections import Counter
from concurrent.futures import CancelledError
from contextlib import contextmanager
import csv
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from hashlib import file_digest
from itertools import chain
from pathlib import Path
from shutil import copy2, rmtree
from tempfile import TemporaryDirectory, mkdtemp

from PIL import Image

from .augmented_split import AugmentedSplit, DEFECT_COVERAGE, PLAN_FILE, SAMPLE_MANIFEST, write_split_reports
from .dataset_splits import DATASET_SPLITS
from .file_io import read_json, write_json
from .grid import IMAGE_SUFFIXES
from .paths import allocate_image_name, augmented_image_name
from .progress import data_worker_map, measured
from .tasks import check_cancelled
from .training_split import (
    EXCLUDED, OK_WITHOUT_JSON, SplitEntry, load_manifest, relative_name, save_manifest, scan_split_entries,
)
from .training_transforms import (
    Augmentation, Rectangle, augment, augmentation_recipes, coarse_label, coarse_rectangles, parse_rectangles,
    save_processed_image, valid_rectangle,
)
from .xanylabeling import annotation_document, paired_image


CLASSES = ("banmian", "guanchuan", "hanmian")  # Preserve the existing training class order.
CLASS_IDS = {name: index for index, name in enumerate(CLASSES)}
REUSED_SPLITS = ("train", "test")
STAGE_NAMES = {"input": "读取原始图片和标注", "augmentation": "增强", "split": "核对计划中的图片归属",
               "labels": "提取大类标签", "yolo": "写入 YOLO"}
AUGMENTED_PLAN_TYPE = "pcb-augmented-split-plan"


class YoloExportError(ValueError):
    def __init__(self, message, intermediate_output=None):
        super().__init__(message)
        self.intermediate_output = intermediate_output


class YoloExportCancelled(CancelledError):
    def __init__(self, intermediate_output=None):
        super().__init__()
        self.intermediate_output = intermediate_output


@dataclass(frozen=True)
class YoloExportPlan:
    source: Path
    entries: tuple[SplitEntry, ...]
    allow_source_destination: bool = False
    flatten_output: bool = False
    augmented_plan: "AugmentedExportPlan | None" = None

    @classmethod
    def from_csv(cls, path):
        source, entries = load_manifest(path)
        return cls(source, tuple(entries))


@dataclass(frozen=True)
class AugmentedExportPlan:
    source: Path
    entries: tuple[SplitEntry, ...]
    augmentation: Augmentation
    split: AugmentedSplit
    samples: tuple[dict, ...]
    scan_issues: tuple[dict, ...]


@dataclass(frozen=True)
class YoloExportSettings:
    augmentation: Augmentation | None = Augmentation()
    augment_splits: tuple[str, ...] = ("train",)
    labels_first: bool = False
    save_augmentation: bool = False
    save_labels: bool = False

    def __post_init__(self):
        if any(split not in DATASET_SPLITS for split in self.augment_splits):
            raise ValueError("增强归属必须是 train、val 或 test。")


@dataclass(frozen=True)
class ExportSample:
    entry: SplitEntry
    source_root: Path
    name: Path
    image: Path
    size: tuple[int, int]
    boxes: tuple[Rectangle, ...]
    full_labels: tuple[str, ...]
    annotation: dict | None
    operations: tuple[str, ...] = ()


def export_counts(plan, settings):
    counts = Counter(entry.split for entry in plan.entries)
    return {
        split: {
            "originals": counts[split],
            "augmented": counts[split] * settings.augmentation.outputs_per_image
            if settings.augmentation is not None and split in settings.augment_splits else 0,
        }
        for split in DATASET_SPLITS
    }


def source_file(root, relative, suffixes):
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file() or Path(relative).suffix.lower() not in suffixes:
        raise ValueError(f"文件格式无效或位置不在原始数据目录内：{relative}")
    return path


def copy_image(source, destination):
    copy2(source, destination)
    with source.open("rb") as original, destination.open("rb") as saved:
        if file_digest(original, "sha256").digest() != file_digest(saved, "sha256").digest():
            raise OSError(f"图片完整复制校验失败：{source.name}")


def yolo_text(rectangles, size):
    """Normalize pixel rectangles to YOLO center, width, and height coordinates."""
    width, height = size
    lines = []
    for box in rectangles:
        if box.label not in CLASS_IDS:
            raise ValueError(f"未知检测大类：{box.label}")
        if not valid_rectangle(box, size):
            raise ValueError("增强后的矩形框越界或宽高无效。")
        x, y = (box.left + box.right) / (2 * width), (box.top + box.bottom) / (2 * height)
        w, h = (box.right - box.left) / width, (box.bottom - box.top) / height
        if round(w, 8) == 0 or round(h, 8) == 0:
            raise ValueError("矩形框归一化后小于 YOLO 导出精度。")
        lines.append(f"{CLASS_IDS[box.label]} {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n")
    return "".join(lines)


def sample_record(sample, image_path, label_path, root):
    return {
        "split": sample.entry.split,
        "source_root": str(sample.source_root),
        "source_image": sample.entry.image,
        "source_annotation": sample.entry.annotation,
        **({"origin_image": sample.entry.origin} if sample.entry.origin else {}),
        "image": image_path.relative_to(root).as_posix(),
        "label": label_path.relative_to(root).as_posix(),
        "full_labels": sample.full_labels,
        "operations": sample.operations,
    }


@contextmanager
def sample_errors(image_name):
    try:
        yield
    except (OSError, ValueError, RecursionError, Image.DecompressionBombError) as error:
        raise ValueError(f"{image_name}：{error}") from error


def read_samples(source, roots, entries, names, keep_annotation, cancel, progress, process, *, load_pixels=True):
    def read(item):
        entry, name = item
        check_cancelled(cancel)
        root = roots[entry.source or source]
        with sample_errors(root / entry.image):
            image_path = source_file(root, entry.image, IMAGE_SUFFIXES)
            with Image.open(image_path) as image:
                size = image.size
                if entry.annotation == OK_WITHOUT_JSON:
                    if entry.labels:
                        raise ValueError("OK 图片的划分记录应为空标签。")
                    raw = annotation_document(image_path.name, size, [])
                else:
                    raw = read_json(source_file(root, entry.annotation, {".json"}))
                    if not isinstance(raw, dict) or paired_image(raw, [Path(entry.image).name]) is None:
                        raise ValueError("标注 JSON 无效或指向其他图片。")
                    if raw.get("pcb_preannotation_pending"):
                        raise ValueError("模型预标注须先人工确认。")
                boxes = tuple(parse_rectangles(raw, size))
                if load_pixels:
                    image.load()
            raw["imageData"] = None
            return ExportSample(entry, root, name, image_path, size, boxes, tuple(box.label for box in boxes),
                                raw if keep_annotation else None)

    samples = []
    seen = set()
    results = process(read, zip(entries, names))
    for sample in measured(results, progress, total=len(entries)):
        check_cancelled(cancel)
        if sample.image in seen:
            raise ValueError(f"{sample.entry.image}：同一张原图在清单中出现多次。")
        seen.add(sample.image)
        samples.append(sample)
    return samples


def augmentation_jobs(samples, used, augmentation, splits, cancel):
    for sample in samples:
        check_cancelled(cancel)
        split = sample.entry.split
        outputs = []
        if split in splits:
            for index, operations, seed in augmentation_recipes(augmentation, sample.entry.image):
                candidate = augmented_image_name(sample.name, index)
                name = allocate_image_name(candidate, used[split])
                outputs.append((name, operations, seed))
        yield sample, outputs


def augment_samples(samples, destination, jobs, cancel, progress, process):
    def enhance(job):
        sample, outputs = job
        check_cancelled(cancel)
        augmented = [sample]
        if not outputs:
            return augmented
        with sample_errors(sample.entry.image), Image.open(sample.image) as image:
            for name, operations, seed in outputs:
                check_cancelled(cancel)
                enhanced, boxes = augment(image, sample.boxes, operations, seed)
                try:
                    image_path = destination / sample.entry.split / name
                    image_path.parent.mkdir(parents=True, exist_ok=True)
                    save_processed_image(enhanced, image_path)
                    augmented.append(replace(sample, name=name, image=image_path, size=enhanced.size, boxes=tuple(boxes),
                                             operations=tuple(name for name, _ in operations)))
                finally:
                    if enhanced is not image:
                        enhanced.close()
        return augmented

    results = process(enhance, jobs)
    return list(chain.from_iterable(measured(results, progress, total=len(samples))))


def write_labelme_stage(root, samples, step, cancel, progress, process):
    def write_sample(sample):
        check_cancelled(cancel)
        with sample_errors(sample.name):
            image_path = root / sample.entry.split / sample.name
            label_path = image_path.with_suffix(".json")
            image_path.parent.mkdir(parents=True, exist_ok=True)
            if image_path != sample.image:
                copy_image(sample.image, image_path)
            shapes = []
            for shape, box in zip(sample.annotation["shapes"], sample.boxes):
                x1, y1, x2, y2 = box.left, box.top, box.right, box.bottom
                shapes.append({**shape, "label": box.label, "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]})
            width, height = sample.size
            write_json(label_path, {**sample.annotation, "imagePath": image_path.name, "imageWidth": width,
                                    "imageHeight": height, "shapes": shapes})
            return sample_record(sample, image_path, label_path, root)

    records = list(measured(process(write_sample, samples), progress, total=len(samples)))
    check_cancelled(cancel)
    write_json(root / "result_manifest.json", {"version": 1, "step": step, "samples": records})


def yolo_paths(root, sample):
    split = sample.entry.split
    return (root / "images" / split / sample.name,
            (root / "labels" / split / sample.name).with_suffix(".txt"))


def write_yolo_stage(root, samples, scratch, cancel, progress, process, *, splits=DATASET_SPLITS):
    for split in splits:
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)

    def write_sample(sample):
        check_cancelled(cancel)
        with sample_errors(sample.name):
            image_path, label_path = yolo_paths(root, sample)
            text = yolo_text(sample.boxes, sample.size)
            image_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.parent.mkdir(parents=True, exist_ok=True)
            if sample.image.is_relative_to(scratch):
                sample.image.rename(image_path)
            else:
                copy_image(sample.image, image_path)
            label_path.write_text(text, encoding="utf-8")
            return sample_record(sample, image_path, label_path, root)

    return list(measured(process(write_sample, samples), progress, total=len(samples)))


def load_reused_samples(previous, plan, cancel):
    previous_plan = YoloExportPlan.from_csv(previous / "split_manifest.csv")
    def assignments(export_plan):
        roots = {root: root.resolve() for root in {entry.source or export_plan.source for entry in export_plan.entries}}
        return {(entry.split, roots[entry.source or export_plan.source], entry.image): entry.annotation
                for entry in export_plan.entries}

    current = assignments(plan)
    if current != assignments(previous_plan):
        raise ValueError("已有导出的原图目录或图片归属与当前划分清单不一致。")

    manifest = read_json(previous / "result_manifest.json")
    if (not isinstance(manifest, dict) or manifest.get("classes") != CLASS_IDS
            or not isinstance(manifest.get("samples"), list)):
        raise ValueError("已有导出的结果清单无效或 YOLO 类别顺序不一致。")

    expected = {key: annotation for key, annotation in current.items() if key[0] in REUSED_SPLITS}
    previous_source = str(previous_plan.source.resolve())
    originals = set()
    used_labels = set()
    reused = []
    for record in manifest["samples"]:
        check_cancelled(cancel)
        if not isinstance(record, dict) or record.get("split") not in DATASET_SPLITS:
            raise ValueError("已有导出的结果清单含无效图片记录。")
        split = record["split"]
        if split not in REUSED_SPLITS:
            continue
        source_image = record.get("source_image")
        source_root = record.get("source_root", previous_source)
        if not isinstance(source_image, str) or not isinstance(source_root, str):
            raise ValueError("已有导出的结果清单含无效来源路径。")
        key = (split, Path(source_root), source_image)
        if key not in expected or record.get("source_annotation") != expected[key]:
            raise ValueError(f"已有导出的 {split} 图片与原划分清单不一致：{source_image}")

        image = Path(relative_name(str(record.get("image", ""))))
        image_dir = Path("images", split)
        if not image.is_relative_to(image_dir) or image.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"已有导出的图片路径无效：{image}")
        label = Path("labels", split) / image.relative_to(image_dir).with_suffix(".txt")
        label_key = label.as_posix().casefold()
        operations = record.get("operations")
        if record.get("label") != label.as_posix() or label_key in used_labels or not isinstance(operations, list):
            raise ValueError(f"已有导出的标签配对或增强记录无效：{image}")
        used_labels.add(label_key)
        if not operations:
            if key in originals:
                raise ValueError(f"已有导出的 {split} 原图重复：{source_image}")
            originals.add(key)
        reused.append({**record, "source_root": source_root})
    if originals != expected.keys():
        split, root, image = min(expected.keys() - originals)
        raise ValueError(f"已有导出的 {split} 缺少原图记录：{root / image}")

    inherited = manifest.get("reused_export")
    settings = inherited.get("settings") if isinstance(inherited, dict) else manifest.get("settings")
    return reused, {"directory": str(previous), "splits": REUSED_SPLITS, "settings": settings}


def copy_reused_samples(previous, root, samples, cancel, progress, process):
    def copy_sample(record):
        check_cancelled(cancel)
        split = record["split"]
        with sample_errors(record["image"]):
            for kind, key, suffixes, copy in (("images", "image", IMAGE_SUFFIXES, copy_image),
                                              ("labels", "label", {".txt"}, copy2)):
                relative = Path(record[key])
                folder = Path(kind, split)
                source = source_file(previous / folder, relative.relative_to(folder), suffixes)
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                copy(source, target)

    for _ in measured(process(copy_sample, samples), progress, total=len(samples)):
        check_cancelled(cancel)


def keep_completed_steps(final, reports, stage, phase, error):
    if not reports:
        return None
    output = stage.parent / "completed_intermediates"
    output.mkdir()
    for report in reports:
        source = report["directory"]
        target = output / source
        target.parent.mkdir(parents=True, exist_ok=True)
        (stage / source).rename(target)
    write_json(output / "export_status.json", {
        "completed_steps": reports, "stopped_at": phase, "message": str(error) or "已取消导出。",
    })
    return output.rename(final.with_name(f"{final.name}_中间结果"))


def plan_augmented_split(directory, augmentation, split, cancel=None, *, progress=None, on_phase=None, workers=1):
    if augmentation is None:
        raise ValueError("请选择至少一种增强操作。")
    if on_phase is not None:
        on_phase("扫描原始数据目录")
    source, entries, issues = scan_split_entries(directory, cancel, progress=progress, workers=workers)
    if not entries:
        raise ValueError(f"没有可导出的图片。请检查同名 LabelMe 标注（扫描异常 {len(issues):,} 条）。")
    split.counts(len(entries) * (1 + augmentation.outputs_per_image))
    entries = tuple(replace(entry, split="") for entry in sorted(entries, key=lambda entry: entry.image))
    used = {"": set()}
    names = [allocate_image_name(Path(entry.image), used[""]) for entry in entries]
    if on_phase is not None:
        on_phase("核对原图和标注并生成划分清单")
    with data_worker_map(workers, cancel=cancel) as process:
        originals = read_samples(source, {source: source}, entries, names, False, cancel, progress, process,
                                 load_pixels=False)
    pool = []
    for sample, recipes in augmentation_jobs(originals, used, augmentation, ("",), cancel):
        unknown = {coarse_label(name) for name in sample.full_labels} - CLASS_IDS.keys()
        if unknown:
            raise ValueError(f"{sample.entry.image}：未知检测大类 {', '.join(sorted(unknown))}")
        pool.append(sample)
        pool.extend(replace(sample, name=name, operations=tuple(operation for operation, _ in operations))
                    for name, operations, _ in recipes)
    root = Path()
    records = tuple(sample_record(sample, *yolo_paths(root, sample), root) for sample in split.assign(pool, cancel))
    return AugmentedExportPlan(source, entries, augmentation, split, records, tuple(issues))


def write_augmented_plan(path, plan):
    write_json(path, {"type": AUGMENTED_PLAN_TYPE, "version": 1, "source": str(plan.source),
                      "augmentation": asdict(plan.augmentation), "split": asdict(plan.split),
                      "samples": plan.samples, "scan_issues": plan.scan_issues})


def load_augmented_plan(path):
    data = read_json(path)
    if not isinstance(data, dict) or data.get("type") != AUGMENTED_PLAN_TYPE or data.get("version") != 1:
        raise ValueError("请选择增强后随机划分生成的计划 JSON。")
    try:
        source = Path(data["source"])
        if not source.is_absolute():
            raise ValueError("原始数据目录必须是绝对路径。")
        config = dict(data["augmentation"])
        config["operations"] = tuple(tuple(item) for item in config["operations"])
        augmentation = Augmentation(**config)
        split = AugmentedSplit(tuple(data["split"]["ratios"]), data["split"]["seed"])
        samples = []
        entries = []
        seen = set()
        for record in data["samples"]:
            name = planned_sample_name(record)
            if name in seen or Path(record["source_root"]) != source:
                raise ValueError("计划里的导出名称重复或原图目录不一致。")
            seen.add(name)
            relative_name(record["source_image"])
            relative_name(record["source_annotation"])
            operations = tuple(record["operations"])
            labels = tuple(record["full_labels"])
            if not all(isinstance(label, str) and label.strip() for label in labels):
                raise ValueError("计划含无效的完整标签。")
            if not operations:
                origin = record.get("origin_image")
                if origin and (not isinstance(origin, str) or not Path(origin).is_absolute()):
                    raise ValueError("计划中的原图路径无效。")
                entries.append(SplitEntry(record["source_image"], record["source_annotation"], labels, "", origin=origin))
            samples.append({**record, "operations": operations, "full_labels": labels})
        if not entries or len({entry.image for entry in entries}) != len(entries):
            raise ValueError("计划缺少原图或原图重复。")
        counts = Counter(record["split"] for record in samples)
        if [counts[part] for part in DATASET_SPLITS] != split.counts(len(entries) * (1 + augmentation.outputs_per_image)):
            raise ValueError("计划的样本数量与划分及增强设置不一致。")
        issues = tuple(issue for issue in data.get("scan_issues", ()) if isinstance(issue, dict))
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError("增强后随机划分计划格式无效。") from error
    return AugmentedExportPlan(source, tuple(entries), augmentation, split, tuple(samples), issues)


def planned_sample_name(record):
    split = record["split"]
    parent = Path("images", split)
    image = Path(relative_name(record["image"]))
    if split not in DATASET_SPLITS or not image.is_relative_to(parent) or image.suffix.lower() not in IMAGE_SUFFIXES:
        raise ValueError("计划含无效的导出图片路径或归属。")
    return image.relative_to(parent)


def apply_augmented_plan(samples, plan, cancel):
    pool = {sample.name: sample for sample in samples}
    root = Path()
    assigned = []
    for record in plan.samples:
        check_cancelled(cancel)
        sample = pool.pop(planned_sample_name(record), None)
        if sample is None:
            raise ValueError(f"增强结果缺少计划中的图片：{record['image']}")
        sample = replace(sample, entry=replace(sample.entry, split=record["split"]))
        if sample_record(sample, *yolo_paths(root, sample), root) != record:
            raise ValueError(f"原图、标注或增强结果已变化，请重新生成划分清单：{sample.entry.image}")
        assigned.append(sample)
    if pool:
        raise ValueError("增强结果中有计划之外的图片，请重新生成划分清单。")
    return assigned


def save_augmented_plan(destination, plan, *, overwrite=False):
    if not destination:
        raise ValueError("请选择保存划分清单的目录。")
    parent = Path(destination).expanduser().resolve(strict=True)
    targets = [parent / name for name in (SAMPLE_MANIFEST, DEFECT_COVERAGE, PLAN_FILE)]
    existing = []
    for target in targets:
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError(f"所选目录中的同名路径无法保存为文件：{target.name}")
        if target.is_file():
            existing.append(target)
    if existing and not overwrite:
        raise FileExistsError("所选目录已包含 " + "、".join(path.name for path in existing))

    stage = Path(mkdtemp(prefix=".pcb-split-", dir=parent))
    backup = stage / "backup"
    installed = []
    retain_backup = False
    try:
        write_augmented_plan(stage / PLAN_FILE, plan)
        write_split_reports(stage, plan.samples, CLASSES, None)
        if existing:
            backup.mkdir()
            for target in existing:
                copy2(target, backup / target.name)
        for target in targets:
            staged = stage / target.name
            if target in existing:
                staged.replace(target)
            else:
                if target.exists() or target.is_symlink():
                    raise FileExistsError(f"所选目录已包含 {target.name}")
                staged.rename(target)
            installed.append(target)
    except OSError:
        try:
            for target in reversed(installed):
                if target in existing:
                    (backup / target.name).replace(target)
                else:
                    target.unlink()
        except OSError as error:
            retain_backup = True
            raise OSError(f"文件恢复未完成。备份保存在 {backup}：{error}") from error
        raise
    finally:
        if not retain_backup:
            rmtree(stage, ignore_errors=True)
    return parent / PLAN_FILE


def export_planned_split(plan, destination, cancel=None, *, progress=None, on_phase=None, workers=1):
    export_plan = YoloExportPlan(plan.source, plan.entries, augmented_plan=plan)
    settings = YoloExportSettings(augmentation=plan.augmentation, augment_splits=())
    return export_yolo(export_plan, destination, settings, cancel, progress=progress, on_phase=on_phase, workers=workers)


def export_augmented_split(directory, destination, augmentation, split, cancel=None, *, progress=None,
                           on_phase=None, scan_workers=1, workers=1):
    plan = plan_augmented_split(directory, augmentation, split, cancel, progress=progress, on_phase=on_phase,
                                workers=scan_workers)
    return export_planned_split(plan, destination, cancel, progress=progress, on_phase=on_phase, workers=workers)


def export_yolo(plan, destination, settings=YoloExportSettings(), cancel=None, *, progress=None, on_phase=None,
                workers=1, previous_export=None, omit_empty_splits=False):
    """Write a new dataset and publish only after all image/label pairs succeed."""
    parent = Path(destination).expanduser().resolve(strict=True)
    if not parent.is_dir():
        raise ValueError("请选择有效的原始数据目录和导出位置。")
    entries = [entry for entry in plan.entries if entry.split != EXCLUDED]
    if not entries:
        raise ValueError("清单里没有要导出的图片。")
    augmented_plan = plan.augmented_plan
    if augmented_plan is not None and (settings.augmentation is None or previous_export is not None):
        raise ValueError("增强后随机划分需要使用原始数据和至少一种增强操作。")
    roots = {root: root.resolve() for root in {entry.source or plan.source for entry in entries}}
    if not plan.allow_source_destination and any(parent.is_relative_to(root) for root in roots.values()):
        raise ValueError("请选择原始数据目录之外的导出位置。")
    previous = None
    if previous_export is not None:
        previous = Path(previous_export).expanduser().resolve(strict=True)
        if not previous.is_dir() or parent.is_relative_to(previous):
            raise ValueError("请选择已有的 YOLO 导出目录，并将新结果保存到该目录之外。")
        entries = [entry for entry in entries if entry.split == "val"]
        if not entries or settings.augmentation is None:
            raise ValueError("补做增强需要划分清单中的 val 原图和至少一种增强操作。")
        settings = replace(settings, augment_splits=("val",))
    for root in {roots[entry.source or plan.source] for entry in entries}:
        if not root.is_dir():
            raise ValueError(f"原始数据目录不存在或无法访问：{root}")
    if augmented_plan is not None:
        entries = [replace(entry, split="") for entry in sorted(entries, key=lambda item: (
            roots[item.source or plan.source].as_posix(), item.image,
        ))]
    used = {split: set() for split in DATASET_SPLITS} if augmented_plan is None else {"": set()}
    names = []
    for entry in entries:
        relative = Path(entry.image)
        if plan.flatten_output:
            relative = Path(relative.name)
        names.append(allocate_image_name(relative, used[entry.split]))
    counts = export_counts(plan, settings) if augmented_plan is None else None
    check_cancelled(cancel)
    steps = ["labels"]
    if augmented_plan is not None:
        steps = ["augmentation", "split", "labels"]
    elif settings.augmentation is not None and settings.augment_splits:
        steps.insert(1 if settings.labels_first else 0, "augmentation")
    save_steps = {"labels": settings.save_labels, "augmentation": settings.save_augmentation,
                  "split": False}

    phase = STAGE_NAMES["input"]

    def begin(description):
        nonlocal phase
        phase = description
        check_cancelled(cancel)
        if on_phase is not None:
            on_phase(description)

    with TemporaryDirectory(prefix=".pcb-yolo-", dir=parent) as temporary:
        staging_root = Path(temporary)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        final = parent / f"YOLO_{stamp}_{staging_root.name.removeprefix('.pcb-yolo-')}"
        stage = staging_root / "dataset"
        scratch = staging_root / "augmented_images"
        reports = []
        provenance = {}
        try:
            with data_worker_map(workers, cancel=cancel) as process:
                if previous is not None:
                    begin("核对已有导出的数据划分")
                    reused, provenance["reused_export"] = load_reused_samples(previous, plan, cancel)
                    for item in reused:
                        if item["operations"]:
                            counts[item["split"]]["augmented"] += 1
                begin(STAGE_NAMES["input"])
                keep_annotation = any(save_steps[step] for step in steps)
                samples = read_samples(plan.source, roots, entries, names, keep_annotation, cancel, progress, process)
                for index, step in enumerate(steps, 1):
                    begin(STAGE_NAMES[step])
                    relative = Path("intermediate") / f"{index:02d}_{step}"
                    snapshot = stage / relative
                    if step == "augmentation":
                        images = snapshot if save_steps[step] else scratch
                        splits = settings.augment_splits if augmented_plan is None else ("",)
                        jobs = augmentation_jobs(samples, used, settings.augmentation, splits, cancel)
                        samples = augment_samples(samples, images, jobs, cancel, progress, process)
                    elif step == "split":
                        samples = apply_augmented_plan(samples, augmented_plan, cancel)
                    else:
                        samples = [replace(sample, boxes=tuple(coarse_rectangles(sample.boxes)))
                                   for sample in measured(samples, progress)]
                    if save_steps[step]:
                        begin(f"保存{STAGE_NAMES[step]}中间结果")
                        write_labelme_stage(snapshot, samples, step, cancel, progress, process)
                        reports.append({"step": step, "directory": relative.as_posix(), "images": len(samples)})

                begin(STAGE_NAMES["yolo"])
                splits = {sample.entry.split for sample in samples} if omit_empty_splits else DATASET_SPLITS
                exported = write_yolo_stage(stage, samples, scratch, cancel, progress, process, splits=splits)
                if previous is not None:
                    begin("复制已有训练集和测试集")
                    copy_reused_samples(previous, stage, reused, cancel, progress, process)
                    exported.extend(reused)
            check_cancelled(cancel)
            yaml_splits = DATASET_SPLITS
            if augmented_plan is None:
                save_manifest(stage / "split_manifest.csv", plan.source, plan.entries)
                provenance["input_manifest"] = "split_manifest.csv"
            else:
                begin("写入划分清单和缺陷覆盖汇总")
                counts = write_split_reports(stage, exported, CLASSES, cancel)
                write_augmented_plan(stage / PLAN_FILE, augmented_plan)
                yaml_splits = tuple(split for split, ratio in zip(DATASET_SPLITS, augmented_plan.split.ratios) if ratio)
                provenance.update(augmented_split=asdict(augmented_plan.split), sample_manifest=SAMPLE_MANIFEST,
                                  defect_coverage=DEFECT_COVERAGE, augmented_plan=PLAN_FILE,
                                  scan_issues=augmented_plan.scan_issues)
            yaml = [f"{split}: images/{split}\n" for split in yaml_splits]
            if omit_empty_splits:
                present = {record["split"] for record in exported}
                yaml = [f"{split}: images/{split}\n" if split in present else f"{split}: null\n"
                        for split in DATASET_SPLITS]
            yaml.append("names:\n")
            yaml.extend(f"  {index}: {name}\n" for name, index in CLASS_IDS.items())
            (stage / "data.yaml").write_text("".join(yaml), encoding="utf-8")
            (stage / "classes.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")
            write_json(stage / "result_manifest.json", {
                "version": 1, "classes": CLASS_IDS, "source": str(plan.source.resolve()),
                "steps": [*steps, "yolo"], "intermediate_outputs": reports,
                "settings": asdict(settings), "counts": counts, "samples": exported,
                **provenance,
            })
            check_cancelled(cancel)
            stage.rename(final)
        except (CancelledError, OSError, ValueError, RuntimeError, csv.Error) as error:
            try:
                saved = keep_completed_steps(final, reports, stage, phase, error)
            except OSError as save_error:
                raise YoloExportError(f"{phase}：{error or '已取消导出。'}；保存中间结果失败：{save_error}") from error
            if isinstance(error, CancelledError):
                raise YoloExportCancelled(saved) from error
            raise YoloExportError(f"{phase}：{error}", saved) from error
    return final
