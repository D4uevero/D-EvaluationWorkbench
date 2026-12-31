"""Export detection and ROI classification datasets from the workbench."""

from collections import Counter, defaultdict
from dataclasses import asdict, replace
from math import ceil, floor
from os.path import normcase
from pathlib import Path
from random import Random
import xml.etree.ElementTree as ET

from PIL import Image

from .dataset_catalog import Dataset
from .dataset_processing import result_directory
from .dataset_splits import DATASET_SPLITS, split_counts
from .file_io import read_json, write_json
from .grid import IMAGE_SUFFIXES
from .paths import allocate_image_name, augmented_image_name
from .progress import data_worker_map, measured
from .tasks import check_cancelled
from .training_export import (
    CLASSES, YoloExportPlan, apply_augmented_plan, augment_samples, augmentation_jobs,
    copy_image, export_counts, export_yolo, read_samples, sample_errors, save_augmented_plan, source_file,
)
from .training_split import relative_name, save_manifest, scan_split_entries
from .training_transforms import augment, augmentation_recipes, coarse_label, save_processed_image


def write_voc(path, image_name, size, depth, rectangles):
    """Write the image dimensions and detection boxes in Pascal VOC XML."""
    root = ET.Element("annotation")
    ET.SubElement(root, "filename").text = image_name
    image_size = ET.SubElement(root, "size")
    for key, value in zip(("width", "height", "depth"), (*size, depth)):
        ET.SubElement(image_size, key).text = str(value)
    for rectangle in rectangles:
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = rectangle.label
        ET.SubElement(obj, "difficult").text = "0"
        bounds = ET.SubElement(obj, "bndbox")
        # VOC uses one-based inclusive pixel bounds.
        for key, value in zip(("xmin", "ymin", "xmax", "ymax"),
                              (floor(rectangle.left) + 1, floor(rectangle.top) + 1,
                               ceil(rectangle.right), ceil(rectangle.bottom))):
            ET.SubElement(bounds, key).text = str(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def coco_boxes(rectangles, image_id, category_ids, first_id):
    """Convert validated rectangles to COCO's top-left and width/height coordinates."""
    for index, box in enumerate(rectangles, first_id):
        width, height = box.right - box.left, box.bottom - box.top
        yield {"id": index, "image_id": image_id, "category_id": category_ids[box.label],
               "bbox": [box.left, box.top, width, height], "area": width * height, "iscrowd": 0,
               "segmentation": []}


def export_detection_format(source, entries, destination, target, cancel=None, *, full_labels=False, progress=None,
                            augmented_plan=None, workers=4):
    if target not in {"COCO", "VOC"}:
        raise ValueError("请选择 COCO 或 Pascal VOC。")
    entries = tuple(entries)
    selected = sorted(augmented_plan.entries, key=lambda entry: entry.image) if augmented_plan else [
        entry for entry in entries if entry.split in DATASET_SPLITS
    ]
    if not selected:
        raise ValueError("清单没有可导出的图片。")
    roots = {entry.source or source: Path(entry.source or source).resolve() for entry in selected}
    categories = set(CLASSES) if not full_labels else set()
    records = []
    partitions = {split: {"images": [], "annotations": []} for split in DATASET_SPLITS}
    manifest = []
    with result_directory(destination, target, *roots.values()) as (stage, final):
        for split in DATASET_SPLITS:
            (stage / "images" / split).mkdir(parents=True)
            if target == "VOC":
                (stage / "labels" / split).mkdir(parents=True)

        used = {"": set()} if augmented_plan else {split: set() for split in DATASET_SPLITS}
        names = [allocate_image_name(Path(entry.image), used[entry.split]) for entry in selected]
        def publish(sample):
            check_cancelled(cancel)
            entry, root, size = sample.entry, sample.source_root, sample.size
            with sample_errors(root / entry.image):
                path = root / entry.image
                depth = 3
                if target == "VOC":
                    with Image.open(sample.image) as image:
                        depth = len(image.getbands())
                boxes = sample.boxes
                original_labels = sorted({box.label for box in boxes})
                if not full_labels:
                    boxes = [replace(box, label=coarse_label(box.label)) for box in boxes]
                    unknown = {box.label for box in boxes}.difference(CLASSES)
                    if unknown:
                        raise ValueError(f"未知检测大类：{', '.join(sorted(unknown))}")
                output = Path(entry.split) / sample.name
                image_path = stage / "images" / output
                image_path.parent.mkdir(parents=True, exist_ok=True)
                copy_image(sample.image, image_path)
                if target == "VOC":
                    write_voc((stage / "labels" / output).with_suffix(".xml"),
                              sample.name.as_posix(), size, depth, boxes)
                return (entry, output, size, boxes), {
                    "split": entry.split, "image": f"images/{output.as_posix()}",
                    "source_image": str(path), "source_annotation": entry.annotation,
                    "origin_image": entry.origin or str(path), "full_labels": original_labels,
                    "operations": sample.operations,
                }

        with data_worker_map(workers, cancel=cancel) as process:
            samples = read_samples(source, roots, selected, names, False, cancel, progress, process, load_pixels=False)
            if augmented_plan:
                jobs = augmentation_jobs(samples, used, augmented_plan.augmentation, ("",), cancel)
                samples = augment_samples(samples, stage.parent / "augmented", jobs, cancel, progress, process)
                samples = apply_augmented_plan(samples, augmented_plan, cancel)
            for record, item in measured(process(publish, samples), progress, total=len(samples)):
                if full_labels:
                    categories.update(item["full_labels"])
                if target == "COCO":
                    records.append(record)
                manifest.append(item)

        names = sorted(categories, key=lambda name: (name.casefold(), name)) if full_labels else CLASSES
        ids = {name: index for index, name in enumerate(names, 1)}
        for entry, output, size, boxes in records:
            check_cancelled(cancel)
            relative = Path(*output.parts[1:]).as_posix()
            images, annotations = (partitions[entry.split][key] for key in ("images", "annotations"))
            image_id = len(images) + 1
            images.append({"id": image_id, "file_name": relative, "width": size[0], "height": size[1]})
            annotations.extend(coco_boxes(boxes, image_id, ids, len(annotations) + 1))

        mapping = [{"id": ids[name], "name": name, **({"yolo_id": ids[name] - 1} if not full_labels else {})}
                   for name in names]
        if target == "COCO":
            for split, data in partitions.items():
                write_json(stage / f"instances_{split}.json",
                           {**data, "categories": [{"id": item["id"], "name": item["name"]} for item in mapping]})
        if augmented_plan:
            save_augmented_plan(stage, augmented_plan)
        else:
            save_manifest(stage / "split_manifest.csv", source, entries)
        write_json(stage / "result_manifest.json", {"workbench_result": target, "categories": mapping,
                                                  "samples": manifest, "version": 1})
    return final


def read_roi_result(root):
    try:
        result = read_json(root.parent / "result_manifest.json")
    except FileNotFoundError as error:
        raise ValueError("请选择 ROI 裁剪生成的分类数据集目录。") from error
    if not isinstance(result, dict) or result.get("workbench_result") != "roi" or not isinstance(result.get("samples"), list):
        raise ValueError("请选择 ROI 裁剪生成的分类数据集。")
    return result


def load_roi_dataset(directory):
    root = Path(directory).resolve()
    if (root / "result_manifest.json").is_file():
        root /= "data"
    if not root.is_dir():
        raise ValueError("找不到 ROI 裁剪结果中的 data 目录。")
    read_roi_result(root)
    return Dataset.from_paths(root, f"{root.parent.name} / {root.name}", kind="classification")


def prepare_direct_yolo(dataset, ratios, split_seed, cancel=None, *, progress=None, workers=1):
    split_counts(0, ratios)
    root, entries, issues = scan_split_entries(dataset, cancel, progress=progress, workers=workers)
    eligible = []
    groups = defaultdict(list)
    for entry in entries:
        check_cancelled(cancel)
        unknown = {coarse_label(name) for name in entry.labels}.difference(CLASSES)
        if unknown:
            issues.append({"file": entry.image, "type": "未知检测大类",
                           "detail": ", ".join(sorted(unknown))})
        else:
            eligible.append(entry)
            groups[normcase(entry.origin or str(root / entry.image))].append(entry)
    if not eligible:
        return YoloExportPlan(root, ()), issues

    targets = list(split_counts(len(eligible), ratios))
    active = [index for index, ratio in enumerate(ratios) if ratio]
    if len(groups) < len(active):
        raise ValueError(f"有 {len(groups)} 组独立原图，至少需要 {len(active)} 组才能填满所选集合。")
    for index in active:
        if not targets[index]:
            donor = max(active, key=targets.__getitem__)
            targets[donor] -= 1
            targets[index] = 1

    ordered = [groups[key] for key in sorted(groups)]
    Random(split_seed).shuffle(ordered)
    ordered.sort(key=len, reverse=True)
    counts = [0] * len(DATASET_SPLITS)
    splits_by_image = {}
    for group_index, entries_in_group in enumerate(ordered):
        check_cancelled(cancel)
        empty = [index for index in active if not counts[index]]
        candidates = empty if len(ordered) - group_index == len(empty) else active
        selected = max(candidates, key=lambda index: targets[index] - counts[index])
        counts[selected] += len(entries_in_group)
        splits_by_image.update((entry.image, DATASET_SPLITS[selected]) for entry in entries_in_group)
    return YoloExportPlan(root, tuple(replace(entry, split=splits_by_image[entry.image]) for entry in eligible)), issues


def export_direct_yolo(dataset, destination, ratios, split_seed, settings, cancel=None, *, progress=None, on_phase=None,
                       workers=1):
    plan, issues = prepare_direct_yolo(dataset, ratios, split_seed, cancel, progress=progress, workers=workers)
    counts = export_counts(plan, settings)
    if not plan.entries:
        return None, counts, issues
    if settings.augmentation is not None and (not settings.augment_splits
            or any(not counts[split]["originals"] for split in settings.augment_splits)):
        raise ValueError("请选择比例大于 0 的增强集合。")
    parent = Path(destination).expanduser().resolve()
    if parent.is_relative_to(plan.source):
        raise ValueError("请选择数据集目录以外的输出位置。")
    check_cancelled(cancel)
    parent.mkdir(parents=True, exist_ok=True)
    output = export_yolo(plan, parent, settings, cancel, progress=progress, on_phase=on_phase, workers=workers,
                         omit_empty_splits=True)
    return output, counts, issues


def classification_assignments(samples, ratios, seed, cancel):
    split_counts(len(samples), ratios)  # Validate ratios before assigning groups.
    weights = {split: ratio / sum(ratios) for split, ratio in zip(DATASET_SPLITS, ratios) if ratio}
    groups = defaultdict(list)
    categories = Counter()
    for relative, sample in samples:
        check_cancelled(cancel)
        origin = sample.get("origin_image") or sample.get("source_image") or relative.as_posix()
        groups[normcase(origin)].append(relative)
        categories[relative.parts[0]] += 1

    ordered = [groups[key] for key in sorted(groups)]
    Random(seed).shuffle(ordered)
    ordered.sort(key=len, reverse=True)
    counts = {split: Counter() for split in weights}
    assignments = {}
    for index, group in enumerate(ordered):
        check_cancelled(cancel)
        labels = Counter(relative.parts[0] for relative in group)
        empty = [split for split in weights if not counts[split]]
        eligible = empty if len(ordered) - index == len(empty) else weights

        def gain(split):
            # Reduce per-class error without letting common classes hide rare ones.
            return sum(quantity * (2 * (weights[split] * categories[name] - counts[split][name]) - quantity)
                       / categories[name] for name, quantity in labels.items())

        selected = max(eligible, key=gain)
        counts[selected].update(labels)
        assignments.update(dict.fromkeys(group, selected))
    return assignments


def export_classification(dataset: Dataset, destination, cancel=None, *, progress=None, workers=1,
                          ratios=None, split_seed=42, augmentation=None, augment_splits=()):
    root = Path(dataset.root).resolve()
    if dataset.kind != "classification":
        raise ValueError("请选择 ROI 裁剪生成的分类数据集。")
    result = read_roi_result(root)
    samples = list({Path(relative_name(sample["image"])).relative_to(root.name): sample
                    for sample in result["samples"]}.items())
    if not samples:
        raise ValueError("所选 ROI 数据集没有可导出的裁片。")
    assignments = classification_assignments(samples, ratios, split_seed, cancel) if ratios is not None else {}
    if augmentation is not None and ratios is not None:
        enabled = {split for split, ratio in zip(DATASET_SPLITS, ratios) if ratio}
        if not augment_splits or not set(augment_splits) <= enabled:
            raise ValueError("请选择比例大于 0 的增强集合。")

    def target_for(relative):
        return Path(assignments[relative]) / relative if assignments else relative

    used = {target_for(relative).with_suffix("").as_posix().casefold() for relative, _ in samples}

    def planned_samples():
        for relative, sample in samples:
            check_cancelled(cancel)
            target = target_for(relative)
            split = assignments.get(relative)
            record = {**sample, "image": target.as_posix()}
            if split is not None:
                record["split"] = split
            variants = []
            if augmentation is not None and (split is None or split in augment_splits):
                for index, operations, seed in augmentation_recipes(augmentation, relative.as_posix()):
                    name = allocate_image_name(augmented_image_name(target, index), used)
                    variants.append((name, operations, seed))
            yield relative, target, record, variants

    with result_directory(destination, "分类样本", root) as (stage, final):
        def copy_sample(planned):
            check_cancelled(cancel)
            relative, target, record, variants = planned
            path = source_file(root, relative, IMAGE_SUFFIXES)
            output = stage / target
            output.parent.mkdir(parents=True, exist_ok=True)
            copy_image(path, output)
            rows = [record]
            if variants:
                with Image.open(path) as image:
                    for name, operations, seed in variants:
                        check_cancelled(cancel)
                        transformed, _ = augment(image, (), operations, seed)
                        try:
                            save_processed_image(transformed, stage / name)
                        finally:
                            if transformed is not image:
                                transformed.close()
                        rows.append({**record, "image": name.as_posix(),
                                     "operations": [operation for operation, _ in operations]})
            return rows

        manifest = []
        with data_worker_map(workers, cancel=cancel) as process:
            for rows in measured(process(copy_sample, planned_samples()), progress, total=len(samples)):
                manifest.extend(rows)
        check_cancelled(cancel)
        settings = {"ratios": ratios, "split_seed": split_seed,
                    "augmentation": asdict(augmentation) if augmentation is not None else None,
                    "augment_splits": augment_splits}
        write_json(stage / "result_manifest.json", {**result, "workbench_result": "classification",
                                                  "settings": settings, "samples": manifest})
    return final
