"""Write COCO and VOC from the workbench's CSV split manifest."""

from dataclasses import replace
from math import ceil, floor
from pathlib import Path
import xml.etree.ElementTree as ET

from PIL import Image

from .dataset_catalog import Dataset
from .dataset_processing import result_directory
from .dataset_splits import DATASET_SPLITS
from .file_io import read_json, write_json
from .grid import IMAGE_SUFFIXES
from .paths import allocate_image_name
from .progress import data_worker_map, measured
from .tasks import check_cancelled
from .training_export import (
    CLASSES, apply_augmented_plan, augment_samples, augmentation_jobs, copy_image, read_samples, sample_errors,
    save_augmented_plan, source_file,
)
from .training_split import save_manifest
from .training_transforms import coarse_label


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


def export_classification(dataset: Dataset, destination, cancel=None, *, progress=None, workers=1):
    root = Path(dataset.root).resolve()
    if dataset.kind != "classification":
        raise ValueError("请选择 ROI 裁剪生成的分类数据集。")
    result = read_roi_result(root)
    samples = [(Path(sample["image"]).relative_to(root.name), sample) for sample in result["samples"]]
    with result_directory(destination, "分类样本", root) as (stage, final):
        def copy_sample(relative):
            check_cancelled(cancel)
            path = source_file(root, relative, IMAGE_SUFFIXES)
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            copy_image(path, target)

        paths = dict.fromkeys(relative for relative, _ in samples)
        with data_worker_map(workers, cancel=cancel) as process:
            for _ in measured(process(copy_sample, paths), progress, total=len(paths)):
                pass
        check_cancelled(cancel)
        manifest = [{**sample, "image": relative.as_posix()} for relative, sample in samples]
        write_json(stage / "result_manifest.json", {**result, "workbench_result": "classification",
                                                  "samples": manifest})
    return final
