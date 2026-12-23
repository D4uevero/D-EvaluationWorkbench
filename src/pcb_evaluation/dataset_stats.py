"""Count labels in paired training images and X-AnyLabeling sidecars."""

from collections import Counter

from .dataset_catalog import scan_labelme
from .tasks import check_cancelled


DEFAULT_DATASET = r"D:\01data\datasets"
REPORT_TYPE = "pcb-training-dataset-stats"


def is_stats_report(data):
    return isinstance(data, dict) and data.get("report_type") == REPORT_TYPE


def scan_dataset(directory, cancel=None, *, progress=None, on_sample=None, workers=1, on_record=None):
    scan = scan_labelme(directory, cancel, progress=progress, workers=workers)
    root, issues = scan.root, scan.issues
    summary = {"images": len(scan.samples), "annotation_files": scan.annotations,
               "paired_images": 0, "empty_annotations": 0}
    boxes = Counter()
    label_images = Counter()
    coarse_images = Counter()
    fine_images = Counter()

    for sample in scan.samples:
        check_cancelled(cancel)
        if sample.shapes is None:
            continue
        summary["paired_images"] += 1
        path = sample.annotation
        if sample.pending_review:
            issues.append({"type": "pending_preannotation", "file": path, "detail": "请先确认模型预标注"})
            continue
        if not sample.shapes:
            summary["empty_annotations"] += 1
            issues.append({"type": "empty_annotation", "file": path, "detail": ""})
        labels_in_image = set()
        valid_shapes = True
        for index, shape in enumerate(sample.shapes, start=1):
            if not isinstance(shape, dict) or shape.get("shape_type") != "rectangle":
                issues.append({"type": "non_rectangle", "file": path, "detail": f"第 {index} 个标注"})
                valid_shapes = False
                continue
            name = shape.get("label")
            if not isinstance(name, str) or not name.strip():
                issues.append({"type": "missing_label", "file": path, "detail": f"第 {index} 个矩形框"})
                valid_shapes = False
                continue
            boxes[name] += 1
            labels_in_image.add(name)
        label_images.update(labels_in_image)
        coarse_images.update({name.partition(";")[0] for name in labels_in_image})
        fine_in_image = {name.partition(";")[2] for name in labels_in_image}
        fine_images.update(fine for fine in fine_in_image if fine.strip())
        if not sample.ambiguous and valid_shapes:
            if on_sample is not None:
                on_sample(sample.image, sample.annotation, labels_in_image)
            if on_record is not None:
                on_record(sample, labels_in_image)

    coarse_boxes = Counter()
    fine_boxes = Counter()
    labels = []
    for label, count in sorted(boxes.items(), key=lambda item: (-item[1], item[0])):
        coarse, _, fine = label.partition(";")
        coarse_boxes[coarse] += count
        if fine.strip():
            fine_boxes[fine] += count
        labels.append({"label": label, "coarse": coarse, "fine": fine or None,
                       "boxes": count, "images": label_images[label]})
    classes = [
        {"coarse": coarse, "boxes": count, "images": coarse_images[coarse]}
        for coarse, count in sorted(coarse_boxes.items(), key=lambda item: (-item[1], item[0]))
    ]
    fine_classes = [
        {"fine": fine, "boxes": count, "images": fine_images[fine]}
        for fine, count in sorted(fine_boxes.items(), key=lambda item: (-item[1], item[0]))
    ]
    summary.update(boxes=sum(boxes.values()), label_count=len(labels), coarse_count=len(classes))
    return {"report_type": REPORT_TYPE, "version": 1, "source": str(root), "summary": summary,
            "classes": classes, "labels": labels, "fine_classes": fine_classes, "issues": issues}
