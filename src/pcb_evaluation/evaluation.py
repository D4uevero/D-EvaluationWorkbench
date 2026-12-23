"""Run PCB grid inference and compare its rectangles with X-AnyLabeling annotations."""

from collections import Counter, defaultdict, deque
from datetime import datetime
from hashlib import file_digest
import math
from pathlib import Path, PurePosixPath
import runpy

from . import grid
from .classification import ROUTES, RegionClassifiers
from .file_io import IMAGE_FORMATS, file_version, open_image, read_json, write_json
from .progress import measured
from .tasks import check_cancelled

CLASSES = ROUTES
INFERENCE = {"imgsz": 640, "conf": 0.25, "iou": 0.70, "max_det": 300}
MATCH_IOU = 0.50
REPORT_VERSION = 3


def inference_settings(values):
    if not isinstance(values, dict):
        raise ValueError("推理参数格式无效。")
    settings = INFERENCE.copy()
    size = values.get("imgsz", settings["imgsz"])
    if type(size) is not int or size < 1:
        raise ValueError("推理尺寸 imgsz 必须是正整数。")
    settings["imgsz"] = size
    for key, title in (("conf", "置信度"), ("iou", "NMS IoU")):
        threshold = values.get(key, settings[key])
        if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
            raise ValueError(f"{title}必须在 0 到 1 之间。")
        settings[key] = float(threshold)
    return settings


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def yolo_factory():
    try:
        if open_image is None:
            raise ImportError("Pillow")
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(f"缺少推理依赖，请用原标注项目的 Python 或安装 requirements.txt：{exc}") from exc
    return YOLO


def run_inference(run_dir, run, grid_script, progress, *, cancel=None):
    YOLO = yolo_factory()
    grid_functions = runpy.run_path(str(grid_script)) if grid_script else vars(grid)
    source = Path(run["source"])
    images = grid_functions["find_images"](source, recursive=True)
    check_cancelled(cancel)
    if not images:
        raise ValueError("图片目录中没有支持的图片。")
    progress(0, len(images), "")

    weights = Path(run["weights"])
    weights_version = file_version(weights)
    with weights.open("rb") as stream:
        run["weights_sha256"] = file_digest(stream, "sha256").hexdigest()
    check_cancelled(cancel)
    model = YOLO(str(weights))
    if file_version(weights) != weights_version:
        raise ValueError("加载模型时权重文件发生变化，请重新运行。")
    if model.task != "detect":
        raise ValueError(f"请选择目标检测模型的 .pt 权重，当前模型任务为 {model.task}。")

    options = dict(run["inference"], save=False, verbose=False)
    classifiers = RegionClassifiers(run["classification_models"], YOLO) if run.get("classification_models") else None
    records = []
    for index, image in enumerate(images, start=1):
        check_cancelled(cancel)
        relative = image.relative_to(source)
        record = {"image": relative.as_posix()}
        try:
            version = file_version(image)
            with open_image(image, formats=IMAGE_FORMATS) as original:
                if original.getexif().get(274, 1) != 1:
                    raise ValueError("图片含 EXIF 旋转信息，请将图片转正并移除方向信息后重新运行。")
                rgb = original.convert("RGB")
                annotation = grid_functions["predict_grid"](model, rgb, image.name, options)
                if classifiers is not None and annotation["shapes"]:
                    classifiers.annotate(rgb, annotation["shapes"])
            if file_version(image) != version:
                raise ValueError("推理期间图片发生变化，请重新运行。")
            count = len(annotation["shapes"])
            if count:
                target = run_dir / "predictions" / relative.with_suffix(".json")
                write_json(target, annotation)
            record.update(
                state="ok", boxes=count, version=version,
                size=[annotation["imageWidth"], annotation["imageHeight"]],
            )
            if classifiers is not None:
                record["classification_counts"] = classification_counts(annotation)
        except Exception as exc:
            record.update(state="failed", error=str(exc) or type(exc).__name__)
        records.append(record)
        progress(index, len(images), record["image"])

    check_cancelled(cancel)
    run.update(images=records, status="completed", finished_at=timestamp())
    return run


def classification_counts(annotation):
    return dict(Counter(shape["classification"]["status"] for shape in annotation["shapes"]))


def classify_saved_detections(run_dir, run, parent_dir, original_records, progress, *, cancel=None):
    source = Path(run["source"])
    if not source.is_dir():
        raise ValueError(f"找不到分类裁图所需的原图目录：{source}")
    total = sum(record["state"] == "ok" and record.get("boxes", 0) > 0 for record in original_records)
    progress(0, total, "")
    classifiers = RegionClassifiers(run["classification_models"], yolo_factory())
    records = []
    completed = 0
    for original in original_records:
        check_cancelled(cancel)
        record = original.copy()
        record.pop("classification_counts", None)
        records.append(record)
        if record["state"] != "ok" or not record.get("boxes"):
            continue

        try:
            relative = Path(record["image"])
            annotation, _boxes = prediction_document(parent_dir, record)
            image_path = source / relative
            try:
                if file_version(image_path) != record["version"]:
                    raise ValueError("原图已发生变化")
                with open_image(image_path, formats=IMAGE_FORMATS) as image:
                    if list(image.size) != record["size"] or image.getexif().get(274, 1) != 1:
                        raise ValueError("原图尺寸或方向与检测记录不一致")
                    classifiers.annotate(image.convert("RGB"), annotation["shapes"])
                if file_version(image_path) != record["version"]:
                    raise ValueError("分类期间原图发生变化")
            except (OSError, ValueError, OverflowError) as error:
                classifiers.mark_input_error(annotation["shapes"], str(error))

            write_json(run_dir / "predictions" / relative.with_suffix(".json"), annotation)
            record["classification_counts"] = classification_counts(annotation)
        except (OSError, ValueError, OverflowError) as error:
            record.update(state="failed", error=f"无法复用检测框：{error}")
        completed += 1
        progress(completed, total, record["image"])
    check_cancelled(cancel)
    run["images"] = records


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def read_boxes(path, image, size):
    return decode_boxes(read_json(path), image, size)


def decode_boxes(data, image, size):
    if not isinstance(data, dict) or not isinstance(data.get("shapes"), list):
        raise ValueError("需要 X-AnyLabeling JSON，其中 shapes 必须为数组，正常图使用空数组。")
    image_path = data.get("imagePath")
    if image_path is not None:
        if not isinstance(image_path, str) or PurePosixPath(image_path.replace("\\", "/")).name != image.name:
            raise ValueError("JSON 中的 imagePath 与原图文件名不一致。")
    if size:
        for key, expected in zip(("imageWidth", "imageHeight"), size):
            if key in data and data[key] is not None and data[key] != expected:
                raise ValueError("JSON 中的图像尺寸与推理时的原图不一致。")

    boxes = []
    for index, shape in enumerate(data["shapes"], start=1):
        if not isinstance(shape, dict) or shape.get("shape_type") != "rectangle":
            raise ValueError(f"第 {index} 个标注需要使用矩形框。")
        label = shape.get("label")
        points = shape.get("points")
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"第 {index} 个矩形缺少类别。")
        if (not isinstance(points, list) or len(points) not in (2, 4) or
                any(not isinstance(p, list) or len(p) != 2 or not all(map(number, p)) for p in points)):
            raise ValueError(f"第 {index} 个矩形的坐标无效。")
        xs, ys = zip(*points)
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        if x1 == x2 or y1 == y2:
            raise ValueError(f"第 {index} 个矩形的面积为零。")
        if len(points) == 4 and {tuple(p) for p in points} != {(x1, y1), (x2, y1), (x2, y2), (x1, y2)}:
            raise ValueError(f"第 {index} 个矩形需要使用与图像坐标轴对齐的框。")
        if size and not (0 <= x1 < x2 <= size[0] and 0 <= y1 < y2 <= size[1]):
            raise ValueError(f"第 {index} 个矩形超出原图边界。")
        box = {"label": label.strip(), "xyxy": [x1, y1, x2, y2]}
        if number(shape.get("score")):
            box["score"] = shape["score"]
        boxes.append(box)
    return boxes


def read_prediction_boxes(run_dir, record):
    return read_prediction_data(run_dir, record)[0]


def read_prediction_data(run_dir, record):
    if "production_boxes" in record:
        return record["production_boxes"], []
    if record["boxes"] == 0:
        return [], []
    data, boxes = prediction_document(run_dir, record)
    return boxes, [shape.get("classification") for shape in data["shapes"]]


def prediction_document(run_dir, record):
    image = Path(record["image"])
    if image.anchor or ".." in image.parts:
        raise ValueError(f"推理记录中的相对路径无效：{image}")
    data = read_json(run_dir / "predictions" / image.with_suffix(".json"))
    boxes = decode_boxes(data, image, record["size"])
    if len(boxes) != record["boxes"]:
        raise ValueError("预测框数与推理清单不一致。")
    return data, boxes


def iou(left, right):
    ax, ay, bx, by = left
    cx, cy, dx, dy = right
    intersection = max(0, min(bx, dx) - max(ax, cx)) * max(0, min(by, dy) - max(ay, cy))
    return intersection / ((bx - ax) * (by - ay) + (dx - cx) * (dy - cy) - intersection)


def match_boxes(predictions, truth):
    """Maximum-cardinality one-to-one matching within each class."""
    by_label = defaultdict(list)
    for index, box in enumerate(truth):
        by_label[box["label"]].append(index)

    edges = []
    for prediction in predictions:
        overlaps = [
            (iou(prediction["xyxy"], truth[index]["xyxy"]), index)
            for index in by_label[prediction["label"]]
        ]
        overlaps = [(overlap, index) for overlap, index in overlaps if overlap >= MATCH_IOU]
        edges.append([index for _overlap, index in sorted(overlaps, key=lambda item: (-item[0], item[1]))])

    assigned_truth = {}
    assigned_predictions = {}
    order = sorted(range(len(predictions)), key=lambda index: -predictions[index].get("score", 0))
    for start in order:
        # Reassign earlier predictions along an alternating path if that adds another match.
        pending = deque([start])
        visited_predictions = {start}
        previous = {}
        end = None
        while pending and end is None:
            p = pending.popleft()
            for t in edges[p]:
                if t in previous:
                    continue
                previous[t] = p
                owner = assigned_truth.get(t)
                if owner is None:
                    end = t
                    break
                if owner not in visited_predictions:
                    visited_predictions.add(owner)
                    pending.append(owner)
        while end is not None:
            p = previous[end]
            prior = assigned_predictions.get(p)
            assigned_truth[end] = p
            assigned_predictions[p] = end
            end = prior
    return assigned_predictions


def metrics(counts):
    tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def evaluate(run_dir, run, annotations, *, progress=None):
    if not annotations.is_dir():
        raise ValueError(f"找不到人工标注目录：{annotations}")
    images = run["images"]
    counts = defaultdict(Counter)
    summary = Counter()
    details = []
    issues = []
    for record in measured(images, progress):
        image = Path(record["image"])
        result = {"image": record["image"], "problems": []}
        details.append(result)
        if record["state"] == "failed":
            result["problems"].append(["inference_failed", f'推理失败：{record["error"]}'])
            summary["inference_failed"] += 1
            continue

        has_predictions = record["boxes"] > 0
        summary["inferred"] += 1
        summary["with_predictions" if has_predictions else "empty_predictions"] += 1
        annotation_missing = False
        try:
            truth = read_boxes(annotations / image.with_suffix(".json"), image, record.get("size"))
        except FileNotFoundError:
            annotation_missing = True
            truth = []
            if not has_predictions:
                result["problems"].append(["pending", "无人工标注且模型无框"])
                summary["pending"] += 1
        except (ValueError, OSError, OverflowError) as exc:
            result["problems"].append(["annotation_invalid", f"人工标注无效：{exc}"])
            summary["annotation_invalid"] += 1

        try:
            if file_version(Path(run["source"]) / image) != record["version"]:
                raise ValueError("原图已更改，请重新运行推理。")
            predictions = read_prediction_boxes(run_dir, record)
        except (ValueError, OSError, OverflowError) as exc:
            result["problems"].append(["prediction_invalid", f"推理记录不可用：{exc}"])
            summary["prediction_invalid"] += 1

        if result["problems"]:
            continue

        matches = match_boxes(predictions, truth)
        matched_truth = set(matches.values())
        result.update(
            truth=truth, predictions=predictions, matches=list(matches.items()),
            version=record["version"], size=record["size"],
        )
        summary["evaluated"] += 1
        if not has_predictions:
            summary["evaluated_empty_predictions"] += 1
        if annotation_missing:
            result["annotation_missing"] = True
            summary["evaluated_missing_annotations"] += 1
        for kind, boxes, matched in (("fp", predictions, matches), ("fn", truth, matched_truth)):
            for index, box in enumerate(boxes):
                if index in matched:
                    if kind == "fp":
                        counts[box["label"]]["tp"] += 1
                else:
                    counts[box["label"]][kind] += 1
                    issues.append({"type": kind, "image_index": len(details) - 1, "box_index": index})

    class_names = [*CLASSES, *sorted(counts.keys() - set(CLASSES))]
    total = Counter()
    for count in counts.values():
        total.update(count)
    return {
        "version": REPORT_VERSION,
        "run_id": run["id"],
        "created_at": timestamp(),
        "source": run["source"],
        "weights": run["weights"],
        "weights_sha256": run["weights_sha256"],
        "parameters": {**run["inference"], "match_iou": MATCH_IOU, "grid": [2, 3]},
        "annotations": str(annotations),
        "summary": {"images": len(images), **{
            key: summary[key] for key in ("inferred", "empty_predictions", "with_predictions", "evaluated",
                                         "evaluated_empty_predictions", "evaluated_missing_annotations",
                                         "pending", "inference_failed", "annotation_invalid", "prediction_invalid")
        }},
        "overall": metrics(total),
        "classes": [{"label": label, **metrics(counts[label])} for label in class_names],
        "images": details,
        "issues": issues,
    }
