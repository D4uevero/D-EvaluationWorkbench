from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
from typing import Any


def _boxes(document: dict[str, Any], image_path: Path) -> list[tuple[str, tuple[float, float, float, float]]]:
    if not isinstance(document, dict) or not isinstance(document.get("shapes"), list):
        raise ValueError("LabelMe shapes 必须是数组")
    if document.get("imagePath") and Path(document["imagePath"]).name != image_path.name:
        raise ValueError("imagePath 与图片文件名不一致")
    boxes = []
    for index, shape in enumerate(document["shapes"], 1):
        if not isinstance(shape, dict) or shape.get("shape_type") not in {"rectangle", "polygon"}:
            raise ValueError(f"第 {index} 个标注类型无效")
        label, points = shape.get("label"), shape.get("points")
        if not isinstance(label, str) or not label.strip() or not isinstance(points, list):
            raise ValueError(f"第 {index} 个标注类别或坐标无效")
        if len(points) < (2 if shape["shape_type"] == "rectangle" else 3):
            raise ValueError(f"第 {index} 个标注坐标不足")
        if any(
            not isinstance(point, (list, tuple)) or len(point) != 2
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in point)
            for point in points
        ):
            raise ValueError(f"第 {index} 个标注坐标无效")
        xs, ys = zip(*points)
        box = (float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys)))
        if box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError(f"第 {index} 个标注面积为零")
        boxes.append((label.strip(), box))
    return boxes


def _iou(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    x1 = max(left[0], right[0])
    y1 = max(left[1], right[1])
    x2 = min(left[2], right[2])
    y2 = min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = (left[2] - left[0]) * (left[3] - left[1])
    right_area = (right[2] - right[0]) * (right[3] - right[1])
    return intersection / (left_area + right_area - intersection)


def compare_documents(
    prediction: dict[str, Any], truth: dict[str, Any], image_path: Path,
    match_iou: float = 0.5,
) -> tuple[int, int, int]:
    """Class-aware, one-to-one maximum matching of prediction and truth boxes."""
    if not isinstance(truth, dict):
        raise ValueError("人工标注 JSON 根节点必须是对象")
    for key in ("imageWidth", "imageHeight"):
        if truth.get(key) is not None and truth[key] != prediction.get(key):
            raise ValueError(f"人工标注的 {key} 与预测图片尺寸不一致")
    predicted = _boxes(prediction, image_path)
    actual = _boxes(truth, image_path)
    edges = [
        sorted(
            (index for index, (truth_label, truth_box) in enumerate(actual)
             if label == truth_label and _iou(box, truth_box) >= match_iou),
            key=lambda index: -_iou(box, actual[index][1]),
        )
        for label, box in predicted
    ]
    assigned_truth: dict[int, int] = {}
    assigned_predictions: dict[int, int] = {}
    for start in range(len(predicted)):
        pending = deque([start])
        visited_predictions = {start}
        previous: dict[int, int] = {}
        end = None
        while pending and end is None:
            candidate = pending.popleft()
            for truth_index in edges[candidate]:
                if truth_index in previous:
                    continue
                previous[truth_index] = candidate
                owner = assigned_truth.get(truth_index)
                if owner is None:
                    end = truth_index
                    break
                if owner not in visited_predictions:
                    visited_predictions.add(owner)
                    pending.append(owner)
        while end is not None:
            candidate = previous[end]
            previous_truth = assigned_predictions.get(candidate)
            assigned_truth[end] = candidate
            assigned_predictions[candidate] = end
            end = previous_truth
    tp = len(assigned_predictions)
    return tp, len(predicted) - tp, len(actual) - tp


def compare_with_file(
    prediction: dict[str, Any], truth_path: Path, image_path: Path,
    match_iou: float,
) -> tuple[int, int, int]:
    with truth_path.open("r", encoding="utf-8-sig") as stream:
        truth = json.load(stream)
    return compare_documents(prediction, truth, image_path, match_iou)
