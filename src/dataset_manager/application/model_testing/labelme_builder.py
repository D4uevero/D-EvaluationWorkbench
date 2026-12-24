from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from PIL import Image

from dataset_manager.application.model_testing.models import ModelType


class LabelMeDocumentBuilder:
    """Converts normalized model predictions into LabelMe documents."""

    @staticmethod
    def build(
        image_path: str, prediction: dict[str, Any], model_type: ModelType
    ) -> dict[str, Any]:
        original_shape = prediction.get("original_shape")
        if (
            isinstance(original_shape, list)
            and len(original_shape) >= 2
            and all(isinstance(value, (int, float)) for value in original_shape[:2])
        ):
            height, width = int(original_shape[0]), int(original_shape[1])
        else:
            with Image.open(image_path) as image:
                width, height = image.size
        detections = prediction.get("detections", [])
        if not isinstance(detections, list):
            raise ValueError("模型检测结果 detections 格式无效")
        segments = prediction.get("segments", [])
        if not isinstance(segments, list):
            segments = []
        shapes: list[dict[str, Any]] = []
        for index, detection in enumerate(detections):
            if not isinstance(detection, dict):
                raise ValueError("模型检测结果必须是对象")
            label = str(detection.get("class_name", "")).strip()
            if not label:
                raise ValueError("模型检测结果缺少类别名称")
            confidence = float(detection.get("confidence", 0.0))
            if not math.isfinite(confidence):
                confidence = 0.0
            confidence = min(max(confidence, 0.0), 1.0)
            polygon = None
            if (
                model_type is ModelType.YOLO_SEGMENTATION
                and index < len(segments)
                and isinstance(segments[index], (list, tuple))
                and len(segments[index]) >= 3
            ):
                polygon = LabelMeDocumentBuilder._polygon_points(
                    segments[index], width, height
                )
            if polygon is not None:
                points = polygon
                shape_type = "polygon"
            else:
                box = detection.get("box_xyxy")
                if not isinstance(box, (list, tuple)) or len(box) != 4:
                    raise ValueError("模型检测结果缺少 box_xyxy")
                coordinates = [float(value) for value in box]
                if not all(math.isfinite(value) for value in coordinates):
                    raise ValueError("模型检测框包含非有限坐标")
                x1, y1, x2, y2 = coordinates
                x1, x2 = sorted((min(max(x1, 0.0), width), min(max(x2, 0.0), width)))
                y1, y2 = sorted((min(max(y1, 0.0), height), min(max(y2, 0.0), height)))
                if x2 <= x1 or y2 <= y1:
                    continue
                points = [[x1, y1], [x2, y2]]
                shape_type = "rectangle"
            shapes.append({
                "label": label,
                "points": points,
                "group_id": None,
                "shape_type": shape_type,
                "flags": {},
                "confidence": confidence,
            })
        return {
            "version": "5.0.1",
            "flags": {},
            "shapes": shapes,
            "imagePath": Path(image_path).name,
            "imageData": None,
            "imageHeight": height,
            "imageWidth": width,
        }

    @staticmethod
    def _polygon_points(
        raw_points: list[Any] | tuple[Any, ...], width: int, height: int
    ) -> list[list[float]] | None:
        points: list[list[float]] = []
        try:
            for point in raw_points:
                if not isinstance(point, (list, tuple)) or len(point) < 2:
                    return None
                x, y = float(point[0]), float(point[1])
                if not math.isfinite(x) or not math.isfinite(y):
                    return None
                points.append([
                    min(max(x, 0.0), width),
                    min(max(y, 0.0), height),
                ])
        except (TypeError, ValueError):
            return None
        unique = {(round(x, 6), round(y, 6)) for x, y in points}
        return points if len(unique) >= 3 else None
