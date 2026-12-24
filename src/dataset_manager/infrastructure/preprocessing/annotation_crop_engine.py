from __future__ import annotations

import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image

from dataset_manager.application.preprocessing.models import (
    AnnotationCropConfig, ProcessingRecord,
)
from dataset_manager.infrastructure.preprocessing.common import (
    load_json_copy, relative_output_path, save_image,
)


class AnnotationCropEngine:
    """Crop every LabelMe shape into a YOLO classification class directory."""

    def process(
        self,
        record: ProcessingRecord,
        dataset_root: str,
        output_directory: Path,
        config: AnnotationCropConfig,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> tuple[int, int, int]:
        if not record.annotation_valid or not record.annotation_path:
            return 0, 0, 1
        raw = load_json_copy(record.annotation_path)
        shapes = raw.get("shapes")
        if not isinstance(shapes, list):
            raise ValueError("LabelMe JSON 缺少有效的 shapes 数组")

        relative = relative_output_path(record.image_path, dataset_root)
        stem = relative.stem
        generated = skipped = 0
        with Image.open(record.image_path) as opened:
            opened.load()
            image = opened.convert("RGB")
            width, height = image.size
            for index, shape in enumerate(shapes, start=1):
                if is_cancelled is not None and is_cancelled():
                    raise InterruptedError("标注区域裁剪任务已取消")
                if not isinstance(shape, dict):
                    skipped += 1
                    continue
                bounds = self._shape_bounds(shape)
                if bounds is None:
                    skipped += 1
                    continue
                left, top, right, bottom = bounds
                left = max(0, math.floor(left) - config.padding)
                top = max(0, math.floor(top) - config.padding)
                right = min(width, math.ceil(right) + config.padding)
                bottom = min(height, math.ceil(bottom) + config.padding)
                if right <= left or bottom <= top:
                    skipped += 1
                    continue
                label = self._safe_folder_name(shape.get("label"))
                # Preserve the complete source hierarchy and place the generated
                # class directory at the source image's deepest directory level.
                target = (
                    output_directory / relative.parent / label
                    / f"{stem}_{index:03d}.png"
                )
                save_image(image.crop((left, top, right, bottom)), target)
                generated += 1
        return generated, 0, skipped

    @staticmethod
    def _shape_bounds(shape: dict[str, Any]) -> tuple[float, float, float, float] | None:
        points = shape.get("points")
        if not isinstance(points, list):
            return None
        valid: list[tuple[float, float]] = []
        for point in points:
            if not isinstance(point, (list, tuple)) or len(point) < 2:
                continue
            try:
                valid.append((float(point[0]), float(point[1])))
            except (TypeError, ValueError):
                continue
        if str(shape.get("shape_type") or "").casefold() == "circle" and len(valid) >= 2:
            (cx, cy), (ex, ey) = valid[:2]
            radius = math.hypot(ex - cx, ey - cy)
            return cx - radius, cy - radius, cx + radius, cy + radius
        if not valid:
            return None
        xs = [point[0] for point in valid]
        ys = [point[1] for point in valid]
        return min(xs), min(ys), max(xs), max(ys)

    @staticmethod
    def _safe_folder_name(value: object) -> str:
        label = str(value or "").strip() or "_空标签"
        label = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", label)
        label = label.rstrip(". ") or "_空标签"
        reserved = {"CON", "PRN", "AUX", "NUL"}
        reserved.update(f"COM{index}" for index in range(1, 10))
        reserved.update(f"LPT{index}" for index in range(1, 10))
        if label.upper() in reserved:
            label = f"_{label}"
        return label[:240]
