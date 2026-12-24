from __future__ import annotations

import math
import os
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps


class PillowVisualizationRenderer:
    @staticmethod
    def target(image_path: str, dataset_root: Path, output_root: Path) -> Path:
        source = Path(image_path).resolve()
        try:
            relative = source.relative_to(dataset_root)
        except ValueError:
            relative = Path(source.name)
        return output_root / relative

    @staticmethod
    def render(image_path: str, prediction: dict[str, Any], target: Path) -> None:
        temporary: Path | None = None
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with Image.open(image_path) as opened:
                source = ImageOps.exif_transpose(opened).convert("RGB")
            source_width, source_height = source.size
            output_size = (
                max(1, int(round(source_width * 0.5))),
                max(1, int(round(source_height * 0.5))),
            )
            rendered = source.resize(output_size, Image.Resampling.LANCZOS)
            original_shape = prediction.get("original_shape")
            if (
                isinstance(original_shape, list)
                and len(original_shape) >= 2
                and all(isinstance(value, (int, float)) for value in original_shape[:2])
                and float(original_shape[0]) > 0
                and float(original_shape[1]) > 0
            ):
                prediction_height = float(original_shape[0])
                prediction_width = float(original_shape[1])
            else:
                prediction_width = float(source_width)
                prediction_height = float(source_height)
            scale_x = output_size[0] / prediction_width
            scale_y = output_size[1] / prediction_height
            draw = ImageDraw.Draw(rendered)
            bright_width = max(3, min(output_size) // 120)
            halo_width = bright_width + max(2, bright_width // 2)
            detections = prediction.get("detections", [])
            if not isinstance(detections, list):
                raise ValueError("模型检测结果 detections 格式无效")
            for detection in detections:
                if not isinstance(detection, dict):
                    continue
                box = detection.get("box_xyxy")
                if not isinstance(box, (list, tuple)) or len(box) != 4:
                    continue
                try:
                    values = [float(value) for value in box]
                except (TypeError, ValueError):
                    continue
                if not all(math.isfinite(value) for value in values):
                    continue
                x1, y1, x2, y2 = values
                x1, x2 = sorted((x1 * scale_x, x2 * scale_x))
                y1, y2 = sorted((y1 * scale_y, y2 * scale_y))
                x1 = min(max(x1, 0.0), output_size[0] - 1)
                x2 = min(max(x2, 0.0), output_size[0] - 1)
                y1 = min(max(y1, 0.0), output_size[1] - 1)
                y2 = min(max(y2, 0.0), output_size[1] - 1)
                if x2 <= x1 or y2 <= y1:
                    continue
                rectangle = (x1, y1, x2, y2)
                draw.rectangle(rectangle, outline=(0, 0, 0), width=halo_width)
                draw.rectangle(rectangle, outline=(255, 255, 0), width=bright_width)
            suffix = target.suffix.casefold()
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=target.parent, prefix=f".{target.stem}.",
                suffix=target.suffix or ".jpg", delete=False,
            ) as stream:
                temporary = Path(stream.name)
            if suffix in {".jpg", ".jpeg"}:
                rendered.save(temporary, quality=95, subsampling=0, optimize=True)
            elif suffix == ".png":
                rendered.save(temporary, optimize=True)
            else:
                rendered.save(temporary)
            os.replace(temporary, target)
            temporary = None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
