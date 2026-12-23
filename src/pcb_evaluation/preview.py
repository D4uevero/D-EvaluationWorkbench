"""Render source images with model or annotation rectangles for preview."""

from io import BytesIO
from pathlib import Path

from .file_io import IMAGE_FORMATS, file_version, open_image


PREDICTION_COLORS = {"banmian": "#44d9ed", "guanchuan": "#ff93cb", "hanmian": "#ffb067"}
SELECTED_COLOR = "#fff069"


def preview_frame(path, version, focus=None, maximum_size=(1600, 1200), *, retry="请重新运行推理"):
    from PIL import Image

    if file_version(path) != version:
        raise ValueError(f"原图已发生变化，{retry}。")

    with open_image(path, formats=IMAGE_FORMATS) as original:
        width, height = original.size
        left, top, right, bottom = 0, 0, width, height
        if focus is not None:
            x1, y1, x2, y2 = focus
            padding = max(90, 0.6 * max(x2 - x1, y2 - y1))
            left, top = max(0, int(x1 - padding)), max(0, int(y1 - padding))
            right, bottom = min(width, int(x2 + padding + 1)), min(height, int(y2 + padding + 1))
        window = (left, top, right, bottom)
        frame = original.crop(window).convert("RGB") if focus is not None else original.convert("RGB")
        frame.thumbnail(maximum_size, Image.Resampling.LANCZOS)
    if file_version(path) != version:
        raise ValueError(f"加载时原图发生变化，{retry}。")

    sx, sy = frame.width / (right - left), frame.height / (bottom - top)
    def map_box(box):
        x1, y1, x2, y2 = box
        if x2 < left or x1 > right or y2 < top or y1 > bottom:
            return None
        return ((x1 - left) * sx, (y1 - top) * sy, (x2 - left) * sx, (y2 - top) * sy)

    return frame, map_box


def draw_box(draw, coordinates, color, stroke):
    draw.rectangle(coordinates, outline="#111827", width=stroke + 2)
    draw.rectangle(coordinates, outline=color, width=stroke)


def png(frame):
    output = BytesIO()
    frame.save(output, format="PNG")
    return output.getvalue()


def review_image(report, index, mode):
    from PIL import ImageDraw

    if not 0 <= index < len(report["issues"]):
        raise FileNotFoundError("没有找到该复核条目。")
    issue = report["issues"][index]
    entry = report["images"][issue["image_index"]]
    issue_key = "predictions" if issue["type"] == "fp" else "truth"
    selected = entry[issue_key][issue["box_index"]]
    path = Path(report["source"]) / entry["image"]
    focus = selected["xyxy"] if mode == "detail" else None
    frame, map_box = preview_frame(path, entry["version"], focus)
    draw = ImageDraw.Draw(frame)

    for key, color in (("predictions", "#ff9850"), ("truth", "#48d9ff")):
        for box in entry[key]:
            coordinates = map_box(box["xyxy"])
            if box is not selected and coordinates is not None:
                draw_box(draw, coordinates, color, 2)
    draw_box(draw, map_box(selected["xyxy"]), SELECTED_COLOR, 3)
    return png(frame)


