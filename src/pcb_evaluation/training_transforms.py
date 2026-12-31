"""Image augmentation and rectangle transforms for training datasets."""

from dataclasses import dataclass, replace
from hashlib import sha256
import math
from pathlib import Path
from random import Random

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


# Apply geometric operations before appearance adjustments.
OPERATIONS = {
    "horizontal_flip": "水平翻转", "vertical_flip": "垂直翻转",
    "rotate_90": "旋转 90°", "rotate_180": "旋转 180°", "rotate_270": "旋转 270°",
    "brightness": "亮度", "contrast": "对比度", "saturation": "饱和度",
    "gaussian_blur": "高斯模糊半径", "gaussian_noise": "高斯噪声标准差",
}
TRANSPOSES = {
    "horizontal_flip": Image.Transpose.FLIP_LEFT_RIGHT,
    "vertical_flip": Image.Transpose.FLIP_TOP_BOTTOM,
    "rotate_90": Image.Transpose.ROTATE_90,
    "rotate_180": Image.Transpose.ROTATE_180,
    "rotate_270": Image.Transpose.ROTATE_270,
}
APPEARANCE_SETTINGS = {
    "brightness": (1.2, 0.1, 3.0), "contrast": (1.2, 0.1, 3.0), "saturation": (1.2, 0.1, 3.0),
    "gaussian_blur": (1.0, 0.1, 20.0), "gaussian_noise": (10.0, 0.1, 100.0),
}


@dataclass(frozen=True)
class Augmentation:
    operations: tuple[tuple[str, float | None], ...] = (("horizontal_flip", None),)
    outputs_per_image: int = 1
    max_operations: int = 1
    seed: int = 42

    def __post_init__(self):
        values = dict(self.operations)
        if not values or len(values) != len(self.operations) or values.keys() - OPERATIONS.keys():
            raise ValueError("请选择有效且不重复的增强操作。")
        if self.outputs_per_image < 1 or self.max_operations < 1 or self.seed < 0:
            raise ValueError("增强张数及组合操作数必须大于 0，随机种子不能小于 0。")
        for name, value in self.operations:
            if name in APPEARANCE_SETTINGS:
                _, minimum, maximum = APPEARANCE_SETTINGS[name]
                if not isinstance(value, (int, float)) or not minimum <= value <= maximum:
                    raise ValueError(f"{OPERATIONS[name]}必须在 {minimum} 到 {maximum} 之间。")


@dataclass(frozen=True)
class Rectangle:
    label: str
    left: float
    top: float
    right: float
    bottom: float


def annotation_shapes(raw, size):
    shapes = raw.get("shapes")
    if not isinstance(shapes, list):
        raise ValueError("标注 JSON 的 shapes 必须是数组。")
    width, height = size
    if (raw.get("imageWidth"), raw.get("imageHeight")) != size:
        raise ValueError(f"标注尺寸与图片尺寸 {width} × {height} 不一致。")
    return shapes


def parse_rectangle(shape, size, index):
    if not isinstance(shape, dict) or shape.get("shape_type") != "rectangle":
        raise ValueError(f"第 {index} 个标注不是矩形框。")
    label = shape.get("label")
    if not isinstance(label, str) or not label.strip():
        raise ValueError(f"第 {index} 个矩形框缺少标签。")
    try:
        points = shape["points"]
        if not isinstance(points, list) or len(points) < 2:
            raise ValueError
        xs, ys = zip(*((float(x), float(y)) for x, y in points))
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"第 {index} 个矩形框的坐标格式无效。") from error
    rectangle = Rectangle(label.strip(), min(xs), min(ys), max(xs), max(ys))
    if not all(math.isfinite(value) for value in (*xs, *ys)) or not valid_rectangle(rectangle, size):
        raise ValueError(f"第 {index} 个矩形框越界或宽高无效。")
    return rectangle


def parse_rectangles(raw, size):
    return [parse_rectangle(shape, size, index) for index, shape in enumerate(annotation_shapes(raw, size), 1)]


def parse_augmentation_shapes(raw, size):
    width, height = size
    geometries = []
    for index, shape in enumerate(annotation_shapes(raw, size), 1):
        if not isinstance(shape, dict) or shape.get("shape_type") != "polygon":
            geometries.append(parse_rectangle(shape, size, index))
            continue
        try:
            if not isinstance(shape["points"], list):
                raise ValueError
            points = tuple((float(x), float(y)) for x, y in shape["points"])
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"第 {index} 个多边形的坐标格式无效。") from error
        if len(set(points)) < 3 or not all(0 <= x <= width and 0 <= y <= height for x, y in points):
            raise ValueError(f"第 {index} 个多边形越界或顶点不足。")
        geometries.append(points)
    return geometries


def valid_rectangle(rectangle, size):
    width, height = size
    return 0 <= rectangle.left < rectangle.right <= width and 0 <= rectangle.top < rectangle.bottom <= height


def coarse_label(label):
    return label.split(";", 1)[0].strip()


def coarse_rectangles(rectangles):
    return [replace(rectangle, label=coarse_label(rectangle.label)) for rectangle in rectangles]


def augmentation_recipes(config, source_image):
    """Use the original relative path even when coarse labeling runs first."""
    values = dict(config.operations)
    enabled = [name for name in OPERATIONS if name in values]
    stable_seed = int.from_bytes(sha256(source_image.encode("utf-8")).digest()[:4], "big")
    seed = config.seed + stable_seed
    random = Random(seed)
    for index in range(1, config.outputs_per_image + 1):
        count = random.randint(1, min(config.max_operations, len(enabled)))
        picked = set(random.sample(enabled, count))
        yield index, tuple((name, values[name]) for name in enabled if name in picked), seed + index


def transpose_point(x, y, operation, size):
    width, height = size
    if operation == "horizontal_flip":
        return width - x, y
    if operation == "vertical_flip":
        return x, height - y
    if operation == "rotate_90":
        return y, width - x
    if operation == "rotate_180":
        return width - x, height - y
    return height - y, x  # rotate_270


def transpose_rectangle(rectangle, operation, size):
    x1, y1 = transpose_point(rectangle.left, rectangle.top, operation, size)
    x2, y2 = transpose_point(rectangle.right, rectangle.bottom, operation, size)
    return Rectangle(rectangle.label, min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))


def transpose_labelme_geometry(geometry, operation, size):
    if isinstance(geometry, Rectangle):
        return transpose_rectangle(geometry, operation, size)
    return tuple(transpose_point(x, y, operation, size) for x, y in geometry)


def augment(image, geometries, operations, seed, *, transform=transpose_rectangle):
    for name, value in operations:
        if name in TRANSPOSES:
            geometries = [transform(geometry, name, image.size) for geometry in geometries]
            image = image.transpose(TRANSPOSES[name])
        elif name == "brightness":
            image = ImageEnhance.Brightness(image).enhance(value)
        elif name == "contrast":
            image = ImageEnhance.Contrast(image).enhance(value)
        elif name == "saturation":
            image = ImageEnhance.Color(image.convert("RGB")).enhance(value)
        elif name == "gaussian_blur":
            image = image.filter(ImageFilter.GaussianBlur(value))
        elif name == "gaussian_noise":
            pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
            noise = np.random.default_rng(seed).normal(0, value, pixels.shape)
            image = Image.fromarray(np.clip(pixels + noise, 0, 255).astype(np.uint8))
    return image, geometries


def save_processed_image(image, path: Path):
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        if image.mode not in {"L", "RGB", "CMYK"}:
            image = image.convert("RGB")
        image.save(path, quality=100, subsampling=0, optimize=False)
    elif suffix == ".webp":
        image.save(path, lossless=True, quality=100, method=6)
    elif suffix == ".png":
        image.save(path, compress_level=0)
    elif suffix in {".tif", ".tiff"}:
        image.save(path, compression="raw")
    else:
        image.save(path)
