"""PCB 2x3 grid inference, from the existing auto_annotate.py workflow."""

import math

from .xanylabeling import annotation_document, rectangle_shape

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def find_images(source, recursive=False):
    if source.is_file():
        if source.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError("不支持的图片格式：" + str(source))
        return [source]
    if not source.is_dir():
        raise ValueError("图片路径不存在：" + str(source))
    iterator = source.rglob("*") if recursive else source.iterdir()
    return validate_prediction_names(sorted(p for p in iterator if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES))


def validate_prediction_names(images):
    # 同目录同主名不同后缀会共用一个 JSON，必须先排除歧义。
    targets = {}
    for image in images:
        target = image.with_suffix(".json")
        if target in targets:
            raise ValueError(f"标注文件名冲突：{targets[target]} 和 {image}；请先重命名其中一张图片")
        targets[target] = image
    return images


def build_annotation(result, image_name):
    """结果坐标已映射到原图，不再次按推理尺寸缩放。"""
    height, width = map(int, result.orig_shape)
    if result.boxes is None:
        raise ValueError("模型没有返回检测框，请确认权重为目标检测模型")
    shapes = []
    boxes = result.boxes
    for coords, score, class_id in zip(
        boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.cls.cpu().tolist()
    ):
        if not all(math.isfinite(v) for v in [*coords, score, class_id]):
            raise ValueError("模型返回了无效坐标或置信度")
        x1, y1, x2, y2 = map(float, coords)
        x1, x2 = sorted(max(0.0, min(float(width), x)) for x in (x1, x2))
        y1, y2 = sorted(max(0.0, min(float(height), y)) for y in (y1, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        shape = rectangle_shape(str(result.names[int(class_id)]), (x1, y1, x2, y2))
        shape["score"] = float(score)
        shapes.append(shape)
    return annotation_document(image_name, (width, height), shapes)


def grid_bounds(width, height):
    """Cover the image with a 2 × 3 grid at integer pixel boundaries."""
    if width < 3 or height < 2:
        raise ValueError("六宫格模式要求图片宽度至少 3 像素、高度至少 2 像素")
    row_edges = [row * height // 2 for row in range(3)]
    column_edges = [column * width // 3 for column in range(4)]
    return [
        (column_edges[column], row_edges[row], column_edges[column + 1], row_edges[row + 1])
        for row in range(2) for column in range(3)
    ]


def split_grid(image):
    """与项目 _split_image_grid 一致：按行优先等分为 2行×3列。"""
    import numpy as np

    bounds = grid_bounds(*image.size)
    # 与项目一致，将 RGB 原图转成 Ultralytics 数组输入要求的 BGR。
    bgr = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
    regions = []
    for left, top, right, bottom in bounds:
        crop = np.ascontiguousarray(bgr[top:bottom, left:right])
        regions.append(((left, top, right, bottom), crop))
    return regions


def predict_grid(model, image, image_name, options):
    """六块批量检测，沿用模型内部预处理，并将框恢复到原图坐标。"""
    regions = split_grid(image)
    width, height = image.size
    sizes = [f"{crop.shape[1]}×{crop.shape[0]}" for _bbox, crop in regions]
    print(f"  项目六宫格：{width}×{height} → 2行×3列，切块尺寸 {', '.join(sizes)}", flush=True)
    # 不先 resize，也不强制 rect=False，保持与项目的 predict 调用一致。
    results = list(model.predict(source=[crop for _bbox, crop in regions], **options))
    if len(results) != len(regions):
        raise ValueError(f"六宫格推理结果数量错误：期望 6，实际 {len(results)}")
    shapes = []
    annotation = None
    for (bbox, crop), result in zip(regions, results):
        if tuple(result.orig_shape) != tuple(crop.shape[:2]):
            raise ValueError("检测结果尺寸与原始切块不一致，无法安全回映射")
        left, top, _right, _bottom = bbox
        annotation = build_annotation(result, image_name)
        for shape in annotation["shapes"]:
            # 与项目缺陷解析一致：切块坐标四舍五入后再加原图偏移。
            local = [[int(round(x)), int(round(y))] for x, y in shape["points"]]
            if local[2][0] <= local[0][0] or local[2][1] <= local[0][1]:
                continue
            shape["points"] = [[x + left, y + top] for x, y in local]
            shapes.append(shape)
    annotation["imageWidth"] = width
    annotation["imageHeight"] = height
    # 项目六宫格无重叠，直接汇总；不附加全图 NMS 或全图数量截断。
    annotation["shapes"] = shapes
    print(f"  六块检测完成，共 {len(shapes)} 个框")
    return annotation
