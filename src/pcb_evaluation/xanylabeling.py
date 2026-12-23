"""Pair X-AnyLabeling documents with images and build rectangle annotations."""

from pathlib import PurePosixPath


def rectangle_shape(label, coordinates):
    x1, y1, x2, y2 = coordinates
    return {
        "label": label,
        "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        "group_id": None,
        "description": "",
        "difficult": False,
        "shape_type": "rectangle",
        "flags": {},
        "attributes": {},
        "kie_linking": [],
    }


def annotation_document(image_name, size, shapes):
    width, height = size
    return {
        "version": "3.3.10",
        "flags": {},
        "shapes": shapes,
        "imagePath": image_name,
        "imageData": None,
        "imageHeight": height,
        "imageWidth": width,
        "description": "",
    }


def paired_image(data, candidates):
    image_path = data.get("imagePath")
    if image_path is None and len(candidates) == 1:
        return candidates[0]
    if isinstance(image_path, str):
        name = PurePosixPath(image_path.replace("\\", "/")).name
        if name in candidates:
            return name
        matches = [image for image in candidates if image.casefold() == name.casefold()]
        if len(matches) == 1:
            return matches[0]
    return None
