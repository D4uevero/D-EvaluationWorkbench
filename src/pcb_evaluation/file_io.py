"""Read project files and publish JSON and CSV atomically."""

import csv
import json
import os
from pathlib import Path
from stat import FILE_ATTRIBUTE_REPARSE_POINT, S_ISLNK
from tempfile import NamedTemporaryFile


try:
    # Capture Pillow's decoder before Ultralytics adds a HEIF fallback on decode errors.
    from PIL.Image import open as open_image
except ImportError:
    open_image = None


IMAGE_FORMATS = ("BMP", "JPEG", "PNG", "TIFF", "WEBP")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data, *, overwrite=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        if overwrite:
            os.replace(temporary, path)
        elif os.name == "nt":
            temporary.rename(path)
        else:
            os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_csv(path, header, rows):
    path = Path(path)
    temporary = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8-sig", newline="", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def file_version(path):
    metadata = path.stat()
    return [metadata.st_size, metadata.st_mtime_ns]


def is_link(metadata):
    attributes = getattr(metadata, "st_file_attributes", 0)
    return S_ISLNK(metadata.st_mode) or bool(attributes & FILE_ATTRIBUTE_REPARSE_POINT)
