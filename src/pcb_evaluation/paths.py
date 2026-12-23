"""Runtime paths for source checkouts and installed launches."""

import os
from pathlib import Path


def default_run_dir():
    root = Path(os.environ.get("PCB_EVALUATION_HOME") or Path.cwd()).resolve()
    legacy = root / "runs"
    if any(legacy.glob("*/manifest.json")):
        return legacy
    return root / "runtime" / "runs"


def configure_runtime(run_root):
    run_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(run_root))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")


def allocate_image_name(relative, used):
    """Reserve a relative image/label stem across different image extensions."""
    candidate = relative
    number = 2
    while candidate.with_suffix("").as_posix().casefold() in used:
        candidate = relative.with_stem(f"{relative.stem}_{number}")
        number += 1
    used.add(candidate.with_suffix("").as_posix().casefold())
    return candidate


def grid_tile_name(image, row, column):
    return image.with_stem(f"{image.stem}_r{row}c{column}")


def grid_group_stems(image):
    return {image.stem.casefold()} | {grid_tile_name(image, row, column).stem.casefold()
                                      for row in range(1, 3) for column in range(1, 4)}


def available_grid_name(image, used):
    candidate, number = image, 2
    while grid_group_stems(candidate) & used:
        candidate = image.with_stem(f"{image.stem}_{number}")
        number += 1
    return candidate


def augmented_image_name(image, index):
    return image.with_stem(f"{image.stem}_a{index}")
