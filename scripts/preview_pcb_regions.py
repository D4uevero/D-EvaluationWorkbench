"""Preview PCB outlines with HSV color masks followed by closing and opening."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT / "src"))

from pcb_evaluation.pcb_regions import (
    PROFILES, ProfileResult, RegionOptions, analyze_profiles, find_regions, read_image,
)

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
DEFAULT_OUTPUT = PROJECT / "runtime" / "pcb-region-previews"


def write_image(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"无法编码 {path.name}")
    encoded.tofile(path)


def preview_grid(
    image: np.ndarray, result: ProfileResult, mask: np.ndarray, overlay: np.ndarray,
) -> np.ndarray:
    panels = (
        ("Original", image), (f"{result.name} seeds", result.seeds),
        ("Color mask", result.color_mask), ("After closing", result.closed),
        ("After opening", result.opened), ("PCB region mask", mask),
        (f"Overlay / {len(result.regions)} region(s)", overlay),
    )
    height, width = image.shape[:2]
    scale = min(1, 400 / width, 250 / height)
    tile_w, tile_h = max(1, round(width * scale)), max(1, round(height * scale))
    cell_w, cell_h = max(250, tile_w) + 10, tile_h + 32
    grid = np.full((2 * cell_h, 4 * cell_w, 3), 27, dtype=np.uint8)
    for index, (label, panel) in enumerate(panels):
        row, col = divmod(index, 4)
        x, y = col * cell_w + 5, row * cell_h
        tile = cv2.resize(panel, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        if tile.ndim == 2:
            tile = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
        grid[y + 24:y + 24 + tile_h, x:x + tile_w] = tile
        cv2.putText(grid, label, (x, y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
    return grid


def preview_image(path: Path, target: Path, options: RegionOptions) -> dict:
    image = read_image(path)
    result, scores, sizes = analyze_profiles(image, options)
    contours = [region.contour for region in result.regions]
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    overlay = image.copy()
    if contours:
        cv2.drawContours(mask, contours, -1, 255, cv2.FILLED)
        tinted = cv2.addWeighted(image, 0.72, np.full_like(image, (198, 161, 26)), 0.28, 0)
        cv2.copyTo(tinted, mask, overlay)
        cv2.drawContours(overlay, contours, -1, (255, 255, 0), max(1, round(min(mask.shape) * 0.003)))
    target.mkdir()
    write_image(target / "preview.jpg", preview_grid(image, result, mask, overlay))
    write_image(target / "overlay.jpg", overlay)
    write_image(target / "mask.png", mask)
    return {
        "source": str(path),
        "output": target.name,
        "status": "located" if contours else "no_region",
        "image_size_wh": [image.shape[1], image.shape[0]],
        "preview_profile": result.name,
        "profile_scores": {name: round(score, 6) for name, score in scores.items()},
        "close_kernel_px": sizes[0],
        "open_kernel_px": sizes[1],
        "regions": [
            {
                "bbox_xywh": region.bbox,
                "area_ratio": round(region.area_ratio, 6),
                "seed_ratio": round(region.seed_ratio, 6),
                "edge_ratio": round(region.edge_ratio, 6) if region.edge_ratio is not None else None,
            }
            for region in result.regions
        ],
    }


def input_images(inputs: list[Path], output_root: Path) -> Iterator[Path]:
    for source in inputs:
        if source.is_file():
            yield source
            continue
        for directory, subdirs, files in os.walk(source):
            current = Path(directory)
            subdirs[:] = sorted(name for name in subdirs if current / name != output_root)
            for name in sorted(files):
                path = current / name
                if path.suffix.lower() in IMAGE_SUFFIXES:
                    yield path


def parse_args() -> argparse.Namespace:
    defaults = RegionOptions()
    parser = argparse.ArgumentParser(description="独立预览 PCB 外轮廓，按闭运算、开运算的顺序处理颜色掩膜。")
    parser.add_argument("inputs", nargs="+", type=Path, metavar="IMAGE_OR_DIR", help="图片路径或目录，目录递归扫描")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="输出根目录，每次运行创建独立子目录")
    parser.add_argument("--profile", choices=("auto", *PROFILES), default="auto", help="自动选方案或指定板色，默认 auto")
    parser.add_argument("--hsv-range", nargs=6, type=int, action="append", metavar=("H0", "S0", "V0", "H1", "S1", "V1"),
                        help="指定板色时覆盖 HSV 阈值，可重复。H 为 0–179，S/V 为 0–255")
    parser.add_argument("--close-ratio", type=float, default=defaults.close_ratio, help="闭运算核边长占图像短边的比例，默认 0.03")
    parser.add_argument("--open-ratio", type=float, default=defaults.open_ratio, help="开运算核边长占图像短边的比例，默认 0.005")
    parser.add_argument("--min-area-ratio", type=float, default=defaults.min_area_ratio, help="单个轮廓的最小图像面积占比，默认 0.01")
    parser.add_argument("--min-seed-ratio", type=float, default=defaults.min_seed_ratio, help="单个轮廓内部的最小板色像素占比，默认 0.20")
    parser.add_argument("--min-dark-edge-ratio", type=float, default=defaults.min_dark_edge_ratio, help="深色候选内部的最小边缘像素占比，默认 0.015")
    options = parser.parse_args()
    for parameter in ("close_ratio", "open_ratio", "min_area_ratio", "min_seed_ratio", "min_dark_edge_ratio"):
        if not 0 < getattr(options, parameter) <= 1:
            parser.error(f"--{parameter.replace('_', '-')} 必须在 (0, 1] 范围内")
    if options.hsv_range:
        if options.profile == "auto":
            parser.error("--hsv-range 需要同时指定 --profile")
        for interval in options.hsv_range:
            if not all(0 <= low <= high <= cap for low, high, cap in zip(interval[:3], interval[3:], (179, 255, 255))):
                parser.error("HSV 下限不能高于上限，H 为 0–179，S/V 为 0–255")
    if options.profile == "auto":
        options.profiles = PROFILES
    else:
        bounds = PROFILES[options.profile]
        if options.hsv_range:
            bounds = tuple((tuple(interval[:3]), tuple(interval[3:])) for interval in options.hsv_range)
        options.profiles = {options.profile: bounds}
    options.inputs = [path.resolve() for path in options.inputs]
    for path in options.inputs:
        if not path.is_file() and not path.is_dir():
            parser.error(f"输入不存在或无法读取：{path}")
    return options


def main() -> int:
    options = parse_args()
    output_root = options.output.resolve()
    images = list(dict.fromkeys(input_images(options.inputs, output_root)))
    if not images:
        print("没有找到可处理的图片。")
        return 2
    output_root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="preview-", dir=output_root))
    counts = {"located": 0, "no_region": 0, "error": 0}
    items = []
    region_options = RegionOptions(
        profiles=options.profiles,
        close_ratio=options.close_ratio,
        open_ratio=options.open_ratio,
        min_area_ratio=options.min_area_ratio,
        min_seed_ratio=options.min_seed_ratio,
        min_dark_edge_ratio=options.min_dark_edge_ratio,
    )
    for index, path in enumerate(images, start=1):
        target = run / f"{index:04d}-{path.stem[:64]}"
        try:
            item = preview_image(path, target, region_options)
        except (OSError, ValueError, cv2.error) as error:
            item = {"source": str(path), "status": "error", "error": str(error)}
            print(f"[{index}/{len(images)}] error  {path.name}  {error}", flush=True)
        else:
            print(f"[{index}/{len(images)}] {item['status']}  {item['preview_profile']}  {path.name}", flush=True)
        counts[item["status"]] += 1
        items.append(item)
    settings = {
        key: value for key, value in vars(options).items()
        if key not in {"inputs", "output", "hsv_range"}
    }
    report = {"settings": settings, "counts": counts, "items": items}
    (run / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"输出目录：{run}")
    return 1 if counts["error"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
