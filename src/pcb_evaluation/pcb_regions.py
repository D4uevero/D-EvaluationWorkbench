"""Locate PCB regions with the color and morphology rules used by the preview."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


Hsv = tuple[int, int, int]
HsvRange = tuple[Hsv, Hsv]
Bbox = tuple[int, int, int, int]

PROFILES: dict[str, tuple[HsvRange, ...]] = {
    "green": (((35, 25, 10), (92, 255, 100)), ((35, 60, 101), (92, 255, 255))),
    "red": (((0, 85, 40), (12, 255, 255)), ((165, 85, 40), (179, 255, 255))),
    "blue": (((93, 90, 35), (138, 255, 255)),),
    "copper": (((2, 52, 72), (38, 255, 255)),),
    "dark": (((0, 0, 25), (179, 255, 80)),),
}
# Warm metal can bridge gaps in solder mask, but cannot qualify a board by itself.
PAD_RANGE: HsvRange = ((12, 65, 75), (38, 255, 255))
AUTO_WEIGHTS = {"copper": 0.75, "dark": 0.60}


@dataclass(frozen=True, slots=True)
class RegionOptions:
    profiles: Mapping[str, tuple[HsvRange, ...]] = field(default_factory=PROFILES.copy)
    close_ratio: float = 0.03
    open_ratio: float = 0.005
    min_area_ratio: float = 0.01
    min_seed_ratio: float = 0.20
    min_dark_edge_ratio: float = 0.015


@dataclass(frozen=True, slots=True)
class Region:
    contour: np.ndarray
    bbox: Bbox
    area_ratio: float
    seed_ratio: float
    edge_ratio: float | None


@dataclass(frozen=True, slots=True)
class ProfileResult:
    name: str
    seeds: np.ndarray
    color_mask: np.ndarray
    closed: np.ndarray
    opened: np.ndarray
    regions: list[Region]


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    if not data.size:
        raise ValueError("图片为空")
    try:
        image = cv2.imdecode(data, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    except cv2.error as error:
        raise ValueError("图片解码失败") from error
    if image is None:
        raise ValueError("图片解码失败")
    return image


def hsv_mask(hsv: np.ndarray, bounds: tuple[HsvRange, ...]) -> np.ndarray:
    mask = cv2.inRange(hsv, *bounds[0])
    for interval in bounds[1:]:
        cv2.bitwise_or(mask, cv2.inRange(hsv, *interval), dst=mask)
    return mask


def kernel_size(short_edge: int, ratio: float) -> int:
    size = max(1, round(short_edge * ratio))
    return min(size + (size % 2 == 0), short_edge - (short_edge % 2 == 0))


def contour_mask(contour: np.ndarray, bbox: Bbox) -> np.ndarray:
    """Fill the detected outline in coordinates local to its bounding rectangle."""
    x, y, width, height = bbox
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED, offset=(-x, -y))
    return mask


def find_regions(
    opened: np.ndarray,
    seeds: np.ndarray,
    edges: np.ndarray | None,
    min_area_ratio: float,
    min_seed_ratio: float,
    min_dark_edge_ratio: float,
) -> list[Region]:
    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions = []
    for contour in contours:
        bbox = cv2.boundingRect(contour)
        x, y, width, height = bbox
        if width * height < min_area_ratio * opened.size:
            continue
        local = contour_mask(contour, bbox)
        area = cv2.countNonZero(local)
        area_ratio = area / opened.size
        if area_ratio < min_area_ratio:
            continue
        bounds = np.s_[y:y + height, x:x + width]
        seed_ratio = cv2.countNonZero(cv2.bitwise_and(seeds[bounds], local)) / area
        if seed_ratio < min_seed_ratio:
            continue
        edge_ratio = None
        if edges is not None:
            edge_ratio = cv2.countNonZero(cv2.bitwise_and(edges[bounds], local)) / area
            if edge_ratio < min_dark_edge_ratio:
                continue
        regions.append(Region(contour, bbox, area_ratio, seed_ratio, edge_ratio))
    return sorted(regions, key=lambda region: (-region.area_ratio, region.bbox))


def analyze_profiles(
    image: np.ndarray,
    options: RegionOptions,
) -> tuple[ProfileResult, dict[str, float], tuple[int, int]]:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    pads = cv2.inRange(hsv, *PAD_RANGE)
    short_edge = min(image.shape[:2])
    close_size = kernel_size(short_edge, options.close_ratio)
    open_size = kernel_size(short_edge, options.open_ratio)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_size, close_size))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (open_size, open_size))

    best = None
    best_rank = (-1.0, -1)
    scores = {}
    for name, bounds in options.profiles.items():
        seeds = hsv_mask(hsv, bounds)
        seed_count = cv2.countNonZero(seeds)
        if seed_count:
            color_mask = seeds if name == "copper" else cv2.bitwise_or(seeds, pads)
            closed = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, close_kernel)
            opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_kernel)
            edges = None
            if name == "dark":
                edges = cv2.Canny(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 18, 45)
            regions = find_regions(
                opened, seeds, edges, options.min_area_ratio,
                options.min_seed_ratio, options.min_dark_edge_ratio,
            )
        else:
            color_mask = closed = opened = seeds
            regions = []
        score = AUTO_WEIGHTS.get(name, 1.0) * sum(
            region.area_ratio * math.sqrt(region.seed_ratio) for region in regions
        )
        scores[name] = score
        rank = (score, seed_count)
        if rank > best_rank:
            best = ProfileResult(name, seeds, color_mask, closed, opened, regions)
            best_rank = rank
    assert best is not None
    return best, scores, (close_size, open_size)
