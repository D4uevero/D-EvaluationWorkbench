"""根据颜色和纹理识别疑似空白的 PCB 图片。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .pcb_regions import Bbox, RegionOptions, analyze_profiles, contour_mask, read_image


@dataclass(frozen=True, slots=True)
class BlankImageAnalysis:
    has_board: bool
    reason: str
    roi: Bbox | None
    laplacian_max_area: int
    image_size: tuple[int, int] | None = None
    outlines: tuple[tuple[tuple[int, int], ...], ...] = ()


class PcbBlankDetector:
    """使用多色 PCB 轮廓内的纹理判断是否需要人工复核。"""

    def __init__(self) -> None:
        self._region_options = RegionOptions()

    def analyze(self, image_path: str | Path, min_area: int = 100) -> BlankImageAnalysis:
        image = read_image(Path(image_path))
        image_size = (image.shape[1], image.shape[0])
        measurements = []
        try:
            result, _, _ = analyze_profiles(image, self._region_options)
            for region in result.regions:
                x, y, width, height = region.bbox
                mask = contour_mask(region.contour, region.bbox)
                pixels = image[y:y + height, x:x + width]
                area = self._laplacian_max_area(pixels, mask, threshold=8.0)
                measurements.append((area, region.bbox))
        except cv2.error as error:
            raise ValueError("PCB 区域或纹理分析失败") from error
        if not measurements:
            return BlankImageAnalysis(False, "no_pcb_region", None, 0, image_size)
        max_area, roi = max(measurements, key=lambda measurement: measurement[0])
        has_board = max_area >= max(1, int(min_area))
        outlines = () if has_board else tuple(
            tuple(map(tuple, region.contour.reshape(-1, 2).tolist())) for region in result.regions
        )
        return BlankImageAnalysis(
            has_board=has_board,
            reason="board_present" if has_board else "low_texture",
            roi=roi,
            laplacian_max_area=max_area,
            image_size=image_size,
            outlines=outlines,
        )

    @staticmethod
    def _laplacian_max_area(image: np.ndarray, mask: np.ndarray, threshold: float) -> int:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        small = gray[::2, ::2]
        if min(small.shape) < 3:
            return 0
        laplacian = (
            small[:-2, 1:-1]
            + small[2:, 1:-1]
            + small[1:-1, :-2]
            + small[1:-1, 2:]
            - 4 * small[1:-1, 1:-1]
        )
        # Require all five Laplacian samples inside the outline to exclude its boundary.
        inside = mask[::2, ::2] != 0
        interior = (
            inside[1:-1, 1:-1]
            & inside[:-2, 1:-1]
            & inside[2:, 1:-1]
            & inside[1:-1, :-2]
            & inside[1:-1, 2:]
        )
        binary = np.ascontiguousarray(interior & (np.abs(laplacian) > threshold), dtype=np.uint8)
        if not np.any(binary):
            return 0
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )
        return int(np.max(stats[1:, cv2.CC_STAT_AREA])) if count > 1 else 0
