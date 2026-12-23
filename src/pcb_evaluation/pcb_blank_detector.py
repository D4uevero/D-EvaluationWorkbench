"""根据颜色和纹理识别疑似空白的 PCB 图片。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class BlankImageAnalysis:
    has_board: bool
    reason: str
    roi: tuple[int, int, int, int] | None
    laplacian_max_area: int


class PcbBlankDetector:
    """使用绿色 PCB ROI 与 Laplacian 连通域判断画面是否有板。"""

    def analyze(self, image_path: str | Path, min_area: int = 100) -> BlankImageAnalysis:
        image = self._read_image(Path(image_path))
        roi = self._get_pcb_roi(image)
        if roi is None:
            return BlankImageAnalysis(False, "no_pcb_region", None, 0)
        x, y, width, height = roi
        max_area = self._laplacian_max_area(
            image[y:y + height, x:x + width], threshold=8.0
        )
        return BlankImageAnalysis(
            has_board=max_area >= max(1, int(min_area)),
            reason="board_present" if max_area >= max(1, int(min_area)) else "empty_board",
            roi=roi,
            laplacian_max_area=max_area,
        )

    @staticmethod
    def _read_image(path: Path) -> np.ndarray:
        encoded = np.fromfile(path, dtype=np.uint8)
        try:
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        except cv2.error as error:
            raise ValueError("图片解码失败") from error
        if image is None or image.size == 0:
            raise ValueError("图片解码失败")
        return image

    @staticmethod
    def _get_pcb_roi(image: np.ndarray) -> tuple[int, int, int, int] | None:
        top_half = image[:max(1, image.shape[0] // 2), :]
        top_gray = cv2.cvtColor(top_half, cv2.COLOR_BGR2GRAY)
        top_white_ratio = float(np.mean(top_gray > 225))
        offset_y = image.shape[0] // 2 if top_white_ratio > 0.7 else 0
        working = image[offset_y:, :]

        hsv = cv2.cvtColor(working, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(
            hsv,
            np.asarray((35, 25, 10), dtype=np.uint8),
            np.asarray((90, 255, 200), dtype=np.uint8),
        )
        kernel = np.ones((20, 20), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            return None
        contour = max(contours, key=cv2.contourArea)
        if float(cv2.contourArea(contour)) < 10_000.0:
            return None
        x, y, width, height = cv2.boundingRect(contour)
        y += offset_y
        if width <= 0 or height <= 0:
            return None
        return int(x), int(y), int(width), int(height)

    @staticmethod
    def _laplacian_max_area(image: np.ndarray, threshold: float) -> int:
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
        binary = np.ascontiguousarray(np.abs(laplacian) > threshold, dtype=np.uint8)
        if not np.any(binary):
            return 0
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )
        return int(np.max(stats[1:, cv2.CC_STAT_AREA])) if count > 1 else 0
