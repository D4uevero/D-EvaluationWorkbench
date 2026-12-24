from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

# 与应用启动顺序一致，先初始化预处理模型包，避免现有包级导出的循环导入。
from dataset_manager.application.preprocessing.models import BlankImageConfig
from dataset_manager.infrastructure.preprocessing.pcb_blank_detector import PcbBlankDetector


class PcbBlankDetectorTests(unittest.TestCase):
    _default_config = BlankImageConfig()
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "中文目录"
        self.root.mkdir()
        self.detector = PcbBlankDetector()

    def tearDown(self) -> None:
        self.temp.cleanup()

    @staticmethod
    def _write(path: Path, image: np.ndarray) -> None:
        success, encoded = cv2.imencode(path.suffix, image)
        if not success:
            raise AssertionError("测试图片编码失败")
        encoded.tofile(path)

    def test_no_green_pcb_region_is_blank(self) -> None:
        path = self.root / "无板.png"
        self._write(path, np.full((300, 400, 3), 255, dtype=np.uint8))

        result = self.detector.analyze(path)

        self.assertFalse(result.has_board)
        self.assertEqual(result.reason, "no_pcb_region")
        self.assertIsNone(result.roi)

    def test_flat_green_roi_is_blank(self) -> None:
        path = self.root / "空载.png"
        image = np.full((300, 400, 3), (0, 120, 0), dtype=np.uint8)
        self._write(path, image)

        result = self.detector.analyze(path)

        self.assertFalse(result.has_board)
        self.assertEqual(result.reason, "empty_board")
        self.assertIsNotNone(result.roi)
        self.assertLess(result.laplacian_max_area, 100)

    def test_textured_green_roi_is_valid(self) -> None:
        path = self.root / "有板.png"
        image = np.full((300, 400, 3), (0, 90, 0), dtype=np.uint8)
        for y in range(20, 280, 12):
            cv2.line(image, (20, y), (380, y), (0, 190, 0), 4)
        for x in range(20, 380, 12):
            cv2.line(image, (x, 20), (x, 280), (0, 190, 0), 4)
        self._write(path, image)

        result = self.detector.analyze(path)

        self.assertTrue(result.has_board)
        self.assertEqual(result.reason, "board_present")
        self.assertGreaterEqual(result.laplacian_max_area, 100)


if __name__ == "__main__":
    unittest.main()
