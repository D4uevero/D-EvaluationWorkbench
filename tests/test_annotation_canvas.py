from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PySide6.QtCore import QPoint, QSize, Qt
from PySide6.QtGui import QPixmap
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication

from dataset_manager.domain.models.labelme import LabelMeDocument, LabelMeShape
from dataset_manager.ui.widgets.annotation_canvas import AnnotationCanvas


class AnnotationCanvasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_renders_rectangle_and_polygon_overlay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "preview.png"
            Image.new("RGB", (160, 120), color=(35, 40, 48)).save(image_path)
            document = LabelMeDocument(
                version="5.0",
                flags={},
                shapes=[
                    LabelMeShape(
                        "box", [[10, 10], [80, 10], [80, 70], [10, 70]],
                        shape_type="rectangle",
                    ),
                    LabelMeShape(
                        "region", [[90, 20], [145, 40], [110, 100]], shape_type="polygon"
                    ),
                    LabelMeShape(
                        "second-box", [[100, 80], [150, 110]], shape_type="rectangle"
                    ),
                ],
                image_path="preview.png",
                image_data=None,
                image_height=120,
                image_width=160,
            )
            canvas = AnnotationCanvas()
            canvas.resize(640, 480)
            canvas.set_content(str(image_path), document)
            output = QPixmap(canvas.size())

            def rendered_pixel(x, y):
                canvas.render(output)
                return output.toImage().pixelColor(x, y)

            canvas.render(output)
            self.assertFalse(output.isNull())
            self.assertEqual(output.size(), canvas.size())
            interior = output.toImage().pixelColor(50, 50)
            self.assertEqual(
                (interior.red(), interior.green(), interior.blue()),
                (35, 40, 48),
            )

            bounds = canvas._shape_bounding_rect(document.shapes[0])
            self.assertEqual((bounds.width(), bounds.height()), (70.0, 60.0))

            spy = QSignalSpy(canvas.shape_label_clicked)
            QTest.mouseClick(
                canvas,
                Qt.MouseButton.LeftButton,
                pos=QPoint(35, 12),
            )
            self.assertEqual(spy.count(), 1)
            self.assertEqual(spy.at(0), [0, "box"])

            selection_spy = QSignalSpy(canvas.rectangle_selected)
            move_spy = QSignalSpy(canvas.rectangle_move_requested)
            QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=QPoint(50, 50))
            QTest.mouseMove(canvas, QPoint(60, 60))
            self.assertEqual(rendered_pixel(36, 60), canvas._label_color("box"))
            self.assertEqual(rendered_pixel(26, 60), interior)
            self.assertEqual(move_spy.count(), 0)
            QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=QPoint(60, 60))
            self.assertEqual(move_spy.count(), 1)
            self.assertEqual(selection_spy.at(0), [0])
            self.assertEqual(move_spy.at(0)[0], 0)
            self.assertEqual(move_spy.at(0)[1][0], [20.0, 20.0])

            resize_spy = QSignalSpy(canvas.rectangle_move_requested)
            QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=QPoint(96, 86))
            QTest.mouseMove(canvas, QPoint(116, 96))
            self.assertEqual(rendered_pixel(55, 96), canvas._label_color("box"))
            self.assertEqual(resize_spy.count(), 0)
            QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=QPoint(116, 96))
            self.assertEqual(resize_spy.count(), 1)
            self.assertEqual(
                resize_spy.at(0)[1],
                [[10.0, 10.0], [100.0, 10.0], [100.0, 80.0], [10.0, 80.0]],
            )

            multi_spy = QSignalSpy(canvas.rectangle_selection_changed)
            QTest.mouseClick(
                canvas, Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.ControlModifier, pos=QPoint(130, 110),
            )
            self.assertEqual(multi_spy.at(multi_spy.count() - 1), [[0, 2]])

            context_spy = QSignalSpy(canvas.rectangle_context_menu_requested)
            QTest.mouseClick(canvas, Qt.MouseButton.RightButton, pos=QPoint(130, 110))
            self.assertEqual(context_spy.count(), 1)
            self.assertEqual(context_spy.at(0)[0], [0, 2])

            add_spy = QSignalSpy(canvas.rectangle_add_requested)
            canvas.set_add_rectangle_mode(True)
            QTest.mousePress(canvas, Qt.MouseButton.LeftButton, pos=QPoint(110, 70))
            QTest.mouseMove(canvas, QPoint(140, 100))
            self.assertEqual(rendered_pixel(110, 80), canvas._label_color("新矩形"))
            self.assertEqual(add_spy.count(), 0)
            QTest.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=QPoint(140, 100))
            self.assertEqual(add_spy.count(), 1)
            self.assertEqual(add_spy.at(0)[0], [[94.0, 54.0], [124.0, 84.0]])

            canvas.fit_to(QSize(320, 240))
            self.assertLessEqual(canvas.width(), 320)
            self.assertLessEqual(canvas.height(), 240)
            self.assertGreater(canvas.zoom_percent, 0)

            canvas.set_zoom(2.0)
            replacement = LabelMeDocument(
                version="5.0", flags={}, shapes=[], image_path="preview.png",
                image_data=None, image_height=120, image_width=160,
            )
            canvas.set_document(replacement)
            self.assertEqual(canvas.zoom_percent, 200)

            pan_spy = QSignalSpy(canvas.pan_requested)
            QTest.mousePress(canvas, Qt.MouseButton.MiddleButton, pos=QPoint(80, 80))
            QTest.mouseMove(canvas, QPoint(100, 95))
            QTest.mouseRelease(canvas, Qt.MouseButton.MiddleButton, pos=QPoint(100, 95))
            self.assertGreaterEqual(pan_spy.count(), 1)


if __name__ == "__main__":
    unittest.main()
