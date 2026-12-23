from importlib.util import find_spec
import os
import unittest


@unittest.skipUnless(find_spec("PySide6"), "需要 PySide6 运行预览缩放测试")
class ImagePreviewTests(unittest.TestCase):
    def test_resize_defers_fit_without_automatic_scrollbars(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QPixmap
        from PySide6.QtWidgets import QApplication

        from pcb_evaluation.qt_widgets import ImagePreview

        class TrackedPreview(ImagePreview):
            fits = 0

            def fitInView(self, *args):
                self.fits += 1
                super().fitInView(*args)

        app = QApplication.instance() or QApplication([])
        view = TrackedPreview()
        view.resize(500, 300)
        view.show()
        image = QPixmap(630, 324)
        image.fill(Qt.GlobalColor.darkGreen)
        view.set_image(image, 4200, 2160)
        view.fit_image((1950, 950, 2200, 1120))
        app.processEvents()
        try:
            initial = view.fits
            for width in (510, 520, 530, 540):
                view.resize(width, 340)
            self.assertEqual(view.fits, initial)
            app.processEvents()
            self.assertEqual(view.fits, initial + 1)
            self.assertFalse(view.horizontalScrollBar().isVisible())
            self.assertFalse(view.verticalScrollBar().isVisible())
            self.assertGreater(view.horizontalScrollBar().maximum(), view.horizontalScrollBar().minimum())
        finally:
            view.close()
