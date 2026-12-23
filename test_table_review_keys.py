from importlib.util import find_spec
import os
import unittest


@unittest.skipUnless(find_spec("PySide6"), "需要 PySide6 运行表格快捷键测试")
class TableReviewKeyTests(unittest.TestCase):
    def test_clicked_row_supports_review_keys_without_window_shortcuts(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtGui import QInputMethodQueryEvent, QKeyEvent
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QApplication

        from pcb_evaluation.qt_widgets import TableReviewKeys, fill_table, table

        app = QApplication.instance() or QApplication([])
        widget = table(("类别", "置信度", "坐标"))
        fill_table(widget, [("banmian", "93%", "1, 2, 3, 4"), ("hanmian", "75%", "5, 6, 7, 8")])
        judgments = []

        def judge(decision):
            judgments.append((widget.selectionModel().selectedRows()[0].row(), decision))

        TableReviewKeys(widget, {Qt.Key.Key_Q: lambda: judge("tp"), Qt.Key.Key_E: lambda: judge("fp")},
                        {}, lambda: True)
        widget.show()
        app.processEvents()
        try:
            for row, column in ((0, 2), (1, 1)):
                center = widget.visualItemRect(widget.item(row, column)).center()
                QTest.mouseClick(widget.viewport(), Qt.MouseButton.LeftButton, pos=center)
                if row == 0:
                    QTest.keyClick(widget, Qt.Key.Key_Q)
                else:
                    event = QKeyEvent(QEvent.Type.KeyPress, 0, Qt.KeyboardModifier.NoModifier, "e")
                    QApplication.sendEvent(widget.viewport(), event)
            self.assertEqual(judgments, [(0, "tp"), (1, "fp")])
            query = QInputMethodQueryEvent(Qt.InputMethodQuery.ImEnabled)
            QApplication.sendEvent(widget, query)
            self.assertFalse(query.value(Qt.InputMethodQuery.ImEnabled))
        finally:
            widget.close()
