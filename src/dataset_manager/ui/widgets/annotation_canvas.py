"""Standalone browser adapter for the shared annotation canvas."""

from PySide6.QtCore import Signal

from labelme_ui.canvas import AnnotationCanvas as SharedAnnotationCanvas


class AnnotationCanvas(SharedAnnotationCanvas):
    rectangle_selected = Signal(int)
    rectangle_selection_changed = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.selection_changed.connect(self._notify_rectangle_selection)

    def _notify_rectangle_selection(self):
        indices = list(self.selected_rectangle_indices)
        self.rectangle_selected.emit(max(indices, default=-1))
        self.rectangle_selection_changed.emit(indices)

    def set_document(self, document):
        self.clear_selection()
        super().set_document(document)
