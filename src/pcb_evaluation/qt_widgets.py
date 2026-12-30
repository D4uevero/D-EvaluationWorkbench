"""Common widgets for the native evaluation pages."""

from threading import Lock

from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QKeySequence, QPen, QPixmap, QPolygonF, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QFileDialog, QFrame, QGraphicsItem, QGraphicsScene, QGraphicsSimpleTextItem, QGraphicsView,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QProgressBar, QPushButton, QSizePolicy,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)


ALIGN = Qt.AlignmentFlag
BOX_INDEX_ROLE = 0


def percentage(value):
    return "—" if value is None else f"{value:.2%}"


def inference_caption(settings):
    return (f"imgsz {settings['imgsz']}  ·  置信度 {settings['conf']:.3f}"
            f"  ·  NMS IoU {settings['iou']:.3f}")


def label(text="", role="", *, wrap=False):
    widget = QLabel(text)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    widget.setObjectName(role)
    if wrap:
        widget.setWordWrap(True)
        widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    return widget


def show_skipped_manifests(widget, skipped):
    if skipped:
        paths = "\n".join(str(path) for path, _ in skipped[:3])
        more = "\n其余路径见提示。" if len(skipped) > 3 else ""
        widget.setText(f"已跳过 {len(skipped)} 条无法读取的记录\n{paths}{more}")
        widget.setToolTip("\n".join(f"{path}\n{error}" for path, error in skipped))
    else:
        widget.clear()
        widget.setToolTip("")
    widget.setVisible(bool(skipped))


def button(text, action=None, role=""):
    widget = QPushButton(text)
    widget.setObjectName(role)
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    if action is not None:
        widget.clicked.connect(action)
    return widget


def card():
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(19, 16, 19, 17)
    layout.setSpacing(10)
    return frame, layout


def metric_tile(layout, title, role):
    tile = QFrame()
    tile.setObjectName("metricTile" if role == "metric" else "countTile")
    content = QVBoxLayout(tile)
    content.setContentsMargins(14, 10, 14, 10)
    content.setSpacing(3)
    content.addWidget(label(title, "fieldLabel"))
    value = label("—", role)
    content.addWidget(value)
    layout.addWidget(tile, 1)
    return value


class WorkProgress(QWidget):
    def __init__(self, name, *, show_name=False):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        if show_name:
            layout.addWidget(label(name, "muted"))
        self.bar = QProgressBar()
        self.bar.setAccessibleName(name)
        self.bar.setTextVisible(False)
        self.caption = label("", "fieldLabel")
        self.caption.setMinimumWidth(45)
        self.caption.setAlignment(ALIGN.AlignRight | ALIGN.AlignVCenter)
        layout.addWidget(self.bar, 1)
        layout.addWidget(self.caption)
        self.lock = Lock()
        self.latest = (0, None)
        self.show_counts = False
        self.hide()

    def record(self, completed, total):
        with self.lock:
            self.latest = (completed, total)

    def snapshot(self):
        with self.lock:
            return self.latest

    def begin(self):
        self.record(0, None)
        self.refresh()
        self.show()

    def refresh(self):
        completed, total = self.snapshot()
        if total is None:
            self.bar.setRange(0, 0)
            self.caption.setText("统计中…")
        else:
            value = min(100, max(0, completed * 100 // total)) if total else 100
            self.bar.setRange(0, 100)
            self.bar.setValue(value)
            self.caption.setText(f"{completed:,} / {total:,} · {value}%" if self.show_counts else f"{value}%")
        return completed, total

    def complete(self):
        _, total = self.snapshot()
        if not self.show_counts or total is None:
            total = 1
        self.record(total, total)
        self.refresh()
        self.show()


class PathField(QWidget):
    path_selected = Signal()

    def __init__(self, title, hint, file_filter=None, *, inline=False):
        super().__init__()
        self.title = title
        self.file_filter = file_filter
        self.input = QLineEdit()
        self.input.setPlaceholderText(hint)
        name = label(title, "fieldLabel")
        name.setBuddy(self.input)
        self.input.setAccessibleName(title)
        layout = QHBoxLayout(self) if inline else QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(name)
        row = layout
        if not inline:
            layout.setSpacing(4)
            row = QHBoxLayout()
            layout.addLayout(row)
        row.addWidget(self.input, 1)
        row.addWidget(button("浏览…", self.browse))

    def browse(self):
        start = self.input.text()
        if self.file_filter:
            path, _ = QFileDialog.getOpenFileName(self, f"选择{self.title}", start, self.file_filter)
        else:
            path = QFileDialog.getExistingDirectory(self, f"选择{self.title}", start)
        if path:
            self.input.setText(path)
            self.path_selected.emit()


def table(headers):
    widget = QTableWidget(0, len(headers))
    widget.setHorizontalHeaderLabels(headers)
    widget.verticalHeader().hide()
    widget.verticalHeader().setDefaultSectionSize(33)
    widget.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    widget.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    widget.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    widget.setAlternatingRowColors(True)
    widget.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    return widget


def fill_table(widget, rows, *, numeric=False):
    sorting = widget.isSortingEnabled()
    if sorting:
        widget.setSortingEnabled(False)
    widget.setUpdatesEnabled(False)
    widget.clearContents()
    widget.setRowCount(len(rows))
    for row, values in enumerate(rows):
        for column, value in enumerate(values):
            text = str(value)
            if numeric and isinstance(value, int):
                item = QTableWidgetItem()
                item.setData(Qt.ItemDataRole.DisplayRole, value)
            else:
                item = QTableWidgetItem(text)
            item.setToolTip(text)
            widget.setItem(row, column, item)
    if sorting:
        widget.setSortingEnabled(True)
    widget.setUpdatesEnabled(True)


def image_shortcuts(parent, move, text_input=None, actions=(), *, suspend_in_text_fields=False,
                    action_context=Qt.ShortcutContext.WindowShortcut):
    shortcuts = []
    for key, direction in (("A", -1), ("D", 1)):
        shortcut = QShortcut(QKeySequence(key), parent)
        shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        shortcut.activated.connect(lambda step=direction: move(step))
        shortcuts.append(shortcut)
    for key, owner, action in actions:
        shortcut = QShortcut(QKeySequence(key), owner)
        shortcut.setContext(action_context)
        shortcut.setAutoRepeat(False)
        shortcut.activated.connect(action)
        shortcuts.append(shortcut)
    if text_input is not None:
        from PySide6.QtWidgets import QApplication

        def focus_changed(_previous, current):
            editing = isinstance(current, QLineEdit) or (isinstance(current, QComboBox) and current.isEditable())
            for shortcut in shortcuts:
                shortcut.setEnabled(current is not text_input and not (suspend_in_text_fields and editing))

        QApplication.instance().focusChanged.connect(focus_changed)
        parent.destroyed.connect(lambda: QApplication.instance().focusChanged.disconnect(focus_changed))
    return shortcuts


class TableReviewKeys(QObject):
    """Handle review keys before the table's type-to-search handling."""

    def __init__(self, table, rating_actions, manual_actions, review_enabled):
        super().__init__(table)
        self.rating_actions = rating_actions
        self.manual_actions = manual_actions
        self.review_enabled = review_enabled
        for widget in (table, table.viewport()):
            widget.setAttribute(Qt.WidgetAttribute.WA_InputMethodEnabled, False)
            widget.installEventFilter(self)

    def eventFilter(self, watched, event):
        kind = event.type()
        if kind == QEvent.Type.InputMethodQuery:
            event.setValue(Qt.InputMethodQuery.ImEnabled, False)
            return True
        if kind not in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress):
            return False
        modifiers = Qt.KeyboardModifier
        if event.modifiers() & (modifiers.ControlModifier | modifiers.AltModifier | modifiers.MetaModifier):
            return False
        key = event.key()
        if key == Qt.Key.Key_unknown or not key:
            # Some keyboard layouts deliver the printable character without a Qt key code.
            text = event.text().upper()
            if len(text) == 1:
                key = ord(text)
        action = self.rating_actions.get(key)
        if action is None and self.review_enabled():
            action = self.manual_actions.get(key)
        if action is None:
            return False
        event.accept()
        if kind == QEvent.Type.KeyPress and not event.isAutoRepeat():
            action()
        return True


class ImagePreview(QGraphicsView):
    box_drawn = Signal(object)
    box_clicked = Signal(int)
    point_clicked = Signal(QPointF)

    def __init__(self):
        super().__init__()
        self.setObjectName("imagePreview")
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QColor("#192731"))
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        # Keep the viewport size stable when a close-up exceeds its visible area.
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.resize_fit = QTimer(self)
        self.resize_fit.setSingleShot(True)
        self.resize_fit.timeout.connect(self.apply_resize_fit)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setMinimumHeight(185)
        self.image = QPixmap()
        self.image_rect = QRectF()
        self.focus_rect = QRectF()
        self.at_fit = True
        self.overlays = []
        self.drawing = False
        self.drag_start = None
        self.draft_box = None
        self.click_start = None

    def reset(self, text):
        self.resize_fit.stop()
        self.set_drawing(False)
        self.scene().clear()
        self.overlays.clear()
        self.image = QPixmap()
        self.image_rect = QRectF()
        self.focus_rect = QRectF()
        self.resetTransform()
        caption = self.scene().addSimpleText(text)
        caption.setBrush(QColor("#d2dee6"))
        self.setSceneRect(caption.boundingRect())
        self.centerOn(caption)

    def show_image(self, data):
        image = QPixmap()
        if not image.loadFromData(data):
            self.reset("无法显示预览")
            return
        self.set_image(image, image.width(), image.height())

    def show_rgb_frame(self, frame, *, size=None):
        pixels = QImage(frame.tobytes(), frame.width, frame.height, frame.width * 3, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(pixels)
        if pixmap.isNull():
            raise ValueError("无法读取图片像素。")
        self.set_image(pixmap, *(size or frame.size))

    def set_image(self, image, width, height):
        from PySide6.QtGui import QTransform

        self.set_drawing(False)
        self.scene().clear()
        self.overlays.clear()
        self.image = image
        self.image_rect = QRectF(0, 0, width, height)
        pixmap = self.scene().addPixmap(image)
        pixmap.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        pixmap.setTransform(QTransform.fromScale(width / image.width(), height / image.height()))
        self.setSceneRect(self.image_rect)
        self.fit_image()

    @staticmethod
    def pen(color, width=2, style=Qt.PenStyle.SolidLine):
        pen = QPen(QColor(color), width, style)
        pen.setCosmetic(True)
        return pen

    def clear_overlays(self):
        for item in self.overlays:
            self.scene().removeItem(item)
        self.overlays.clear()

    def set_outlines(self, outlines, color):
        self.clear_overlays()
        for points in outlines:
            polygon = QPolygonF([QPointF(x, y) for x, y in points])
            self.overlays.append(self.scene().addPolygon(polygon, self.pen(color)))

    def set_boxes(self, entries):
        self.clear_overlays()
        scene = self.scene()
        for index, entry in sorted(enumerate(entries), key=lambda item: item[1][3]):
            coordinates, caption, color, selected, dashed = entry
            x1, y1, x2, y2 = coordinates
            rect = QRectF(x1, y1, x2 - x1, y2 - y1)
            style = Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine
            self.overlays.append(scene.addRect(rect, self.pen("#15212d", 5 if selected else 4)))
            self.overlays.append(scene.addRect(rect, self.pen(color, 3 if selected else 2, style)))
            tag = scene.addRect(QRectF(), self.pen(color, 1), QBrush(QColor("#15212d")))
            tag.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            tag.setData(BOX_INDEX_ROLE, index)
            text = QGraphicsSimpleTextItem(caption, tag)
            text.setBrush(QColor(color))
            text.setData(BOX_INDEX_ROLE, index)
            bounds = text.boundingRect()
            top = -bounds.height() - 5 if y1 > 45 else 0
            tag.setRect(0, top, bounds.width() + 12, bounds.height() + 5)
            tag.setPos(x1, y1)
            text.setPos(6, top + 2)
            self.overlays.append(tag)

    def fit_image(self, coordinates=None):
        if self.image.isNull():
            return
        self.focus_rect = self.image_rect
        if coordinates is not None:
            x1, y1, x2, y2 = coordinates
            pad = max(90, 0.6 * max(x2 - x1, y2 - y1))
            self.focus_rect = QRectF(x1 - pad, y1 - pad, x2 - x1 + 2 * pad, y2 - y1 + 2 * pad)
            self.focus_rect = self.focus_rect.intersected(self.image_rect)
        self.at_fit = True
        self.fitInView(self.focus_rect, Qt.AspectRatioMode.KeepAspectRatio)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.at_fit and not self.focus_rect.isEmpty():
            self.resize_fit.start(0)

    def apply_resize_fit(self):
        if self.at_fit and not self.focus_rect.isEmpty():
            self.fitInView(self.focus_rect, Qt.AspectRatioMode.KeepAspectRatio)

    def zoom_original(self):
        if not self.image.isNull():
            center = self.mapToScene(self.viewport().rect().center())
            self.resetTransform()
            self.centerOn(center)
            self.at_fit = False

    def fit_width(self):
        if not self.image.isNull():
            scale = max(1, self.viewport().width() - 2) / self.image_rect.width()
            self.resetTransform()
            self.scale(scale, scale)
            self.centerOn(self.image_rect.center())
            self.at_fit = False

    def zoom_by(self, factor, anchor=None):
        if self.image.isNull():
            return
        target = self.transform().m11() * factor
        fit = min(self.viewport().width() / self.image_rect.width(),
                  self.viewport().height() / self.image_rect.height())
        if anchor is not None and target < fit * 0.85:
            self.fit_image()
        elif min(0.1, fit) <= target <= max(8, fit * 2):
            position = self.viewport().rect().center() if anchor is None else anchor
            point = self.mapToScene(position)
            self.scale(factor, factor)
            shift = self.mapToScene(position) - point
            self.translate(shift.x(), shift.y())
            self.at_fit = False

    def wheelEvent(self, event):
        if self.image.isNull() or not event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            super().wheelEvent(event)
            return
        delta = event.angleDelta().y() or event.pixelDelta().y()
        if delta:
            self.zoom_by(1.22 if delta > 0 else 1 / 1.22, event.position().toPoint())
        event.accept()

    def set_drawing(self, enabled):
        self.drawing = enabled and not self.image.isNull()
        self.drag_start = None
        if self.draft_box is not None:
            self.scene().removeItem(self.draft_box)
            self.draft_box = None
        self.setDragMode(QGraphicsView.DragMode.NoDrag if self.drawing else QGraphicsView.DragMode.ScrollHandDrag)
        self.viewport().setCursor(Qt.CursorShape.CrossCursor if self.drawing else Qt.CursorShape.OpenHandCursor)

    def mousePressEvent(self, event):
        if self.drawing and event.button() == Qt.MouseButton.LeftButton:
            point = self.mapToScene(event.position().toPoint())
            if self.image_rect.contains(point):
                self.drag_start = point
                self.draft_box = self.scene().addRect(QRectF(point, point), self.pen("#ff93cb", 3))
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self.click_start = event.position().toPoint()
        super().mousePressEvent(event)

    def drawn_rect(self, event):
        point = self.mapToScene(event.position().toPoint())
        point = QPointF(max(0, min(point.x(), self.image_rect.width())),
                        max(0, min(point.y(), self.image_rect.height())))
        return QRectF(self.drag_start, point).normalized()

    def mouseMoveEvent(self, event):
        if self.drag_start is not None:
            self.draft_box.setRect(self.drawn_rect(event))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.drag_start is not None and event.button() == Qt.MouseButton.LeftButton:
            rect = self.drawn_rect(event)
            self.scene().removeItem(self.draft_box)
            self.draft_box = None
            self.drag_start = None
            if rect.width() >= 2 and rect.height() >= 2:
                self.box_drawn.emit([round(v, 2) for v in (rect.left(), rect.top(), rect.right(), rect.bottom())])
            event.accept()
            return
        super().mouseReleaseEvent(event)
        if event.button() == Qt.MouseButton.LeftButton and self.click_start is not None:
            point = event.position().toPoint()
            if not self.drawing and (point - self.click_start).manhattanLength() <= 4:
                self.setFocus(Qt.FocusReason.MouseFocusReason)
                for item in self.items(point):
                    index = item.data(BOX_INDEX_ROLE)
                    if index is not None:
                        self.box_clicked.emit(index)
                        break
                else:
                    self.point_clicked.emit(self.mapToScene(point))
            self.click_start = None


class EditableImagePreview(ImagePreview):
    box_edited = Signal(int, object)

    def __init__(self):
        super().__init__()
        self.entries = []
        self.edit = None
        self.viewport().setMouseTracking(True)

    def set_image(self, image, width, height):
        self.entries = []
        super().set_image(image, width, height)

    def reset(self, text):
        self.entries = []
        super().reset(text)

    def set_drawing(self, enabled):
        if self.edit is not None:
            self.edit = None
            self.render_boxes(self.entries)
        super().set_drawing(enabled)

    def set_boxes(self, entries):
        self.entries = entries
        self.render_boxes(entries)

    def render_boxes(self, entries):
        super().set_boxes(entries)
        for coordinates, _, color, selected, _ in entries:
            if not selected:
                continue
            left, top, right, bottom = coordinates
            xs = (left, (left + right) / 2, right)
            ys = (top, (top + bottom) / 2, bottom)
            for xi, x in enumerate(xs):
                for yi, y in enumerate(ys):
                    if xi == yi == 1:
                        continue
                    handle = self.scene().addRect(-3.5, -3.5, 7, 7, self.pen("#15212d", 1), QBrush(QColor(color)))
                    handle.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
                    handle.setPos(x, y)
                    self.overlays.append(handle)

    def edit_target(self, position):
        item = next(((index, entry[0]) for index, entry in enumerate(self.entries) if entry[3]), None)
        if item is None or self.drawing:
            return None
        index, coordinates = item
        left, top, right, bottom = coordinates
        point = self.mapToScene(position)
        tolerance = 6 / self.transform().m11()
        if not (left - tolerance <= point.x() <= right + tolerance and top - tolerance <= point.y() <= bottom + tolerance):
            return None
        horizontal = self.nearest_edge(point.x(), left, right, min(tolerance, (right - left) / 3))
        vertical = self.nearest_edge(point.y(), top, bottom, min(tolerance, (bottom - top) / 3))
        if not (horizontal or vertical) and not QRectF(QPointF(left, top), QPointF(right, bottom)).contains(point):
            return None
        return index, coordinates, horizontal, vertical

    @staticmethod
    def nearest_edge(value, start, end, tolerance):
        first, last = abs(value - start), abs(value - end)
        if min(first, last) > tolerance:
            return 0
        return -1 if first <= last else 1

    @staticmethod
    def edit_cursor(horizontal, vertical):
        if horizontal and vertical:
            return Qt.CursorShape.SizeFDiagCursor if horizontal == vertical else Qt.CursorShape.SizeBDiagCursor
        if horizontal:
            return Qt.CursorShape.SizeHorCursor
        if vertical:
            return Qt.CursorShape.SizeVerCursor
        return Qt.CursorShape.SizeAllCursor

    def mousePressEvent(self, event):
        position = event.position().toPoint()
        target = self.edit_target(position) if event.button() == Qt.MouseButton.LeftButton else None
        if target is None:
            super().mousePressEvent(event)
            return
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        self.edit = (self.mapToScene(position), *target)
        self.viewport().setCursor(self.edit_cursor(*target[2:]))
        event.accept()

    def edited_coordinates(self, position):
        start, _, coordinates, horizontal, vertical = self.edit
        left, top, right, bottom = coordinates
        delta = self.mapToScene(position) - start
        width, height = self.image_rect.width(), self.image_rect.height()
        if not horizontal and not vertical:
            dx = max(-left, min(delta.x(), width - right))
            dy = max(-top, min(delta.y(), height - bottom))
            return left + dx, top + dy, right + dx, bottom + dy
        minimum_width, minimum_height = min(2, right - left), min(2, bottom - top)
        if horizontal < 0:
            left = max(0, min(left + delta.x(), right - minimum_width))
        elif horizontal > 0:
            right = min(width, max(right + delta.x(), left + minimum_width))
        if vertical < 0:
            top = max(0, min(top + delta.y(), bottom - minimum_height))
        elif vertical > 0:
            bottom = min(height, max(bottom + delta.y(), top + minimum_height))
        return left, top, right, bottom

    def mouseMoveEvent(self, event):
        position = event.position().toPoint()
        if self.edit is not None:
            index = self.edit[1]
            preview = list(self.entries)
            preview[index] = (self.edited_coordinates(position), *preview[index][1:])
            self.render_boxes(preview)
            event.accept()
            return
        if not self.drawing and not event.buttons():
            target = self.edit_target(position)
            self.viewport().setCursor(self.edit_cursor(*target[2:]) if target else Qt.CursorShape.OpenHandCursor)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.edit is None or event.button() != Qt.MouseButton.LeftButton:
            super().mouseReleaseEvent(event)
            return
        coordinates = self.edited_coordinates(event.position().toPoint())
        _, index, previous, _, _ = self.edit
        self.edit = None
        self.render_boxes(self.entries)
        if coordinates != previous:
            self.box_edited.emit(index, coordinates)
        event.accept()
