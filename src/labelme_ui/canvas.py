"""Preview and edit LabelMe annotations on an image canvas."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from PySide6.QtCore import QPoint, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor, QFont, QFontMetrics, QKeySequence, QPainter, QPen, QPixmap, QPolygonF, QShortcut,
)
from PySide6.QtWidgets import QScrollArea, QWidget


class LabelMeShape(Protocol):
    label: str
    shape_type: str | None

    @property
    def points(self) -> Sequence[Sequence[float]]: ...


class LabelMeDocument(Protocol):
    @property
    def shapes(self) -> Sequence[LabelMeShape]: ...


@dataclass
class _RectanglePreview:
    label: str
    points: list[list[float]]
    shape_type: str | None = "rectangle"


class AnnotationCanvas(QWidget):
    shape_label_clicked = Signal(int, str)
    selection_changed = Signal()
    rectangle_context_menu_requested = Signal(object, object)
    rectangle_move_requested = Signal(int, object)
    rectangle_add_requested = Signal(object)
    pan_requested = Signal(float, float)
    zoom_changed = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pixmap = QPixmap()
        self._document: LabelMeDocument | None = None
        self._show_annotations = True
        self._show_shape_boxes = True
        self._show_labels = True
        self._zoom = 1.0
        self._add_rectangle_mode = False
        self._drag_kind: str | None = None
        self._drag_shape_index = -1
        self._drag_start = QPointF()
        self._drag_original_points: list[list[float]] = []
        self._preview_points: list[list[float]] | None = None
        self._selected_shape_indices: tuple[int, ...] = ()
        self._resize_corner: str | None = None
        self._pan_button = Qt.MouseButton.NoButton
        self._pan_position = QPointF()
        self.setMinimumSize(64, 64)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self._select_all_shortcut = QShortcut(QKeySequence.StandardKey.SelectAll, self)
        self._select_all_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        self._select_all_shortcut.setAutoRepeat(False)
        self._select_all_shortcut.activated.connect(self._select_all_annotations)

    def set_content(self, image_path: str, document: LabelMeDocument | None) -> None:
        self.clear_selection()
        self._pixmap = QPixmap(image_path)
        if not self._pixmap.isNull():
            self._zoom = 1.0
            self._apply_zoom_size()
        self.set_document(document)

    def set_document(self, document: LabelMeDocument | None) -> None:
        self._reset_drag()
        self._document = document
        if document is None:
            self.clear_selection()
        else:
            self._set_selection(tuple(
                index for index in self._selected_shape_indices
                if index < len(document.shapes) and self._has_visible_geometry(document.shapes[index])
            ))
        self.update()

    def clear(self) -> None:
        self._pixmap = QPixmap()
        self.set_document(None)
        self.zoom_changed.emit(0)

    @property
    def has_image(self) -> bool:
        return not self._pixmap.isNull()

    @property
    def selected_shape_indices(self) -> tuple[int, ...]:
        return self._selected_shape_indices

    @property
    def selected_rectangle_indices(self) -> tuple[int, ...]:
        if self._document is None:
            return ()
        return tuple(index for index in self._selected_shape_indices
                     if self._document.shapes[index].shape_type == "rectangle")

    def clear_selection(self) -> None:
        self._set_selection(())

    def _select_all_annotations(self) -> None:
        if (
            self._document is None or self._pixmap.isNull() or not self._show_annotations
            or not self._show_shape_boxes or self._add_rectangle_mode or self._drag_kind is not None
        ):
            return
        self._set_selection(tuple(
            index for index, shape in enumerate(self._document.shapes)
            if self._has_visible_geometry(shape)
        ))

    def _set_selection(self, indices: tuple[int, ...]) -> None:
        if indices == self._selected_shape_indices:
            return
        self._selected_shape_indices = indices
        self.selection_changed.emit()
        self.update()

    def _toggle_selection(self, index: int) -> None:
        selected = set(self._selected_shape_indices)
        self._set_selection(tuple(sorted(selected ^ {index})))

    def set_annotations_visible(self, visible: bool) -> None:
        self._show_annotations = visible
        self.update()

    def set_shape_boxes_visible(self, visible: bool) -> None:
        self._show_shape_boxes = visible
        if not visible:
            self.clear_selection()
        self.update()

    def set_labels_visible(self, visible: bool) -> None:
        self._show_labels = visible
        self.update()

    def set_add_rectangle_mode(self, enabled: bool) -> None:
        self._reset_drag()
        self._add_rectangle_mode = enabled
        if enabled:
            self.clear_selection()
        self.setCursor(
            Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor
        )
        self.update()

    def fit_to(self, viewport_size: QSize) -> None:
        if self._pixmap.isNull():
            return
        available_width = max(1, viewport_size.width() - 36)
        available_height = max(1, viewport_size.height() - 36)
        self.set_zoom(min(
            available_width / self._pixmap.width(),
            available_height / self._pixmap.height(),
        ))

    def set_zoom(self, zoom: float) -> None:
        if self._pixmap.isNull():
            return
        self._zoom = max(0.05, min(8.0, zoom))
        self._apply_zoom_size()
        self.zoom_changed.emit(round(self._zoom * 100))
        self.update()

    def zoom_by(self, factor: float) -> None:
        self.set_zoom(self._zoom * factor)

    @property
    def zoom_percent(self) -> int:
        return round(self._zoom * 100)

    def _apply_zoom_size(self) -> None:
        width = round(self._pixmap.width() * self._zoom) + 32
        height = round(self._pixmap.height() * self._zoom) + 32
        self.resize(max(self.minimumWidth(), width), max(self.minimumHeight(), height))

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(640, 480)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API name
        del event
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#11151a"))
        if self._pixmap.isNull():
            painter.setPen(QColor("#9aa4b2"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "请选择图片")
            return

        left, top, scale, target_width, target_height = self._target_geometry()
        target = QRectF(left, top, target_width, target_height)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.drawPixmap(target, self._pixmap, QRectF(self._pixmap.rect()))
        if not self._show_annotations:
            return

        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if self._document is not None:
            for index, shape in enumerate(self._document.shapes):
                if index == self._drag_shape_index and self._preview_points is not None:
                    preview = _RectanglePreview(shape.label, self._preview_points)
                    self._draw_shape(painter, preview, left, top, scale)
                else:
                    self._draw_shape(painter, shape, left, top, scale)
            if self._selected_shape_indices:
                painter.setPen(QPen(QColor("#38bdf8"), 3, Qt.PenStyle.DashLine))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                for index in self._selected_shape_indices:
                    shape = self._document.shapes[index]
                    if shape.shape_type == "polygon":
                        painter.drawPolygon(QPolygonF([
                            QPointF(left + x * scale, top + y * scale) for x, y in shape.points
                        ]))
                        continue
                    if len(self._selected_shape_indices) == 1:
                        points = (
                            self._preview_points
                            if self._drag_shape_index == index and self._preview_points is not None
                            else shape.points
                        )
                        self._draw_resize_handles(
                            painter, points, left, top, scale, self._label_color(shape.label),
                        )
                        continue
                    bounds = self._shape_bounding_rect(shape)
                    if bounds is not None:
                        painter.drawRect(QRectF(
                            left + bounds.x() * scale, top + bounds.y() * scale,
                            bounds.width() * scale, bounds.height() * scale,
                        ))
        if self._drag_kind == "add" and self._preview_points is not None:
            self._draw_shape(
                painter,
                _RectanglePreview("新矩形", self._preview_points),
                left,
                top,
                scale,
            )

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if self._pixmap.isNull() or self._drag_kind is not None:
            super().mousePressEvent(event)
            return
        if event.button() == Qt.MouseButton.MiddleButton:
            self._start_pan(event)
            return
        image_point = self._widget_to_image(event.position(), clamp=False)
        if not self._show_annotations:
            if event.button() == Qt.MouseButton.LeftButton and image_point is not None:
                self._start_pan(event)
            else:
                super().mousePressEvent(event)
            return
        label_index = self._label_at(event.position())
        if event.button() == Qt.MouseButton.RightButton and not self._add_rectangle_mode:
            index = label_index if label_index is not None else self._rectangle_at(image_point)
            if index is not None:
                if index not in self._selected_shape_indices:
                    self._set_selection((index,))
                self.rectangle_context_menu_requested.emit(list(self._selected_shape_indices),
                                                           event.globalPosition().toPoint())
                event.accept()
                return
        if event.button() is not Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        extend_selection = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        if label_index is not None:
            shape = self._document.shapes[label_index]
            if not extend_selection:
                self.shape_label_clicked.emit(label_index, shape.label)
            elif self._show_shape_boxes and self._has_visible_geometry(shape):
                self._toggle_selection(label_index)
            event.accept()
            return
        if image_point is None:
            super().mousePressEvent(event)
            return
        if self._add_rectangle_mode:
            self._drag_kind = "add"
            self._drag_start = image_point
            self._preview_points = [
                [image_point.x(), image_point.y()],
                [image_point.x(), image_point.y()],
            ]
            event.accept()
            return
        resize_corner = None if extend_selection else self._hit_resize_handle(event.position())
        if resize_corner is not None:
            index = self._selected_shape_indices[0]
            shape = self._document.shapes[index]
            self._drag_kind = "resize"
            self._drag_shape_index = index
            self._drag_start = image_point
            self._drag_original_points = [list(point) for point in shape.points]
            self._preview_points = [list(point) for point in shape.points]
            self._resize_corner = resize_corner
            self.setCursor(self._corner_cursor(resize_corner))
            event.accept()
            return
        index = self._rectangle_at(image_point)
        if index is not None:
            if extend_selection:
                self._toggle_selection(index)
                event.accept()
                return
            self._set_selection((index,))
            shape = self._document.shapes[index]
            self._drag_kind = "move"
            self._drag_shape_index = index
            self._drag_start = image_point
            self._drag_original_points = [list(point) for point in shape.points]
            self._preview_points = [list(point) for point in shape.points]
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            self.update()
            event.accept()
            return
        if not extend_selection:
            self.clear_selection()
        self._start_pan(event)

    def _label_at(self, position: QPointF) -> int | None:
        if not self._show_labels or self._add_rectangle_mode or self._document is None:
            return None
        left, top, scale, _, _ = self._target_geometry()
        for index in range(len(self._document.shapes) - 1, -1, -1):
            label_rect = self._label_rect(self._document.shapes[index], left, top, scale)
            if label_rect is not None and label_rect.contains(position):
                return index
        return None

    def _rectangle_at(self, image_point: QPointF | None) -> int | None:
        if self._document is None or not self._show_shape_boxes or image_point is None:
            return None
        for index in range(len(self._document.shapes) - 1, -1, -1):
            shape = self._document.shapes[index]
            if shape.shape_type == "rectangle" and self._has_visible_geometry(shape):
                bounds = self._shape_bounding_rect(shape)
                if bounds is not None and bounds.contains(image_point):
                    return index
        return None

    def _start_pan(self, event) -> None:
        self._drag_kind = "pan"
        self._pan_button = event.button()
        self._pan_position = event.globalPosition()
        self.setCursor(Qt.CursorShape.ClosedHandCursor)
        event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if self._drag_kind == "pan":
            position = event.globalPosition()
            delta = position - self._pan_position
            self._pan_position = position
            if not delta.isNull():
                self.pan_requested.emit(delta.x(), delta.y())
            event.accept()
            return
        if self._drag_kind is None:
            if not self._add_rectangle_mode:
                corner = self._hit_resize_handle(event.position())
                self.setCursor(
                    self._corner_cursor(corner)
                    if corner is not None
                    else Qt.CursorShape.ArrowCursor
                )
            super().mouseMoveEvent(event)
            return
        current = self._widget_to_image(event.position(), clamp=True)
        if current is None:
            return
        if self._drag_kind == "add":
            self._preview_points = [
                [min(self._drag_start.x(), current.x()), min(self._drag_start.y(), current.y())],
                [max(self._drag_start.x(), current.x()), max(self._drag_start.y(), current.y())],
            ]
        elif self._drag_kind == "move":
            dx = current.x() - self._drag_start.x()
            dy = current.y() - self._drag_start.y()
            xs = [point[0] for point in self._drag_original_points]
            ys = [point[1] for point in self._drag_original_points]
            dx = max(-min(xs), min(dx, self._pixmap.width() - max(xs)))
            dy = max(-min(ys), min(dy, self._pixmap.height() - max(ys)))
            self._preview_points = [
                [float(x + dx), float(y + dy)] for x, y in self._drag_original_points
            ]
        else:
            self._preview_points = self._resized_points(current)
        self.update()
        event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if self._drag_kind == "pan":
            if event.button() == self._pan_button:
                self._reset_drag()
                self.setCursor(Qt.CursorShape.CrossCursor if self._add_rectangle_mode else Qt.CursorShape.ArrowCursor)
            event.accept()
            return
        if event.button() is not Qt.MouseButton.LeftButton or self._drag_kind is None:
            super().mouseReleaseEvent(event)
            return
        kind = self._drag_kind
        shape_index = self._drag_shape_index
        points = [list(point) for point in (self._preview_points or [])]
        original = [list(point) for point in self._drag_original_points]
        self._reset_drag()
        self.setCursor(
            Qt.CursorShape.CrossCursor
            if self._add_rectangle_mode
            else Qt.CursorShape.ArrowCursor
        )
        self.update()
        if len(points) >= 2:
            xs = [point[0] for point in points]
            ys = [point[1] for point in points]
            valid_size = max(xs) - min(xs) >= 2 and max(ys) - min(ys) >= 2
            if kind == "add" and valid_size:
                self.rectangle_add_requested.emit(points)
            elif kind in {"move", "resize"} and valid_size and points != original:
                self.rectangle_move_requested.emit(shape_index, points)
        event.accept()

    def _widget_to_image(self, position: QPointF, clamp: bool) -> QPointF | None:
        left, top, scale, target_width, target_height = self._target_geometry()
        x = (position.x() - left) / scale
        y = (position.y() - top) / scale
        if not clamp and not (0 <= x <= self._pixmap.width() and 0 <= y <= self._pixmap.height()):
            return None
        if clamp:
            x = max(0.0, min(float(self._pixmap.width()), x))
            y = max(0.0, min(float(self._pixmap.height()), y))
        return QPointF(x, y)

    def _reset_drag(self) -> None:
        self._drag_kind = None
        self._drag_shape_index = -1
        self._drag_original_points = []
        self._preview_points = None
        self._resize_corner = None
        self._pan_button = Qt.MouseButton.NoButton

    def _resized_points(self, current: QPointF) -> list[list[float]]:
        xs = [float(point[0]) for point in self._drag_original_points]
        ys = [float(point[1]) for point in self._drag_original_points]
        left, right = min(xs), max(xs)
        top, bottom = min(ys), max(ys)
        corner = self._resize_corner
        if corner in {"top_left", "bottom_left"}:
            left = min(current.x(), right - 2.0)
        if corner in {"top_right", "bottom_right"}:
            right = max(current.x(), left + 2.0)
        if corner in {"top_left", "top_right"}:
            top = min(current.y(), bottom - 2.0)
        if corner in {"bottom_left", "bottom_right"}:
            bottom = max(current.y(), top + 2.0)
        left = max(0.0, left)
        top = max(0.0, top)
        right = min(float(self._pixmap.width()), right)
        bottom = min(float(self._pixmap.height()), bottom)
        if len(self._drag_original_points) >= 4:
            return [
                [left, top], [right, top], [right, bottom], [left, bottom],
            ]
        return [[left, top], [right, bottom]]

    def _hit_resize_handle(self, position: QPointF) -> str | None:
        if (
            not self._show_shape_boxes
            or
            self._document is None
            or len(self._selected_shape_indices) != 1
        ):
            return None
        shape = self._document.shapes[self._selected_shape_indices[0]]
        if shape.shape_type != "rectangle":
            return None
        left, top, scale, _, _ = self._target_geometry()
        bounds = self._shape_bounding_rect(shape)
        if bounds is None:
            return None
        handles = {
            "top_left": QPointF(left + bounds.left() * scale, top + bounds.top() * scale),
            "top_right": QPointF(left + bounds.right() * scale, top + bounds.top() * scale),
            "bottom_right": QPointF(left + bounds.right() * scale, top + bounds.bottom() * scale),
            "bottom_left": QPointF(left + bounds.left() * scale, top + bounds.bottom() * scale),
        }
        for name, center in handles.items():
            if QRectF(center.x() - 7, center.y() - 7, 14, 14).contains(position):
                return name
        return None

    @staticmethod
    def _corner_cursor(corner: str | None) -> Qt.CursorShape:
        if corner in {"top_left", "bottom_right"}:
            return Qt.CursorShape.SizeFDiagCursor
        return Qt.CursorShape.SizeBDiagCursor

    def _target_geometry(self) -> tuple[float, float, float, float, float]:
        scale = self._zoom
        target_width = self._pixmap.width() * scale
        target_height = self._pixmap.height() * scale
        left = (self.width() - target_width) / 2
        top = (self.height() - target_height) / 2
        return left, top, scale, target_width, target_height

    @staticmethod
    def _shape_bounding_rect(shape: LabelMeShape) -> QRectF | None:
        if not shape.points:
            return None
        xs = [point[0] for point in shape.points]
        ys = [point[1] for point in shape.points]
        return QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))

    def _label_rect(
        self, shape: LabelMeShape, left: float, top: float, scale: float
    ) -> QRectF | None:
        bounds = self._shape_bounding_rect(shape)
        if bounds is None:
            return None
        font = QFont(self.font().family(), 9, QFont.Weight.DemiBold)
        width = max(44, QFontMetrics(font).horizontalAdvance(shape.label) + 12)
        anchor_x = left + bounds.left() * scale
        anchor_y = top + bounds.top() * scale
        return QRectF(anchor_x, max(0.0, anchor_y - 22), width, 20)

    @staticmethod
    def _has_visible_geometry(shape: LabelMeShape) -> bool:
        return (shape.shape_type == "rectangle" and len(shape.points) >= 2) or (
            shape.shape_type == "polygon" and len(shape.points) >= 3
        )

    def _draw_shape(
        self, painter: QPainter, shape: LabelMeShape, left: float, top: float, scale: float
    ) -> None:
        if not self._has_visible_geometry(shape):
            return
        color = self._label_color(shape.label)
        points = [QPointF(left + x * scale, top + y * scale) for x, y in shape.points]
        if self._show_shape_boxes:
            painter.setPen(QPen(color, 2.0))
            if shape.shape_type == "rectangle":
                painter.setBrush(Qt.BrushStyle.NoBrush)
                bounds = self._shape_bounding_rect(shape)
                if bounds is None:
                    return
                painter.drawRect(QRectF(
                    left + bounds.left() * scale,
                    top + bounds.top() * scale,
                    bounds.width() * scale,
                    bounds.height() * scale,
                ))
            else:
                painter.setBrush(QColor(color.red(), color.green(), color.blue(), 45))
                painter.drawPolygon(QPolygonF(points))
        if not self._show_labels:
            return
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setFont(QFont(painter.font().family(), 9, QFont.Weight.DemiBold))
        label_rect = self._label_rect(shape, left, top, scale)
        if label_rect is None:
            return
        painter.fillRect(label_rect, QColor(color.red(), color.green(), color.blue(), 190))
        painter.setPen(Qt.GlobalColor.white)
        painter.drawText(label_rect.adjusted(5, 0, -3, 0), Qt.AlignmentFlag.AlignVCenter, shape.label)

    @staticmethod
    def _draw_resize_handles(
        painter: QPainter,
        points: list[list[float]],
        left: float,
        top: float,
        scale: float,
        color: QColor,
    ) -> None:
        if len(points) < 2:
            return
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        corners = (
            (min(xs), min(ys)), (max(xs), min(ys)),
            (max(xs), max(ys)), (min(xs), max(ys)),
        )
        painter.setPen(QPen(Qt.GlobalColor.white, 1.5))
        painter.setBrush(color)
        for x, y in corners:
            center_x = left + x * scale
            center_y = top + y * scale
            painter.drawRect(QRectF(center_x - 4, center_y - 4, 8, 8))
        painter.setBrush(Qt.BrushStyle.NoBrush)

    @staticmethod
    def _label_color(label: str) -> QColor:
        palette = (
            "#38bdf8", "#fb7185", "#a78bfa", "#34d399", "#fbbf24",
            "#f97316", "#22d3ee", "#e879f9",
        )
        index = sum(ord(character) for character in label) % len(palette)
        return QColor(palette[index])


class AnnotationViewport(QScrollArea):
    def __init__(self, canvas: AnnotationCanvas):
        super().__init__()
        self.canvas = canvas
        self.fit_mode = True
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.viewport().setObjectName("catalogViewportBackground")
        self.setWidget(canvas)
        self.canvas.pan_requested.connect(self.pan_by)

    def pan_by(self, dx, dy):
        horizontal, vertical = self.horizontalScrollBar(), self.verticalScrollBar()
        horizontal.setValue(horizontal.value() - round(dx))
        vertical.setValue(vertical.value() - round(dy))

    def fit(self):
        self.fit_mode = True
        size = self.maximumViewportSize()
        if self.canvas.has_image:
            self.canvas.fit_to(size)
        else:
            self.canvas.resize(size)

    def resizeEvent(self, event):  # noqa: N802 - Qt API name
        super().resizeEvent(event)
        if self.fit_mode:
            self.fit()

    def zoom_at(self, factor, anchor=None):
        if not self.canvas.has_image:
            return
        self.fit_mode = False
        view = self.viewport()
        if anchor is None:
            anchor = view.rect().center()
        local = self.canvas.mapFrom(view, anchor)
        left, top, old_scale, *_ = self.canvas._target_geometry()
        image_position = QPointF((local.x() - left) / old_scale, (local.y() - top) / old_scale)
        self.canvas.zoom_by(factor)
        left, top, new_scale, *_ = self.canvas._target_geometry()
        scaled = QPoint(round(left + image_position.x() * new_scale), round(top + image_position.y() * new_scale))
        offset = self.canvas.mapTo(view, scaled) - anchor
        horizontal, vertical = self.horizontalScrollBar(), self.verticalScrollBar()
        horizontal.setValue(horizontal.value() + offset.x())
        vertical.setValue(vertical.value() + offset.y())

    def wheelEvent(self, event):  # noqa: N802 - Qt API name
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            if delta := event.angleDelta().y():
                self.zoom_at(1.25 ** (delta / 120), event.position().toPoint())
            event.accept()
            return
        super().wheelEvent(event)

