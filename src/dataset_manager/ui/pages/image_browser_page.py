from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QEvent, QPointF, QTimer, Qt
from PySide6.QtGui import QBrush, QColor, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QMenu, QMessageBox, QPushButton, QScrollArea, QSplitter,
    QVBoxLayout, QWidget, QInputDialog,
)

from dataset_manager.application.dto.image_record import BrowserImage, ImageFilter
from dataset_manager.application.services.annotation_service import AnnotationService
from dataset_manager.application.services.image_service import ImageService
from dataset_manager.application.services.project_service import ProjectService
from dataset_manager.ui.widgets.annotation_canvas import AnnotationCanvas
from dataset_manager.ui.widgets.file_info_view import FileInfoView


class ImageBrowserPage(QWidget):
    _ANOMALY_FILTER = ("system_filter", "anomalies")

    def __init__(
        self,
        project_service: ProjectService,
        image_service: ImageService,
        annotation_service: AnnotationService,
    ) -> None:
        super().__init__()
        self._project_service = project_service
        self._image_service = image_service
        self._annotation_service = annotation_service
        self._images: list[BrowserImage] = []
        self._current_image: BrowserImage | None = None
        self._current_document = None
        self._selected_shape_index = -1
        self._selected_shape_indices: set[int] = set()

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(12)
        title = QLabel("图片浏览")
        title.setStyleSheet("font-size: 25px; font-weight: 700;")
        root.addWidget(title)

        self._source_splitter = QSplitter(Qt.Orientation.Horizontal)
        self._source_splitter.setObjectName("sourceSplitter")
        self._source_splitter.setChildrenCollapsible(False)
        self._project_combo = QComboBox()
        self._dataset_combo = QComboBox()
        self._project_combo.currentIndexChanged.connect(self._reload_datasets)
        self._dataset_combo.currentIndexChanged.connect(self._dataset_changed)
        project_source = QWidget()
        project_layout = QHBoxLayout(project_source)
        project_layout.setContentsMargins(0, 0, 8, 0)
        project_layout.addWidget(QLabel("项目"))
        project_layout.addWidget(self._project_combo, 1)
        dataset_source = QWidget()
        dataset_layout = QHBoxLayout(dataset_source)
        dataset_layout.setContentsMargins(8, 0, 0, 0)
        dataset_layout.addWidget(QLabel("数据集"))
        dataset_layout.addWidget(self._dataset_combo, 1)
        self._source_splitter.addWidget(project_source)
        self._source_splitter.addWidget(dataset_source)
        self._source_splitter.setStretchFactor(0, 1)
        self._source_splitter.setStretchFactor(1, 1)
        root.addWidget(self._source_splitter)

        self._info_panel = QFrame()
        self._info_panel.setObjectName("fileInfoPanel")
        info_layout = QVBoxLayout(self._info_panel)
        info_title = QLabel("文件与标注信息")
        info_title.setStyleSheet("font-weight: 700;")
        self._edit_status = QLabel(
            "Ctrl+左键多选标注框，右键批量改名或删除；空白处左键/任意位置中键平移图片"
        )
        self._edit_status.setWordWrap(True)
        self._edit_status.setStyleSheet("color: #7b8491;")
        self._details = FileInfoView()
        self._details.setPlainText("选择图片后显示标注信息")
        info_layout.addWidget(info_title)
        info_layout.addWidget(self._edit_status)
        info_layout.addWidget(self._details, 1)

        filter_row = QHBoxLayout()
        self._filename = QLineEdit()
        self._filename.setPlaceholderText("按文件名筛选")
        self._category = QComboBox()
        self._category.addItem("请选择类别", None)
        self._category.addItem("全部有效 JSON", "")
        self._category.addItem("异常图片", self._ANOMALY_FILTER)
        self._category.currentIndexChanged.connect(self._category_selected)
        apply_button = QPushButton("应用筛选")
        apply_button.clicked.connect(self.refresh_images)
        reset_button = QPushButton("重置")
        reset_button.clicked.connect(self._reset_filters)
        filter_row.addWidget(self._filename, 2)
        filter_row.addWidget(self._category, 1)
        filter_row.addWidget(apply_button)
        filter_row.addWidget(reset_button)
        root.addLayout(filter_row)

        action_row = QHBoxLayout()
        self._result_label = QLabel("请选择类别")
        action_row.addWidget(self._result_label)
        valid_legend = QLabel("绿色文件名 = 有效 JSON")
        valid_legend.setStyleSheet("color: #22c55e; font-weight: 600;")
        action_row.addWidget(valid_legend)
        action_row.addStretch()
        self._add_rectangle_button = QPushButton("新增矩形框 (R)")
        self._add_rectangle_button.setObjectName("addRectangleButton")
        self._add_rectangle_button.setCheckable(True)
        self._add_rectangle_button.setEnabled(False)
        self._add_rectangle_button.toggled.connect(self._toggle_add_rectangle)
        action_row.addWidget(self._add_rectangle_button)
        self._delete_shape_button = QPushButton("删除选中矩形框 (Q)")
        self._delete_shape_button.setObjectName("deleteShapeButton")
        self._delete_shape_button.clicked.connect(self._delete_current_shape)
        self._delete_shape_button.setEnabled(False)
        action_row.addWidget(self._delete_shape_button)
        self._delete_json_button = QPushButton("删除 JSON (E)")
        self._delete_json_button.setObjectName("deleteAnnotationButton")
        self._delete_json_button.clicked.connect(self._delete_current_annotation)
        self._delete_json_button.setEnabled(False)
        action_row.addWidget(self._delete_json_button)
        self._show_boxes = QCheckBox("显示标签框")
        self._show_boxes.setChecked(True)
        self._show_boxes.toggled.connect(self._canvas_boxes_visible)
        action_row.addWidget(self._show_boxes)
        self._show_labels = QCheckBox("显示标签名")
        self._show_labels.setChecked(True)
        self._show_labels.toggled.connect(self._canvas_labels_visible)
        action_row.addWidget(self._show_labels)
        root.addLayout(action_row)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setObjectName("browserContentSplitter")
        left_splitter = QSplitter(Qt.Orientation.Vertical)
        left_splitter.setObjectName("fileListInfoSplitter")
        left_splitter.setChildrenCollapsible(False)
        self._list = QListWidget()
        self._list.setViewMode(QListWidget.ViewMode.ListMode)
        self._list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self._list.currentItemChanged.connect(self._preview_item)
        left_splitter.addWidget(self._list)
        left_splitter.addWidget(self._info_panel)
        left_splitter.setStretchFactor(0, 3)
        left_splitter.setStretchFactor(1, 2)
        splitter.addWidget(left_splitter)

        preview_panel = QFrame()
        preview_panel.setObjectName("card")
        preview_layout = QVBoxLayout(preview_panel)

        image_column = QWidget()
        image_layout = QVBoxLayout(image_column)
        image_layout.setContentsMargins(0, 0, 0, 0)
        zoom_row = QHBoxLayout()
        self._previous_button = QPushButton("← 上一张 (A)")
        self._previous_button.setObjectName("previousImageButton")
        self._previous_button.setToolTip("快捷键：A")
        self._previous_button.clicked.connect(lambda: self._navigate_image(-1))
        self._next_button = QPushButton("下一张 (D) →")
        self._next_button.setObjectName("nextImageButton")
        self._next_button.setToolTip("快捷键：D")
        self._next_button.clicked.connect(lambda: self._navigate_image(1))
        self._position_label = QLabel("当前图片：0 / 0")
        fit_button = QPushButton("适应窗口")
        fit_button.clicked.connect(self._fit_image)
        zoom_out_button = QPushButton("－")
        zoom_out_button.clicked.connect(lambda: self._zoom_at_viewport_center(0.8))
        zoom_in_button = QPushButton("＋")
        zoom_in_button.clicked.connect(lambda: self._zoom_at_viewport_center(1.25))
        self._zoom_label = QLabel("100%")
        zoom_row.addWidget(self._previous_button)
        zoom_row.addWidget(self._next_button)
        zoom_row.addWidget(self._position_label)
        zoom_row.addSpacing(12)
        zoom_row.addWidget(fit_button)
        zoom_row.addWidget(zoom_out_button)
        zoom_row.addWidget(zoom_in_button)
        zoom_row.addWidget(self._zoom_label)
        zoom_row.addStretch()
        zoom_row.addWidget(QLabel("Ctrl + 滚轮缩放"))
        image_layout.addLayout(zoom_row)

        self._canvas = AnnotationCanvas()
        self._canvas.shape_label_clicked.connect(self._edit_shape_label)
        self._canvas.rectangle_selection_changed.connect(self._select_rectangles)
        self._canvas.rectangle_context_menu_requested.connect(
            self._show_rectangle_context_menu
        )
        self._canvas.rectangle_move_requested.connect(self._move_rectangle)
        self._canvas.rectangle_add_requested.connect(self._add_rectangle)
        self._canvas.pan_requested.connect(self._pan_image)
        self._canvas.zoom_changed.connect(lambda percent: self._zoom_label.setText(f"{percent}%"))
        self._delete_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Delete), self)
        self._delete_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._delete_shortcut.activated.connect(self._delete_current_shape)
        self._previous_shortcut = QShortcut(QKeySequence(Qt.Key.Key_A), self)
        self._previous_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._previous_shortcut.activated.connect(lambda: self._navigate_by_shortcut(-1))
        self._next_shortcut = QShortcut(QKeySequence(Qt.Key.Key_D), self)
        self._next_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._next_shortcut.activated.connect(lambda: self._navigate_by_shortcut(1))
        self._delete_shape_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Q), self)
        self._delete_shape_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._delete_shape_shortcut.activated.connect(self._delete_shape_by_shortcut)
        self._delete_json_shortcut = QShortcut(QKeySequence(Qt.Key.Key_E), self)
        self._delete_json_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._delete_json_shortcut.activated.connect(self._delete_json_by_shortcut)
        self._add_rectangle_shortcut = QShortcut(QKeySequence(Qt.Key.Key_R), self)
        self._add_rectangle_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._add_rectangle_shortcut.activated.connect(self._toggle_add_by_shortcut)
        self._letter_shortcuts = (
            self._previous_shortcut, self._next_shortcut, self._delete_shape_shortcut,
            self._delete_json_shortcut, self._add_rectangle_shortcut,
        )
        self._filename.installEventFilter(self)
        self._image_scroll = QScrollArea()
        self._image_scroll.setWidget(self._canvas)
        self._image_scroll.setWidgetResizable(False)
        self._image_scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image_scroll.setMinimumHeight(300)
        self._image_scroll.viewport().installEventFilter(self)
        image_layout.addWidget(self._image_scroll, 1)
        preview_layout.addWidget(image_column, 1)
        splitter.addWidget(preview_panel)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        root.addWidget(splitter, 1)
        self._update_navigation()
        self.reload_sources()

    def reload_sources(self) -> None:
        selected = self._project_combo.currentData()
        self._project_combo.blockSignals(True)
        self._project_combo.clear()
        for project in self._project_service.list_projects():
            self._project_combo.addItem(project.name, project.id)
        index = self._project_combo.findData(selected)
        self._project_combo.setCurrentIndex(index if index >= 0 else (0 if self._project_combo.count() else -1))
        self._project_combo.blockSignals(False)
        self._reload_datasets()

    def refresh_images(self) -> None:
        project_id = self._project_combo.currentData()
        dataset_id = self._dataset_combo.currentData()
        selection = self._category.currentData()
        if (
            not project_id
            or not dataset_id
            or self._category.currentIndex() <= 0
            or not isinstance(selection, (str, tuple))
        ):
            self._images = []
            self._populate(waiting_for_category=True)
            return
        anomalies_only = selection == self._ANOMALY_FILTER
        category = selection if isinstance(selection, str) else ""
        query = ImageFilter(
            filename=self._filename.text().strip(),
            category=category,
            valid_annotations_only=selection == "",
            anomalies_only=anomalies_only,
        )
        try:
            self._images = self._image_service.list_images(project_id, dataset_id, query)
        except (OSError, KeyError, ValueError) as error:
            self._images = []
            QMessageBox.warning(self, "无法读取扫描缓存", str(error))
        self._populate()

    def _reload_datasets(self) -> None:
        selected = self._dataset_combo.currentData()
        self._dataset_combo.blockSignals(True)
        self._dataset_combo.clear()
        project_id = self._project_combo.currentData()
        if project_id:
            try:
                project = self._project_service.get_project(project_id)
            except KeyError:
                project = None
            if project is not None:
                for dataset in project.datasets:
                    self._dataset_combo.addItem(dataset.name, dataset.id)
                    self._dataset_combo.setItemData(
                        self._dataset_combo.count() - 1,
                        dataset.root_path,
                        Qt.ItemDataRole.ToolTipRole,
                    )
        index = self._dataset_combo.findData(selected)
        self._dataset_combo.setCurrentIndex(index if index >= 0 else (0 if self._dataset_combo.count() else -1))
        self._dataset_combo.blockSignals(False)
        self._dataset_changed()

    def _dataset_changed(self) -> None:
        self._category.blockSignals(True)
        self._category.clear()
        self._category.addItem("请选择类别", None)
        self._category.addItem("全部有效 JSON", "")
        self._category.addItem("异常图片", self._ANOMALY_FILTER)
        project_id = self._project_combo.currentData()
        dataset_id = self._dataset_combo.currentData()
        if project_id and dataset_id:
            try:
                for category in self._image_service.categories(project_id, dataset_id):
                    self._category.addItem(category, category)
            except (KeyError, ValueError):
                pass
        self._category.setCurrentIndex(0)
        self._category.blockSignals(False)
        self._images = []
        self._populate(waiting_for_category=True)

    def _populate(self, waiting_for_category: bool = False) -> None:
        self._list.clear()
        self._current_image = None
        self._current_document = None
        self._selected_shape_index = -1
        self._selected_shape_indices.clear()
        self._canvas.clear()
        self._update_delete_actions()
        self._details.setPlainText("选择图片后显示标注信息")
        self._result_label.setText(
            "请选择类别" if waiting_for_category else f"{len(self._images)} 张图片"
        )
        for image in self._images:
            name = Path(image.image_path).name
            item = QListWidgetItem(name)
            item.setData(Qt.ItemDataRole.UserRole, image)
            if image.annotation_valid:
                item.setForeground(QBrush(QColor("#22c55e")))
            item.setToolTip(
                f"{image.image_path}\n类别：{', '.join(image.categories) or '无'}\n"
                f"异常项：{image.issue_count}"
            )
            self._list.addItem(item)
        if self._list.count():
            self._list.setCurrentRow(0)
        else:
            self._update_navigation()

    def _preview_item(self, current: QListWidgetItem | None) -> None:
        self._update_navigation()
        if current is None:
            self._current_image = None
            self._current_document = None
            self._selected_shape_index = -1
            self._selected_shape_indices.clear()
            self._canvas.clear()
            self._update_delete_actions()
            return
        image = current.data(Qt.ItemDataRole.UserRole)
        self._current_image = image
        self._selected_shape_index = -1
        self._selected_shape_indices.clear()
        self._refresh_current_preview(preserve_view=False)

    def _refresh_current_preview(self, preserve_view: bool) -> None:
        image = self._current_image
        if image is None:
            return
        result = self._annotation_service.read(image.annotation_path, image.image_path)
        document = result.document if result is not None else None
        self._current_document = document
        self._selected_shape_index = -1
        self._selected_shape_indices.clear()
        if preserve_view:
            self._canvas.set_document(document)
        else:
            self._canvas.set_content(image.image_path, document)
            self._fit_image()
        shape_lines = []
        if document is not None:
            shape_lines = [
                f"{index + 1}. {shape.label} · {shape.shape_type} · {len(shape.points)} 点"
                for index, shape in enumerate(document.shapes)
            ]
        issue_count = len(result.issues) if result is not None else image.issue_count
        self._details.setPlainText(
            f"文件名：{Path(image.image_path).name}\n"
            f"图片路径：{image.image_path}\n"
            f"JSON 路径：{image.annotation_path or '无'}\n"
            f"尺寸：{image.width or '?'} × {image.height or '?'}\n"
            f"类别：{', '.join(image.categories) or '无'}\n异常项：{issue_count}\n"
            + ("标注：\n" + "\n".join(shape_lines) if shape_lines else "标注：无")
        )
        self._update_delete_actions()

    def _canvas_boxes_visible(self, checked: bool) -> None:
        self._canvas.set_shape_boxes_visible(checked)
        if not checked:
            self._select_rectangle(-1)

    def _canvas_labels_visible(self, checked: bool) -> None:
        self._canvas.set_labels_visible(checked)

    def _toggle_add_rectangle(self, checked: bool) -> None:
        if checked and self._current_image is None:
            self._add_rectangle_button.setChecked(False)
            return
        if checked and not self._show_boxes.isChecked():
            self._show_boxes.setChecked(True)
        self._canvas.set_add_rectangle_mode(checked)
        self._add_rectangle_button.setText(
            "退出新增模式 (R)" if checked else "新增矩形框 (R)"
        )
        if checked:
            self._edit_status.setText("新增模式：在图片上按住左键拖动绘制矩形框。")
            self._edit_status.setStyleSheet("color: #38bdf8; font-weight: 600;")

    def _move_rectangle(self, shape_index: int, points: object) -> None:
        image = self._current_image
        if image is None or image.annotation_path is None or not isinstance(points, list):
            return
        try:
            self._annotation_service.update_rectangle_points(
                image.annotation_path, shape_index, points
            )
        except (OSError, ValueError, IndexError) as error:
            QMessageBox.critical(self, "移动矩形框失败", str(error))
            self._refresh_current_preview(preserve_view=True)
            return
        self._edit_status.setText("矩形框坐标已原子写入 JSON。")
        self._edit_status.setStyleSheet("color: #22c55e; font-weight: 600;")
        self._refresh_current_preview(preserve_view=True)

    def _add_rectangle(self, points: object) -> None:
        image = self._current_image
        if image is None or not isinstance(points, list):
            return
        label, accepted = QInputDialog.getText(self, "新增矩形框", "类别名称：")
        clean_label = label.strip()
        if not accepted or not clean_label:
            return
        try:
            if image.annotation_path is not None:
                self._annotation_service.add_rectangle(
                    image.annotation_path, clean_label, points
                )
            else:
                if image.width is None or image.height is None:
                    raise ValueError("缺少图片尺寸，无法创建 LabelMe JSON")
                annotation_path = str(Path(image.image_path).with_suffix(".json"))
                self._annotation_service.create_annotation_with_rectangle(
                    annotation_path,
                    image.image_path,
                    image.width,
                    image.height,
                    clean_label,
                    points,
                )
                updated = replace(
                    image,
                    annotation_path=annotation_path,
                    categories=tuple(sorted({*image.categories, clean_label})),
                    annotation_valid=True,
                )
                row = self._list.currentRow()
                item = self._list.currentItem()
                if 0 <= row < len(self._images):
                    self._images[row] = updated
                if item is not None:
                    item.setData(Qt.ItemDataRole.UserRole, updated)
                    item.setForeground(QBrush(QColor("#22c55e")))
                self._current_image = updated
        except (OSError, ValueError) as error:
            QMessageBox.critical(self, "新增矩形框失败", str(error))
            self._refresh_current_preview(preserve_view=True)
            return
        self._edit_status.setText(
            "新矩形框已原子写入 JSON。刷新数据集后更新类别索引。"
        )
        self._edit_status.setStyleSheet("color: #22c55e; font-weight: 600;")
        self._refresh_current_preview(preserve_view=True)

    def _edit_shape_label(self, shape_index: int, current_label: str) -> None:
        image = self._current_image
        if image is None or image.annotation_path is None:
            return
        new_label, accepted = QInputDialog.getText(
            self,
            "修改标注类别",
            f"Shape #{shape_index + 1} 类别名称：",
            text=current_label,
        )
        clean_label = new_label.strip()
        if not accepted or not clean_label or clean_label == current_label:
            return
        try:
            self._annotation_service.update_shape_label(
                image.annotation_path, shape_index, clean_label
            )
        except (OSError, ValueError, IndexError) as error:
            QMessageBox.critical(self, "标注修改失败", str(error))
            return
        self._edit_status.setText(
            "已原子写入 JSON。类别筛选索引将在刷新数据集后更新。"
        )
        self._edit_status.setStyleSheet("color: #22c55e; font-weight: 600;")
        self._refresh_current_preview(preserve_view=True)

    def _pan_image(self, dx: float, dy: float) -> None:
        horizontal = self._image_scroll.horizontalScrollBar()
        vertical = self._image_scroll.verticalScrollBar()
        horizontal.setValue(horizontal.value() - round(dx))
        vertical.setValue(vertical.value() - round(dy))

    def _select_rectangle(self, shape_index: int) -> None:
        self._select_rectangles([shape_index] if shape_index >= 0 else [])

    def _select_rectangles(self, shape_indices: object) -> None:
        document = self._current_document
        candidates = shape_indices if isinstance(shape_indices, list) else []
        selected = {
            index for index in candidates
            if isinstance(index, int)
            and document is not None
            and 0 <= index < len(document.shapes)
            and document.shapes[index].shape_type == "rectangle"
        }
        self._selected_shape_indices = selected
        self._selected_shape_index = max(selected, default=-1)
        if not selected:
            self._selected_shape_index = -1
            self._update_delete_actions()
            return
        if len(selected) == 1:
            shape_index = next(iter(selected))
            shape = document.shapes[shape_index]
            status = (
                f"已选中矩形框 #{shape_index + 1}：{shape.label}。"
                "按住 Ctrl 可继续多选，右键可修改名称或删除。"
            )
        else:
            status = f"已选中 {len(selected)} 个矩形框。右键可批量修改名称或删除。"
        self._edit_status.setText(status)
        self._edit_status.setStyleSheet("color: #38bdf8; font-weight: 600;")
        self._update_delete_actions()

    def _show_rectangle_context_menu(
        self, shape_indices: object, global_position: object
    ) -> None:
        self._select_rectangles(shape_indices)
        if not self._selected_shape_indices:
            return
        menu = QMenu(self)
        rename_action = menu.addAction(
            f"批量修改标注名称（{len(self._selected_shape_indices)}）"
        )
        delete_action = menu.addAction(
            f"删除矩形框（{len(self._selected_shape_indices)}）"
        )
        chosen = menu.exec(global_position)
        if chosen is rename_action:
            self._rename_selected_shapes()
        elif chosen is delete_action:
            self._delete_current_shape()

    def _rename_selected_shapes(self) -> None:
        image = self._current_image
        document = self._current_document
        indices = sorted(self._selected_shape_indices)
        if image is None or image.annotation_path is None or document is None or not indices:
            return
        current_labels = {document.shapes[index].label for index in indices}
        default_label = next(iter(current_labels)) if len(current_labels) == 1 else ""
        new_label, accepted = QInputDialog.getText(
            self,
            "批量修改标注名称",
            f"将选中的 {len(indices)} 个矩形框修改为：",
            text=default_label,
        )
        clean_label = new_label.strip()
        if not accepted or not clean_label:
            return
        try:
            self._annotation_service.update_shape_labels(
                image.annotation_path, indices, clean_label
            )
        except (OSError, ValueError, IndexError) as error:
            QMessageBox.critical(self, "批量修改标注失败", str(error))
            return
        self._edit_status.setText(
            f"已将 {len(indices)} 个矩形框修改为“{clean_label}”并原子写入 JSON。"
        )
        self._edit_status.setStyleSheet("color: #22c55e; font-weight: 600;")
        self._refresh_current_preview(preserve_view=True)

    def _delete_current_shape(self) -> None:
        image = self._current_image
        document = self._current_document
        if image is None or image.annotation_path is None or document is None:
            return
        shape_indices = sorted(self._selected_shape_indices)
        if not shape_indices:
            return
        try:
            self._annotation_service.delete_shapes(image.annotation_path, shape_indices)
        except (OSError, ValueError, IndexError) as error:
            QMessageBox.critical(self, "删除矩形框失败", str(error))
            return
        self._selected_shape_index = -1
        self._selected_shape_indices.clear()
        self._edit_status.setText(
            f"已删除 {len(shape_indices)} 个矩形框并原子写入 JSON。刷新数据集后更新类别索引。"
        )
        self._edit_status.setStyleSheet("color: #22c55e; font-weight: 600;")
        self._refresh_current_preview(preserve_view=True)

    def _delete_current_annotation(self) -> None:
        image = self._current_image
        if image is None or image.annotation_path is None:
            return
        try:
            self._annotation_service.delete_annotation(image.annotation_path)
        except (OSError, ValueError) as error:
            QMessageBox.critical(self, "删除 JSON 失败", str(error))
            return
        updated = replace(
            image,
            annotation_path=None,
            categories=(),
            annotation_valid=False,
        )
        row = self._list.currentRow()
        item = self._list.currentItem()
        if 0 <= row < len(self._images):
            self._images[row] = updated
        if item is not None:
            item.setData(Qt.ItemDataRole.UserRole, updated)
            item.setForeground(QBrush())
            item.setToolTip(f"{updated.image_path}\n类别：无\nJSON 已删除")
        self._current_image = updated
        self._edit_status.setText("JSON 标注文件已删除，图片保留。请刷新数据集更新扫描索引。")
        self._edit_status.setStyleSheet("color: #f59e0b; font-weight: 600;")
        self._preview_item(item)

    def _update_delete_actions(self) -> None:
        has_json = bool(
            self._current_image is not None and self._current_image.annotation_path
        )
        has_selected_rectangle = bool(
            has_json
            and self._current_document is not None
            and self._selected_shape_indices
        )
        self._delete_shape_button.setEnabled(has_selected_rectangle)
        self._delete_json_button.setEnabled(has_json)
        can_add_rectangle = bool(
            self._current_image is not None
            and (not has_json or self._current_document is not None)
        )
        self._add_rectangle_button.setEnabled(can_add_rectangle)
        if not can_add_rectangle and self._add_rectangle_button.isChecked():
            self._add_rectangle_button.setChecked(False)

    def _reset_filters(self) -> None:
        self._filename.clear()
        self._category.setCurrentIndex(0)
        self._images = []
        self._populate(waiting_for_category=True)

    def _category_selected(self, index: int) -> None:
        if index <= 0:
            self._images = []
            self._populate(waiting_for_category=True)
            return
        self.refresh_images()

    def _navigate_image(self, offset: int) -> None:
        count = self._list.count()
        if count <= 0:
            return
        current = self._list.currentRow()
        if current < 0:
            current = 0 if offset >= 0 else count - 1
        target = max(0, min(count - 1, current + offset))
        if target != current or self._list.currentRow() < 0:
            self._list.setCurrentRow(target)
            self._list.scrollToItem(self._list.item(target))
        self._update_navigation()

    def _navigate_by_shortcut(self, offset: int) -> None:
        if self._text_input_has_focus():
            return
        self._navigate_image(offset)

    @staticmethod
    def _text_input_has_focus() -> bool:
        return isinstance(QApplication.focusWidget(), QLineEdit)

    def _delete_shape_by_shortcut(self) -> None:
        if not self._text_input_has_focus() and self._delete_shape_button.isEnabled():
            self._delete_current_shape()

    def _delete_json_by_shortcut(self) -> None:
        if not self._text_input_has_focus() and self._delete_json_button.isEnabled():
            self._delete_current_annotation()

    def _toggle_add_by_shortcut(self) -> None:
        if not self._text_input_has_focus() and self._add_rectangle_button.isEnabled():
            self._add_rectangle_button.toggle()

    def _update_navigation(self) -> None:
        count = self._list.count()
        row = self._list.currentRow()
        has_current = 0 <= row < count
        self._previous_button.setEnabled(has_current and row > 0)
        self._next_button.setEnabled(has_current and row < count - 1)
        self._position_label.setText(
            f"当前图片：{row + 1 if has_current else 0} / {count}"
        )

    def _fit_image(self) -> None:
        self._canvas.fit_to(self._image_scroll.viewport().size())

    def _zoom_at_viewport_center(self, factor: float) -> None:
        self._zoom_at(factor, QPointF(self._image_scroll.viewport().rect().center()))

    def _zoom_at(self, factor: float, viewport_position: QPointF) -> None:
        old_width = self._canvas.width()
        old_height = self._canvas.height()
        if old_width <= 0 or old_height <= 0:
            return
        viewport = self._image_scroll.viewport()
        horizontal = self._image_scroll.horizontalScrollBar()
        vertical = self._image_scroll.verticalScrollBar()
        offset_x = max(0.0, (viewport.width() - old_width) / 2)
        offset_y = max(0.0, (viewport.height() - old_height) / 2)
        image_ratio_x = (
            horizontal.value() + viewport_position.x() - offset_x
        ) / old_width
        image_ratio_y = (
            vertical.value() + viewport_position.y() - offset_y
        ) / old_height
        image_ratio_x = max(0.0, min(1.0, image_ratio_x))
        image_ratio_y = max(0.0, min(1.0, image_ratio_y))

        self._canvas.zoom_by(factor)
        new_horizontal = round(image_ratio_x * self._canvas.width() - viewport_position.x())
        new_vertical = round(image_ratio_y * self._canvas.height() - viewport_position.y())

        def restore_anchor() -> None:
            horizontal.setValue(new_horizontal)
            vertical.setValue(new_vertical)

        restore_anchor()
        QTimer.singleShot(0, restore_anchor)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API name
        if watched is self._filename and event.type() in {
            QEvent.Type.FocusIn, QEvent.Type.FocusOut,
        }:
            enabled = event.type() == QEvent.Type.FocusOut
            for shortcut in self._letter_shortcuts:
                shortcut.setEnabled(enabled)
        if (
            watched is self._image_scroll.viewport()
            and event.type() == QEvent.Type.Wheel
            and event.modifiers() & Qt.KeyboardModifier.ControlModifier
        ):
            self._zoom_at(
                1.2 if event.angleDelta().y() > 0 else 1 / 1.2,
                event.position(),
            )
            event.accept()
            return True
        return super().eventFilter(watched, event)


