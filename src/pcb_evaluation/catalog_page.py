"""Register datasets and browse or edit their LabelMe documents."""

from copy import deepcopy
from pathlib import Path

from PIL import Image
from PySide6.QtCore import QEvent, QSignalBlocker, QStringListModel, Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QCompleter, QDialog, QDialogButtonBox, QFileDialog, QFrame, QHBoxLayout,
    QHeaderView, QLineEdit, QListView, QMenu, QMessageBox, QPlainTextEdit, QSplitter, QVBoxLayout, QWidget,
)

from labelme_ui.file_info import FileInfoView

from .annotation_canvas import AnnotationCanvas, AnnotationViewport
from .annotation_models import LabelMeDocument
from .dataset_catalog import Dataset, scan_labelme
from .dataset_stats_page import ISSUE_NAMES
from .file_io import file_version, read_json, write_json
from .grid import IMAGE_SUFFIXES
from .ok_samples import recycle_file
from .pinyin_rename import apply_pinyin_rename, prepare_pinyin_rename
from .pinyin_rename_dialog import PinyinRenameDialog, show_pinyin_result
from .qt_widgets import button, fill_table, image_shortcuts, label, table
from .training_export import source_file
from .xanylabeling import annotation_document, paired_image
from .workbench_widgets import DatasetPicker, WorkbenchTask, add_processing_threads, choose_dataset


class ImageFileList(QStringListModel):
    def __init__(self, owner):
        super().__init__(owner)
        self.valid_rows = set()

    def set_samples(self, samples):
        self.valid_rows = {row for row, sample in enumerate(samples) if sample.shapes is not None and not sample.ambiguous}
        self.setStringList([sample.image for sample in samples])

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if role == Qt.ItemDataRole.ForegroundRole and index.row() in self.valid_rows:
            return QColor("#18794e")
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            path = super().data(index, Qt.ItemDataRole.DisplayRole)
            return path.rsplit("/", 1)[-1] if path and role == Qt.ItemDataRole.DisplayRole else path
        return super().data(index, role)


class CategoryPicker(QComboBox):
    def __init__(self):
        super().__init__()
        self.setMaxVisibleItems(10)
        view = QListView()
        view.setUniformItemSizes(True)
        view.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setView(view)

    def showPopup(self):
        super().showPopup()
        # Qt resets the view's scrollbar policy when opening the popup.
        self.view().setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

    def wheelEvent(self, event):
        event.ignore()


class AnnotationLabelDialog(QDialog):
    def __init__(self, parent, title, prompt, labels, default=""):
        super().__init__(parent)
        self.setWindowTitle(title)
        layout = QVBoxLayout(self)
        self.combo = QComboBox()
        self.combo.setEditable(True)
        self.combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo.setMinimumContentsLength(26)
        self.combo.addItems(labels)
        self.combo.setCurrentIndex(-1)
        self.combo.setEditText(default)
        editor = self.combo.lineEdit()
        editor.setPlaceholderText("搜索已有标签或输入新标签")
        editor.setToolTip("只有一个匹配标签时，按 Tab 补全。")
        completer = self.combo.completer()
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        completer.popup().setObjectName("comboCompletions")
        for widget in (self.combo, editor, completer.popup()):
            widget.installEventFilter(self)

        caption = label(prompt, "fieldLabel")
        caption.setBuddy(self.combo)
        layout.addWidget(caption)
        layout.addWidget(self.combo)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        confirm = buttons.button(QDialogButtonBox.StandardButton.Ok)
        confirm.setEnabled(bool(default.strip()))
        self.combo.editTextChanged.connect(lambda text: confirm.setEnabled(bool(text.strip())))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        editor.setFocus()
        editor.selectAll()

    def eventFilter(self, watched, event):
        if (event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Tab
                and event.modifiers() == Qt.KeyboardModifier.NoModifier):
            completer = self.combo.completer()
            popup = completer.popup()
            popup_open = popup.isVisible()
            # The combo box may preview the highlighted suggestion in the editor.
            typed = completer.completionPrefix() if popup_open else self.combo.currentText()
            if typed.strip():
                completer.setCompletionPrefix(typed.strip())
                if completer.completionCount() == 1:
                    match = completer.completionModel().index(0, 0).data()
                    if match != typed:
                        popup.hide()
                        self.combo.setCurrentIndex(self.combo.findText(match))
                        self.combo.setEditText(match)
                        self.combo.setFocus()
                        self.combo.lineEdit().end(False)
                        return True
            if popup_open:
                popup.hide()
                self.combo.setEditText(typed)
                if watched is popup:
                    self.focusNextChild()
                    return True
        return super().eventFilter(watched, event)


class CatalogPage:
    def __init__(self, layout, controller, tasks, handoff):
        self.panel = layout.parentWidget()
        self.controller = controller
        self.handoff = handoff
        self.scan = None
        self.scan_key = None
        self.last_annotation_labels = {}
        self.visible = []
        self.document = None
        self.revision = None
        self.current = None
        self.review_key = None
        self.review_images = None
        self.review_complete = False
        self.annotation = None
        self.image_size = None
        self.image_path = self.image_revision = None
        self.body = QWidget()
        content = QVBoxLayout(self.body)
        content.setContentsMargins(0, 0, 0, 0)
        content.setSpacing(8)
        layout.addWidget(self.body, 1)
        controls = QHBoxLayout()
        self.picker = DatasetPicker(controller)
        self.picker.add_to_source_row(controls)
        controls.addWidget(button("导入数据", self.import_dataset, "primary"))
        controls.addWidget(button("更多选项设置", self.register))
        controls.addWidget(button("重新扫描", self.start_scan))
        self.remove_dataset_button = button("移除数据集", self.remove_dataset)
        self.remove_dataset_button.setEnabled(False)
        self.picker.currentIndexChanged.connect(self.update_remove_button)
        controller.changed.connect(self.update_remove_button)
        controls.addWidget(self.remove_dataset_button)
        content.addLayout(controls)

        filters = QHBoxLayout()
        self.search = QLineEdit(placeholderText="按文件名或相对路径筛选")
        self.category = CategoryPicker()
        self.category.setAccessibleName("按类别浏览")
        self.category.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.category.setMinimumContentsLength(12)
        self.issue_button = button("配对异常", self.show_issues)
        filters.addWidget(self.search, 2)
        filters.addWidget(self.category, 1)
        filters.addWidget(button("重置", self.reset_filters))
        filters.addWidget(self.issue_button)
        self.workers = add_processing_threads(filters, "catalog/scanThreads", caption="扫描线程")
        content.addLayout(filters)
        self.category.currentIndexChanged.connect(self.filter)
        self.search.textChanged.connect(self.filter)

        tools = QHBoxLayout()
        self.draw = button("新增矩形 (R)", self.set_drawing, "segmented")
        self.draw.setCheckable(True)
        self.draw.setToolTip("按 R 切换画框模式，在图片上拖动绘制矩形")
        self.rename = button("修改标签 (W)", lambda: self.rename_shape())
        self.rename.setToolTip("修改当前选中的一个或多个标注的标签名")
        self.remove = button("删除矩形 (Q)", self.remove_shape)
        self.remove.setToolTip("从当前标注中删除选中的矩形框")
        self.remove_json = button("删除 JSON (E)", self.recycle_annotation, "catalogDeleteJson")
        self.remove_json.setToolTip("将当前图片的标注 JSON 移入回收站")
        self.pinyin_rename = button("文件名转拼音", self.preview_pinyin_rename)
        self.pinyin_rename.setToolTip("预览当前图片或整个数据集的文件名、标注 JSON 和 imagePath 改名")
        self.confirm_button = button("确认当前标注", self.confirm)
        self.confirm_button.hide()
        for control in (self.draw, self.rename, self.remove, self.remove_json, self.pinyin_rename):
            tools.addWidget(control)
        tools.addStretch()
        boxes = QCheckBox("标注框")
        captions = QCheckBox("标签名")
        boxes.setAccessibleName("显示标注框")
        captions.setAccessibleName("显示标签名")
        boxes.setChecked(True)
        captions.setChecked(True)
        tools.addWidget(boxes)
        tools.addWidget(captions)
        tools.addWidget(self.confirm_button)
        content.addLayout(tools)

        split = QSplitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        listing = QSplitter(Qt.Orientation.Vertical)
        listing.setChildrenCollapsible(False)
        listing.setMinimumWidth(150)
        self.files = QListView()
        self.files.setObjectName("catalogFiles")
        self.files.setAccessibleName("图片文件列表")
        self.files.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.files.setUniformItemSizes(True)
        self.model = ImageFileList(self.files)
        self.files.setModel(self.model)
        self.files.selectionModel().currentChanged.connect(self.preview_image)
        file_panel = QWidget()
        file_layout = QVBoxLayout(file_panel)
        file_layout.setContentsMargins(0, 0, 0, 0)
        file_layout.setSpacing(5)
        file_header = QHBoxLayout()
        self.file_count = label("0 张", "fieldLabel")
        file_header.addWidget(self.file_count, 1)
        legend = label("绿色：有效JSON", "catalogValidLabel")
        file_header.addWidget(legend)
        file_layout.addLayout(file_header)
        file_layout.addWidget(self.files, 1)
        listing.addWidget(file_panel)
        info = QWidget()
        info_layout = QVBoxLayout(info)
        info_layout.setContentsMargins(0, 4, 0, 0)
        info_layout.addWidget(label("文件与标注信息", "fieldLabel"))
        info_layout.addWidget(label("Ctrl + 单击多选 · 右键批量编辑\n左键拖空白处或中键拖动平移", "muted", wrap=True))
        self.details = FileInfoView()
        self.details.setPlaceholderText("选择图片后显示文件与标注信息")
        self.details.setObjectName("catalogFileInfo")
        self.details.setAccessibleName("文件与标注信息")
        info_layout.addWidget(self.details, 1)
        listing.addWidget(info)
        listing.setSizes([320, 220])
        split.addWidget(listing)

        right = QFrame()
        right.setObjectName("catalogPreview")
        preview = QVBoxLayout(right)
        preview.setContentsMargins(8, 8, 8, 8)
        preview.setSpacing(8)
        paging = QHBoxLayout()
        paging.setSpacing(5)
        self.previous = button("← 上一张 (A)", lambda: self.move(-1))
        self.previous.setToolTip("上一张 (A)")
        self.next = button("下一张 (D) →", lambda: self.move(1))
        self.next.setToolTip("下一张 (D)")
        self.counter = label("0 / 0", "muted")
        self.counter.setAccessibleName("当前图片序号")
        paging.addWidget(self.previous)
        paging.addWidget(self.next)
        paging.addWidget(self.counter)
        paging.addStretch()
        fit = button("适应窗口", self.fit)
        zoom_out = button("−", lambda: self.viewport.zoom_at(0.8))
        zoom_in = button("+", lambda: self.viewport.zoom_at(1.25))
        zoom_out.setAccessibleName("缩小图片")
        zoom_in.setAccessibleName("放大图片")
        self.zoom_level = label("—", "muted")
        self.zoom_level.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.zoom_level.setMinimumWidth(40)
        self.zoom_level.setToolTip("Ctrl + 滚轮缩放")
        for control in (fit, zoom_out, zoom_in, self.zoom_level):
            paging.addWidget(control)
        preview.addLayout(paging)

        self.canvas = AnnotationCanvas()
        self.canvas.zoom_changed.connect(lambda percent: self.zoom_level.setText(f"{percent}%" if percent else "—"))
        self.canvas.rectangle_move_requested.connect(self.move_rectangle)
        self.canvas.rectangle_add_requested.connect(self.add_rectangle)
        self.canvas.selection_changed.connect(self.update_buttons)
        self.canvas.shape_label_clicked.connect(lambda index, _name: self.rename_shape(index))
        self.canvas.rectangle_context_menu_requested.connect(self.show_shape_actions)
        boxes.toggled.connect(self.canvas.set_shape_boxes_visible)
        captions.toggled.connect(self.canvas.set_labels_visible)
        self.viewport = AnnotationViewport(self.canvas)
        self.viewport.setObjectName("catalogViewport")
        preview.addWidget(self.viewport, 1)
        split.addWidget(right)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([200, 720])
        content.addWidget(split, 1)
        actions = tuple((key, self.body, control.click) for key, control in (
            ("R", self.draw), ("W", self.rename), ("Q", self.remove), ("Delete", self.remove), ("E", self.remove_json)
        ))
        self.shortcuts = image_shortcuts(
            self.body, self.move, text_input=self.search, actions=actions, suspend_in_text_fields=True,
            action_context=Qt.ShortcutContext.WidgetWithChildrenShortcut,
        )

        self.issue_dialog = QDialog(self.panel)
        self.issue_dialog.setWindowTitle("配对异常")
        self.issue_dialog.resize(860, 560)
        issue_layout = QVBoxLayout(self.issue_dialog)
        self.issues = table(("问题", "相关文件（相对路径）"))
        self.issues.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        issue_layout.addWidget(self.issues, 1)
        issue_layout.addWidget(label("异常详情", "fieldLabel"))
        self.issue_details = QPlainTextEdit(readOnly=True, placeholderText="选择上方异常查看详细信息")
        self.issue_details.setAccessibleName("异常详情")
        issue_layout.addWidget(self.issue_details, 1)
        self.issues.currentCellChanged.connect(lambda row, *_: self.show_issue_details(row))
        close_issues = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close_issues.rejected.connect(self.issue_dialog.reject)
        issue_layout.addWidget(close_issues)

        self.preprocess = button("预处理", lambda: self.open_next("preprocess"))
        self.statistics = button("统计与划分", lambda: self.open_next("stats"))
        self.job = WorkbenchTask(layout, "数据集扫描", tasks, controls=self.body,
                                 status_actions=(self.preprocess, self.statistics))
        if controller.catalog.load_error:
            self.job.status.setText(controller.catalog.load_error)
        self.picker.activated.connect(self.start_scan)
        self.picker.selection_removed.connect(self.start_scan)
        controller.dataset_scanned.connect(self.use_project_scan)
        self.update_buttons()

    def activate(self):
        dataset = self.picker.currentData()
        if dataset is not None and self.scan_key != dataset.key and self.job.pending is None:
            self.select(dataset, show_all=True)

    def select(self, dataset, *, show_all=False, review=False, review_images=None):
        self.review_key = dataset.key if review else None
        self.review_images = review_images if review else None
        self.picker.select(dataset)
        if show_all:
            self.clear_filters()
        self.start_scan()

    def open_next(self, target):
        dataset = self.picker.currentData()
        if dataset:
            self.handoff(dataset, target)

    def import_dataset(self):
        path = QFileDialog.getExistingDirectory(self.panel, "选择数据集根目录")
        if path:
            self.add_dataset(Dataset.from_paths(path))

    def register(self):
        dataset = choose_dataset(self.panel, title="设置：加载数据目录")
        if dataset is not None:
            self.add_dataset(dataset)

    def add_dataset(self, dataset):
        try:
            dataset.directories()
            self.controller.add(dataset)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self.panel, "加载失败", str(error))
            return
        self.select(dataset)

    def remove_dataset(self):
        dataset = self.picker.currentData()
        if dataset is None or dataset.key in self.controller.project_entries:
            return
        try:
            self.controller.remove(dataset)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self.panel, "移除数据集失败", str(error))
            return
        self.job.status.setText(f"已取消登记「{dataset.name}」")

    def update_remove_button(self):
        dataset = self.picker.currentData()
        in_project = dataset is not None and dataset.key in self.controller.project_entries
        self.remove_dataset_button.setEnabled(dataset is not None and not in_project)
        self.remove_dataset_button.setToolTip("项目数据集由项目登记提供" if in_project else "从工作台列表移除，保留原文件")

    def start_scan(self, *_signal, selected_image=None):
        dataset = self.picker.currentData()
        if dataset is None or self.review_key != dataset.key:
            self.review_key = self.review_images = None
        self.review_complete = False
        if not dataset:
            self.scan = None
            self.scan_key = None
            with QSignalBlocker(self.category), QSignalBlocker(self.search):
                self.category.clear()
                self.search.clear()
            self.issues.setRowCount(0)
            self.issue_button.setText("配对异常")
            self.job.progress.hide()
            self.job.status.setText(self.controller.catalog.load_error or "")
            self.filter()
            return
        if self.scan_key != dataset.key:
            self.scan = None
            self.filter()
        self.preprocess.setEnabled(False)
        self.statistics.setEnabled(False)
        self.job.start("正在扫描图片与 JSON…", scan_labelme,
                       lambda result: self.scanned_dataset(dataset, result, selected_image), dataset,
                       progress=self.job.progress.record, workers=self.workers.value(), show_counts=True)

    def scanned_dataset(self, dataset, result, selected_image=None):
        if self.picker.currentData() != dataset:
            self.start_scan()
            return
        self.scanned(result, resume_review=self.review_key is not None and selected_image is None,
                     selected_image=selected_image)

    def use_project_scan(self, dataset, result):
        selected = self.picker.currentData()
        if selected is not None and selected.key == dataset.key and self.job.pending is None:
            self.scanned(result, preserve_view=True)

    def scanned(self, result, *, resume_review=False, after_image=None, selected_image=None, preserve_view=False):
        self.scan = result
        dataset = self.picker.currentData()
        self.scan_key = dataset.key if dataset else None
        if self.review_key is not None:
            pending, status = self.review_progress()
            if resume_review and pending:
                selected_image = self.next_pending_image(pending, after_image)
        else:
            status = (f"{len(result.samples):,} 张图片 · {result.annotations:,} 个 JSON"
                      f" · {len(result.issues):,} 条配对异常")
        self.refresh_categories(selected_image, preserve_view=preserve_view)
        fill_table(self.issues, [(ISSUE_NAMES.get(row["type"], row["type"]), row["file"]) for row in result.issues])
        self.issue_button.setText(f"配对异常 ({len(result.issues):,})…")
        self.job.progress.hide()
        self.job.status.setText(status)

    def preview_pinyin_rename(self):
        dataset = self.picker.currentData()
        if dataset is None or self.scan is None:
            return
        current = self.current.image if self.current else None
        previous_status = self.job.status.text()
        self.job.start("正在检查拼音改名范围…", prepare_pinyin_rename,
                       lambda preview: self.confirm_pinyin_rename(dataset, preview, previous_status), dataset, current,
                       progress=self.job.progress.record, workers=self.workers.value(), show_counts=True)

    def confirm_pinyin_rename(self, dataset, preview, previous_status):
        self.job.progress.hide()
        self.job.status.setText(previous_status)
        if self.picker.currentData() != dataset:
            self.start_scan()
            return
        dialog = PinyinRenameDialog(self.panel, preview)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        log_dir = self.controller.catalog.path.parent / "rename-logs"
        self.job.start("正在应用拼音改名…", apply_pinyin_rename,
                       lambda result: self.pinyin_rename_finished(dataset, preview, result), dataset, dialog.rows, log_dir,
                       progress=self.job.progress.record, workers=self.workers.value(), show_counts=True)

    def pinyin_rename_finished(self, dataset, preview, result):
        rows, log, log_error = result
        selected = None
        if self.picker.currentData() == dataset:
            renamed = {row.source.image.relative_to(preview.root).as_posix(): row.image.relative_to(preview.root).as_posix()
                       for row in rows if not row.reason and row.image}
            if self.review_images is not None:
                self.review_images = {renamed.get(image, image) for image in self.review_images}
            current = self.current.image if self.current else None
            selected = renamed.get(current, current)
            if current in renamed and self.search.text().strip().casefold() not in selected.casefold():
                with QSignalBlocker(self.search):
                    self.search.clear()
        self.start_scan(selected_image=selected)
        show_pinyin_result(self.panel, rows, log, log_error)

    def review_progress(self):
        images = self.review_images
        total = len(images) if images is not None else len(self.scan.samples)
        confirmed = 0
        pending = []
        for sample in self.scan.samples:
            if (images is not None and sample.image not in images) or sample.ambiguous or sample.shapes is None:
                continue
            if sample.pending_review:
                pending.append(sample.image)
            else:
                confirmed += 1
        unavailable = total - confirmed - len(pending)
        self.review_complete = total > 0 and confirmed == total
        status = f"已确认 {confirmed:,} / {total:,} 张"
        if self.review_complete:
            return pending, f"本批次已全部确认 · {status}"
        status += f" · 待确认 {len(pending):,} 张"
        if unavailable:
            status += f" · {unavailable:,} 张缺少有效配对"
        return pending, status

    def next_pending_image(self, pending, after_image):
        if after_image is None:
            return pending[0]
        remaining = set(pending)
        after = next((index for index, sample in enumerate(self.scan.samples) if sample.image == after_image), -1)
        return next((sample.image for sample in self.scan.samples[after + 1:] if sample.image in remaining), pending[0])

    def refresh_categories(self, selected_image=None, *, preserve_view=False):
        index = self.category.currentData()
        categories = {shape["label"] for sample in self.scan.samples for shape in sample.shapes or []
                      if isinstance(shape, dict) and isinstance(shape.get("label"), str) and shape["label"].strip()}
        with QSignalBlocker(self.category):
            self.category.clear()
            for name, mode in (("全部图片", None), ("全部有效 JSON", 1), ("异常项图片", 4),
                               ("待确认标注", 2), ("缺少标注", 3)):
                self.category.addItem(name, mode)
            for name in sorted(categories, key=str.casefold):
                self.category.addItem(name, name)
            self.category.setCurrentIndex(max(0, self.category.findData(index)))
        self.filter(selected_image=selected_image, preserve_view=preserve_view)

    def filter(self, *_signal, selected_image=None, preserve_view=False):
        current = selected_image if selected_image is not None else (self.current.image if self.current else "")
        mode = self.category.currentData()
        query = self.search.text().strip().casefold()

        def matches(sample):
            if query not in sample.image.casefold():
                return False
            if isinstance(mode, str):
                return any(isinstance(shape, dict) and shape.get("label") == mode for shape in sample.shapes or [])
            return {1: sample.shapes is not None and not sample.ambiguous,
                    2: sample.pending_review,
                    3: sample.annotation is None and not sample.ambiguous,
                    4: bool(sample.pairing_issues) or sample.shapes == [],
                    }.get(mode, True)

        self.visible = [sample for sample in self.scan.samples if matches(sample)] if self.scan else []
        self.file_count.setText(f"{len(self.visible):,} 张")
        row = next((i for i, sample in enumerate(self.visible) if sample.image == current), 0)
        with QSignalBlocker(self.files.selectionModel()):
            self.model.set_samples(self.visible)
            index = self.model.index(row)
            self.files.setCurrentIndex(index)
        self.preview_image(index, preserve_view=preserve_view)

    def clear_filters(self):
        with QSignalBlocker(self.category), QSignalBlocker(self.search):
            self.category.setCurrentIndex(0)
            self.search.clear()

    def reset_filters(self):
        self.clear_filters()
        self.filter()

    def show_issues(self):
        if self.scan is None:
            return
        current_issues = self.current.pairing_issues if self.current else ()
        row = next((index for index, issue in enumerate(self.scan.issues) if issue in current_issues), 0)
        if self.scan.issues:
            self.issues.setCurrentCell(row, 0)
            self.issues.scrollToItem(self.issues.item(row, 0))
        self.show_issue_details(row)
        self.issue_dialog.exec()

    def show_issue_details(self, row):
        if self.scan is None or not 0 <= row < len(self.scan.issues):
            self.issue_details.clear()
            return
        issue = self.scan.issues[row]
        name = ISSUE_NAMES.get(issue["type"], issue["type"])
        lines = [name, f"相关路径：{self.scan.root / issue['file']}"]
        if issue["detail"]:
            lines.extend(("", issue["detail"]))
        self.issue_details.setPlainText("\n".join(lines))

    def move(self, offset):
        if self.visible:
            row = min(len(self.visible) - 1, max(0, self.files.currentIndex().row() + offset))
            self.files.setCurrentIndex(self.model.index(row))

    def fit(self):
        self.viewport.fit()

    def preview_image(self, index, *_signal, preserve_view=False):
        previous_image, previous_revision = self.image_path, self.image_revision
        self.current = self.visible[index.row()] if index.isValid() and index.row() < len(self.visible) else None
        self.set_drawing(False)
        self.document = self.annotation = self.revision = self.image_size = None
        self.image_path = self.image_revision = None
        self.counter.setText(f"{index.row() + 1 if self.current else 0} / {len(self.visible)}")
        self.details.clear()
        if self.current is None:
            self.canvas.clear()
            self.fit()
        else:
            preview_error = ""
            try:
                image = source_file(self.scan.root, self.current.image, IMAGE_SUFFIXES)
                self.image_path, self.image_revision = image, file_version(image)
                with Image.open(image) as frame:
                    self.image_size = frame.size
                if self.current.annotation:
                    path = source_file(self.scan.root, self.current.annotation, {".json"})
                    revision = file_version(path)
                    raw = read_json(path)
                    if not isinstance(raw, dict) or not paired_image(raw, [image.name]) or not isinstance(raw.get("shapes"), list):
                        raise ValueError("标注文档已变化，请重新扫描。")
                    self.annotation, self.document, self.revision = path, raw, revision
                elif not self.current.ambiguous:
                    dataset = self.picker.currentData()
                    if dataset:
                        _, image_root, annotation_root = dataset.directories()
                        path = (annotation_root / image.relative_to(image_root)).with_suffix(".json").resolve()
                        if not path.is_relative_to(annotation_root):
                            raise ValueError("标注路径超出标注目录。")
                        self.annotation = path
                    else:
                        self.annotation = image.with_suffix(".json")
                overlay = LabelMeDocument.from_shapes(self.document["shapes"]) if self.document else None
                if (preserve_view and self.canvas.has_image and image == previous_image
                        and self.image_revision == previous_revision):
                    self.canvas.set_document(overlay)
                else:
                    self.canvas.set_content(str(image), overlay)
                    self.fit()
            except (OSError, ValueError, RecursionError, Image.DecompressionBombError) as error:
                self.annotation = self.document = None
                self.canvas.clear()
                self.fit()
                preview_error = str(error)
            self.details.setPlainText(self.file_information(preview_error))
        self.update_buttons()

    def file_information(self, preview_error=""):
        sample = self.current
        root = self.scan.root
        image = self.image_path or root / sample.image
        annotation = root / sample.annotation if sample.annotation else "未配对"
        size = f"{self.image_size[0]} × {self.image_size[1]} 像素" if self.image_size else "未读取"
        shapes = self.document["shapes"] if self.document else []
        labels = dict.fromkeys(
            shape["label"] for shape in shapes
            if isinstance(shape, dict) and isinstance(shape.get("label"), str) and shape["label"].strip()
        )
        lines = [
            f"文件名：{image.name}",
            f"图片路径：{image}",
            f"JSON 路径：{annotation}",
            f"尺寸：{size}",
            f"类别：{'、'.join(labels) if labels else '—'}",
            f"异常项：{len(sample.pairing_issues) + bool(preview_error)}",
        ]
        for issue in sample.pairing_issues:
            name = ISSUE_NAMES.get(issue["type"], issue["type"])
            lines.append(f"  {name}")
            if issue["file"] != sample.image:
                lines.append(f"    相关路径：{root / issue['file']}")
            lines.extend(f"    {line}" for line in issue["detail"].splitlines())
        if preview_error:
            lines.append(f"  {preview_error}")
        if sample.pending_review:
            lines.append("状态：待人工确认")

        if self.document:
            lines.append(f"标注：{len(shapes)} 个")
            for index, shape in enumerate(shapes, 1):
                if not isinstance(shape, dict):
                    lines.append(f"{index}. 无效标注")
                    continue
                name = shape.get("label") or "未命名"
                kind = shape.get("shape_type") or "未知类型"
                points = shape.get("points")
                point_count = f"{len(points)} 点" if isinstance(points, list) else "无坐标"
                lines.append(f"{index}. {name} · {kind} · {point_count}")
            feedback = self.document.get("pcb_feedback")
            if isinstance(feedback, list) and feedback:
                lines.extend(("", *(item for item in feedback if isinstance(item, str))))
        else:
            lines.append("标注：未读取")
        return "\n".join(lines)

    def update_buttons(self):
        enabled = self.annotation is not None and self.current is not None and not self.current.ambiguous
        self.draw.setEnabled(enabled)
        indices = self.canvas.selected_shape_indices
        document_ready = enabled and self.document is not None
        self.rename.setEnabled(document_ready and bool(indices))
        self.remove.setEnabled(document_ready and bool(self.canvas.selected_rectangle_indices))
        self.remove_json.setEnabled(document_ready and self.revision is not None)
        self.pinyin_rename.setEnabled(bool(self.scan and self.scan.samples))
        reviewing = self.review_key is not None and self.current and (
            self.review_images is None or self.current.image in self.review_images
        )
        self.confirm_button.setText("确认并下一张" if reviewing else "确认当前标注")
        self.confirm_button.setVisible(document_ready and bool(self.document.get("pcb_preannotation_pending")))
        row = self.files.currentIndex().row()
        self.previous.setEnabled(row > 0)
        self.next.setEnabled(0 <= row < len(self.visible) - 1)
        self.issue_button.setEnabled(self.scan is not None)
        self.preprocess.setEnabled(self.scan is not None)
        self.statistics.setEnabled(self.scan is not None and (self.review_key is None or self.review_complete))

    def save(self, document, *, advance_review=False, clear_selection=False, assigned_label=None):
        if self.annotation is None or self.current.ambiguous:
            return
        try:
            self.verify_current_files()
            write_json(self.annotation, document, overwrite=self.revision is not None)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self.panel, "标注保存失败", str(error))
            return
        if assigned_label is not None and self.scan_key is not None:
            self.last_annotation_labels[self.scan_key] = assigned_label
        self.current.annotation = self.annotation.relative_to(self.scan.root).as_posix()
        self.current.shapes = document["shapes"]
        self.current.pending_review = bool(document.get("pcb_preannotation_pending"))
        category = self.category.currentData()
        if isinstance(category, str) and not any(isinstance(shape, dict) and shape.get("label") == category
                                                 for shape in self.current.shapes):
            with QSignalBlocker(self.category):
                self.category.setCurrentIndex(0)
        self.scan.issues[:] = [row for row in self.scan.issues if not (
            row["type"] == "missing_annotation" and row["file"] == self.current.image
        )]
        self.current.pairing_issues[:] = [row for row in self.current.pairing_issues
                                          if row["type"] != "missing_annotation"]
        if self.revision is None:
            self.scan.annotations += 1
        if clear_selection:
            self.canvas.clear_selection()
        if advance_review:
            self.clear_filters()
        self.scanned(self.scan, resume_review=advance_review, after_image=self.current.image, preserve_view=True)

    def verify_current_files(self):
        if self.revision is not None:
            path = source_file(self.scan.root, self.current.annotation, {".json"})
            if path != self.annotation or file_version(path) != self.revision:
                raise ValueError("标注已在其他程序中修改，请重新扫描。")
        if self.image_revision is None or file_version(self.image_path) != self.image_revision:
            raise ValueError("原图已发生变化，请重新扫描。")

    def choose_annotation_label(self, title, prompt, default=""):
        labels = [value for row in range(self.category.count())
                  if isinstance(value := self.category.itemData(row), str)]
        default = self.last_annotation_labels.get(self.scan_key, default)
        dialog = AnnotationLabelDialog(self.panel, title, prompt, labels, default)
        return dialog.combo.currentText().strip() if dialog.exec() == QDialog.DialogCode.Accepted else ""

    def rename_shape(self, index=None):
        indices = self.canvas.selected_shape_indices if index is None else (index,)
        if self.document is None or self.current.ambiguous or not indices:
            return
        labels = {str(self.document["shapes"][row].get("label", "")) for row in indices}
        default = next(iter(labels)) if len(labels) == 1 else ""
        title = "修改标签" if len(indices) == 1 else "批量修改标签"
        prompt = "标签名称" if len(indices) == 1 else f"将选中的 {len(indices)} 个标注改为同一个标签"
        name = self.choose_annotation_label(title, prompt, default)
        if not name or labels == {name}:
            return
        document = deepcopy(self.document)
        for row in indices:
            document["shapes"][row]["label"] = name
        self.save(document, assigned_label=name)

    def show_shape_actions(self, indices, position):
        if not self.rename.isEnabled():
            return
        menu = QMenu()
        rename_text = "修改标签 (W)" if len(indices) == 1 else f"批量修改标签（{len(indices)} 个）"
        rename_action = menu.addAction(rename_text)
        rectangles = self.canvas.selected_rectangle_indices
        delete_action = menu.addAction(f"删除矩形（{len(rectangles)} 个）") if rectangles else None
        chosen = menu.exec(position)
        if chosen is rename_action:
            self.rename_shape()
        elif chosen is not None and chosen is delete_action:
            self.remove_shape()

    def set_drawing(self, enabled):
        self.draw.setChecked(enabled)
        self.canvas.set_add_rectangle_mode(enabled)
        if enabled:
            self.canvas.setFocus()

    def add_rectangle(self, points):
        self.set_drawing(False)
        name = self.choose_annotation_label("新增矩形", "标签名称")
        if name:
            document = deepcopy(self.document) if self.document else annotation_document(
                Path(self.current.image).name, self.image_size, []
            )
            document["shapes"].append({"shape_type": "rectangle", "label": name, "points": points,
                                       "flags": {}, "group_id": None})
            self.save(document, assigned_label=name)

    def move_rectangle(self, index, points):
        if self.document is not None:
            document = deepcopy(self.document)
            document["shapes"][index]["points"] = points
            self.save(document)

    def remove_shape(self):
        if not self.remove.isEnabled():
            return
        indices = self.canvas.selected_rectangle_indices
        if QMessageBox.question(
            self.panel, "删除矩形", f"从当前标注中删除选中的 {len(indices)} 个矩形框？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return
        document = deepcopy(self.document)
        for index in reversed(indices):
            del document["shapes"][index]
        self.save(document, clear_selection=True)

    def recycle_annotation(self):
        if not self.remove_json.isEnabled() or QMessageBox.question(
            self.panel, "删除标注 JSON", f"将标注文件移入回收站？\n{self.current.annotation}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return
        try:
            self.verify_current_files()
            recycle_file(self.annotation)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self.panel, "标注回收失败", str(error))
            return
        self.scan.annotations -= 1
        self.current.annotation = self.current.shapes = self.current.origin = None
        self.current.pending_review = False
        issue = {"type": "missing_annotation", "file": self.current.image, "detail": ""}
        self.scan.issues.append(issue)
        self.current.pairing_issues.append(issue)
        self.scanned(self.scan, preserve_view=True)

    def confirm(self):
        if self.document and self.document.get("pcb_preannotation_pending"):
            document = deepcopy(self.document)
            document.pop("pcb_preannotation_pending")
            advance = self.review_key is not None and (
                self.review_images is None or self.current.image in self.review_images
            )
            self.save(document, advance_review=advance)

    def close(self):
        self.job.close()
