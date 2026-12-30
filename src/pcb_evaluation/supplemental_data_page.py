"""Pick missing training samples, crop them, and annotate each tile in the desktop app."""

from collections import Counter, deque
from concurrent.futures import CancelledError
from dataclasses import replace
from pathlib import Path
from threading import Event

from PySide6.QtCore import QObject, QItemSelectionModel, QSettings, QSignalBlocker, QTimer, Qt, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QCompleter, QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout,
    QHeaderView, QLineEdit, QMessageBox, QSizePolicy, QSplitter, QTabWidget, QVBoxLayout, QWidget,
)

from .file_io import file_version
from .preview import PREDICTION_COLORS, SELECTED_COLOR, preview_frame
from .qt_widgets import (
    EditableImagePreview, ImagePreview, PathField, TableReviewKeys, WorkProgress, button, fill_table,
    image_shortcuts, label, table,
)
from .supplemental_data import ANNOTATED, DATA_ERRORS, ERROR, OK, PENDING, SupplementalBatch, checked_label, scan_source
from .supplemental_export_dialog import SupplementalExportDialog
from .training_export import CLASS_IDS
from .training_transforms import Rectangle, coarse_label, valid_rectangle
from .tasks import TaskExecutor
from .workbench_widgets import add_processing_threads


SOURCE_KEY = "supplementalData/source"
DIRECTORY_KEY = "supplementalData/directImageDirectory"
LABELS_KEY = "supplementalData/annotationLabels"
SAMPLE_FOLDERS = {PENDING: "待标注样本", OK: "OK 样本"}
TILE_STATUS = {PENDING: "未处理", ANNOTATED: "已标注", OK: "已确认 OK", ERROR: "异常"}
QUEUE_NAMES = {PENDING: "待标注", OK: "OK 样本"}
CLASS_NAMES = {"banmian": "板面", "guanchuan": "贯穿", "hanmian": "焊面"}


class AnnotationLabelPicker(QWidget):
    def __init__(self, labels=()):
        super().__init__()
        self.labels = set()
        self.major = QComboBox()
        self.major.setAccessibleName("YOLO 大类")
        self.major.setToolTip("选择新细类对应的 YOLO 大类。")
        for key in CLASS_IDS:
            self.major.addItem(CLASS_NAMES[key], key)

        self.name = QComboBox()
        self.name.setEditable(True)
        self.name.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.name.setMinimumWidth(140)
        self.name.setAccessibleName("标注名称")
        self.name.setToolTip("输入新细类或从下拉框选择已有标签。也可输入完整标签，例如 banmian;cahua。")
        self.name.lineEdit().setPlaceholderText("输入或选择标注名称")
        completer = self.name.completer()
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        completer.popup().setObjectName("comboCompletions")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.major)
        layout.addWidget(self.name, 1)
        self.add_labels(CLASS_IDS)
        self.add_labels(labels)
        self.name.editTextChanged.connect(self.sync_major)
        self.major.currentIndexChanged.connect(self.change_major)

    def add_labels(self, labels):
        new = set(labels) - self.labels
        self.name.addItems(sorted(new, key=str.casefold))
        self.labels.update(new)
        return bool(new)

    def set_label(self, value):
        self.name.setEditText(value)

    def sync_major(self, value):
        index = self.major.findData(coarse_label(value.replace("；", ";", 1)))
        if index >= 0:
            with QSignalBlocker(self.major):
                self.major.setCurrentIndex(index)

    def change_major(self, _index):
        value = self.name.currentText().replace("；", ";", 1)
        old, separator, detail = value.partition(";")
        if old.strip() in CLASS_IDS:
            self.set_label(f"{self.major.currentData()}{separator}{detail}")

    def value(self):
        value = self.name.currentText().strip().replace("；", ";", 1)
        if value and ";" not in value and value not in CLASS_IDS:
            value = f"{self.major.currentData()};{value}"
        return checked_label(value)


class SupplementalDataPage(QObject):
    work_finished = Signal()

    def __init__(self, layout, storage, *, tasks=None):
        super().__init__(layout.parentWidget())
        self.panel = layout.parentWidget()
        self.storage = storage
        self.settings = QSettings("PCB", "Model Evaluation")
        self.tasks = tasks
        self.cancel = Event()
        self.executor = TaskExecutor("补充数据处理", tasks, cancel=self.cancel.set,
                                     thread_name_prefix="supplemental-data")
        self.pending = None
        self.batch = None
        self.images = ()
        self.queued = {}
        self.tiles = {}
        self.visible_boards = ()
        self.board_rows = {}
        self.visible_tiles = ()
        self.current = None
        self.annotation = None
        self.draw_mode = None
        self.box_clipboard = None
        self.undo_history = deque(maxlen=10)
        self.failures = ()
        self.errors_title = ""
        self.activated = False

        self.tabs = QTabWidget()
        self.tabs.addTab(self.board_tab(), "原图选样")
        self.tabs.addTab(self.tile_tab(), "裁片标注")
        layout.addWidget(self.tabs, 1)

        actions = QHBoxLayout()
        self.summary = label("", "fieldLabel", wrap=True)
        self.crop_kind = QComboBox()
        self.crop_kind.setAccessibleName("裁剪队列")
        self.crop_kind.setToolTip("选择要裁剪为 2×3 裁片的原图队列。")
        for kind, name in QUEUE_NAMES.items():
            self.crop_kind.addItem(name, kind)
        self.crop_button = button("2×3 裁剪", self.start_crop)
        self.export_button = button("增强导出…", self.open_export, "primary")
        actions.addWidget(self.summary, 1)
        actions.addWidget(self.crop_kind)
        self.workers = add_processing_threads(actions, "supplementalData/processingThreads", settings=self.settings)
        self.workers.setToolTip("直接加载图片或裁剪原图时使用的线程数")
        actions.addWidget(self.crop_button)
        actions.addWidget(self.export_button)
        layout.addLayout(actions)

        status_row = QHBoxLayout()
        self.status = label("", "muted", wrap=True)
        self.cancel_button = button("取消", self.stop)
        self.errors_button = button("查看裁剪失败", self.show_failures)
        status_row.addWidget(self.status, 1)
        status_row.addWidget(self.errors_button)
        status_row.addWidget(self.cancel_button)
        layout.addLayout(status_row)
        self.progress = WorkProgress("补充数据处理进度")
        layout.addWidget(self.progress)
        self.timer = QTimer(self.panel, interval=100)
        self.timer.timeout.connect(self.poll)
        self.work_finished.connect(self.poll, Qt.ConnectionType.QueuedConnection)
        self.source.path_selected.connect(self.load_source)
        self.source.input.returnPressed.connect(self.load_source)
        self.source.input.textChanged.connect(self.update_actions)
        for field in self.sample_folders.values():
            field.input.textChanged.connect(self.update_actions)
        self.crop_kind.currentIndexChanged.connect(self.update_actions)
        self.status.setText("导入目录挑选原图，或在「裁片标注」中加载图片文件夹。")
        self.update_actions()

    def board_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        source_row = QHBoxLayout()
        self.source = PathField("待选样原图目录", "选择要做补样筛选和 2×3 裁剪的原图目录")
        self.source.input.setText(self.settings.value(SOURCE_KEY, "", type=str))
        self.load_button = button("导入目录", self.load_source, "primary")
        source_row.addWidget(self.source, 1)
        source_row.addWidget(self.load_button, alignment=Qt.AlignmentFlag.AlignBottom)
        layout.addLayout(source_row)
        destinations = QHBoxLayout()
        self.sample_folders = {}
        for kind, name in SAMPLE_FOLDERS.items():
            field = PathField(f"{name}保存位置", "原图放在所选目录，裁片平铺在「裁片」目录")
            self.sample_folders[kind] = field
            destinations.addWidget(field, 1)
        layout.addLayout(destinations)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        items = QVBoxLayout(left)
        items.setContentsMargins(0, 0, 0, 0)
        self.board_search = QLineEdit()
        self.board_search.setPlaceholderText("搜索原图相对路径")
        self.board_search.setAccessibleName("搜索原图")
        items.addWidget(self.board_search)
        self.board_list = table(("原图相对路径", "批次状态", "保存位置"))
        self.board_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.board_list.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        items.addWidget(self.board_list, 1)
        add_actions = QHBoxLayout()
        self.add_button = button("加入待标注（E）", lambda: self.add_boards(PENDING), "primary")
        self.add_ok_button = button("加入 OK 样本（Q）", lambda: self.add_boards(OK))
        self.add_ok_button.setToolTip("确认所选原图没有缺陷，裁出的六张图将自动标为 OK。")
        add_actions.addWidget(self.add_button)
        add_actions.addWidget(self.add_ok_button)
        items.addLayout(add_actions)
        splitter.addWidget(left)
        self.board_preview = ImagePreview()
        self.board_preview.setAccessibleName("原图预览")
        self.board_preview.reset("导入目录后预览原图")
        splitter.addWidget(self.board_preview)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        splitter.setChildrenCollapsible(False)
        layout.addWidget(splitter, 1)
        self.board_list.currentCellChanged.connect(self.preview_board)
        self.board_list.itemSelectionChanged.connect(self.update_actions)
        self.board_search.textChanged.connect(self.show_boards)
        self.board_keys = image_shortcuts(
            page, lambda step: self.move(self.board_list, step), self.board_search,
            (("E", self.add_button, self.add_button.click), ("Q", self.add_ok_button, self.add_ok_button.click)),
            suspend_in_text_fields=True,
        )
        self.board_table_keys = TableReviewKeys(
            self.board_list, {Qt.Key.Key_E: self.add_button.click, Qt.Key.Key_Q: self.add_ok_button.click},
            {}, lambda: False,
        )
        return page

    def tile_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        left = QWidget()
        items = QVBoxLayout(left)
        items.setContentsMargins(0, 0, 0, 0)
        self.directory_button = button("加载文件夹…", self.choose_image_directory, "primary")
        self.directory_button.setToolTip("Ctrl+U · 加载所选文件夹及其子目录中的图片。")
        items.addWidget(self.directory_button)
        self.tile_filter = QComboBox()
        self.tile_filter.setAccessibleName("标注状态筛选")
        self.tile_filter.addItem("全部图片", None)
        for status, caption in TILE_STATUS.items():
            self.tile_filter.addItem(caption, status)
        self.remove_direct_button = button("移出所选", self.remove_direct_selection)
        self.remove_direct_button.setToolTip("移出从文件夹加载的所选图片。重新加载文件夹可以恢复标注。")
        list_actions = QHBoxLayout()
        list_actions.addWidget(self.tile_filter, 1)
        list_actions.addWidget(self.remove_direct_button)
        items.addLayout(list_actions)
        self.tile_list = table(("原图 / 裁片", "状态"))
        self.tile_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tile_list.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        items.addWidget(self.tile_list, 1)
        file_actions = QHBoxLayout()
        self.open_crops = button("打开图片目录", self.open_crop_directory)
        self.refresh_button = button("刷新标注", self.refresh_tiles)
        file_actions.addWidget(self.open_crops)
        file_actions.addWidget(self.refresh_button)
        items.addLayout(file_actions)
        splitter.addWidget(left)

        right = QWidget()
        editor = QVBoxLayout(right)
        editor.setContentsMargins(0, 0, 0, 0)
        self.tile_info = label("", "fieldLabel", wrap=True)
        editor.addWidget(self.tile_info)
        self.tile_preview = EditableImagePreview()
        self.tile_preview.setAccessibleName("裁片标注画布")
        self.tile_preview.setToolTip("选中框后拖动内部移动，拖动边或角调整大小。")
        self.tile_preview.reset("选择图片开始标注")
        editor.addWidget(self.tile_preview, 1)
        tools = QHBoxLayout()
        self.label_picker = AnnotationLabelPicker(self.settings.value(LABELS_KEY, [], type=list))
        self.draw_button = button("画框", lambda: self.start_draw("add"))
        self.redraw_button = button("重画", lambda: self.start_draw("redraw"))
        self.rename_button = button("改类别", self.rename_box)
        self.delete_button = button("删框", self.delete_box)
        self.draw_button.setToolTip("R / Ctrl+R · 画矩形框")
        self.redraw_button.setToolTip("重画选中的矩形框")
        self.rename_button.setToolTip("Ctrl+E · 打开选中框的类别编辑")
        self.delete_button.setToolTip("Delete · 删除选中框")
        tools.addWidget(self.label_picker, 1)
        for control in (self.draw_button, self.redraw_button, self.rename_button, self.delete_button):
            tools.addWidget(control)
        editor.addLayout(tools)
        self.box_list = table(("类别", "坐标 x1, y1, x2, y2"))
        self.box_list.setMaximumHeight(100)
        editor.addWidget(self.box_list)
        confirmation = QHBoxLayout()
        confirmation.addWidget(button("上一张 (A)", lambda: self.move(self.tile_list, -1)))
        next_image = button("下一张 (D)", lambda: self.move(self.tile_list, 1))
        next_image.setToolTip("可直接翻图，略过未处理的图片。")
        confirmation.addWidget(next_image)
        confirmation.addStretch()
        self.ok_button = button("确认 OK", self.confirm_ok)
        self.ok_button.setToolTip("将无框图片确认为 OK 样本，导出 YOLO 时生成空 TXT。")
        confirmation.addWidget(self.ok_button)
        editor.addLayout(confirmation)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        splitter.setChildrenCollapsible(False)
        layout.addWidget(splitter, 1)

        self.tile_filter.currentIndexChanged.connect(self.show_tiles)
        self.tile_list.currentCellChanged.connect(self.preview_tile)
        self.tile_list.itemSelectionChanged.connect(self.update_actions)
        self.box_list.currentCellChanged.connect(self.box_selected)
        self.tile_preview.box_drawn.connect(self.receive_box)
        self.tile_preview.box_edited.connect(self.edit_box_coordinates)
        self.tile_preview.box_clicked.connect(self.select_box)
        self.tile_preview.point_clicked.connect(self.pick_box)
        self.tile_keys = image_shortcuts(page, lambda step: self.move(self.tile_list, step),
                                         self.label_picker.name.lineEdit(), suspend_in_text_fields=True)
        self.bind_annotation_shortcuts(page)
        return page

    def bind_annotation_shortcuts(self, page):
        bindings = (
            (("R", "Ctrl+R"), lambda: self.start_draw("add")),
            (("Ctrl+J",), self.edit_boxes),
            (("Escape",), self.stop_draw),
            (("Ctrl+E",), self.edit_label),
            (("Delete",), self.delete_box),
            (("Ctrl+Z",), self.undo_box_edit),
            (("Ctrl+C",), self.copy_box),
            (("Ctrl+V",), lambda: self.insert_box(self.box_clipboard)),
            (("Ctrl+D",), self.duplicate_box),
            (("Ctrl+S",), self.save_current_annotation),
            (("Ctrl+U",), self.choose_image_directory),
            (("Ctrl+Shift+A",), lambda: self.move_unconfirmed(-1)),
            (("Ctrl+Shift+D",), lambda: self.move_unconfirmed(1)),
            (("Ctrl++", "Ctrl+="), lambda: self.tile_preview.zoom_by(1.22)),
            (("Ctrl+-",), lambda: self.tile_preview.zoom_by(1 / 1.22)),
            (("Ctrl+0",), self.tile_preview.zoom_original),
            (("Ctrl+F",), self.tile_preview.fit_image),
            (("Ctrl+Shift+F",), self.tile_preview.fit_width),
        )
        for keys, action in bindings:
            for key in keys:
                shortcut = QShortcut(QKeySequence(key), page)
                shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
                shortcut.setAutoRepeat(False)
                shortcut.activated.connect(action)
                self.tile_keys.append(shortcut)

    def activate(self):
        if not self.activated:
            self.activated = True
            if self.source.input.text().strip() or SupplementalBatch(self.storage, None).direct_root.is_dir():
                self.load_source()

    def load_source(self):
        if self.pending is not None:
            return
        directory = self.source.input.text().strip()
        if directory:
            self.start_work("导入原图", scan_source, self.source_loaded, directory, self.storage,
                            progress=self.progress.record)
        else:
            batch = SupplementalBatch(self.storage, None)

            def load_standalone(cancel):
                return batch, (), {}, batch.tiles(cancel)

            self.start_work("打开独立标注", load_standalone, self.source_loaded)

    def source_loaded(self, result):
        self.batch, self.images, queued, tiles = result
        self.queued = queued
        self.tiles = {tile.image: tile for tile in tiles}
        self.failures = ()
        directory = str(self.batch.source) if self.batch.source is not None else ""
        self.source.input.setText(directory)
        self.settings.setValue(SOURCE_KEY, directory)
        for kind, field in self.sample_folders.items():
            saved = self.settings.value(f"supplementalData/queueDestination/{kind}", "", type=str)
            field.input.setText(saved or str(self.batch.root / SAMPLE_FOLDERS[kind]))
        self.show_boards()
        self.show_tiles()
        if self.batch.source is None:
            self.tabs.setCurrentIndex(1)
            self.status.setText("请选择待标注的图片文件夹。")
        else:
            self.tabs.setCurrentIndex(0)
            self.status.setText(f"已导入 {len(self.images):,} 张原图，可多选加入待标注或 OK 样本队列。")

    def choose_image_directory(self):
        start = self.settings.value(DIRECTORY_KEY, self.source.input.text().strip(), type=str)
        directory = QFileDialog.getExistingDirectory(self.panel, "选择图片文件夹", start)
        if directory:
            self.settings.setValue(DIRECTORY_KEY, directory)
            self.load_image_directory(directory)

    def load_image_directory(self, directory):
        if self.pending is not None or not directory:
            return
        if self.batch is None:
            self.batch = SupplementalBatch(self.storage, None)
        batch = self.batch
        workers = self.workers.value()

        def load(cancel):
            loaded, failures = batch.import_directory(directory, cancel, progress=self.progress.record, workers=workers)
            return loaded, failures, batch.tiles(cancel)

        self.start_work("加载标注图片", load, self.images_loaded)

    def images_loaded(self, result):
        loaded, self.failures, tiles = result
        self.errors_title = "图片加载与标注同步异常"
        self.tiles = {tile.image: tile for tile in tiles}
        self.tabs.setCurrentIndex(1)
        with QSignalBlocker(self.tile_filter):
            self.tile_filter.setCurrentIndex(0)
        self.show_tiles(preferred=loaded[0] if loaded else None)
        message = f"已加载 {len(loaded):,} 张图片。"
        if self.failures:
            message += f" 有 {len(self.failures):,} 项需要检查。"
        elif not loaded:
            message = "所选文件夹中没有支持的图片。"
        self.status.setText(message)

    def start_work(self, operation, task, finished, *args, **options):
        self.operation, self.finished = operation, finished
        self.cancel.clear()
        self.progress.begin()
        self.status.setText(f"正在{operation}…")
        self.pending = self.executor.submit(task, *args, cancel=self.cancel, **options)
        self.update_actions()
        self.timer.start()
        self.pending.add_done_callback(self.notify_work_finished)

    def notify_work_finished(self, future):
        if self.pending is future:
            self.work_finished.emit()

    @Slot()
    def poll(self):
        if self.pending is None:
            return
        if not self.pending.done():
            completed, total = self.progress.refresh()
            if total is not None and not self.cancel.is_set():
                self.status.setText(f"{self.operation} · {completed:,} / {total:,}")
            return
        future, self.pending = self.pending, None
        self.timer.stop()
        self.progress.hide()
        try:
            self.finished(future.result())
        except CancelledError:
            if self.operation in ("裁剪原图", "加载标注图片"):
                self.refresh_tiles()
            else:
                self.status.setText(f"已取消{self.operation}。")
        except DATA_ERRORS as error:
            if self.operation == "导入原图" and self.batch is not None:
                self.source.input.setText(str(self.batch.source) if self.batch.source else "")
            self.status.setText(f"{self.operation}失败：{error}")
        self.update_actions()

    def stop(self):
        self.cancel.set()
        self.status.setText(f"正在取消{self.operation}…")
        self.update_actions()

    def close(self):
        self.timer.stop()
        self.cancel.set()
        self.pending = None
        self.executor.shutdown(wait=False, cancel_futures=True)

    def selected_boards(self):
        return tuple(self.visible_boards[item.row()] for item in self.board_list.selectionModel().selectedRows())

    def show_boards(self, *_signal):
        selected = set(self.selected_boards())
        row = self.board_list.currentRow()
        current = self.visible_boards[row] if 0 <= row < len(self.visible_boards) else None
        complete = {tile.board for tile in self.tiles.values()}
        errors = {tile.board: tile.error for tile in self.tiles.values() if tile.status == ERROR}
        locations = self.batch.board_locations() if self.batch else {}
        query = self.board_search.text().strip().casefold()
        self.visible_boards = tuple(path for path in self.images if query in path.as_posix().casefold())
        self.board_rows = {path: row for row, path in enumerate(self.visible_boards)}
        with QSignalBlocker(self.board_list):
            fill_table(self.board_list, [(path.as_posix(), "裁片异常" if path in errors else "已裁剪" if path in complete
                                          else QUEUE_NAMES.get(self.queued.get(path), ""),
                                          str(locations[path][1] if path in complete else locations[path][0])
                                          if path in locations else "") for path in self.visible_boards])
            current_row = self.board_rows.get(current, 0)
            self.board_list.setCurrentCell(current_row if self.visible_boards else -1, 0)
            for index, path in enumerate(self.visible_boards):
                if path in errors:
                    self.board_list.item(index, 1).setToolTip(errors[path])
                if path in selected:
                    self.board_list.selectionModel().select(self.board_list.model().index(index, 0),
                                                            QItemSelectionModel.SelectionFlag.Select |
                                                            QItemSelectionModel.SelectionFlag.Rows)
        self.preview_board(self.board_list.currentRow())

    def preview_board(self, row, *_signal):
        if self.batch and 0 <= row < len(self.visible_boards):
            path = self.batch.source / self.visible_boards[row]
            try:
                frame, _ = preview_frame(path, file_version(path), retry="请重新导入目录")
                self.board_preview.show_rgb_frame(frame)
            except DATA_ERRORS as error:
                self.board_preview.reset("无法预览这张原图")
                self.status.setText(f"预览失败：{error}")
        else:
            self.board_preview.reset("选择原图以预览" if self.batch else "导入目录后预览原图")
        self.update_actions()

    def add_boards(self, kind):
        if self.pending is not None:
            return
        destination = self.sample_folders[kind].input.text().strip()
        batch, images = self.batch, self.selected_boards()
        if batch is None or not images or not destination:
            return
        self.failures = ()
        self.settings.setValue(f"supplementalData/queueDestination/{kind}", destination)
        self.start_work(f"保存{QUEUE_NAMES[kind]}", batch.add_boards,
                        lambda result: self.add_finished(kind, destination, result), images, kind=kind,
                        destination=destination, progress=self.progress.record, keep_partial=True)

    def add_finished(self, kind, destination, result):
        self.failures = result.failures
        self.errors_title = "图片保存失败"
        if result.saved or not result.cancelled:
            with QSignalBlocker(self.crop_kind):
                self.crop_kind.setCurrentIndex(self.crop_kind.findData(kind))
        for path, location in result.saved.items():
            self.queued[path] = kind
            row = self.board_rows.get(path)
            if row is not None:
                for column, text in ((1, QUEUE_NAMES[kind]), (2, str(location) if location is not None else "")):
                    item = self.board_list.item(row, column)
                    item.setText(text)
                    item.setToolTip(text)
        message = f"已保存 {result.count:,} 张{QUEUE_NAMES[kind]}原图 · {Path(destination)}"
        if result.cancelled:
            message = f"已取消保存。{message}"
        if self.failures:
            message += f"\n{len(self.failures):,} 张保存失败。"
        self.status.setText(message)

    def start_crop(self):
        batch, kind = self.batch, self.crop_kind.currentData()
        workers = self.workers.value()

        def crop(cancel):
            result = batch.crop_pending(cancel, kind=kind, progress=self.progress.record, workers=workers)
            return kind, result, batch.crop_queue(), batch.tiles(cancel)

        self.start_work("裁剪原图", crop, self.crop_finished)

    def crop_finished(self, result):
        kind, (count, self.failures), queued, tiles = result
        self.errors_title = "裁剪失败"
        self.reload_selection(queued, tiles)
        if count:
            self.tabs.setCurrentIndex(1)
        message = f"「{QUEUE_NAMES[kind]}」队列完成 {count:,} 张原图，共生成 {count * 6:,} 张裁片。"
        if self.failures:
            message += f" {len(self.failures):,} 张原图裁剪失败，可查看原因后重试。"
        self.status.setText(message)

    def show_failures(self):
        message = QMessageBox(QMessageBox.Icon.Warning, self.errors_title, f"{len(self.failures):,} 张图片处理失败。",
                              parent=self.panel)
        message.setDetailedText("\n".join(self.failures))
        message.exec()

    def open_crop_directory(self):
        folder = self.batch.annotation_path(self.current).parent if self.current else self.batch.crop_root
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def refresh_tiles(self):
        batch = self.batch

        def read_tiles(cancel):
            return batch.crop_queue(), batch.tiles(cancel)

        self.start_work("刷新裁片", read_tiles, self.refresh_finished)

    def refresh_finished(self, result):
        self.reload_selection(*result)
        self.status.setText("已重新读取裁片与标注文件。")

    def reload_selection(self, queued, tiles):
        self.queued = queued
        self.tiles = {tile.image: tile for tile in tiles}
        self.show_boards()
        self.show_tiles()

    def show_tiles(self, *_signal, preferred=None):
        self.remember_labels(name for tile in self.tiles.values() for name in tile.labels)
        status = self.tile_filter.currentData()
        if preferred is None and self.current is not None:
            preferred = self.current.image
        self.visible_tiles = tuple(path for path, tile in self.tiles.items() if status is None or tile.status == status)
        with QSignalBlocker(self.tile_list):
            fill_table(self.tile_list, [(self.tile_name(self.tiles[path]),
                                         self.tile_caption(self.tiles[path])) for path in self.visible_tiles])
            for index, path in enumerate(self.visible_tiles):
                if self.tiles[path].error:
                    self.tile_list.item(index, 1).setToolTip(self.tiles[path].error)
            row = self.visible_tiles.index(preferred) if preferred in self.visible_tiles else 0
            self.tile_list.clearSelection()
            self.tile_list.setCurrentCell(row if self.visible_tiles else -1, 0,
                                          QItemSelectionModel.SelectionFlag.ClearAndSelect |
                                          QItemSelectionModel.SelectionFlag.Rows)
        self.preview_tile(self.tile_list.currentRow())

    def selected_direct_images(self):
        paths = (self.visible_tiles[row.row()] for row in self.tile_list.selectionModel().selectedRows())
        return tuple(path for path in paths if self.tiles[path].board is None)

    def remove_direct_selection(self):
        selected = self.selected_direct_images()
        if self.pending is not None or not selected:
            return
        try:
            self.batch.remove_direct_images(selected)
        except DATA_ERRORS as error:
            self.status.setText(f"移出图片失败：{error}")
            return
        for image in selected:
            del self.tiles[image]
        self.show_tiles()
        self.status.setText(f"已从列表移出 {len(selected):,} 张图片。重新加载文件夹可恢复标注。")

    @staticmethod
    def tile_name(tile):
        if tile.board is None:
            return tile.image.name
        return f"{tile.board.as_posix()} / {tile.image.stem.rsplit('_', 1)[-1]}"

    @staticmethod
    def tile_caption(tile):
        status = TILE_STATUS[tile.status]
        return f"{status} · {tile.count} 框" if tile.count else status

    def preview_tile(self, row, *_signal):
        self.stop_draw()
        self.undo_history.clear()
        self.annotation = None
        self.current = self.tiles[self.visible_tiles[row]] if 0 <= row < len(self.visible_tiles) else None
        if self.current is None:
            self.tile_preview.reset("当前筛选下没有图片" if self.tiles else "选择图片开始标注")
        else:
            try:
                self.annotation = self.batch.read(self.current)
                path = self.batch.image_path(self.current)
                frame, _ = preview_frame(path, file_version(path), retry="请刷新标注")
                self.tile_preview.show_rgb_frame(frame, size=self.annotation.size)
                self.update_tile_record()
            except DATA_ERRORS as error:
                self.annotation = None
                self.current = replace(self.current, status=ERROR, count=0, error=self.current.error or str(error),
                                       labels=())
                self.tiles[self.current.image] = self.current
                item = self.tile_list.item(row, 1)
                item.setText(TILE_STATUS[ERROR])
                item.setToolTip(self.current.error)
                self.tile_preview.reset("无法加载图片或标注")
        self.show_boxes()

    def update_tile_record(self):
        self.current = replace(self.current, status=self.annotation.status, count=len(self.annotation.boxes), error="",
                               labels=self.annotation.labels)
        self.tiles[self.current.image] = self.current
        self.remember_labels(self.current.labels)
        item = self.tile_list.item(self.tile_list.currentRow(), 1)
        if item is not None:
            item.setText(self.tile_caption(self.current))

    def show_boxes(self, selected=-1):
        boxes = self.annotation.boxes if self.annotation else ()
        with QSignalBlocker(self.box_list):
            fill_table(self.box_list, [(box.label, ", ".join(f"{value:g}" for value in self.coordinates(box)))
                                       for box in boxes])
            self.box_list.setCurrentCell(selected, 0)
        self.update_overlays()
        if self.current is None:
            self.tile_info.clear()
            self.tile_info.setToolTip("")
        else:
            caption = f"{self.current.image.name}  ·  {self.tile_caption(self.current)}"
            if self.current.error:
                caption += f"  ·  {self.current.error}"
            self.tile_info.setText(caption)
            self.tile_info.setToolTip(str(self.batch.annotation_path(self.current)))
        self.update_actions()

    @staticmethod
    def coordinates(box):
        return box.left, box.top, box.right, box.bottom

    def update_overlays(self, pending=None):
        boxes = self.annotation.boxes if self.annotation else ()
        selected = self.box_list.currentRow()
        overlays = [(self.coordinates(box), box.label,
                     SELECTED_COLOR if index == selected else PREDICTION_COLORS[coarse_label(box.label)],
                     index == selected, False) for index, box in enumerate(boxes)]
        if pending is not None:
            overlays.append((pending, "待命名", SELECTED_COLOR, True, False))
        self.tile_preview.set_boxes(overlays)

    def box_selected(self, row, *_signal):
        if self.annotation and 0 <= row < len(self.annotation.boxes):
            self.stop_draw()
            self.label_picker.set_label(self.annotation.boxes[row].label)
        self.update_overlays()
        self.update_actions()

    def select_box(self, row):
        self.box_list.setCurrentCell(row, 0)

    def pick_box(self, point):
        if self.annotation:
            candidates = [(index, (box.right - box.left) * (box.bottom - box.top))
                          for index, box in enumerate(self.annotation.boxes)
                          if box.left <= point.x() <= box.right and box.top <= point.y() <= box.bottom]
            if candidates:
                self.select_box(min(candidates, key=lambda pair: pair[1])[0])

    def remember_labels(self, labels):
        if self.label_picker.add_labels(labels):
            self.settings.setValue(LABELS_KEY, sorted(self.label_picker.labels - CLASS_IDS.keys(), key=str.casefold))

    def entered_label(self):
        try:
            return self.label_picker.value()
        except ValueError as error:
            self.status.setText(str(error))
            self.label_picker.name.setFocus()
            return None

    def start_draw(self, mode):
        control = self.draw_button if mode == "add" else self.redraw_button
        if not control.isEnabled():
            return
        self.draw_mode = mode
        self.tile_preview.set_drawing(True)
        self.tile_preview.setFocus()
        if mode == "add":
            self.status.setText("拖出矩形框，松开鼠标后输入或选择标签。Esc 可取消画框。")
        else:
            self.status.setText("拖出新的矩形范围。Esc 可取消重画。")

    def stop_draw(self):
        self.draw_mode = None
        self.tile_preview.set_drawing(False)

    def edit_boxes(self):
        if self.annotation is not None:
            self.stop_draw()
            self.tile_preview.setFocus()
            self.status.setText("编辑模式 · 拖动选中框的内部可移动，拖动边或角可调整大小。")

    def receive_box(self, coordinates):
        mode = self.draw_mode
        self.stop_draw()
        if not self.annotation or self.pending is not None or mode is None:
            return
        boxes = list(self.annotation.boxes)
        if mode == "redraw":
            selected = self.box_list.currentRow()
            boxes[selected] = Rectangle(boxes[selected].label, *coordinates)
            self.save_boxes(boxes, selected=selected)
            return
        self.update_overlays(pending=coordinates)
        try:
            name = self.choose_label(self.label_picker.name.currentText(), title="命名新矩形框")
        finally:
            self.update_overlays()
        if name is None:
            self.status.setText("已取消新框。")
            return
        boxes.append(Rectangle(name, *coordinates))
        if self.save_boxes(boxes, selected=len(boxes) - 1):
            self.label_picker.set_label(name)

    def rename_box(self):
        if self.rename_button.isEnabled():
            name = self.entered_label()
            if name is None:
                return
            row = self.box_list.currentRow()
            boxes = list(self.annotation.boxes)
            boxes[row] = replace(boxes[row], label=name)
            if self.save_boxes(boxes, selected=row):
                self.label_picker.set_label(name)

    def edit_box_coordinates(self, index, coordinates):
        if self.pending is not None or self.annotation is None or not 0 <= index < len(self.annotation.boxes):
            return
        boxes = list(self.annotation.boxes)
        boxes[index] = Rectangle(boxes[index].label, *coordinates)
        self.save_boxes(boxes, selected=index)

    def choose_label(self, current, *, title="编辑标注名称"):
        dialog = QDialog(self.panel)
        dialog.setWindowTitle(title)
        dialog.resize(420, 120)
        layout = QVBoxLayout(dialog)
        picker = AnnotationLabelPicker(self.label_picker.labels)
        picker.major.setCurrentIndex(picker.major.findData(self.label_picker.major.currentData()))
        picker.set_label(current)
        layout.addWidget(picker)
        error_message = label("", "muted", wrap=True)
        error_message.hide()
        layout.addWidget(error_message)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("确定")
        buttons.button(QDialogButtonBox.StandardButton.Ok).setDefault(True)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        layout.addWidget(buttons)

        def accept_label():
            try:
                picker.value()
            except ValueError as error:
                error_message.setText(str(error))
                error_message.show()
                picker.name.setFocus()
            else:
                dialog.accept()

        buttons.accepted.connect(accept_label)
        buttons.rejected.connect(dialog.reject)
        picker.name.setFocus()
        picker.name.lineEdit().selectAll()
        try:
            return picker.value() if dialog.exec() == QDialog.DialogCode.Accepted else None
        finally:
            dialog.deleteLater()

    def edit_label(self):
        if not self.rename_button.isEnabled():
            return
        box = self.annotation.boxes[self.box_list.currentRow()]
        self.stop_draw()
        value = self.choose_label(box.label)
        if value is not None:
            self.label_picker.set_label(value)
            self.rename_box()

    def delete_box(self):
        if self.delete_button.isEnabled():
            row = self.box_list.currentRow()
            boxes = list(self.annotation.boxes)
            del boxes[row]
            self.save_boxes(boxes, selected=min(row, len(boxes) - 1))

    def copy_box(self):
        if self.rename_button.isEnabled():
            self.box_clipboard = self.annotation.boxes[self.box_list.currentRow()]
            self.status.setText("已复制选中的矩形框。")

    def insert_box(self, box):
        if box is None or not self.draw_button.isEnabled():
            return
        if not valid_rectangle(box, self.annotation.size):
            self.status.setText("矩形框超出当前图片范围，无法粘贴。")
            return
        boxes = self.annotation.boxes
        self.save_boxes((*boxes, box), selected=len(boxes))

    def duplicate_box(self):
        if not self.rename_button.isEnabled():
            return
        box = self.annotation.boxes[self.box_list.currentRow()]
        width, height = self.annotation.size
        dx = min(6, width - box.right) or -min(6, box.left)
        dy = min(6, height - box.bottom) or -min(6, box.top)
        self.insert_box(Rectangle(box.label, box.left + dx, box.top + dy, box.right + dx, box.bottom + dy))

    def save_boxes(self, boxes, *, status=None, selected=-1, record_undo=True):
        previous, previous_selection = self.annotation, self.box_list.currentRow()
        self.stop_draw()
        try:
            self.annotation = self.batch.save(self.current, self.annotation, boxes, status)
        except DATA_ERRORS as error:
            self.status.setText(f"保存失败：{error}")
            return False
        if record_undo and previous.boxes != self.annotation.boxes:
            self.undo_history.append((previous, previous_selection))
        self.update_tile_record()
        self.show_boxes(selected)
        if self.annotation.status == OK:
            self.status.setText("已确认 OK。导出 YOLO 时会写入空 TXT。")
        elif not self.annotation.boxes:
            self.status.setText("矩形框已清空 · 未处理。")
        elif self.current.board is None and self.current.source is None:
            self.status.setText("JSON 已保存到工作区。重新加载源文件夹即可将标注同步到图片旁。")
        else:
            self.status.setText(f"{self.current.image.name} · {TILE_STATUS[self.annotation.status]} · 同名 JSON 已写入图片旁。")
        return True

    def undo_box_edit(self):
        if self.draw_mode is not None or self.tile_preview.edit is not None:
            self.stop_draw()
        elif self.undo_history and self.annotation is not None:
            previous, selected = self.undo_history[-1]
            if self.save_boxes(previous.boxes, status=previous.status, selected=selected, record_undo=False):
                self.undo_history.pop()

    def save_current_annotation(self):
        if self.annotation is None:
            return
        if self.annotation.status == PENDING:
            self.status.setText("当前图片没有标注框，可直接翻到下一张。")
            return
        self.save_boxes(self.annotation.boxes, status=self.annotation.status, selected=self.box_list.currentRow())

    def confirm_ok(self):
        if not self.ok_button.isEnabled() or not self.save_boxes((), status=OK):
            return
        row = self.tile_list.currentRow()
        next_tile = next((path for path in self.visible_tiles[row + 1:] if self.tiles[path].status == PENDING), None)
        self.show_tiles(preferred=next_tile or self.current.image)

    @staticmethod
    def move(widget, step):
        row = widget.currentRow() + step
        if widget.isEnabled() and 0 <= row < widget.rowCount():
            widget.setCurrentCell(row, 0)

    def move_unconfirmed(self, step):
        stop = len(self.visible_tiles) if step > 0 else -1
        for row in range(self.tile_list.currentRow() + step, stop, step):
            if self.tiles[self.visible_tiles[row]].status == PENDING:
                self.tile_list.setCurrentCell(row, 0)
                break

    def open_export(self):
        batch = self.batch

        def prepare(cancel):
            return batch.export_samples(cancel=cancel)

        self.start_work("收集导出图片", prepare, self.export_ready)

    def export_ready(self, samples):
        if not samples:
            self.status.setText("当前没有可导出的图片。请先画框并命名，或确认 OK 样本。")
            return
        self.update_actions()
        self.status.setText(f"已收集 {len(samples):,} 张可导出的图片。")
        dialog = SupplementalExportDialog(self.panel, self.batch.crop_root, samples, tasks=self.tasks)
        dialog.exec()
        dialog.deleteLater()

    def update_actions(self, *_signal):
        ready = self.pending is None
        counts = Counter(tile.status for tile in self.tiles.values())
        queue_counts = Counter(self.queued.values())
        complete = {tile.board for tile in self.tiles.values()}
        editing = ready and self.annotation is not None
        selected = editing and 0 <= self.box_list.currentRow() < len(self.annotation.boxes)
        self.source.setEnabled(ready)
        self.tabs.setEnabled(ready)
        has_source = bool(self.source.input.text().strip())
        self.load_button.setText("导入目录" if has_source else "独立标注")
        self.load_button.setEnabled(ready)
        available = set(self.selected_boards()) - complete
        for kind, control in ((PENDING, self.add_button), (OK, self.add_ok_button)):
            field = self.sample_folders[kind]
            control.setEnabled(ready and bool(field.input.text().strip()) and any(
                self.queued.get(path) != kind for path in available))
        self.crop_kind.setEnabled(ready)
        self.workers.setEnabled(ready)
        self.crop_button.setEnabled(ready and bool(queue_counts[self.crop_kind.currentData()]))
        self.export_button.setEnabled(ready and bool(counts[ANNOTATED] or counts[OK]))
        self.remove_direct_button.setEnabled(ready and bool(self.selected_direct_images()))
        self.open_crops.setEnabled(ready and bool(self.tiles))
        self.refresh_button.setEnabled(ready and self.batch is not None)
        self.cancel_button.setVisible(not ready)
        self.cancel_button.setEnabled(not self.cancel.is_set())
        self.errors_button.setText(f"查看{self.errors_title}")
        self.errors_button.setVisible(ready and bool(self.failures))
        for control in (self.redraw_button, self.rename_button, self.delete_button):
            control.setEnabled(selected)
        self.label_picker.setEnabled(editing)
        self.draw_button.setEnabled(editing)
        self.ok_button.setEnabled(editing and not self.annotation.boxes)
        summary = (f"待裁原图  待标注 {queue_counts[PENDING]:,} · OK {queue_counts[OK]:,}\n"
                   f"裁片  已标注 {counts[ANNOTATED]:,} · OK {counts[OK]:,} · 未处理 {counts[PENDING]:,}")
        if counts[ERROR]:
            summary += f" · 异常 {counts[ERROR]:,}"
        self.summary.setText(summary)
