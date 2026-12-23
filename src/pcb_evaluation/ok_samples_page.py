"""Select, preview, export, and recycle unannotated training images."""

from threading import Event, Lock

from PIL.Image import DecompressionBombError
from PySide6.QtCore import QItemSelectionModel, QSettings, QSignalBlocker, QTimer, Qt
from PySide6.QtWidgets import (
    QAbstractItemView, QFileDialog, QHBoxLayout, QHeaderView, QMessageBox, QSpinBox, QSplitter,
    QVBoxLayout,
)

from .ok_samples import (
    DEFAULT_SCAN_WORKERS, MAX_SCAN_WORKERS, SCAN_THREADS_KEY, process_samples, scan_ok_samples,
)
from .preview import preview_frame
from .qt_widgets import ALIGN, ImagePreview, PathField, WorkProgress, button, card, fill_table, label, table
from .tasks import TaskExecutor


class OkSamplesPage:
    def __init__(self, layout, on_deleted, *, tasks=None):
        self.panel = layout.parentWidget()
        self.on_deleted = on_deleted
        self.cancel = Event()
        self.executor = TaskExecutor("OK 样本筛选或文件处理", tasks, cancel=self.cancel.set,
                                     thread_name_prefix="ok-samples")
        self.pending = None
        self.operation = ""
        self.scan = None
        self.progress_lock = Lock()
        self.latest_progress = ("扫描", 0, None)
        self.settings = QSettings("PCB", "Model Evaluation")

        folders, folder_layout = card()
        inputs = QHBoxLayout()
        self.images = PathField("图片目录", "选择 images 目录")
        self.labels = PathField("标签目录", "选择相对层级一致的 labels 目录")
        self.scan_button = button("查找 OK 样本", self.start_scan, "primary")
        self.threads = QSpinBox()
        self.threads.setAccessibleName("扫描线程")
        self.threads.setRange(1, MAX_SCAN_WORKERS)
        self.threads.setKeyboardTracking(False)
        self.threads.setValue(self.settings.value(SCAN_THREADS_KEY, DEFAULT_SCAN_WORKERS, type=int))
        self.threads.valueChanged.connect(lambda value: self.settings.setValue(SCAN_THREADS_KEY, value))
        thread_label = label("扫描线程", "fieldLabel")
        thread_label.setBuddy(self.threads)
        thread_field = QVBoxLayout()
        thread_field.setSpacing(4)
        thread_field.addWidget(thread_label)
        thread_field.addWidget(self.threads)
        inputs.addWidget(self.images, 1)
        inputs.addWidget(self.labels, 1)
        inputs.addLayout(thread_field)
        inputs.addWidget(self.scan_button, alignment=ALIGN.AlignBottom)
        folder_layout.addLayout(inputs)
        self.status = label("", "muted", wrap=True)
        folder_layout.addWidget(self.status)
        self.progress = WorkProgress("OK 样本进度")
        folder_layout.addWidget(self.progress)
        layout.addWidget(folders)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.list = table(("图片相对路径", "标签状态"))
        self.list.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list.setMinimumWidth(280)
        self.preview = ImagePreview()
        self.preview.setAccessibleName("OK 样本预览")
        splitter.addWidget(self.list)
        splitter.addWidget(self.preview)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        splitter.setChildrenCollapsible(False)
        layout.addWidget(splitter, 1)

        actions = QHBoxLayout()
        self.count = label("", "muted")
        self.select_all = button("全选", self.list.selectAll)
        self.export_button = button("导出所选…", self.export_selection)
        self.delete_button = button("删除所选…", self.delete_selection)
        actions.addWidget(self.count, 1)
        actions.addWidget(self.select_all)
        actions.addWidget(self.export_button)
        actions.addWidget(self.delete_button)
        layout.addLayout(actions)

        for control in (self.images.input, self.labels.input):
            control.textChanged.connect(self.clear_scan)
            control.returnPressed.connect(self.start_scan)
        self.list.itemSelectionChanged.connect(self.update_actions)
        self.list.currentCellChanged.connect(self.show_preview)
        self.timer = QTimer(self.panel, interval=100)
        self.timer.timeout.connect(self.finish)
        self.clear_scan()

    def clear_scan(self):
        self.progress.hide()
        self.status.setText("按相同相对路径和文件名匹配图片与 TXT 或 JSON 标签。")
        self.show_scan(None)

    def show_scan(self, scan):
        self.scan = scan
        samples = scan.samples if scan else ()
        with QSignalBlocker(self.list):
            fill_table(self.list, [(sample.image.path.as_posix(), "空标签" if sample.labels else "缺少标签")
                                   for sample in samples])
            self.list.clearSelection()
            self.list.setCurrentCell(-1, -1)
        if samples:
            self.list.setCurrentCell(0, 0, QItemSelectionModel.SelectionFlag.NoUpdate)
        else:
            self.preview.reset("没有 OK 样本" if scan else "扫描后预览 OK 样本")
        self.update_actions()

    def show_preview(self, row, _column, _previous_row, _previous_column):
        if self.scan is None or row < 0:
            return
        image = self.scan.samples[row].image
        try:
            frame, _ = preview_frame(self.scan.images / image.path, list(image.version[2:4]), retry="请重新扫描")
            self.preview.show_rgb_frame(frame)
        except (OSError, ValueError, DecompressionBombError):
            self.preview.reset("无法预览这张图片")

    def selected_samples(self):
        if self.scan is None or self.pending is not None:
            return ()
        return tuple(self.scan.samples[row.row()] for row in self.list.selectionModel().selectedRows())

    def update_actions(self):
        ready = self.pending is None
        selected = len(self.selected_samples())
        results = len(self.scan.samples) if self.scan else 0
        self.scan_button.setEnabled(ready and all(field.input.text().strip() for field in (self.images, self.labels)))
        self.select_all.setEnabled(ready and results > 0)
        self.export_button.setEnabled(selected > 0)
        self.delete_button.setEnabled(selected > 0)
        self.count.setText(f"已选 {selected:,} / {results:,} 张 OK 样本")

    def start(self, operation, task, *args, **kwargs):
        self.operation = operation
        self.record_progress(0, None)
        self.update_progress()
        self.progress.show()
        if operation != "扫描":
            kwargs["copying"] = self.record_processing
        self.pending = self.executor.submit(
            task, *args, cancel=self.cancel, workers=self.threads.value(), progress=self.record_progress, **kwargs,
        )
        for widget in (self.images, self.labels, self.threads, self.list):
            widget.setEnabled(False)
        self.update_actions()
        self.timer.start()

    def record_progress(self, checked, total):
        phase = "扫描" if self.operation == "扫描" else f"{self.operation}前校验"
        with self.progress_lock:
            self.latest_progress = (phase, checked, total)

    def record_processing(self, checked, total):
        with self.progress_lock:
            self.latest_progress = (self.operation, checked, total)

    def update_progress(self):
        with self.progress_lock:
            phase, checked, total = self.latest_progress
        self.progress.record(checked, total)
        self.progress.refresh()
        if total is None:
            self.status.setText(f"{phase} · 正在查找图片，已找到 {checked:,} 张")
        else:
            verb = "已处理" if phase in ("导出", "删除") else "已检查"
            self.status.setText(f"{phase} · {verb} {checked:,} / {total:,} 张图片")

    def start_scan(self):
        if not self.scan_button.isEnabled():
            return
        self.show_scan(None)
        self.start("扫描", scan_ok_samples, self.images.input.text().strip(), self.labels.input.text().strip())

    def export_selection(self):
        selection = self.selected_samples()
        if not selection:
            return
        destination = QFileDialog.getExistingDirectory(self.panel, "选择 OK 样本的导出位置", str(self.scan.images.parent))
        if destination:
            self.start("导出", process_samples, self.scan, selection, destination=destination)

    def delete_selection(self):
        selection = self.selected_samples()
        if not selection:
            return
        labels = sum(len(sample.labels) for sample in selection)
        answer = QMessageBox.question(
            self.panel, "删除 OK 样本",
            f"将选中的 {len(selection):,} 张图片和 {labels:,} 个配对空标签移入回收站？\n\n"
            f"图片目录：{self.scan.images}\n标签目录：{self.scan.labels}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.start("删除", process_samples, self.scan, selection)

    def finish(self):
        if not self.pending.done():
            self.update_progress()
            return
        future, self.pending = self.pending, None
        self.timer.stop()
        for widget in (self.images, self.labels, self.threads, self.list):
            widget.setEnabled(True)
        self.update_actions()
        try:
            result = future.result()
        except (OSError, ValueError, RuntimeError) as error:
            self.progress.hide()
            self.status.setText(f"{self.operation}失败：{error}")
            return
        self.progress.complete()
        if self.operation == "扫描":
            self.show_scan(result)
            empty = sum(bool(sample.labels) for sample in result.samples)
            missing = len(result.samples) - empty
            annotated = result.total - len(result.samples) - result.excluded
            self.status.setText(f"共 {result.total:,} 张 · 缺少标签 {missing:,} 张 · 空标签 {empty:,} 张"
                                f" · 有标注 {annotated:,} 张 · 异常跳过 {result.excluded:,} 张")
            return
        self.show_scan(result.scan)
        if self.operation == "删除":
            self.on_deleted({result.scan.images / image for image in result.completed})
        summary = f"已{self.operation} {len(result.completed):,} 张"
        if result.skipped:
            summary += f" · {result.skipped:,} 张图片或标签已变化"
        if result.errors:
            summary += f" · {len(result.errors):,} 个文件处理失败"
        if result.output is not None:
            summary += f"\n{result.output}"
        self.status.setText(summary)
        if result.errors:
            warning = QMessageBox(QMessageBox.Icon.Warning, f"{self.operation}结果", summary, parent=self.panel)
            warning.setDetailedText("\n".join(result.errors))
            warning.exec()

    def close(self):
        self.timer.stop()
        self.cancel.set()
        self.executor.shutdown(wait=False, cancel_futures=True)
