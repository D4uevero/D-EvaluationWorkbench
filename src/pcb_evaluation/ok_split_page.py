"""Split an independently chosen OK image folder into training, validation and test sets."""

from threading import Event, Lock

from PySide6.QtCore import QSettings, QTimer, Qt
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QDoubleSpinBox, QGridLayout, QHBoxLayout, QMessageBox, QVBoxLayout

from .augmentation_options import AugmentationOptions
from .dataset_splits import DATASET_SPLITS, DEFAULT_SPLIT_RATIOS, split_counts
from .ok_samples import SCAN_THREADS_KEY, export_split_directory, scan_ok_samples
from .qt_widgets import PathField, WorkProgress, button, card, label
from .tasks import TaskExecutor
from .workbench_widgets import add_processing_threads


SPLIT_LABELS = ("训练集", "验证集", "测试集")


class OkSplitPage:
    def __init__(self, layout, *, tasks=None):
        self.panel = layout.parentWidget()
        self.cancel = Event()
        self.executor = TaskExecutor("OK 样本比例导出", tasks, cancel=self.cancel.set,
                                     thread_name_prefix="ok-split")
        self.pending = None
        self.exporting = False
        self.total = None
        self.augmentation = None
        self.augment_splits = ("train",)
        self.progress_lock = Lock()
        self.latest = ("扫描", 0, None)
        self.settings = QSettings("PCB", "Model Evaluation")

        folders, folder_layout = card()
        paths = QHBoxLayout()
        self.images = PathField("输入图片目录", "选择 OK 样本所在的目录")
        self.labels = PathField("标签目录（可选）", "填写后只导出缺标签或空标签的图片")
        self.destination = PathField("导出位置", "选择存放划分结果的目录")
        paths.addWidget(self.images, 1)
        paths.addWidget(self.labels, 1)
        folder_layout.addLayout(paths)
        folder_layout.addWidget(self.destination)
        layout.addWidget(folders)

        ratios, ratio_layout = card()
        fields = QGridLayout()
        ratio_layout.addLayout(fields)
        for column, title in enumerate(("数据集", "比例", "预计张数")):
            fields.addWidget(label(title, "fieldLabel"), 0, column)
        self.ratio_inputs = []
        self.estimates = []
        for row, (name, ratio) in enumerate(zip(SPLIT_LABELS, DEFAULT_SPLIT_RATIOS), start=1):
            title = label(name)
            control = QDoubleSpinBox()
            control.setAccessibleName(f"{name}比例")
            control.setRange(0, 100)
            control.setDecimals(2)
            control.setValue(ratio)
            title.setBuddy(control)
            estimate = label()
            fields.addWidget(title, row, 0)
            fields.addWidget(control, row, 1)
            fields.addWidget(estimate, row, 2)
            self.ratio_inputs.append(control)
            self.estimates.append(estimate)
        ratio_layout.addWidget(label("可填 80 / 10 / 10、8 / 1 / 1 或小数。", "muted"))
        augmentation_row = QHBoxLayout()
        self.augmentation_button = button("增强设置…", self.configure_augmentation)
        self.augmentation_summary = label("", "muted", wrap=True)
        augmentation_row.addWidget(self.augmentation_button)
        augmentation_row.addWidget(self.augmentation_summary, 1)
        ratio_layout.addLayout(augmentation_row)
        layout.addWidget(ratios)

        actions = QHBoxLayout()
        self.workers = add_processing_threads(actions, "okSplit/processingThreads", settings=self.settings,
                                              fallback_key=SCAN_THREADS_KEY)
        self.scan_button = button("扫描并预览", self.start_scan)
        self.export_button = button("按比例导出", self.start_export, "primary")
        actions.addWidget(self.scan_button)
        actions.addWidget(self.export_button)
        actions.addStretch()
        layout.addLayout(actions)
        self.status = label("", "muted", wrap=True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.status)
        self.progress = WorkProgress("比例导出进度")
        layout.addWidget(self.progress)
        layout.addStretch()

        for field in (self.images, self.labels):
            field.input.textChanged.connect(self.reset_preview)
        self.destination.input.textChanged.connect(self.update_actions)
        for control in self.ratio_inputs:
            control.valueChanged.connect(self.update_actions)
        self.timer = QTimer(self.panel, interval=100)
        self.timer.timeout.connect(self.poll)
        self.update_actions()

    def ratios(self):
        return tuple(round(field.value() * 100) for field in self.ratio_inputs)

    def configure_augmentation(self):
        dialog = QDialog(self.panel)
        dialog.setWindowTitle("比例导出 · 增强设置")
        dialog.resize(630, 345)
        layout = QVBoxLayout(dialog)
        options = AugmentationOptions(self.augmentation, self.augment_splits)
        layout.addWidget(options)
        error = label("", "muted", wrap=True)
        layout.addWidget(error)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("应用")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        layout.addWidget(buttons)

        def apply():
            try:
                self.augmentation, splits = options.settings()
            except ValueError as problem:
                error.setText(str(problem))
                return
            if splits:
                self.augment_splits = splits
            self.update_actions()
            dialog.accept()

        options.changed.connect(error.clear)
        buttons.accepted.connect(apply)
        buttons.rejected.connect(dialog.reject)
        dialog.exec()
        dialog.deleteLater()

    def reset_preview(self):
        self.total = None
        self.progress.hide()
        self.status.clear()
        self.update_actions()

    def update_actions(self):
        ready = self.pending is None and bool(self.images.input.text().strip())
        ratios = self.ratios()
        self.scan_button.setEnabled(ready)
        self.export_button.setEnabled(ready and any(ratios) and bool(self.destination.input.text().strip()))
        self.augmentation_summary.setText("增强已关闭" if self.augmentation is None else
                                          f"{'、'.join(self.augment_splits)} 每张新增 {self.augmentation.outputs_per_image} 张")
        counts = split_counts(self.total, ratios) if self.total is not None and any(ratios) else (None,) * 3
        for split, caption, count in zip(DATASET_SPLITS, self.estimates, counts):
            text = "—" if count is None else f"{count:,} 张"
            if count is not None and self.augmentation is not None and split in self.augment_splits:
                text = f"原图 {count:,} + 增强 {count * self.augmentation.outputs_per_image:,} 张"
            caption.setText(text)

    def start_scan(self):
        if self.scan_button.isEnabled():
            self.start(False)

    def start_export(self):
        if self.export_button.isEnabled():
            self.start(True)

    def start(self, exporting):
        self.exporting = exporting
        images = self.images.input.text().strip()
        labels = self.labels.input.text().strip() or None
        workers = self.workers.value()
        self.record("扫描", 0, None)
        if exporting:
            self.pending = self.executor.submit(
                export_split_directory, images, labels, self.destination.input.text().strip(), self.ratios(),
                self.cancel, workers=workers, progress=self.scanning, copying=self.copying,
                augmentation=self.augmentation, augment_splits=self.augment_splits,
            )
        else:
            self.pending = self.executor.submit(scan_ok_samples, images, labels, self.cancel,
                                                workers=workers, progress=self.scanning)
        self.set_inputs_enabled(False)
        self.update_actions()
        self.progress.begin()
        self.status.setText("正在扫描图片…")
        self.timer.start()

    def set_inputs_enabled(self, enabled):
        for widget in (self.images, self.labels, self.destination, self.workers, self.augmentation_button, *self.ratio_inputs):
            widget.setEnabled(enabled)

    def scanning(self, checked, total):
        self.record("扫描", checked, total)

    def copying(self, checked, total):
        self.record("导出", checked, total)

    def record(self, phase, checked, total):
        with self.progress_lock:
            self.latest = (phase, checked, total)

    def poll(self):
        if not self.pending.done():
            with self.progress_lock:
                phase, checked, total = self.latest
            self.progress.record(checked, total)
            self.progress.refresh()
            if total is None:
                self.status.setText(f"正在查找图片，已找到 {checked:,} 张")
            else:
                verb = "已检查" if phase == "扫描" else "已处理"
                self.status.setText(f"{phase} · {verb} {checked:,} / {total:,} 张")
            return

        future, self.pending = self.pending, None
        self.timer.stop()
        self.set_inputs_enabled(True)
        try:
            result = future.result()
        except (OSError, ValueError, RuntimeError) as error:
            self.progress.hide()
            self.total = None
            self.update_actions()
            self.status.setText(f"{'导出' if self.exporting else '扫描'}失败：{error}")
            return
        self.progress.complete()
        scan = result.scan if self.exporting else result
        self.total = len(scan.samples)
        self.update_actions()
        if not self.exporting:
            self.status.setText(f"扫描完成 · 可划分 {self.total:,} / {scan.total:,} 张")
            return
        parts = []
        for name, title in zip(DATASET_SPLITS, SPLIT_LABELS):
            originals = result.splits[name]
            if result.augmented is None or name not in self.augment_splits:
                parts.append(f"{title} {originals:,} 张")
            else:
                parts.append(f"{title} 原图 {originals:,} + 增强 {result.augmented[name]:,} 张")
        counts = " · ".join(parts)
        summary = f"{counts}\n{result.output}" if result.output is not None else "没有可导出的 OK 样本。"
        if result.errors:
            summary += f"\n{len(result.errors):,} 个文件处理失败"
        self.status.setText(summary)
        if result.errors:
            warning = QMessageBox(QMessageBox.Icon.Warning, "比例导出结果", summary, parent=self.panel)
            warning.setDetailedText("\n".join(result.errors))
            warning.exec()

    def close(self):
        self.timer.stop()
        self.cancel.set()
        self.executor.shutdown(wait=False, cancel_futures=True)
