"""Crop collected OK boards into training-ready background images."""

from concurrent.futures import CancelledError
from threading import Event

from PySide6.QtCore import QSettings, QTimer, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QHBoxLayout, QMessageBox

from .ok_crop import crop_ok_directory
from .ok_samples import SCAN_THREADS_KEY
from .qt_widgets import PathField, WorkProgress, button, card, label
from .tasks import TaskExecutor
from .workbench_widgets import add_processing_threads


class OkCropPage:
    def __init__(self, layout, *, tasks=None):
        self.panel = layout.parentWidget()
        self.settings = QSettings("PCB", "Model Evaluation")
        self.cancel = Event()
        self.executor = TaskExecutor("OK 样本裁剪", tasks, cancel=self.cancel.set,
                                     thread_name_prefix="ok-crop")
        self.pending = None
        self.result = None
        self.phase = "扫描"
        self.collection_directory = ""

        frame, fields = card()
        self.images = PathField("已确认的 OK 图片目录", "选择收集 OK 样本时使用的输出目录")
        self.destination = PathField("裁片导出位置", "选择存放 OK 背景裁片的目录")
        fields.addWidget(self.images)
        fields.addWidget(self.destination)
        fields.addWidget(label("每张原图按 2 行 × 3 列切成六张，裁片平铺在输出目录根层。",
                               "muted", wrap=True))
        layout.addWidget(frame)

        actions = QHBoxLayout()
        self.workers = add_processing_threads(actions, "okCrop/processingThreads", settings=self.settings,
                                              fallback_key=SCAN_THREADS_KEY)
        self.start_button = button("开始裁剪", self.start, "primary")
        self.cancel_button = button("取消裁剪", self.stop)
        self.open_button = button("打开输出目录", self.open_output)
        self.errors_button = button("查看失败文件", self.show_errors)
        for widget in (self.start_button, self.cancel_button, self.open_button, self.errors_button):
            actions.addWidget(widget)
        actions.addStretch()
        layout.addLayout(actions)

        self.status = label("", "muted", wrap=True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.progress = WorkProgress("OK 背景图裁剪进度")
        layout.addWidget(self.status)
        layout.addWidget(self.progress)
        layout.addStretch()

        self.images.input.textChanged.connect(self.update_actions)
        self.destination.input.textChanged.connect(self.update_actions)
        self.timer = QTimer(self.panel, interval=100)
        self.timer.timeout.connect(self.poll)
        self.update_actions()

    def activate(self, collection_directory):
        current = self.images.input.text().strip()
        if self.pending is None and collection_directory and (not current or current == self.collection_directory):
            self.images.input.setText(collection_directory)
        self.collection_directory = collection_directory

    def update_actions(self):
        ready = self.pending is None
        self.images.setEnabled(ready)
        self.destination.setEnabled(ready)
        self.workers.setEnabled(ready)
        self.start_button.setEnabled(ready and bool(self.images.input.text().strip())
                                     and bool(self.destination.input.text().strip()))
        self.cancel_button.setEnabled(not ready and not self.cancel.is_set())
        self.open_button.setEnabled(ready and self.result is not None and self.result.output is not None)
        self.errors_button.setVisible(ready and self.result is not None and bool(self.result.errors))

    def start(self):
        if not self.start_button.isEnabled():
            return
        self.cancel.clear()
        self.result = None
        self.phase = "扫描"
        self.progress.begin()
        self.status.setText("正在扫描 OK 样本…")
        self.pending = self.executor.submit(crop_ok_directory, self.images.input.text().strip(),
                                            self.destination.input.text().strip(), self.cancel, workers=self.workers.value(),
                                            scanning=self.scanning, cropping=self.cropping)
        self.update_actions()
        self.timer.start()

    def scanning(self, checked, total):
        self.progress.record(checked, total)

    def cropping(self, checked, total):
        self.phase = "裁剪"
        self.progress.record(checked, total)

    def poll(self):
        if not self.pending.done():
            checked, total = self.progress.refresh()
            if not self.cancel.is_set():
                text = f"已找到 {checked:,} 张图" if total is None else f"{checked:,} / {total:,} 张原图"
                self.status.setText(f"{self.phase} · {text}")
            return
        future, self.pending = self.pending, None
        self.timer.stop()
        try:
            self.result = future.result()
        except CancelledError:
            self.progress.hide()
            self.status.setText("已取消裁剪。")
        except (OSError, ValueError, RuntimeError) as error:
            self.progress.hide()
            self.status.setText(f"裁剪失败：{error}")
        else:
            self.progress.complete()
            result = self.result
            text = f"扫描 {result.scanned:,} 张 · 可裁剪 {result.eligible:,} 张 · 已导出 {result.tiles:,} 张裁片"
            if result.errors:
                text += f" · {len(result.errors):,} 张原图处理失败"
            if result.output is not None:
                text += f"\n{result.output}"
            self.status.setText(text)
        self.update_actions()

    def open_output(self):
        if self.result is not None and self.result.output is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.result.output)))

    def show_errors(self):
        if self.result is None or not self.result.errors:
            return
        message = QMessageBox(QMessageBox.Icon.Warning, "裁剪失败文件", f"{len(self.result.errors):,} 张原图处理失败。",
                              parent=self.panel)
        message.setDetailedText("\n".join(self.result.errors))
        message.exec()

    def stop(self):
        self.cancel.set()
        self.status.setText("正在取消裁剪…")
        self.update_actions()

    def close(self):
        self.timer.stop()
        self.cancel.set()
        self.executor.shutdown(wait=False, cancel_futures=True)
