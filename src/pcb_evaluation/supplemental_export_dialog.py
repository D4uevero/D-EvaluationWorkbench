"""Export the selected supplemental sample groups without an input split manifest."""

from collections import Counter
from pathlib import Path
from threading import Event

from PySide6.QtCore import QSettings, QTimer, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDoubleSpinBox, QGridLayout, QHBoxLayout, QScrollArea, QTabWidget, QVBoxLayout, QWidget,
)

from .augmentation_options import AugmentationOptions, number_field
from .dataset_splits import DATASET_SPLITS, DEFAULT_SPLIT_RATIOS
from .progress import DEFAULT_DATA_WORKERS, MAX_DATA_WORKERS
from .qt_widgets import PathField, WorkProgress, button, label
from .supplemental_data import ANNOTATED, OK
from .supplemental_export import EXPORT_NAMES, export_supplemental, supplemental_plans
from .training_export import YoloExportSettings, export_counts
from .training_export_dialog import EXPORT_THREADS_KEY
from .tasks import TaskExecutor


class SupplementalExportDialog(QDialog):
    def __init__(self, parent, source, samples, *, tasks=None):
        super().__init__(parent)
        self.source = source
        self.samples = samples
        self.counts = Counter(item.kind for item in samples)
        self.cancel = Event()
        self.executor = TaskExecutor("补充数据导出", tasks, cancel=self.cancel.set,
                                     thread_name_prefix="supplemental-export")
        self.pending = None
        self.phase = "准备导出"
        self.plans = {}
        self.results = {}
        self.setWindowTitle("补充数据 · 增强导出")
        self.resize(760, 650)

        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        self.tabs.addTab(self.setup_tab(), "样本、比例与位置")
        options = QScrollArea()
        options.setWidgetResizable(True)
        self.augmentation = AugmentationOptions()
        options.setWidget(self.augmentation)
        self.tabs.addTab(options, "增强设置")
        layout.addWidget(self.tabs, 1)

        self.preview = label("", "fieldLabel", wrap=True)
        self.status = label("", "muted", wrap=True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.progress = WorkProgress("补充数据导出进度")
        for widget in (self.preview, self.status, self.progress):
            layout.addWidget(widget)

        actions = QHBoxLayout()
        self.open_results = {}
        for kind, caption in ((ANNOTATED, "打开标注结果"), (OK, "打开 OK 结果")):
            control = button(caption, lambda _checked=False, group=kind: self.open_result(group))
            control.setEnabled(False)
            self.open_results[kind] = control
            actions.addWidget(control)
        actions.addStretch()
        self.close_button = button("关闭", self.reject)
        self.export_button = button("增强并导出 YOLO", self.start, "primary")
        actions.addWidget(self.close_button)
        actions.addWidget(self.export_button)
        layout.addLayout(actions)

        self.timer = QTimer(self, interval=100)
        self.timer.timeout.connect(self.poll)
        for field in self.destinations.values():
            field.input.textChanged.connect(self.update_preview)
        for field in self.selection.values():
            field.toggled.connect(self.update_preview)
        for field in self.ratio_inputs:
            field.valueChanged.connect(self.update_preview)
        self.augmentation.changed.connect(self.update_preview)
        self.finished.connect(self.shutdown)
        self.update_preview()

    def setup_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self.selection, self.destinations = {}, {}
        for kind in EXPORT_NAMES:
            caption = EXPORT_NAMES[kind]
            control = QCheckBox(f"导出{caption}（{self.counts[kind]:,} 张）")
            control.setEnabled(bool(self.counts[kind]))
            control.setChecked(bool(self.counts[kind]) and (kind == ANNOTATED or not self.counts[ANNOTATED]))
            field = PathField(f"{caption}导出位置", "选择存放该组 YOLO 数据集的目录")
            self.selection[kind], self.destinations[kind] = control, field
            layout.addWidget(control)
            layout.addWidget(field)

        layout.addWidget(label("划分比例", "fieldLabel"))
        ratios = QGridLayout()
        self.ratio_inputs = []
        for column, (split, default) in enumerate(zip(DATASET_SPLITS, DEFAULT_SPLIT_RATIOS)):
            control = QDoubleSpinBox()
            control.setAccessibleName(f"{split} 比例")
            control.setRange(0, 100)
            control.setDecimals(2)
            control.setValue(default)
            control.setKeyboardTracking(False)
            caption = label(split)
            caption.setBuddy(control)
            ratios.addWidget(caption, 0, column)
            ratios.addWidget(control, 1, column)
            self.ratio_inputs.append(control)
        layout.addLayout(ratios)
        layout.addWidget(label("同一原图的裁片使用相同的集合。OK 图片生成空 TXT。", "muted", wrap=True))
        preferences = QSettings("PCB", "Model Evaluation")
        threads = QGridLayout()
        self.workers = number_field(threads, "处理线程", 0, 1, MAX_DATA_WORKERS,
                                    preferences.value(EXPORT_THREADS_KEY, DEFAULT_DATA_WORKERS, type=int))
        layout.addLayout(threads)
        layout.addStretch()
        return page

    def settings(self):
        augmentation, splits = self.augmentation.settings()
        return YoloExportSettings(augmentation=augmentation, augment_splits=splits)

    def update_preview(self, *_signal):
        kinds = tuple(kind for kind, control in self.selection.items() if control.isChecked())
        for kind, field in self.destinations.items():
            field.setEnabled(kind in kinds)
        self.plans = {}
        self.export_button.setEnabled(False)
        if not kinds:
            self.preview.setText("请选择要导出的样本。")
            return
        ratios = tuple(round(field.value() * 100) for field in self.ratio_inputs)
        try:
            settings = self.settings()
            self.plans = supplemental_plans(self.source, self.samples, kinds, ratios)
        except ValueError as error:
            self.preview.setText(str(error))
            return
        summaries = []
        for kind, plan in self.plans.items():
            counts = export_counts(plan, settings)
            summary = " · ".join(f"{split} {value['originals']:,} 张" +
                                 (f" + {value['augmented']:,} 增强" if value['augmented'] else "")
                                 for split, value in counts.items())
            summaries.append(f"{EXPORT_NAMES[kind]}  {summary}")
        self.preview.setText("\n".join(summaries))
        self.export_button.setEnabled(self.pending is None and all(self.destinations[kind].input.text().strip()
                                                                   for kind in kinds))

    def start(self):
        if not self.export_button.isEnabled():
            return
        try:
            destinations = {kind: Path(self.destinations[kind].input.text().strip()).expanduser().resolve(strict=True)
                            for kind in self.plans}
            if any(not path.is_dir() for path in destinations.values()):
                raise ValueError("请选择现有的导出目录。")
            if len(set(destinations.values())) != len(destinations):
                raise ValueError("请为已标注图片和 OK 图片选择不同的导出位置。")
            settings = self.settings()
        except (OSError, ValueError) as error:
            self.status.setText(str(error))
            return
        self.results = {}
        for control in self.open_results.values():
            control.setEnabled(False)
        self.cancel.clear()
        self.tabs.setEnabled(False)
        self.export_button.setEnabled(False)
        self.close_button.setText("取消导出")
        self.phase = "准备导出"
        self.status.setText(self.phase)
        self.progress.begin()
        self.pending = self.executor.submit(export_supplemental, self.plans, destinations, settings, self.cancel,
                                            progress=self.progress.record, on_phase=self.record_phase,
                                            workers=self.workers.value())
        self.timer.start()

    def record_phase(self, phase):
        self.phase = phase
        self.progress.record(0, None)

    def poll(self):
        if not self.pending.done():
            self.progress.refresh()
            if not self.cancel.is_set():
                self.status.setText(self.phase)
            return
        future, self.pending = self.pending, None
        self.timer.stop()
        self.tabs.setEnabled(True)
        self.close_button.setEnabled(True)
        self.close_button.setText("关闭")
        self.update_preview()
        lines = []
        for result in future.result():
            caption = EXPORT_NAMES[result.kind]
            if result.output is not None:
                self.results[result.kind] = result.output
                self.open_results[result.kind].setEnabled(True)
            if result.error:
                lines.append(f"{caption} · {result.error}")
                if result.output is not None:
                    lines.append(f"保留的中间结果 · {result.output}")
            else:
                lines.append(f"{caption} · 已导出到 {result.output}")
        self.status.setText("\n".join(lines))
        self.progress.hide()

    def open_result(self, kind):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.results[kind])))

    def reject(self):
        if self.pending is not None:
            self.cancel.set()
            self.close_button.setEnabled(False)
            self.status.setText("正在取消导出…")
        else:
            super().reject()

    def shutdown(self):
        self.timer.stop()
        self.cancel.set()
        self.executor.shutdown(wait=False, cancel_futures=True)
