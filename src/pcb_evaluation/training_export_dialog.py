"""Configure and run a manifest-driven YOLO export in the desktop app."""

from collections import Counter
from concurrent.futures import CancelledError
import csv
from threading import Event

from PySide6.QtCore import QSettings, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFrame, QGridLayout, QHBoxLayout, QListWidget,
    QListWidgetItem, QScrollArea, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from .augmented_split import AugmentedSplit, DEFECT_COVERAGE, SAMPLE_MANIFEST
from .augmentation_options import AugmentationOptions, number_field
from .dataset_splits import DATASET_SPLITS
from .progress import DEFAULT_DATA_WORKERS, MAX_DATA_WORKERS
from .qt_widgets import PathField, WorkProgress, button, card, label
from .training_export import YoloExportPlan, YoloExportSettings, export_counts, export_planned_split, export_yolo
from .training_transforms import Augmentation
from .tasks import TaskExecutor


STEP_TITLES = {"augmentation": "增强", "labels": "标签分割（大类）"}
EXPORT_THREADS_KEY = "trainingExport/processingThreads"


class AugmentedSplitDialog(QDialog):
    def __init__(self, parent, augmentation=None, split=None):
        super().__init__(parent)
        split = split or AugmentedSplit()
        self.setWindowTitle("生成增强后随机划分清单")
        self.resize(720, 430)
        layout = QVBoxLayout(self)
        fields = QGridLayout()
        self.ratio_fields = []
        scale = 100 if max(split.ratios) > 100 else 1
        for column, (part, ratio) in enumerate(zip(DATASET_SPLITS, split.ratios)):
            title = f"{part} 比例"
            field = QDoubleSpinBox()
            field.setAccessibleName(title)
            field.setDecimals(2)
            field.setRange(0, 100)
            field.setValue(ratio / scale)
            caption = label(title, "fieldLabel")
            caption.setBuddy(field)
            fields.addWidget(caption, 0, column)
            fields.addWidget(field, 1, column)
            fields.setColumnStretch(column, 1)
            self.ratio_fields.append(field)
        self.split_seed = number_field(fields, "划分种子", len(DATASET_SPLITS), 0, 2_147_483_647, split.seed)
        layout.addLayout(fields)
        self.augmentation = AugmentationOptions(augmentation or Augmentation(), all_samples=True)
        layout.addWidget(self.augmentation)
        self.error = label("", "muted", wrap=True)
        layout.addWidget(self.error)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("生成清单")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def accept(self):
        try:
            ratios = tuple(round(field.value() * 100) for field in self.ratio_fields)
            split = AugmentedSplit(ratios, self.split_seed.value())
            augmentation, _ = self.augmentation.settings()
        except ValueError as error:
            self.error.setText(str(error))
            return
        self.options = augmentation, split
        super().accept()


class YoloExportOptions(QWidget):
    changed = Signal()

    def __init__(self, *, incremental=False, compact=False):
        super().__init__()
        self.planned = False
        preferences = QSettings("PCB", "Model Evaluation")
        self.setObjectName("page")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.thread_controls = QWidget()
        threads = QHBoxLayout(self.thread_controls)
        threads.setContentsMargins(0, 0, 0, 0)
        caption = label("处理线程", "fieldLabel")
        self.export_threads = QSpinBox()
        self.export_threads.setRange(1, MAX_DATA_WORKERS)
        self.export_threads.setValue(preferences.value(EXPORT_THREADS_KEY, DEFAULT_DATA_WORKERS, type=int))
        self.export_threads.setMaximumWidth(110)
        self.export_threads.setToolTip("并行读取图片和标注、生成增强图、写出数据的线程数")
        self.export_threads.valueChanged.connect(lambda value: preferences.setValue(EXPORT_THREADS_KEY, value))
        caption.setBuddy(self.export_threads)
        threads.addWidget(caption)
        threads.addWidget(self.export_threads)
        layout.addWidget(self.thread_controls, alignment=Qt.AlignmentFlag.AlignLeft)

        steps = QWidget()
        controls = QVBoxLayout(steps)
        controls.setContentsMargins(12, 12, 12, 12)
        self.reuse_export = QCheckBox("基于已有导出补做增强")
        self.reuse_export.setVisible(not incremental)
        self.previous_export = PathField("已有 YOLO 导出目录", "选择包含 split_manifest.csv 和 result_manifest.json 的目录")
        controls.addWidget(self.reuse_export)
        controls.addWidget(self.previous_export)
        controls.addLayout(self.step_order())
        controls.addStretch()
        self.configuration = QTabWidget()
        self.configuration.addTab(self.augmentation_options(compact), "增强设置")
        self.configuration.addTab(self.scroll_panel(self.intermediate_options()), "中间结果")
        self.configuration.addTab(self.scroll_panel(steps), "处理顺序")
        layout.addWidget(self.configuration, 1)

        if incremental:
            self.augmentation.enabled_checkbox.setChecked(False)
        self.augmentation.changed.connect(self.changed)
        self.previous_export.input.textChanged.connect(self.changed)
        self.reuse_export.toggled.connect(self.refresh_mode)
        self.augmentation.enabled_checkbox.toggled.connect(self.refresh_order)
        self.order.model().rowsMoved.connect(self.refresh_order)
        self.refresh_mode()

    def set_planned(self, planned):
        self.planned = planned
        self.configuration.setVisible(not planned)

    def previous_path(self):
        if not self.planned and self.reuse_export.isChecked():
            return self.previous_export.input.text().strip()
        return None

    def step_order(self):
        order_row = QHBoxLayout()
        order_caption = QVBoxLayout()
        order_caption.setSpacing(4)
        order_caption.addWidget(label("处理顺序", "fieldLabel"))
        order_caption.addWidget(label("拖拽换序", "muted"))
        order_caption.addStretch()
        self.order = QListWidget()
        self.order.setObjectName("exportStepOrder")
        self.order.setAccessibleName("处理顺序")
        self.order.setToolTip("按住步骤，拖到另一行上方或下方")
        self.order.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.order.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.order.setDragDropOverwriteMode(False)
        self.order.setDropIndicatorShown(True)
        self.order.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.order.setFixedHeight(64)
        for step in STEP_TITLES:
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, step)
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsDropEnabled)
            item.setSizeHint(QSize(0, 30))
            self.order.addItem(item)
        order_row.addLayout(order_caption)
        order_row.addWidget(self.order, 1)
        return order_row

    @staticmethod
    def scroll_panel(page):
        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(page)
        return scroll

    def augmentation_options(self, compact):
        page = QWidget()
        layout = QVBoxLayout(page)
        inset = 8 if compact else 12
        layout.setContentsMargins(inset, inset, inset, inset)
        layout.setSpacing(10)
        self.augmentation = AugmentationOptions(compact=compact)
        layout.addWidget(self.augmentation)
        layout.addStretch()
        return self.scroll_panel(page)

    def intermediate_options(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(12, 12, 12, 12)
        frame, options = card()
        layout.addWidget(frame)
        options.addWidget(label("保存阶段结果", "cardTitle"))
        self.save_augmentation = QCheckBox()
        self.save_labels = QCheckBox()
        self.snapshot_options = QVBoxLayout()
        options.addLayout(self.snapshot_options)
        for widget in (self.save_augmentation, self.save_labels):
            widget.toggled.connect(self.changed.emit)
        self.snapshot_hint = label("", "muted", wrap=True)
        options.addWidget(self.snapshot_hint)
        options.addWidget(label("后续步骤失败或取消时，已保存完成的阶段结果可单独打开。", "muted", wrap=True))
        layout.addStretch()
        return page

    def refresh_mode(self):
        reuse = self.reuse_export.isChecked()
        self.previous_export.setVisible(reuse)
        self.augmentation.set_validation_only(reuse)
        self.snapshot_hint.setText("每个选中的阶段会保存 val 图片和同名 LabelMe JSON。" if reuse else
                                   "每个选中的阶段会输出图片和同名 LabelMe JSON，按 train、val、test 存放。")
        self.refresh_order()

    def refresh_order(self):
        enabled = self.augmentation.augmentation_enabled()
        modes = QAbstractItemView.DragDropMode
        self.order.setDragDropMode(modes.InternalMove if enabled else modes.NoDragDrop)
        self.order.setFixedHeight(64 if enabled else 34)
        self.save_augmentation.setEnabled(enabled)
        checks = {"augmentation": self.save_augmentation, "labels": self.save_labels}
        for widget in checks.values():
            self.snapshot_options.removeWidget(widget)

        number = 0
        for row in range(self.order.count()):
            item = self.order.item(row)
            step = item.data(Qt.ItemDataRole.UserRole)
            skipped = step == "augmentation" and not enabled
            item.setHidden(skipped)
            if not skipped:
                number += 1
                item.setText(f"{number}. {STEP_TITLES[step]}")
                checks[step].setText(f"{number}. 保存{STEP_TITLES[step]}后的结果")
                self.snapshot_options.addWidget(checks[step])
        self.save_augmentation.setVisible(enabled)
        self.changed.emit()

    def settings(self):
        augmentation, splits = self.augmentation.settings()
        if augmentation is None:
            return YoloExportSettings(augmentation=None, augment_splits=(), labels_first=True,
                                      save_labels=self.save_labels.isChecked())
        labels_first = self.order.item(0).data(Qt.ItemDataRole.UserRole) == "labels"
        return YoloExportSettings(augmentation, splits, labels_first,
                                  save_augmentation=self.save_augmentation.isChecked(),
                                  save_labels=self.save_labels.isChecked())


class TrainingExportDialog(QDialog):
    def __init__(self, parent, manifest=None, *, incremental=False, current_plan=None, augmented_plan=None, tasks=None):
        super().__init__(parent)
        self.augmented_mode = augmented_plan is not None
        self.setWindowTitle("按增强划分清单导出 YOLO" if self.augmented_mode else
                            "导出新增 YOLO" if incremental else "按划分清单导出 YOLO")
        self.resize(820, 320 if self.augmented_mode else 700)
        self.setMinimumSize(690, 270 if self.augmented_mode else 470)
        self.cancel = Event()
        self.executor = TaskExecutor("训练集 YOLO 导出", tasks, cancel=self.cancel.set,
                                     thread_name_prefix="yolo-export")
        self.pending = None
        self.plan = augmented_plan if self.augmented_mode else current_plan
        self.manifest = None
        self.result = None
        self.phase = "准备导出"
        self.finished.connect(self.shutdown)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(12)
        self.inputs = QWidget()
        form = QVBoxLayout(self.inputs)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(12)
        paths = QHBoxLayout()
        self.destination = PathField("导出位置", "选择用于存放新 YOLO 数据集的目录")
        if current_plan is not None:
            paths.addWidget(label("使用当前划分清单", "fieldLabel"))
        elif not self.augmented_mode:
            self.manifest = PathField("划分清单 CSV", "选择已保存的划分清单", "CSV 清单 (*.csv)")
            self.manifest.setEnabled(not incremental)
            if manifest:
                self.manifest.input.setText(str(manifest))
            paths.addWidget(self.manifest, 1)
        paths.addWidget(self.destination, 1)
        form.addLayout(paths)
        self.options = YoloExportOptions(incremental=incremental)
        self.options.set_planned(self.augmented_mode)
        self.augmentation = self.options.augmentation
        form.addWidget(self.options, 1)
        layout.addWidget(self.inputs, 1)

        footer, footer_layout = card()
        footer_layout.setContentsMargins(14, 10, 14, 10)
        footer_layout.setSpacing(5)
        self.preview = label("", "fieldLabel", wrap=True)
        self.saved_preview = label("", "muted", wrap=True)
        self.status = label("", "muted", wrap=True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.progress = WorkProgress("YOLO 导出进度")
        for widget in (self.preview, self.saved_preview, self.status, self.progress):
            footer_layout.addWidget(widget)
        layout.addWidget(footer)

        actions = QHBoxLayout()
        self.open_output = button("打开结果目录", self.open_result)
        self.open_output.setEnabled(False)
        self.open_intermediate = button("打开中间结果", self.open_snapshots)
        self.open_intermediate.hide()
        self.close_button = button("关闭", self.reject)
        self.export_button = button("导出 YOLO", self.start_export, "primary")
        actions.addWidget(self.open_output)
        actions.addWidget(self.open_intermediate)
        actions.addStretch()
        actions.addWidget(self.close_button)
        actions.addWidget(self.export_button)
        layout.addLayout(actions)
        self.timer = QTimer(self, interval=100)
        self.timer.timeout.connect(self.poll)
        self.destination.input.textChanged.connect(self.update_preview)
        self.options.changed.connect(self.update_preview)
        if self.manifest is not None:
            self.manifest.input.textChanged.connect(self.reload_manifest)
            self.reload_manifest()
        else:
            self.update_preview()

    def reload_manifest(self):
        self.plan = None
        filename = self.manifest.input.text().strip()
        if filename:
            try:
                self.plan = YoloExportPlan.from_csv(filename)
            except (OSError, ValueError, csv.Error) as error:
                self.status.setText(f"无法读取清单：{error}")
            else:
                self.status.clear()
        else:
            self.status.setText("请选择已保存的划分清单。")
        self.update_preview()

    def update_preview(self):
        if self.augmented_mode:
            counts = Counter(row["split"] for row in self.plan.samples)
            summary = " · ".join(f"{part} {counts[part]:,} 张" for part in DATASET_SPLITS)
            self.preview.setText(f"按已生成的清单导出 · {summary}")
            ready = bool(self.destination.input.text().strip())
            self.export_button.setEnabled(ready and self.pending is None)
            return
        ready = False
        snapshots = []
        if self.plan is not None:
            try:
                settings = self.options.settings()
                counts = export_counts(self.plan, settings)
            except ValueError as error:
                self.preview.setText(str(error))
            else:
                reuse = self.options.reuse_export.isChecked()
                if reuse:
                    counts = {"val": counts["val"]}
                summary = " · ".join(f"{split} 原图 {count['originals']:,} + 增强 {count['augmented']:,}"
                                     for split, count in counts.items())
                ready = any(count["originals"] for count in counts.values())
                if reuse:
                    summary = f"{summary} · train、test 复制自已有导出" if ready else "清单中没有 val 原图。"
                    ready = ready and bool(self.options.previous_path())
                self.preview.setText(summary)
                originals = sum(count["originals"] for count in counts.values())
                total = originals + sum(count["augmented"] for count in counts.values())
                if settings.save_augmentation:
                    snapshots.append(f"增强后 {total:,} 张")
                if settings.save_labels:
                    item = f"提取大类后 {originals if settings.labels_first else total:,} 张"
                    snapshots.insert(0 if settings.labels_first else len(snapshots), item)
        else:
            self.preview.clear()
        self.saved_preview.setText("保存中间结果 · " + " · ".join(snapshots) if snapshots else "")
        self.saved_preview.setVisible(bool(snapshots))
        self.export_button.setEnabled(ready and self.pending is None and bool(self.destination.input.text().strip()))

    def start_export(self):
        if not self.export_button.isEnabled():
            return
        if self.manifest is not None:
            self.reload_manifest()  # Pick up changes made in a spreadsheet after the dialog opened.
            if not self.export_button.isEnabled():
                return
        self.result = None
        self.open_output.setEnabled(False)
        self.open_intermediate.hide()
        self.inputs.setEnabled(False)
        self.close_button.setText("取消导出")
        self.cancel.clear()
        self.progress.begin()
        self.phase = "准备导出"
        self.status.setText(self.phase)
        destination = self.destination.input.text().strip()
        options = dict(progress=self.progress.record, on_phase=self.record_phase, workers=self.options.export_threads.value())
        if self.augmented_mode:
            self.pending = self.executor.submit(export_planned_split, self.plan, destination, self.cancel, **options)
        else:
            previous = self.options.previous_path()
            self.pending = self.executor.submit(export_yolo, self.plan, destination, self.options.settings(), self.cancel,
                                                previous_export=previous, **options)
        self.update_preview()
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
        self.inputs.setEnabled(True)
        self.close_button.setEnabled(True)
        self.close_button.setText("关闭")
        self.update_preview()
        try:
            self.result = future.result()
        except (CancelledError, OSError, ValueError, RuntimeError) as error:
            self.progress.hide()
            self.result = getattr(error, "intermediate_output", None)
            status = "已取消导出。" if isinstance(error, CancelledError) else f"导出失败：{error}"
            if self.result is not None:
                status += f"\n已保留中间结果 · {self.result / 'intermediate'}"
            self.status.setText(status)
        else:
            self.progress.complete()
            status = f"已导出 {self.result / 'data.yaml'}"
            if self.augmented_mode:
                status += f"\n划分清单 {SAMPLE_MANIFEST} · 缺陷覆盖汇总 {DEFECT_COVERAGE}"
            self.status.setText(status)
        self.open_output.setEnabled(self.result is not None)
        self.open_intermediate.setVisible(self.result is not None and (self.result / "intermediate").is_dir())

    def open_result(self):
        if self.result is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.result)))

    def open_snapshots(self):
        if self.result is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.result / "intermediate")))

    def reject(self):
        if self.pending is not None:
            self.cancel.set()
            self.close_button.setEnabled(False)
            self.status.setText("正在取消导出…")
            return
        super().reject()

    def shutdown(self):
        self.timer.stop()
        self.cancel.set()
        self.executor.shutdown(wait=False, cancel_futures=True)
