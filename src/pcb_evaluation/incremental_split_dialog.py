"""Review and export an incremental batch from the training split page."""

from concurrent.futures import CancelledError
import csv
from pathlib import Path
from threading import Event

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QFileDialog, QHBoxLayout, QMessageBox, QTabWidget, QVBoxLayout, QWidget,
)

from .dataset_stats_page import ISSUE_NAMES
from .incremental_split import plan_incremental_split, save_incremental_manifests
from .qt_widgets import PathField, WorkProgress, button, fill_table, label, table
from .training_export_dialog import TrainingExportDialog
from .training_split import ASSIGNMENTS, EXCLUDED
from .tasks import TaskExecutor
from .workbench_widgets import DatasetSourceField


ISSUE_TITLES = {
    **ISSUE_NAMES,
    "existing_image": "重复图片，已略过",
    "baseline_image_unavailable": "旧图片无法读取，未核对内容",
}


class IncrementalSplitDialog(QDialog):
    def __init__(self, parent, baseline, workers, *, random_seed=None, tasks=None, catalog=None, dataset=None):
        super().__init__(parent)
        self.setWindowTitle("新增数据划分")
        self.resize(1000, 680)
        self.workers = workers
        self.random_seed = random_seed
        self.tasks = tasks
        self.cancel = Event()
        self.executor = TaskExecutor("新增数据划分", tasks, cancel=self.cancel.set,
                                     thread_name_prefix="incremental-split")
        self.pending = None
        self.plan = None
        self.saved = None
        self.phase = ""
        self.splits = {}

        layout = QVBoxLayout(self)
        self.inputs = QWidget()
        inputs = QVBoxLayout(self.inputs)
        inputs.setContentsMargins(0, 0, 0, 0)
        self.baseline = PathField("旧划分清单", "选择保存过的划分清单", "CSV 清单 (*.csv)", inline=True)
        if baseline is not None:
            self.baseline.input.setText(str(baseline))
        inputs.addWidget(self.baseline)
        self.data_source = DatasetSourceField(catalog, default_directory=dataset.root if dataset is not None else "")
        if dataset is not None and self.data_source.dataset_picker is not None:
            self.data_source.dataset_picker.select(dataset)
        inputs.addWidget(self.data_source)

        strategy_row = QHBoxLayout()
        method = "按小类分层" if random_seed is None else f"随机划分（种子 {random_seed}）"
        strategy_row.addWidget(label(f"初分方式  {method} · 8:1:1", "fieldLabel"), 1)
        self.scan = button("扫描并建议划分", self.start_scan, "primary")
        strategy_row.addWidget(self.scan)
        inputs.addLayout(strategy_row)
        layout.addWidget(self.inputs)

        self.progress = WorkProgress("新增数据扫描进度")
        layout.addWidget(self.progress)
        self.status = label("先划分新增原图，再参考旧清单调整稀有小类。", "muted", wrap=True)
        layout.addWidget(self.status)
        tabs = QTabWidget()
        layout.addWidget(tabs, 1)

        images_tab = QWidget()
        images_layout = QVBoxLayout(images_tab)
        self.images = table(("新增图片相对路径", "完整标签", "初分归属", "当前归属", "调整原因"))
        self.images.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.images.setSortingEnabled(True)
        self.images.sortItems(0, Qt.SortOrder.AscendingOrder)
        self.images.itemSelectionChanged.connect(self.update_actions)
        images_layout.addWidget(self.images, 1)
        move_actions = QHBoxLayout()
        self.image_summary = label("", "muted")
        move_actions.addWidget(self.image_summary, 1)
        self.move_buttons = []
        for split in ASSIGNMENTS:
            text = "排除所选" if split == EXCLUDED else f"移至 {split}"
            control = button(text, lambda _checked=False, target=split: self.move_selected(target))
            self.move_buttons.append(control)
            move_actions.addWidget(control)
        images_layout.addLayout(move_actions)
        tabs.addTab(images_tab, "新增图片")

        coverage_tab = QWidget()
        coverage_layout = QVBoxLayout(coverage_tab)
        coverage_layout.addWidget(label("各列按原图统计，显示合并前 → 合并后。", "muted", wrap=True))
        self.coverage_table = table(("完整标签", "train", "val", "test", "排除"))
        coverage_layout.addWidget(self.coverage_table, 1)
        tabs.addTab(coverage_tab, "小类覆盖对比")
        self.issue_table = table(("问题", "相对路径", "详情"))
        tabs.addTab(self.issue_table, "扫描异常")

        self.saved_status = label("", "muted", wrap=True)
        self.saved_status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.saved_status)
        actions = QHBoxLayout()
        actions.addStretch()
        self.close_button = button("关闭", self.reject)
        self.export_button = button("导出新增 YOLO…", lambda: self.open_export(0))
        self.export_merged_button = button("导出合并 YOLO…", lambda: self.open_export(1))
        self.save_button = button("保存新增和合并清单…", self.save, "primary")
        for control in (self.close_button, self.export_button, self.export_merged_button, self.save_button):
            actions.addWidget(control)
        layout.addLayout(actions)

        self.timer = QTimer(self, interval=100)
        self.timer.timeout.connect(self.poll)
        self.finished.connect(self.shutdown)
        self.baseline.input.textChanged.connect(self.reset_preview)
        self.data_source.changed.connect(self.reset_preview)
        for field in (self.baseline.input, self.data_source.input):
            field.returnPressed.connect(self.start_scan)
        self.update_actions()

    def reset_preview(self):
        self.plan = None
        self.splits.clear()
        self.saved = None
        self.saved_status.clear()
        self.image_summary.clear()
        for widget in (self.images, self.coverage_table, self.issue_table):
            widget.setRowCount(0)
        self.update_actions()

    def update_actions(self):
        idle = self.pending is None
        self.inputs.setEnabled(idle)
        self.scan.setEnabled(idle and bool(self.baseline.input.text().strip() and self.data_source.value()))
        self.save_button.setEnabled(idle and bool(self.splits))
        self.export_button.setEnabled(idle and self.saved is not None and any(
            split != EXCLUDED for split in self.splits.values()
        ))
        self.export_merged_button.setEnabled(idle and self.saved is not None)
        selected = self.images.selectionModel().selectedRows()
        for control in self.move_buttons:
            control.setEnabled(idle and bool(selected))

    def start_scan(self):
        if not self.scan.isEnabled():
            return
        self.reset_preview()
        self.cancel.clear()
        self.progress.begin()
        self.record_phase("正在读取旧清单和新增标注…")
        self.status.setText(self.phase)
        self.pending = self.executor.submit(
            plan_incremental_split, self.baseline.input.text().strip(), self.data_source.value(),
            self.cancel, workers=self.workers, progress=self.progress.record,
            on_phase=self.record_phase, random_seed=self.random_seed,
        )
        self.close_button.setText("取消扫描")
        self.update_actions()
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
        self.close_button.setText("关闭")
        self.close_button.setEnabled(True)
        try:
            self.plan = future.result()
        except (CancelledError, OSError, ValueError, RuntimeError, csv.Error) as error:
            self.progress.hide()
            self.status.setText("已取消扫描。" if isinstance(error, CancelledError) else f"扫描失败：{error}")
        else:
            self.progress.complete()
            self.splits = {entry.image: entry.split for entry in self.plan.suggested}
            fill_table(self.issue_table, [(ISSUE_TITLES.get(issue["type"], issue["type"]), issue["file"], issue["detail"])
                                          for issue in self.plan.issues])
            self.refresh_preview()
            status = "已生成分配建议" if self.splits else "没有可分配的新增图片"
            self.status.setText(f"{status} · {len(self.plan.issues):,} 条扫描异常")
        self.update_actions()

    def refresh_preview(self):
        fill_table(self.images, [(
            entry.image, " · ".join(entry.labels) or "空标注", initial.split, self.splits[entry.image],
            self.plan.reasons.get(entry.image, "") if self.splits[entry.image] == entry.split else "手动分配",
        ) for initial, entry in zip(self.plan.initial, self.plan.suggested)])
        total_changed = sum(initial.split != self.splits[initial.image] for initial in self.plan.initial)
        self.image_summary.setText(f"新增 {len(self.splits):,} 张 · 初分后调整 {total_changed:,} 张")
        before, after = self.plan.counts(self.splits)
        labels = sorted(before.keys() | after.keys())
        fill_table(self.coverage_table, [(name or "OK（空标注）", *(
            f"{before[name][split]:,} → {after[name][split]:,}" for split in ASSIGNMENTS
        )) for name in labels])

    def move_selected(self, split):
        images = [index.data() for index in self.images.selectionModel().selectedRows()]
        changed = [image for image in images if self.splits[image] != split]
        if changed:
            for image in changed:
                self.splits[image] = split
            self.saved = None
            self.saved_status.setText("分配有未保存的修改。")
            self.refresh_preview()
            self.update_actions()

    def save(self):
        if not self.save_button.isEnabled():
            return
        suggested = Path(self.baseline.input.text().strip()).resolve().parent
        destination = QFileDialog.getExistingDirectory(self, "选择新增和合并清单的保存位置", str(suggested))
        if not destination:
            return
        try:
            self.saved = save_incremental_manifests(self.plan, self.splits, destination)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "无法保存清单", str(error))
            return
        new_csv, merged_csv = self.saved
        self.saved_status.setText(f"已保存至 {new_csv.parent}\n{new_csv.name} · {merged_csv.name}")
        self.update_actions()

    def open_export(self, index=0):
        if self.saved is not None:
            TrainingExportDialog(self, self.saved[index], incremental=True, tasks=self.tasks).exec()

    def reject(self):
        if self.pending is not None:
            self.cancel.set()
            self.close_button.setEnabled(False)
            self.status.setText("正在取消扫描…")
            return
        super().reject()

    def shutdown(self):
        self.timer.stop()
        self.cancel.set()
        self.executor.shutdown(wait=False, cancel_futures=True)
