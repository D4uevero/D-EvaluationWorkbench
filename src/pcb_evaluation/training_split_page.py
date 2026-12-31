"""Generate, review, and save training split manifests in the desktop app."""

import csv
import os
from dataclasses import replace
from pathlib import Path
from threading import Event

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QLineEdit, QMessageBox,
    QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from .augmented_split import PAIR_FIELDS, PLAN_FILE, read_split_reports, split_reports
from .dataset_catalog import Dataset
from .dataset_stats_page import ISSUE_NAMES
from .incremental_split_dialog import IncrementalSplitDialog
from .progress import DEFAULT_DATA_WORKERS, MAX_DATA_WORKERS
from .qt_widgets import WorkProgress, button, card, fill_table, label, table
from .split_table import SplitTableView
from .training_export import CLASSES, YoloExportPlan, load_augmented_plan, plan_augmented_split, save_augmented_plan
from .training_export_dialog import AugmentedSplitDialog, TrainingExportDialog
from .training_split import (
    ASSIGNMENTS, DEFAULT_SOURCE, DEFAULT_SPLIT_SEED, EXCLUDED, RARE_IMAGE_LIMIT, coverage, generate_manifest,
    load_manifest, save_manifest, save_train_only_report, train_only_labels,
)
from .tasks import TaskExecutor
from .workbench_widgets import DatasetSourceField


SPLIT_NAMES = {"train": "train", "val": "val", "test": "test", EXCLUDED: "排除"}
CSV_FILTER = "CSV 清单 (*.csv)"
SCAN_THREADS_KEY = "trainingSplit/scanThreads"
AUGMENTED_METHOD = "augmented"
LEVEL_NAMES = {"total": "全部", "coarse": "大类", "fine": "小类", "background": "空标注"}
SEARCH_DELAY_MS = 150


class TrainingSplitPage:
    def __init__(self, layout, *, tasks=None, catalog=None, show_export=None):
        self.panel = layout.parentWidget()
        self.show_export = show_export
        self.settings = QSettings("PCB", "Model Evaluation")
        self.tasks = tasks
        self.catalog = catalog
        self.cancel = Event()
        self.executor = TaskExecutor("训练集划分", tasks, cancel=self.cancel.set,
                                     thread_name_prefix="training-split")
        self.pending = None
        self.entries = {}
        self.train_only_rows = []
        self.source = None
        self.plan_dataset = None
        self.scan_source = None
        self.path = None
        self.dirty = False
        self.generated_randomly = False
        self.augmented_plan = None
        self.reports = None
        self.augmented_options = ()

        layout.setSpacing(10)
        settings_card, controls = card()
        controls.setContentsMargins(12, 10, 12, 10)
        controls.setSpacing(8)
        self.data_source = DatasetSourceField(catalog, default_directory=DEFAULT_SOURCE)
        self.dataset_picker = self.data_source.dataset_picker
        self.data_source.input.returnPressed.connect(self.start_scan)
        controls.addWidget(self.data_source)

        strategy = QHBoxLayout()
        method_caption = label("划分方式", "fieldLabel")
        self.split_method = QComboBox()
        self.split_method.setAccessibleName("划分方式")
        self.split_method.addItem("按小类分层", False)
        self.split_method.addItem("随机划分", True)
        self.split_method.addItem("增强后随机划分", AUGMENTED_METHOD)
        method_caption.setBuddy(self.split_method)
        strategy.addWidget(method_caption)
        strategy.addWidget(self.split_method)

        thread_caption = label("扫描线程", "fieldLabel")
        self.scan_threads = QSpinBox()
        self.scan_threads.setAccessibleName("扫描线程")
        self.scan_threads.setToolTip("并行读取标注 JSON 的线程数")
        self.scan_threads.setRange(1, MAX_DATA_WORKERS)
        self.scan_threads.setValue(self.settings.value(SCAN_THREADS_KEY, DEFAULT_DATA_WORKERS, type=int))
        self.scan_threads.valueChanged.connect(lambda value: self.settings.setValue(SCAN_THREADS_KEY, value))
        thread_caption.setBuddy(self.scan_threads)
        strategy.addSpacing(6)
        strategy.addWidget(thread_caption)
        strategy.addWidget(self.scan_threads)

        self.seed_options = QWidget()
        seed_layout = QHBoxLayout(self.seed_options)
        seed_layout.setContentsMargins(6, 0, 0, 0)
        seed_caption = label("划分种子", "fieldLabel")
        self.split_seed = QSpinBox()
        self.split_seed.setAccessibleName("划分种子")
        self.split_seed.setToolTip("同一批图片使用相同种子会得到相同的划分")
        self.split_seed.setRange(0, 2_147_483_647)
        self.split_seed.setValue(DEFAULT_SPLIT_SEED)
        seed_caption.setBuddy(self.split_seed)
        seed_layout.addWidget(seed_caption)
        seed_layout.addWidget(self.split_seed)
        strategy.addWidget(self.seed_options)
        strategy.addStretch()
        self.scan = button("生成 8:1:1 划分", self.start_scan, "primary")
        strategy.addWidget(self.scan)
        controls.addLayout(strategy)
        self.strategy_hint = label("", "muted", wrap=True)
        controls.addWidget(self.strategy_hint)
        layout.addWidget(settings_card)

        manifest_actions = QHBoxLayout()
        self.open = button("打开清单…", self.open_csv)
        self.incremental = button("划分新增数据…", lambda: self.open_incremental())
        self.save = button("保存清单…", self.save_csv)
        self.export = button("导出 YOLO…", self.open_export)
        manifest_actions.addWidget(self.open)
        manifest_actions.addWidget(self.incremental)
        manifest_actions.addStretch()
        manifest_actions.addWidget(self.save)
        manifest_actions.addWidget(self.export)
        layout.addLayout(manifest_actions)

        self.progress = WorkProgress("训练集划分进度")
        layout.addWidget(self.progress)
        self.status = label("", "muted", wrap=True)
        layout.addWidget(self.status)
        self.manifest_source = label("", "fieldLabel", wrap=True)
        layout.addWidget(self.manifest_source)
        self.summary = label("", "fieldLabel", wrap=True)
        self.summary.hide()
        layout.addWidget(self.summary)

        tabs = QTabWidget()
        self.tabs = tabs
        layout.addWidget(tabs, 1)
        images = QWidget()
        images_layout = QVBoxLayout(images)
        filters = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setAccessibleName("搜索图片或标签")
        self.search.setPlaceholderText("搜索文件名或完整标签")
        self.search.setClearButtonEnabled(True)
        self.split_filter = QComboBox()
        self.split_filter.setAccessibleName("按归属筛选")
        self.split_filter.addItem("全部归属", None)
        for split, title in SPLIT_NAMES.items():
            self.split_filter.addItem(title, split)
        filters.addWidget(self.search, 1)
        filters.addWidget(self.split_filter)
        images_layout.addLayout(filters)

        self.images = SplitTableView(("图片路径", "完整标签", "归属", "来源原图"), (0, 1, 3), split_column=2)
        self.images.setColumnHidden(3, True)
        self.images.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.images.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.images.horizontalHeader().setResizeContentsPrecision(0)
        self.images.sortByColumn(0, Qt.SortOrder.AscendingOrder)
        images_layout.addWidget(self.images, 1)
        actions = QHBoxLayout()
        self.selection = label("", "muted")
        actions.addWidget(self.selection, 1)
        self.move_buttons = []
        for split, title in SPLIT_NAMES.items():
            text = "排除所选" if split == EXCLUDED else f"移至 {title}"
            control = button(text, lambda _checked=False, target=split: self.move_selected(target))
            self.move_buttons.append(control)
            actions.addWidget(control)
        images_layout.addLayout(actions)
        self.images_tab = tabs.addTab(images, "图片清单")

        coverage_tab = QWidget()
        coverage_layout = QVBoxLayout(coverage_tab)
        coverage_actions = QHBoxLayout()
        self.train_only_filter = QCheckBox("仅显示训练集独有小类")
        self.train_only_filter.setToolTip("train 有原图，val 和 test 均为 0 张")
        self.train_only_filter.toggled.connect(self.change_coverage_filter)
        self.train_only_count = label("", "muted")
        self.export_train_only = button("导出补采清单…", self.save_coverage_csv)
        coverage_actions.addWidget(self.train_only_filter)
        coverage_actions.addWidget(self.train_only_count, 1)
        coverage_actions.addWidget(self.export_train_only)
        coverage_layout.addLayout(coverage_actions)
        self.labels = table(("完整标签", "总原图数", *SPLIT_NAMES.values()))
        self.labels.setSortingEnabled(True)
        coverage_layout.addWidget(self.labels, 1)
        self.coverage_tab = tabs.addTab(coverage_tab, "小类覆盖")
        self.add_report_tabs()
        self.issues = table(("问题", "相对路径", "详情"))
        tabs.addTab(self.issues, "扫描异常")

        self.image_search_timer = QTimer(self.panel, interval=SEARCH_DELAY_MS, singleShot=True)
        self.image_search_timer.timeout.connect(self.filter_images)
        self.search.textChanged.connect(lambda: self.image_search_timer.start())
        self.split_filter.currentIndexChanged.connect(self.filter_images)
        self.images.selectionModel().selectionChanged.connect(self.update_selection)
        self.data_source.changed.connect(self.update_actions)
        self.split_method.currentIndexChanged.connect(self.update_actions)
        self.timer = QTimer(self.panel, interval=100)
        self.timer.timeout.connect(self.finish_scan)
        self.update_actions()

    def update_actions(self):
        ready = self.pending is None
        method = self.split_method.currentData()
        augmented = method == AUGMENTED_METHOD
        self.data_source.setEnabled(ready)
        self.scan_threads.setEnabled(ready)
        self.split_method.setEnabled(ready)
        self.seed_options.setVisible(method is True)
        self.seed_options.setEnabled(ready)
        if augmented:
            self.strategy_hint.setText("先确定原图和拟生成增强图的归属，再按清单增强并导出。")
        elif method is True:
            self.strategy_hint.setText("按原图随机分配，稀有小类也可能进入 val 或 test。")
        else:
            self.strategy_hint.setText(f"只出现在 {RARE_IMAGE_LIMIT} 张及以下图片里的标签优先留在 train。")
        self.scan.setText("生成划分清单…" if augmented else "生成 8:1:1 划分")
        self.scan.setEnabled(ready and bool(self.data_source.value()))
        self.open.setEnabled(ready)
        self.incremental.setEnabled(ready and not augmented and self.reports is None)
        self.save.setEnabled(ready and (bool(self.entries) or self.augmented_plan is not None))
        self.export.setEnabled(ready and (self.augmented_plan is not None or (not augmented and self.reports is None)))
        self.export_train_only.setEnabled(ready and bool(self.train_only_rows))
        self.manifest_source.setVisible(self.source is not None)
        if self.source is not None:
            message = f"当前清单来源：{self.manifest_source_name()}"
            if self.source_differs_from_manifest():
                message += "\n所选待划分数据与当前清单不同。生成新清单前可保存当前调整。"
            self.manifest_source.setText(message)
        self.update_selection()

    def update_selection(self):
        count = len(self.images.selectionModel().selectedRows())
        self.selection.setText(f"显示 {self.images.model().rowCount():,} 张 · 选中 {count:,} 张")
        for widget in self.move_buttons:
            widget.setEnabled(self.pending is None and count > 0)

    def start_scan(self):
        if not self.scan.isEnabled() or not self.confirm_discard():
            return
        directory = self.data_source.value()
        workers = self.scan_threads.value()
        if self.split_method.currentData() == AUGMENTED_METHOD:
            dialog = AugmentedSplitDialog(self.panel, *self.augmented_options)
            if not dialog.exec():
                return
            self.augmented_options = dialog.options
            self.scan_source = directory
            self.status.setText("正在生成增强后随机划分清单…")
            self.progress.begin()
            self.pending = self.executor.submit(plan_augmented_split, directory, *dialog.options, self.cancel,
                                                progress=self.progress.record, workers=workers)
            self.update_actions()
            self.timer.start()
            return
        self.status.setText("正在读取图片与标注…")
        self.progress.begin()
        self.scan_source = directory
        seed = self.split_seed.value() if self.split_method.currentData() else None
        self.pending = self.executor.submit(generate_manifest, directory, self.cancel, progress=self.progress.record,
                                            workers=workers, random_seed=seed)
        self.update_actions()
        self.timer.start()

    def finish_scan(self):
        if not self.pending.done():
            self.progress.refresh()
            return
        future, self.pending = self.pending, None
        self.timer.stop()
        try:
            result = future.result()
        except (OSError, ValueError, RuntimeError) as error:
            self.progress.hide()
            self.status.setText(f"生成失败：{error}")
            self.update_actions()
            return
        self.progress.complete()
        if self.split_method.currentData() == AUGMENTED_METHOD:
            self.display_reports(split_reports(result.samples, CLASSES), plan=result, scan_source=self.scan_source)
            self.dirty = True
            self.status.setText(f"已生成 {len(result.samples):,} 条待导出样本 · {len(result.scan_issues):,} 条扫描异常")
            return
        source, entries, issues = result
        self.display(source, entries, issues, scan_source=self.scan_source)
        self.generated_randomly = self.split_method.currentData()
        self.dirty = bool(entries)
        method = "随机划分" if self.generated_randomly else "分层划分"
        self.status.setText(f"已生成{method}清单 · {len(issues):,} 条扫描异常" if entries
                            else "没有可划分的图片，请查看扫描异常或选择其他目录。")

    def display(self, source, entries, issues=(), path=None, *, scan_source=None):
        self.augmented_plan = self.reports = None
        self.show_report_tabs(False)
        self.source, self.path = source, path
        self.plan_dataset = scan_source if isinstance(scan_source, Dataset) else None
        multiple_sources = any(entry.source is not None for entry in entries)
        self.entries = {
            str((entry.source or source) / entry.image) if multiple_sources else entry.image: entry
            for entry in entries
        }
        if scan_source is None:
            self.data_source.show_directory(source)
        self.search.clear()
        self.split_filter.setCurrentIndex(0)
        self.filter_images()
        self.set_image_rows()
        self.fill_coverage()
        self.fill_issues(issues)
        self.update_actions()

    def fill_issues(self, issues):
        fill_table(self.issues, [(ISSUE_NAMES.get(issue.get("type"), issue.get("type", "")),
                                 issue.get("file", ""), issue.get("detail", "")) for issue in issues])

    def add_report_tabs(self):
        samples = QWidget()
        layout = QVBoxLayout(samples)
        self.report_search = QLineEdit()
        self.report_search.setAccessibleName("搜索逐图划分")
        self.report_search.setPlaceholderText("搜索导出图片、原图或完整标签")
        self.report_search.setClearButtonEnabled(True)
        self.report_search_timer = QTimer(self.panel, interval=SEARCH_DELAY_MS, singleShot=True)
        self.report_search_timer.timeout.connect(self.filter_sample_report)
        self.report_search.textChanged.connect(lambda: self.report_search_timer.start())
        layout.addWidget(self.report_search)
        self.report_samples = SplitTableView(("归属", "类型", "导出图片", "原图路径", "完整标签及框数", "同源集合"),
                                             (2, 3, 4))
        layout.addWidget(self.report_samples, 1)
        self.report_samples_tab = self.tabs.addTab(samples, "逐图划分清单")

        defects = QWidget()
        layout = QVBoxLayout(defects)
        metric_row = QHBoxLayout()
        metric_row.addWidget(label("统计项目", "fieldLabel"))
        self.report_metric = QComboBox()
        self.report_metric.setAccessibleName("缺陷覆盖统计项目")
        for title, field in (("图片数", "images"), ("原图文件数", "original_files"), ("增强图数", "augmented_files"),
                             ("去重原图来源数", "unique_source_images"), ("标注框数", "boxes")):
            self.report_metric.addItem(title, field)
        self.report_metric.currentIndexChanged.connect(self.fill_defect_report)
        metric_row.addWidget(self.report_metric)
        metric_row.addStretch()
        layout.addLayout(metric_row)
        self.report_defects = table(("层级", "完整标签", "总计", "train", "val", "test",
                                     "train–val 同源", "train–test 同源", "val–test 同源"))
        self.report_defects.setSortingEnabled(True)
        layout.addWidget(self.report_defects, 1)
        self.report_defects_tab = self.tabs.addTab(defects, "缺陷覆盖汇总")
        self.show_report_tabs(False)

    def show_report_tabs(self, show):
        self.tabs.setTabVisible(self.images_tab, not show)
        self.tabs.setTabVisible(self.coverage_tab, not show)
        self.tabs.setTabVisible(self.report_samples_tab, show)
        self.tabs.setTabVisible(self.report_defects_tab, show)
        self.tabs.setCurrentIndex(self.report_samples_tab if show else self.images_tab)

    def display_reports(self, reports, *, plan=None, path=None, scan_source=None):
        self.reports, self.augmented_plan, self.path = reports, plan, path
        self.entries.clear()
        self.train_only_rows = []
        self.source = plan.source if plan is not None else None
        self.plan_dataset = scan_source if isinstance(scan_source, Dataset) else None
        if plan is not None:
            if scan_source is None:
                self.data_source.show_directory(plan.source)
            self.augmented_options = plan.augmentation, plan.split
        self.split_method.setCurrentIndex(self.split_method.findData(AUGMENTED_METHOD))
        self.report_search.clear()
        self.filter_sample_report()
        self.fill_sample_report()
        self.fill_defect_report()
        self.fill_issues(plan.scan_issues if plan else ())
        self.summary.hide()
        self.show_report_tabs(True)
        if not reports.sample_rows:
            self.tabs.setCurrentIndex(self.report_defects_tab)
        self.update_actions()

    def fill_sample_report(self):
        rows = []
        for row in self.reports.sample_rows if self.reports else ():
            image, source, labels = (row.get(key) or "" for key in ("image", "source_image", "full_label_counts"))
            rows.append((row["split"], "增强图" if row["sample_type"] == "augmented" else "原图",
                         image, source, "空标注" if labels == "{}" else labels, row["source_splits"]))
        self.report_samples.set_rows(rows)

    def filter_sample_report(self):
        self.report_search_timer.stop()
        self.report_samples.set_filter(self.report_search.text())

    def fill_defect_report(self):
        metric = self.report_metric.currentData()
        fields = (*(f"{part}_{metric}" for part in ("total", "train", "val", "test")), *PAIR_FIELDS)
        rows = []
        for row in self.reports.defect_rows if self.reports else ():
            level = LEVEL_NAMES.get(row["label_level"], row["label_level"])
            counts = [row.get(key, "") for key in fields]
            rows.append((level, row["label"] or level, *(int(value) if str(value).isdecimal() else value for value in counts)))
        fill_table(self.report_defects, rows, numeric=True)

    def filter_images(self):
        self.image_search_timer.stop()
        split = self.split_filter.currentData()
        self.images.set_filter(self.search.text(), SPLIT_NAMES.get(split))
        self.update_selection()

    def set_image_rows(self):
        self.images.set_rows([(image, " · ".join(entry.labels) or "空标注", SPLIT_NAMES[entry.split], entry.origin or "")
                              for image, entry in self.entries.items()])
        self.images.setColumnHidden(3, not any(entry.origin for entry in self.entries.values()))
        self.update_selection()

    def fill_coverage(self):
        totals, labels = coverage(self.entries.values())
        self.train_only_rows = train_only_labels(labels)
        self.train_only_count.setText(f"仅 train 有原图 {len(self.train_only_rows):,} 种")
        self.export_train_only.setEnabled(self.pending is None and bool(self.train_only_rows))
        rows = self.train_only_rows if self.train_only_filter.isChecked() else sorted(labels.items())
        fill_table(self.labels, [(name, sum(counts.values()), *(counts[split] for split in ASSIGNMENTS))
                                 for name, counts in rows], numeric=True)
        summary = " · ".join(f"{title} {totals[split]:,} 张" for split, title in SPLIT_NAMES.items())
        uncovered = sum(counts["train"] == 0 for counts in labels.values())
        if uncovered:
            summary += f" · {uncovered} 个标签在 train 中无样本"
        self.summary.setText(summary)
        self.summary.setVisible(bool(self.entries))

    def change_coverage_filter(self, enabled):
        self.fill_coverage()
        self.labels.sortItems(2 if enabled else 0, Qt.SortOrder.AscendingOrder)

    def save_coverage_csv(self):
        suggested = self.path.with_name("仅训练集小类_补采清单.csv") if self.path else "仅训练集小类_补采清单.csv"
        filename, _ = QFileDialog.getSaveFileName(self.panel, "导出补采清单", str(suggested), CSV_FILTER)
        if not filename:
            return
        path = Path(filename)
        if path.suffix.lower() != ".csv":
            QMessageBox.warning(self.panel, "无法导出补采清单", "请选择 .csv 文件名。")
            return
        if self.path is not None and path.resolve() == self.path.resolve():
            QMessageBox.warning(self.panel, "请选择其他文件名", "补采清单和当前划分清单需要使用不同的文件名。")
            return
        try:
            save_train_only_report(path, self.train_only_rows)
        except OSError as error:
            QMessageBox.warning(self.panel, "无法导出补采清单", str(error))
            return
        self.status.setText(f"已导出 {len(self.train_only_rows):,} 种小类的补采清单 · {path}")

    def move_selected(self, split):
        selected = self.images.selectionModel().selectedRows()
        changed = False
        for index in selected:
            image = index.data()
            entry = self.entries[image]
            if entry.split != split:
                self.entries[image] = replace(entry, split=split)
                changed = True
        if changed:
            self.dirty = True
            self.set_image_rows()
            self.fill_coverage()
            self.status.setText("清单有未保存的修改。")

    def open_csv(self):
        if not self.confirm_discard():
            return
        filename, _ = QFileDialog.getOpenFileName(self.panel, "打开划分清单", str(self.path or ""),
                                                  "划分清单或报告 (*.csv *.json)")
        if not filename:
            return
        try:
            path = Path(filename)
            if path.suffix.lower() == ".json":
                plan = load_augmented_plan(path)
                self.display_reports(split_reports(plan.samples, CLASSES), plan=plan, path=path)
            else:
                try:
                    source, entries = load_manifest(path)
                except ValueError as problem:
                    try:
                        reports = read_split_reports(path)
                    except ValueError:
                        raise problem from None
                    self.display_reports(reports, path=path)
                else:
                    if self.split_method.currentData() == AUGMENTED_METHOD:
                        self.split_method.setCurrentIndex(0)
                    self.display(source, entries, path=path)
        except (OSError, ValueError, csv.Error) as error:
            QMessageBox.warning(self.panel, "无法打开清单", str(error))
            return
        self.progress.hide()
        self.dirty = False
        self.status.setText(f"已打开 {filename}")

    def save_csv(self):
        if self.augmented_plan is not None:
            return self.save_augmented_csv()
        suggested = "随机划分清单.csv" if self.generated_randomly else "训练集划分清单.csv"
        filename, _ = QFileDialog.getSaveFileName(self.panel, "保存划分清单", str(self.path or suggested), CSV_FILTER)
        if not filename:
            return False
        path = Path(filename)
        if path.suffix.lower() != ".csv":
            QMessageBox.warning(self.panel, "无法保存清单", "请选择 .csv 文件名。")
            return False
        try:
            save_manifest(path, self.source, self.entries.values())
        except OSError as error:
            QMessageBox.warning(self.panel, "无法保存清单", str(error))
            return False
        self.path = path
        self.dirty = False
        self.status.setText(f"已保存 {path}")
        return True

    def save_augmented_csv(self):
        suggested = str(self.path.parent) if self.path is not None else ""
        destination = QFileDialog.getExistingDirectory(self.panel, "选择保存划分清单的目录", suggested)
        if not destination:
            QMessageBox.information(self.panel, "选择保存位置", "请先选择一个文件夹保存划分计划和两张 CSV。")
            return False
        try:
            try:
                self.path = save_augmented_plan(destination, self.augmented_plan)
            except FileExistsError as error:
                buttons = QMessageBox.StandardButton
                choice = QMessageBox.question(self.panel, "覆盖划分清单", f"{error}。\n是否覆盖已有文件？",
                                              buttons.Yes | buttons.No, buttons.No)
                if choice != buttons.Yes:
                    return False
                self.path = save_augmented_plan(destination, self.augmented_plan, overwrite=True)
        except (OSError, ValueError, csv.Error) as error:
            QMessageBox.warning(self.panel, "无法保存清单", str(error))
            return False
        self.dirty = False
        self.status.setText(f"已保存划分计划和两张 CSV · {self.path.parent}")
        return True

    def open_export(self):
        if self.show_export is not None:
            self.show_export()
            return
        plan = self.export_plan()
        dialog = TrainingExportDialog(self.panel, self.path, current_plan=plan if self.augmented_plan is None else None,
                                      augmented_plan=self.augmented_plan, tasks=self.tasks)
        dialog.exec()
        if plan is not None and dialog.result is not None:
            self.export_finished(plan, dialog.result)

    def export_plan(self):
        if self.augmented_plan is not None:
            return self.augmented_plan
        if self.entries:
            return YoloExportPlan(self.source, tuple(self.entries.values()))
        return None

    def manifest_source_name(self):
        return f"{self.plan_dataset.name} · {self.source}" if self.plan_dataset is not None else str(self.source)

    def source_differs_from_manifest(self):
        selected = self.data_source.value()
        if not selected or self.source is None:
            return False
        if isinstance(selected, Dataset) and self.plan_dataset is not None:
            return selected.key != self.plan_dataset.key
        path = selected.root if isinstance(selected, Dataset) else selected
        return os.path.normcase(os.path.abspath(path)) != os.path.normcase(os.path.abspath(self.source))

    def export_finished(self, plan, destination):
        # A background export only saves the snapshot it received at startup.
        if plan != self.export_plan():
            return
        manifest = destination / (PLAN_FILE if plan is self.augmented_plan else "split_manifest.csv")
        if manifest.is_file() and (destination / "data.yaml").is_file():
            self.path = manifest
            self.dirty = False
            self.status.setText(f"已按当前清单导出 YOLO · {destination}")

    def open_incremental(self, dataset=None):
        seed = self.split_seed.value() if self.split_method.currentData() else None
        baseline = self.path if self.path and self.path.suffix.lower() == ".csv" else None
        IncrementalSplitDialog(self.panel, baseline, self.scan_threads.value(), random_seed=seed, tasks=self.tasks,
                               catalog=self.catalog, dataset=dataset).exec()

    def confirm_discard(self):
        if not self.dirty:
            return True
        buttons = QMessageBox.StandardButton
        decision = QMessageBox.question(self.panel, "保存划分清单", "当前清单尚未保存。要先保存吗？",
                                        buttons.Save | buttons.Discard | buttons.Cancel, buttons.Save)
        return decision == buttons.Discard or (decision == buttons.Save and self.save_csv())

    def close(self):
        self.timer.stop()
        self.image_search_timer.stop()
        self.report_search_timer.stop()
        self.cancel.set()
        self.executor.shutdown(wait=False, cancel_futures=True)
