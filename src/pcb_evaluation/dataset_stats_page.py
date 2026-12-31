"""Browse and export training-label counts from the desktop app."""

from pathlib import Path
from threading import Event

from PySide6.QtCore import QSignalBlocker, QTimer, Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLineEdit, QMessageBox, QTabWidget, QVBoxLayout, QWidget,
)

from .dataset_stats import DEFAULT_DATASET, is_stats_report, scan_dataset
from .dataset_xlsx import write_dataset_xlsx
from .file_io import read_json, write_json
from .qt_widgets import WorkProgress, button, card, fill_table, label, table
from .tasks import TaskExecutor
from .workbench_widgets import DatasetSourceField, add_processing_threads


ISSUE_NAMES = {
    "unreadable_directory": "目录无法读取",
    "unreadable_json": "JSON 无法读取",
    "invalid_annotation": "标注格式无效",
    "missing_image": "缺少同名图片",
    "image_path_mismatch": "无法确定对应图片",
    "duplicate_annotation": "图片有重复标注文件",
    "empty_annotation": "空标注",
    "non_rectangle": "非矩形标注",
    "missing_label": "标注框缺少标签",
    "missing_annotation": "缺少标注 JSON",
    "pending_preannotation": "待确认模型或补充标注",
}


class DatasetStatsPage:
    def __init__(self, layout, *, tasks=None, catalog=None):
        self.cancel = Event()
        self.executor = TaskExecutor("数据统计", tasks, cancel=self.cancel.set,
                                     thread_name_prefix="dataset-stats")
        self.pending = None
        self.report = None
        self.report_source = None
        self.scan_source = None
        self.started = False

        layout.setSpacing(10)
        source_card, source_layout = card()
        source_layout.setContentsMargins(12, 10, 12, 10)
        self.data_source = DatasetSourceField(catalog, default_directory=DEFAULT_DATASET)
        self.dataset_picker = self.data_source.dataset_picker
        self.data_source.input.returnPressed.connect(self.start_scan)
        self.data_source.changed.connect(self.source_changed)
        source_layout.addWidget(self.data_source)
        layout.addWidget(source_card)

        controls = QHBoxLayout()
        self.scan_button = button("扫描统计", self.start_scan, "primary")
        self.export_button = button("导出 JSON", self.export_report)
        self.excel_button = button("导出 Excel", self.export_excel)
        self.export_button.setEnabled(False)
        self.excel_button.setEnabled(False)
        self.workers = add_processing_threads(controls, "datasetStats/scanThreads", caption="扫描线程")
        controls.addWidget(self.scan_button)
        controls.addStretch()
        controls.addWidget(self.export_button)
        controls.addWidget(self.excel_button)
        layout.addLayout(controls)
        self.status = label("", "muted", wrap=True)
        layout.addWidget(self.status)
        self.progress = WorkProgress("数据统计进度")
        layout.addWidget(self.progress)

        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        stats = QWidget()
        stats_layout = QVBoxLayout(stats)
        stats_layout.addWidget(label("大类汇总", "fieldLabel"))
        self.classes = table(("大类", "框数", "覆盖图片数"))
        self.classes.setMaximumHeight(137)
        self.classes.setSortingEnabled(True)
        self.classes.sortItems(1, Qt.SortOrder.DescendingOrder)
        self.classes.cellClicked.connect(self.select_class)
        stats_layout.addWidget(self.classes)

        filters = QHBoxLayout()
        filters.addWidget(label("小类明细", "fieldLabel"), 1)
        filter_label = label("按大类筛选", "fieldLabel")
        self.class_filter = QComboBox()
        filter_label.setBuddy(self.class_filter)
        self.class_filter.setAccessibleName("按大类筛选")
        self.class_filter.currentIndexChanged.connect(self.fill_labels)
        filters.addWidget(filter_label)
        filters.addWidget(self.class_filter)
        stats_layout.addLayout(filters)
        self.labels = table(("大类", "小类", "完整标签", "框数", "覆盖图片数"))
        self.labels.setSortingEnabled(True)
        self.labels.sortItems(3, Qt.SortOrder.DescendingOrder)
        stats_layout.addWidget(self.labels, 1)
        self.tabs.addTab(stats, "标签统计")

        fine_stats = QWidget()
        fine_layout = QVBoxLayout(fine_stats)
        fine_filters = QHBoxLayout()
        fine_label = label("搜索小类", "fieldLabel")
        self.fine_search = QLineEdit()
        self.fine_search.setAccessibleName("搜索小类")
        self.fine_search.setPlaceholderText("输入小类名称，如 cahua")
        self.fine_search.setClearButtonEnabled(True)
        self.fine_search.setMaximumWidth(360)
        fine_label.setBuddy(self.fine_search)
        self.fine_exact = QCheckBox("精确匹配")
        self.fine_matches = label("", "muted")
        self.fine_search.textChanged.connect(self.fill_fine_classes)
        self.fine_exact.toggled.connect(self.fill_fine_classes)
        fine_filters.addWidget(fine_label)
        fine_filters.addWidget(self.fine_search, 2)
        fine_filters.addWidget(self.fine_exact)
        fine_filters.addStretch(1)
        fine_filters.addWidget(self.fine_matches)
        fine_layout.addLayout(fine_filters)
        fine_layout.addWidget(label("合并各大类下的同名小类，覆盖图片按小类去重。", "muted", wrap=True))
        self.fine_classes = table(("小类", "框数", "覆盖图片数"))
        self.fine_classes.setSortingEnabled(True)
        self.fine_classes.sortItems(1, Qt.SortOrder.DescendingOrder)
        fine_layout.addWidget(self.fine_classes, 1)
        self.tabs.addTab(fine_stats, "小类汇总")

        self.issues = table(("问题", "相对路径", "详情"))
        self.issues_tab = self.tabs.addTab(self.issues, "数据异常")

        self.timer = QTimer(layout.parentWidget())
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.finish_scan)
        self.update_scan_button()

    def update_scan_button(self):
        self.scan_button.setEnabled(self.pending is None and bool(self.data_source.value()))

    def source_changed(self):
        self.update_scan_button()
        source = self.data_source.value()
        if self.pending is None and (self.report is None or source != self.report_source):
            self.display_report(None)
            self.status.setText("当前数据来源待扫描。" if source else "请选择数据来源。")

    def activate(self):
        if not self.started:
            self.start_scan()

    def start_scan(self):
        source = self.data_source.value()
        if self.pending is not None or not source:
            return
        self.started = True
        self.scan_source = source
        self.display_report(None)
        self.data_source.setEnabled(False)
        self.workers.setEnabled(False)
        self.scan_button.setEnabled(False)
        self.status.setText("正在扫描图片和标注 JSON…")
        self.progress.begin()
        self.pending = self.executor.submit(scan_dataset, source, self.cancel, progress=self.progress.record,
                                            workers=self.workers.value())
        self.timer.start()

    def finish_scan(self):
        if not self.pending.done():
            self.progress.refresh()
            return
        result, self.pending = self.pending, None
        self.timer.stop()
        self.data_source.setEnabled(True)
        self.workers.setEnabled(True)
        self.update_scan_button()
        if self.data_source.value() != self.scan_source:
            self.progress.hide()
            self.source_changed()
            return
        try:
            report = result.result()
        except (OSError, ValueError, RuntimeError) as error:
            self.progress.hide()
            self.status.setText(f"扫描失败：{error}")
            return
        self.display_report(report, source=self.scan_source)
        self.progress.complete()
        summary = report["summary"]
        self.status.setText(
            f"统计来源：{report['source']}\n{summary['images']:,} 张图片 · {summary['paired_images']:,} 张有配对标注"
            f" · {summary['boxes']:,} 个框 · {summary['coarse_count']:,} 个大类 · {summary['label_count']:,} 个完整标签"
        )

    def display_report(self, report, *, source=None):
        self.report = report
        self.report_source = (source or self.data_source.value()) if report is not None else None
        self.export_button.setEnabled(report is not None)
        self.excel_button.setEnabled(report is not None)
        classes = report["classes"] if report else []
        fine_classes = report["fine_classes"] if report else []
        issues = report["issues"] if report else []
        with QSignalBlocker(self.class_filter):
            self.class_filter.clear()
            self.class_filter.addItem("全部大类", None)
            for row in classes:
                self.class_filter.addItem(row["coarse"] or "未填写", row["coarse"])
        self.class_filter.setEnabled(bool(classes))
        self.fine_search.setEnabled(bool(fine_classes))
        self.fine_exact.setEnabled(bool(fine_classes))
        self.fill_fine_classes()
        fill_table(self.classes, [(row["coarse"], row["boxes"], row["images"]) for row in classes], numeric=True)
        self.fill_labels()
        fill_table(self.issues, [(ISSUE_NAMES[row["type"]], row["file"], row["detail"]) for row in issues])
        self.tabs.setTabText(self.issues_tab, f"数据异常 ({len(issues):,})" if report else "数据异常")

    def select_class(self, row, _column):
        coarse = self.classes.item(row, 0).text()
        self.class_filter.setCurrentIndex(self.class_filter.findData(coarse))

    def fill_labels(self):
        coarse = self.class_filter.currentData()
        labels = self.report["labels"] if self.report else []
        fill_table(self.labels, [
            (row["coarse"], row["fine"] or "—", row["label"], row["boxes"], row["images"])
            for row in labels if coarse is None or row["coarse"] == coarse
        ], numeric=True)

    def fill_fine_classes(self):
        rows = self.report["fine_classes"] if self.report else []
        query = self.fine_search.text().strip().casefold()
        if not query:
            matches = rows
        elif self.fine_exact.isChecked():
            matches = [row for row in rows if row["fine"].casefold() == query]
        else:
            matches = [row for row in rows if query in row["fine"].casefold()]
        fill_table(self.fine_classes, [(row["fine"], row["boxes"], row["images"]) for row in matches], numeric=True)
        self.fine_classes.scrollToTop()

        if self.report is None:
            self.fine_matches.clear()
        elif not matches and query:
            self.fine_matches.setText("未找到匹配的小类")
        else:
            self.fine_matches.setText(f"显示 {len(matches):,} / {len(rows):,} 个小类")

    def export_report(self):
        self.save_report(".json", "JSON 文件", write_json)

    def export_excel(self):
        self.save_report(".xlsx", "Excel 工作簿", write_dataset_xlsx)

    def save_report(self, suffix, file_type, writer):
        if self.report is None:
            return
        source = Path(self.report["source"])
        default = source.parent / f"training-dataset-stats{suffix}"
        dialog = QFileDialog(self.tabs, "导出训练数据统计", str(default), f"{file_type} (*{suffix})")
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setDefaultSuffix(suffix[1:])
        if not dialog.exec():
            return
        try:
            path = Path(dialog.selectedFiles()[0])
            if path.suffix.lower() != suffix:
                raise ValueError(f"请使用 {suffix} 文件扩展名。")
            if (suffix == ".json" and path.resolve().is_relative_to(source)
                    and path.exists() and not is_stats_report(read_json(path))):
                raise ValueError("请选择其他文件名，避免覆盖训练数据目录中的原文件。")
            writer(path, self.report)
        except (OSError, ValueError, RuntimeError) as error:
            QMessageBox.warning(self.tabs, "导出失败", str(error))

    def close(self):
        self.timer.stop()
        self.cancel.set()
        self.executor.shutdown(wait=False, cancel_futures=True)
