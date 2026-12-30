"""Import and review saved production decisions in the desktop app."""

from pathlib import Path
import sqlite3

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QAbstractItemView, QComboBox, QHBoxLayout, QTabWidget, QVBoxLayout, QWidget

from .evaluation_feedback import production_feedback
from .production import ProductionRuns, calculate_production_report
from .qt_widgets import PathField, WorkProgress, button, card, fill_table, label, percentage, show_skipped_manifests, table
from .review_panel import ReviewPanel
from .tasks import TaskExecutor
from .workbench_widgets import add_processing_threads


ISSUE_NAMES = {"fp": "误检", "fn": "漏检", "wrong_class": "类别判错"}


class ProductionPage:
    def __init__(self, root, layout, *, tasks=None, add_feedback=None):
        self.store = ProductionRuns(root, tasks=tasks)
        self.executor = TaskExecutor("生产结果导入或指标计算", self.store.tasks, thread_name_prefix="production-evaluation")
        self.pending = None
        self.report = None
        self.review_revision = 0
        self.visible_issues = []
        self.add_feedback = add_feedback

        controls = QHBoxLayout()
        self.directory = PathField("生产会话目录", "选择包含生产逐帧 JSON 和同名原图的目录")
        self.import_button = button("导入生产结果", self.start_import, "primary")
        controls.addWidget(self.directory, 1)
        self.workers = add_processing_threads(controls, "production/processingThreads")
        controls.addWidget(self.import_button, alignment=Qt.AlignmentFlag.AlignBottom)
        layout.addLayout(controls)
        self.run_warnings = label("", "taskStatus", wrap=True)
        self.run_warnings.hide()
        layout.addWidget(self.run_warnings)
        self.status = label("", "muted", wrap=True)
        self.status.hide()
        layout.addWidget(self.status)
        self.progress = WorkProgress("生产评估进度")
        layout.addWidget(self.progress)

        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        review_page = QWidget()
        self.review = ReviewPanel(self.store, QVBoxLayout(review_page), self.start_report,
                                  production=True, review_saved=self.review_changed)
        self.tabs.addTab(review_page, "人工复判")
        self.tabs.addTab(self.create_report(), "指标与明细")
        self.tabs.currentChanged.connect(self.focus_review)
        self.review.runs.currentIndexChanged.connect(self.run_changed)

        self.timer = QTimer(layout.parentWidget())
        self.timer.setInterval(50)
        self.timer.timeout.connect(self.finish_task)
        self.load_runs()
        self.run_changed()

    def load_runs(self, preferred=None):
        skipped = []
        self.review.set_runs(self.store.list(skipped=skipped), preferred, describe_run=self.describe_run)
        show_skipped_manifests(self.run_warnings, skipped)

    @staticmethod
    def describe_run(run):
        when = run["created_at"][:19].replace("T", " ")
        return f"{when}  ·  {Path(run['source']).name}  ·  {run['total']} 张", run["source"]

    def create_report(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self.coverage = label("", "muted", wrap=True)
        layout.addWidget(self.coverage)
        scores = QHBoxLayout()
        for name, title in (("detection_score", "总体检出率"), ("classification_score", "已检出缺陷的分类正确率")):
            tile, content = card()
            content.addWidget(label(title, "fieldLabel"))
            value = label("—", "cardTitle")
            content.addWidget(value)
            setattr(self, name, value)
            scores.addWidget(tile, 1)
        layout.addLayout(scores)
        layout.addWidget(label("按类别统计 · 位置和类别均正确才计为正确检出", "muted"))
        self.classes = table(("类别", "TP", "FP", "FN", "查准率", "召回率", "F1"))
        layout.addWidget(self.classes, 1)

        self.detail_tabs = QTabWidget()
        detail = QWidget()
        details = QVBoxLayout(detail)
        filters = QHBoxLayout()
        self.issue_kind = QComboBox()
        self.issue_kind.addItem("全部问题", None)
        for kind, name in ISSUE_NAMES.items():
            self.issue_kind.addItem(name, kind)
        self.issue_kind.currentIndexChanged.connect(self.fill_issues)
        filters.addWidget(self.issue_kind)
        filters.addWidget(label("双击查看对应原图和框", "muted"), 1)
        details.addLayout(filters)
        self.issues = table(("问题", "图片", "生产判定", "生产类别", "真实类别"))
        self.issues.cellDoubleClicked.connect(self.open_issue)
        details.addWidget(self.issues)
        if self.add_feedback is not None:
            self.issues.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
            details.addWidget(button("所选条目加入补充清单", self.queue_feedback))
        self.detail_tabs.addTab(detail, "误检、漏检与错类")
        self.anomalies = table(("逐帧 JSON", "生产判定", "原因"))
        self.detail_tabs.addTab(self.anomalies, "导入与复核异常")
        layout.addWidget(self.detail_tabs, 2)
        return page

    def show_status(self, message):
        self.status.setText(message)
        self.status.setVisible(bool(message))

    def start_import(self):
        if self.pending is not None:
            return
        self.import_button.setEnabled(False)
        self.workers.setEnabled(False)
        self.show_status("正在读取逐帧 JSON 和原图…")
        self.progress.begin()
        future = self.executor.submit(self.store.import_directory, self.directory.input.text(),
                                      progress=self.progress.record, workers=self.workers.value())
        self.pending = ("import", future, None)
        self.timer.start()

    def start_report(self, run_id):
        if self.pending is not None:
            return
        self.import_button.setEnabled(False)
        self.workers.setEnabled(False)
        self.review.set_calculating(True)
        self.show_status("正在计算生产指标…")
        self.progress.begin()
        future = self.executor.submit(calculate_production_report, self.store, run_id,
                                      progress=self.progress.record, workers=self.workers.value())
        self.pending = ("report", future, (run_id, self.review_revision))
        self.timer.start()

    def finish_task(self):
        if self.pending is None:
            return
        if not self.pending[1].done():
            self.progress.refresh()
            return
        kind, result, snapshot = self.pending
        self.pending = None
        self.timer.stop()
        self.import_button.setEnabled(True)
        self.workers.setEnabled(True)
        self.review.set_calculating(False)
        try:
            value = result.result()
            self.progress.complete()
            if kind == "import":
                self.load_runs(value)
                self.tabs.setCurrentIndex(0)
                self.focus_review(0)
                self.run_changed()
            elif snapshot == (self.review.runs.currentData(), self.review_revision):
                self.show_status("")
                self.display_report(value)
                self.tabs.setCurrentIndex(1)
            else:
                self.show_status("复判记录已更新，请重新计算生产指标。")
        except (OSError, ValueError, OverflowError, sqlite3.Error) as error:
            self.progress.hide()
            action = "导入" if kind == "import" else "计算"
            self.show_status(f"{action}失败：{error}")

    def run_changed(self):
        run = self.review.run
        self.display_report(None)
        if run:
            self.show_status(f"{run['total']} 帧可复判 · {len(run['anomalies'])} 条异常")

    def review_changed(self):
        self.review_revision += 1
        if self.report is not None:
            self.display_report(None)

    def focus_review(self, index):
        if index == 0:
            self.review.focus_first_image()

    def display_report(self, report):
        self.report = report
        run = self.review.run
        notice = "确认至少一帧后，点击「计算生产指标」。" if run else "请先导入生产结果。"
        detection = classification = "—"
        if report:
            notice = (f"已复判 {report['reviewed']} / {report['total']} 帧 · 待复判 {report['pending']} 帧"
                      f" · 其中已复判 OK {report['reviewed_ok']} 帧、无框 {report['reviewed_empty']} 帧")
            detection = f"{percentage(report['detection_recall'])}  ({report['detected']} / {report['defects']})"
            classification = (f"{percentage(report['classification_accuracy'])}  "
                              f"({report['classified_correctly']} / {report['detected']})")
        self.coverage.setText(notice)
        self.detection_score.setText(detection)
        self.classification_score.setText(classification)
        fill_table(self.classes, [
            (row["label"], row["tp"], row["fp"], row["fn"], *(percentage(row[key]) for key in ("precision", "recall", "f1")))
            for row in (report["classes"] if report else [])
        ])
        self.fill_issues()
        anomalies = (report or run or {}).get("anomalies", [])
        fill_table(self.anomalies, [(row["file"], row["decision"] or "—", row["reason"]) for row in anomalies])
        self.detail_tabs.setTabText(1, f"导入与复核异常 ({len(anomalies)})")

    def fill_issues(self):
        kind = self.issue_kind.currentData()
        self.visible_issues = [row for row in (self.report["issues"] if self.report else [])
                               if kind is None or kind == row["type"]]
        fill_table(self.issues, [
            (ISSUE_NAMES[row["type"]], Path(row["image"]).name, row["decision"], row["predicted"] or "—", row["actual"] or "—")
            for row in self.visible_issues
        ])
        for index, row in enumerate(self.visible_issues):
            self.issues.item(index, 1).setToolTip(row["image"])
        self.detail_tabs.setTabText(0, f"误检、漏检与错类 ({len(self.visible_issues)})")

    def open_issue(self, row, _column):
        issue = self.visible_issues[row]
        self.tabs.setCurrentIndex(0)
        self.review.focus_production_issue(issue["image"], issue["box"])

    def queue_feedback(self):
        selected = [self.visible_issues[index.row()] for index in self.issues.selectionModel().selectedRows()]
        if selected and self.report and self.review.run:
            try:
                added = self.add_feedback(production_feedback(self.report, selected, self.review.run))
            except (OSError, ValueError, KeyError) as error:
                self.show_status(f"加入补充清单失败：{error}")
            else:
                self.show_status(f"已加入 {added} 条。可在「评估样本回流」确认。")

    def close(self):
        self.timer.stop()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.review.close()
        self.store.close()
