"""Detection metrics and review of the false positives and false negatives in a report."""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QButtonGroup, QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QMessageBox, QSplitter,
    QTabWidget,
)

from .evaluation_feedback import detection_feedback
from .file_io import write_json
from .manual_review import MANUAL_MODE
from .preview import review_image
from .qt_widgets import (
    ALIGN, ImagePreview, button, card, fill_table, image_shortcuts, inference_caption, label, metric_tile, percentage,
    table,
)


ISSUE_NAMES = {"fp": "误检", "fn": "漏检"}
ISSUE_COLORS = {"fp": "#934b00", "fn": "#ad2457"}
PAGE_SIZE = 80


class DetectionReportPages:
    def __init__(self, parent, metrics_layout, review_layout, *, add_feedback, open_feedback):
        self.parent = parent
        self.add_feedback = add_feedback
        self.report = None
        self.issue_page = 0
        self.visible_issues = []
        self.selected_issue = None
        self.preview_mode = "detail"
        self._build_metrics(metrics_layout)
        self._build_review(review_layout, open_feedback)

    def _build_metrics(self, layout):
        toolbar = QHBoxLayout()
        self.report_summary = label("选择推理记录并计算指标。", "muted", wrap=True)
        toolbar.addWidget(self.report_summary, 1)
        self.class_selector = QComboBox()
        self.class_selector.setAccessibleName("统计类别")
        self.class_selector.addItem("全部类别", None)
        self.class_selector.currentIndexChanged.connect(self.change_class)
        toolbar.addWidget(self.class_selector)
        self.export_button = button("导出报告 JSON", self.export_report)
        self.export_button.setEnabled(False)
        toolbar.addWidget(self.export_button)
        layout.addLayout(toolbar)
        metrics = QHBoxLayout()
        self.metric_values = [
            metric_tile(metrics, title, "metric") for title in ("查准率  Precision", "检出率  Recall", "F1 分数")
        ]
        layout.addLayout(metrics)
        box, content = card()
        content.addWidget(label("分类计数", "cardTitle"))
        self.scores = table(("类别", "正确检出", "误检", "漏检", "查准率", "检出率", "F1"))
        self.scores.setMinimumHeight(182)
        self.scores.setMaximumHeight(250)
        content.addWidget(self.scores)
        self.coverage = label("", "muted", wrap=True)
        content.addWidget(self.coverage)
        layout.addWidget(box)
        metadata, details = card()
        details.addWidget(label("评估参数", "cardTitle"))
        self.metadata = label("—", "muted", wrap=True)
        self.metadata.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        details.addWidget(self.metadata)
        layout.addWidget(metadata)
        layout.addStretch()

    def _build_review(self, layout, open_feedback):
        self.defect_notice = label("", "muted", wrap=True)
        layout.addWidget(self.defect_notice)
        tabs = QTabWidget()
        split = QSplitter(Qt.Orientation.Horizontal)
        list_panel, list_box = card()
        list_panel.setMinimumWidth(315)
        filter_row = QHBoxLayout()
        self.issue_kind = QComboBox()
        for title, key in (("全部类型", None), ("误检", "fp"), ("漏检", "fn")):
            self.issue_kind.addItem(title, key)
        self.issue_kind.currentIndexChanged.connect(self.filter_issues)
        filter_row.addWidget(self.issue_kind)
        self.issue_category = label("全部类别", "muted")
        filter_row.addWidget(self.issue_category, 1)
        list_box.addLayout(filter_row)
        self.issue_table = table(("类型", "原图相对路径", "类别"))
        self.issue_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        header = self.issue_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.issue_table.currentCellChanged.connect(self.open_issue)
        list_box.addWidget(self.issue_table, 1)
        pager = QHBoxLayout()
        self.previous_page = button("上一页", lambda: self.change_page(-1))
        self.next_page = button("下一页", lambda: self.change_page(1))
        self.page_number = label("", "muted")
        self.page_number.setAlignment(ALIGN.AlignCenter)
        pager.addWidget(self.previous_page)
        pager.addWidget(self.page_number, 1)
        pager.addWidget(self.next_page)
        list_box.addLayout(pager)
        list_box.addWidget(button("所选条目加入补充清单", self.add_detection_feedback))
        list_box.addWidget(button("查看评估补充清单", open_feedback))
        split.addWidget(list_panel)

        preview_panel, display = card()
        self.preview_title = label("原图预览", "cardTitle", wrap=True)
        display.addWidget(self.preview_title)
        tools = QHBoxLayout()
        self.view_switch = QButtonGroup(self.parent)
        for index, (title, mode) in enumerate((("局部", "detail"), ("整图", "full"))):
            item = button(title, lambda checked=False, name=mode: self.show_preview(name), "segmented")
            item.setCheckable(True)
            self.view_switch.addButton(item, index)
            tools.addWidget(item)
        self.view_switch.button(0).setChecked(True)
        tools.addStretch()
        for name, tone in (("当前框", "selectedLegend"), ("模型框", "modelLegend"), ("人工框", "truthLegend")):
            tools.addWidget(label("■ " + name, tone))
        display.addLayout(tools)
        self.preview = ImagePreview()
        self.preview.reset("选择左侧条目查看原图")
        display.addWidget(self.preview, 1)
        self.preview_details = label("", "muted", wrap=True)
        display.addWidget(self.preview_details)
        split.addWidget(preview_panel)
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 3)
        tabs.addTab(split, "误检与漏检")
        self.exclusions = table(("原图相对路径", "原因"))
        tabs.addTab(self.exclusions, "待标注与异常")
        self.review_tabs = tabs
        layout.addWidget(tabs, 1)
        self.review_shortcuts = image_shortcuts(layout.parentWidget(), self.move_issue_image)
        self.render_issue_page()

    def show_notice(self, message):
        self.defect_notice.setText(message)
        self.defect_notice.setVisible(bool(message))

    def set_report(self, report):
        self.report = report
        message = ""
        if report is None:
            message = "计算检测评估指标后，可在这里查看对应的误检和漏检。"
        elif report.get("tile_comparison") and not report["summary"]["evaluated"]:
            message = "没有可参与比对的裁片，请查看「待标注与异常」。"
        elif not report["issues"]:
            message = "当前报告中误检 0 项，漏检 0 项。"
        self.show_notice(message)
        manual = bool(report and report.get("mode") == MANUAL_MODE)
        self.review_tabs.setTabText(1, "待复核与异常" if manual else "待标注与异常")
        self.class_selector.blockSignals(True)
        self.class_selector.clear()
        self.class_selector.addItem("全部类别", None)
        self.export_button.setEnabled(report is not None)
        if report:
            for entry in report["classes"]:
                self.class_selector.addItem(entry["label"], entry["label"])
            summary, parameters = report["summary"], report["parameters"]
            mode = "裁片直接推理" if parameters.get("grid") == [1, 1] else "2×3"
            settings = f"{mode}  ·  {inference_caption(parameters)}"
            if manual:
                pending = summary.get("review_pending", summary["inferred"] - summary["evaluated"])
                reviewed_empty = summary.get("reviewed_empty_predictions", summary["empty_predictions"])
                self.report_summary.setText(f"人工复核  ·  已确认 {summary['evaluated']} / {summary['inferred']} 张"
                                            f"  ·  待确认 {pending} 张")
                self.coverage.setText(f"无框图已复核 {reviewed_empty} 张  ·  推理失败 {summary['inference_failed']} 张")
                self.metadata.setText(f"模型权重　{report['weights']}\n逐图确认模型框和手绘漏检框\n{settings}")
            elif report.get("tile_comparison"):
                label_level = "按大类" if parameters["label_level"] == "coarse" else "按完整标签"
                self.report_summary.setText(f"2×3测试文件  ·  参与统计 {summary['evaluated']} / {summary['images']} 张裁片"
                                            f"  ·  {label_level}")
                self.coverage.setText(f"OK 图 {summary['confirmed_ok']} 张"
                                      f"  ·  OK 图有预测框 {summary['ok_with_predictions']} 张"
                                      f"  ·  缺人工 JSON 按 OK {summary['evaluated_missing_annotations']} 张"
                                      f"  ·  待确认 {summary['pending']} 张"
                                      f"  ·  标注无效 {summary['annotation_invalid']} 张"
                                      f"  ·  推理失败 {summary['inference_failed']} 张"
                                      f"  ·  推理记录不可用 {summary['prediction_invalid']} 张")
                self.metadata.setText(f"模型权重　{report['weights']}\n人工标注　{report['annotations']}\n"
                                      f"{settings}  ·  匹配 IoU {parameters['match_iou']:.2f}")
            else:
                self.report_summary.setText(f"人工标注比对  ·  参与统计 {summary['evaluated']} 张  ·  有模型框 "
                                            f"{summary['with_predictions']} 张  ·  扫描原图 {summary['images']} 张")
                ok_summary = (f"OK 图 {summary['confirmed_ok']} 张  ·  OK 图有预测框 {summary['ok_with_predictions']} 张"
                              if "confirmed_ok" in summary else
                              f"纳入模型无框图 {summary['evaluated_empty_predictions']} 张")
                self.coverage.setText(ok_summary +
                                      f"  ·  缺人工 JSON 按空标注 {summary['evaluated_missing_annotations']} 张"
                                      f"  ·  待标注 {summary['pending']} 张"
                                      f"  ·  推理失败 {summary['inference_failed']} 张"
                                      f"  ·  标注无效 {summary['annotation_invalid']} 张"
                                      f"  ·  推理记录不可用 {summary['prediction_invalid']} 张")
                self.metadata.setText(f"模型权重　{report['weights']}\n人工标注　{report['annotations']}\n"
                                      f"{settings}  ·  匹配 IoU {parameters['match_iou']:.2f}")
            fill_table(self.exclusions, [
                (entry["image"], "；".join(problem[1] for problem in entry["problems"]))
                for entry in report["images"] if entry["problems"]
            ])
        else:
            self.report_summary.setText("选择推理记录并计算指标。")
            self.coverage.clear()
            self.metadata.setText("—")
            fill_table(self.exclusions, [])
        self.class_selector.blockSignals(False)
        self.class_selector.setEnabled(bool(report))
        self.change_class()

    def change_class(self):
        category = self.class_selector.currentData()
        rows = []
        if self.report:
            classes = self.report["classes"]
            rows = [entry for entry in classes if entry["label"] == category] if category else [
                {"label": "总体", **self.report["overall"]}, *classes,
            ]
        score = rows[0] if rows else {}
        for key, widget in zip(("precision", "recall", "f1"), self.metric_values):
            widget.setText(percentage(score.get(key)))
        fill_table(self.scores, [
            (row["label"], row["tp"], row["fp"], row["fn"],
             percentage(row["precision"]), percentage(row["recall"]), percentage(row["f1"]))
            for row in rows
        ])
        self.filter_issues()

    def filter_issues(self):
        category = self.class_selector.currentData()
        self.issue_category.setText(category or "全部类别")
        self.issue_page = 0
        self.visible_issues = []
        if self.report:
            choice = self.issue_kind.currentData()
            for index, item in enumerate(self.report["issues"]):
                if (not choice or item["type"] == choice) and (not category or self.issue_box(item)["label"] == category):
                    self.visible_issues.append(index)
        self.render_issue_page()

    def issue_box(self, item):
        image = self.report["images"][item["image_index"]]
        key = "predictions" if item["type"] == "fp" else "truth"
        return image[key][item["box_index"]]

    def change_page(self, offset):
        self.issue_page += offset
        self.render_issue_page()

    def move_issue_image(self, step):
        if not self.visible_issues:
            return
        row = self.issue_table.currentRow()
        if row < 0:
            self.issue_table.setCurrentCell(0, 0)
            return
        current = self.issue_page * PAGE_SIZE + row
        issue = self.report["issues"][self.visible_issues[current]]
        for offset in range(current + step, len(self.visible_issues) if step > 0 else -1, step):
            candidate = self.report["issues"][self.visible_issues[offset]]
            if candidate["image_index"] != issue["image_index"]:
                page, target = divmod(offset, PAGE_SIZE)
                if page != self.issue_page:
                    self.issue_page = page
                    self.render_issue_page()
                self.issue_table.setCurrentCell(target, 0)
                return

    def render_issue_page(self):
        self.issue_table.blockSignals(True)
        count = len(self.visible_issues)
        start = self.issue_page * PAGE_SIZE
        rows = []
        types = []
        for index in self.visible_issues[start:start + PAGE_SIZE]:
            issue = self.report["issues"][index]
            image = self.report["images"][issue["image_index"]]
            rows.append((ISSUE_NAMES[issue["type"]], image["image"], self.issue_box(issue)["label"]))
            types.append(issue["type"])
        fill_table(self.issue_table, rows)
        for row, kind in enumerate(types):
            self.issue_table.item(row, 0).setForeground(QColor(ISSUE_COLORS[kind]))
        self.issue_table.clearSelection()
        self.issue_table.setCurrentCell(-1, -1)
        self.issue_table.blockSignals(False)
        pages = (count + PAGE_SIZE - 1) // PAGE_SIZE
        self.page_number.setText(f"{self.issue_page + 1} / {pages}  ·  {count} 条" if count else "暂无条目")
        self.previous_page.setEnabled(self.issue_page > 0)
        self.next_page.setEnabled(self.issue_page + 1 < pages)
        self.selected_issue = None
        self.preview_title.setText("原图预览")
        self.preview_details.clear()
        self.preview.reset("选择左侧条目查看原图")

    def open_issue(self, row, _column, prior_row, _prior_column):
        if row < 0 or row == prior_row:
            return
        self.selected_issue = self.visible_issues[self.issue_page * PAGE_SIZE + row]
        issue = self.report["issues"][self.selected_issue]
        image = self.report["images"][issue["image_index"]]
        box = self.issue_box(issue)
        coordinates = ", ".join(f"{value:g}" for value in box["xyxy"])
        self.preview_title.setText(f"{ISSUE_NAMES[issue['type']]} · {image['image']}")
        self.preview_details.setText(f"{box['label']}  ·  原图 {image['size'][0]}×{image['size'][1]}  ·  [{coordinates}]")
        self.show_preview(self.preview_mode)

    def show_preview(self, mode):
        self.preview_mode = mode
        self.view_switch.button(0 if mode == "detail" else 1).setChecked(True)
        if self.selected_issue is None:
            return
        try:
            data = review_image(self.report, self.selected_issue, mode)
        except (OSError, ValueError) as error:
            self.preview.reset(str(error))
        else:
            self.preview.show_image(data)

    def export_report(self):
        if self.report is None:
            return
        filename = f"pcb-evaluation-{self.report['run_id']}-{self.report['id']}.json"
        path, _ = QFileDialog.getSaveFileName(self.parent, "导出评估报告", filename, "JSON 文件 (*.json)")
        if path:
            try:
                write_json(Path(path), self.report)
            except OSError as error:
                QMessageBox.warning(self.parent, "导出失败", str(error))

    def add_detection_feedback(self):
        indices = [self.visible_issues[self.issue_page * PAGE_SIZE + row.row()]
                   for row in self.issue_table.selectionModel().selectedRows()]
        if indices and self.report:
            try:
                added = self.add_feedback(detection_feedback(self.report, indices))
            except (OSError, ValueError, KeyError) as error:
                QMessageBox.warning(self.parent, "加入补充清单失败", str(error))
                return
            self.show_notice(f"已加入 {added} 条评估记录。可在「补充数据 → 评估样本回流」确认样本。")
