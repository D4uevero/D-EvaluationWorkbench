"""Desktop dialogs for classifier settings and evaluation output."""

import os
from pathlib import Path

from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QHBoxLayout, QMessageBox,
    QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from .classification import CLASSIFICATION_OUTCOMES, ROUTES, display_label
from .evaluation_feedback import FINDINGS
from .file_io import write_json
from .qt_widgets import PathField, button, card, fill_table, label, percentage, table


def default_models():
    project = Path(os.environ.get("PCB_EVALUATION_HOME") or Path.cwd()).resolve()
    production = project.parent.parent / "pcb_0915" / "models" / "pcb_defect"
    models = {}
    for route in ROUTES:
        path = production / f"{route}.pt"
        models[route] = {"weights": str(path) if path.is_file() else "", "imgsz": 512, "confidence": None}
    return models


def editable_models(models):
    return {
        route: {"weights": spec["weights"], "imgsz": spec["imgsz"],
                "confidence": None if spec.get("inherit_confidence") else spec["confidence"]}
        for route, spec in models.items()
    }


def configure_classifiers(parent, settings, apply_text="应用", *, edit_weights=True):
    dialog = QDialog(parent)
    dialog.setWindowTitle("检测后分类 · 权重与参数" if edit_weights else "分类参数")
    if edit_weights:
        dialog.resize(780, 370)
    layout = QVBoxLayout(dialog)
    if edit_weights:
        layout.addWidget(label("按检测粗类配置分类模型。权重留空时，该粗类沿用检测结果。", "muted"))
    controls = {}
    for route in ROUTES:
        spec = settings.get(route, {})
        frame, inner = card()
        row = QHBoxLayout()
        weights = None
        if edit_weights:
            weights = PathField(f"{route} 分类权重", "选择 .pt 分类权重", "PyTorch 权重 (*.pt)")
            weights.input.setText(spec.get("weights", ""))
            row.addWidget(weights, 1)
        else:
            row.addWidget(label(route, "fieldLabel"), 1)
        size = QSpinBox()
        size.setRange(32, 2**31 - 1)
        size.setSingleStep(32)
        size.setValue(spec.get("imgsz", 512))
        conf = QDoubleSpinBox()
        conf.setDecimals(3)
        conf.setRange(-0.001, 1.0)
        conf.setSingleStep(0.01)
        conf.setSpecialValueText("跟随检测")
        conf.setValue(-0.001 if spec.get("confidence") is None else spec["confidence"])
        for title, control in (("分类尺寸", size), ("分类置信度", conf)):
            field = QVBoxLayout()
            name = label(title, "fieldLabel")
            name.setBuddy(control)
            field.addWidget(name)
            field.addWidget(control)
            row.addLayout(field)
        inner.addLayout(row)
        layout.addWidget(frame)
        controls[route] = (weights, size, conf)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    buttons.button(QDialogButtonBox.StandardButton.Ok).setText(apply_text)
    buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    models = {}
    for route, (field, size, conf) in controls.items():
        weights = field.input.text().strip() if field else settings.get(route, {}).get("weights", "")
        if weights or not edit_weights:
            models[route] = {"weights": weights, "imgsz": size.value(),
                             "confidence": None if conf.value() < 0 else conf.value()}
    return models


class ClassificationReportDialog(QDialog):
    def __init__(self, parent, report, *, add_feedback=None):
        super().__init__(parent)
        self.report = report
        self.add_feedback = add_feedback
        self.findings = []
        self.setWindowTitle("分类模型指标")
        self.resize(850, 610)
        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        header.addWidget(label("分类模型指标", "pageTitle"), 1)
        self.route = QComboBox()
        self.route.addItem("全部入口", None)
        for route in report["routes"]:
            self.route.addItem(route, route)
        header.addWidget(self.route)
        header.addWidget(button("导出报告 JSON", self.export))
        layout.addLayout(header)
        self.coverage = label("", "muted", wrap=True)
        self.accuracy = label("", "cardTitle", wrap=True)
        layout.addWidget(self.coverage)
        self.outcomes = table(("统计范围", *CLASSIFICATION_OUTCOMES.values()))
        self.outcomes.setFixedHeight(110)
        layout.addWidget(self.outcomes)
        layout.addWidget(self.accuracy)
        layout.addWidget(label("预测与真值一致计分类正确。缺陷判成另一细类计分类错误，判为无缺陷计分类漏检。无缺陷判为缺陷计分类误检。",
                               "muted", wrap=True))
        layout.addWidget(label("按已标真值且有分类输出的框计数。Top-1 包含转人工前的预测。", "muted", wrap=True))
        self.classes = table(("细类", "模型预测", "已评分真值", "查准率", "召回率", "F1"))
        self.confusion = table(("真实细类", "预测细类", "数量"))
        tabs = QTabWidget()
        tabs.addTab(self.classes, "细类统计")
        tabs.addTab(self.confusion, "混淆明细")
        self.feedback_table = None
        if add_feedback is not None:
            feedback = QWidget()
            feedback_layout = QVBoxLayout(feedback)
            self.feedback_table = table(("原图", "检测框", "结果", "模型预测", "真实细类"))
            self.feedback_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
            feedback_layout.addWidget(self.feedback_table, 1)
            actions = QHBoxLayout()
            self.feedback_status = label("", "muted")
            actions.addWidget(self.feedback_status, 1)
            actions.addWidget(button("所选条目加入补充清单", self.queue_feedback))
            feedback_layout.addLayout(actions)
            tabs.addTab(feedback, "错类与误漏检")
        layout.addWidget(tabs, 1)
        self.route.currentIndexChanged.connect(self.update_summary)
        self.update_summary()

    def update_summary(self):
        route = self.route.currentData()
        result = self.report["routes"][route] if route else self.report["overall"]
        self.coverage.setText(f"分类候选 {result['total']} 个 · 已标真值 {result['reviewed']} 个"
                              f" · 转人工 {result['manual']} 个 · 分类失败 {result['errors']} 个")
        fill_table(self.outcomes, [
            (title, *(result[key][outcome] for outcome in CLASSIFICATION_OUTCOMES))
            for title, key in (("Top-1 预测", "top1_outcomes"), ("自动判定", "automatic_outcomes"))
        ])
        self.accuracy.setText(
            f"Top-1 准确率 {percentage(result['top1_accuracy'])}（{result['scored']} 个）"
            f" · 自动判定准确率 {percentage(result['automatic_accuracy'])}（{result['automatic_scored']} 个）"
            f" · 自动覆盖率 {percentage(result['automatic_coverage'])}"
        )
        fill_table(self.classes, [
            (display_label(row["label"]), row["predicted"], row["truth"],
             percentage(row["precision"]), percentage(row["recall"]), percentage(row["f1"]))
            for row in result["classes"]
        ])
        fill_table(self.confusion, [
            (display_label(row["truth"]), display_label(row["predicted"]), row["count"])
            for row in result["confusion"]
        ])
        if self.feedback_table is not None:
            self.findings = [item for item in self.report.get("reviewed_boxes", [])
                             if item.get("top1_outcome") in FINDINGS and (not route or item["route"] == route)]
            fill_table(self.feedback_table, [(item["image"], item["box_index"] + 1, FINDINGS[item["top1_outcome"]],
                                              display_label(item["predicted"]), display_label(item["truth"]))
                                             for item in self.findings])

    def queue_feedback(self):
        selected = [self.findings[index.row()] for index in self.feedback_table.selectionModel().selectedRows()]
        if selected:
            try:
                added = self.add_feedback(self.report, selected)
            except (OSError, ValueError, KeyError) as error:
                self.feedback_status.setText(f"加入失败：{error}")
            else:
                self.feedback_status.setText(f"已加入 {added} 条。可在「评估样本回流」确认。")

    def export(self):
        name = f"pcb-classification-{self.report['run_id']}-{self.report['id']}.json"
        path, _ = QFileDialog.getSaveFileName(self, "导出分类报告", name, "JSON 文件 (*.json)")
        if path:
            try:
                write_json(Path(path), self.report)
            except OSError as error:
                QMessageBox.warning(self, "导出失败", str(error))
