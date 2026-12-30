"""Review the evaluation supplement list before publishing an incremental batch."""

from collections import defaultdict

from PySide6.QtWidgets import QAbstractItemView, QHBoxLayout, QMessageBox, QVBoxLayout, QWidget

from .evaluation_feedback import FINDINGS, prepare_feedback_batch
from .qt_widgets import PathField, button, fill_table, table
from .workbench_widgets import WorkbenchTask, add_processing_threads


class FeedbackPage:
    def __init__(self, layout, queue, catalog, tasks, output, handoff, browse):
        self.panel = layout.parentWidget()
        self.queue, self.catalog, self.handoff, self.browse = queue, catalog, handoff, browse
        self.groups = []
        self.result = None
        controls = QWidget()
        box = QVBoxLayout(controls)
        self.output = PathField("补充批次保存位置", "选择用于新增待训练样本的位置")
        self.output.input.setText(str(output))
        box.addWidget(self.output)
        self.items = table(("原图相对路径", "问题类型", "类别与复核结果", "原图目录"))
        self.items.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        box.addWidget(self.items, 1)
        actions = QHBoxLayout()
        actions.addWidget(button("全选", self.items.selectAll))
        self.workers = add_processing_threads(actions, "evaluationFeedback/processingThreads")
        actions.addWidget(button("确认所选并生成补充批次…", self.prepare, "primary"))
        self.review_button = button("浏览批次并补标", self.open_result)
        self.next_button = button("交给增量划分…", self.open_incremental)
        for control in (self.review_button, self.next_button):
            control.setEnabled(False)
            actions.addWidget(control)
        self.catalog.changed.connect(self.update_result_actions)
        box.addLayout(actions)
        layout.addWidget(controls, 1)
        self.job = WorkbenchTask(layout, "生成评估补充批次", tasks, controls=controls)

    def refresh(self):
        try:
            records = self.queue.load()
        except (OSError, ValueError, KeyError) as error:
            self.job.status.setText(f"补充清单无法读取：{error}")
            return
        groups = defaultdict(list)
        for record in records:
            groups[(record["root"], record["image"])].append(record)
        self.groups = list(groups.values())
        fill_table(self.items, [(rows[0]["image"], "、".join(dict.fromkeys(FINDINGS[row["kind"]] for row in rows)),
                                "、".join(dict.fromkeys(row["label"] for row in rows)), rows[0]["root"])
                               for rows in self.groups])
        if not self.groups:
            self.job.status.setText("可从检测复核和分类错误明细加入评估样本。")

    def prepare(self):
        selected = [self.groups[index.row()] for index in self.items.selectionModel().selectedRows()]
        output = self.output.input.text().strip()
        if not selected or not output:
            self.job.status.setText("请选择要补充的原图和批次保存位置。")
            return
        if QMessageBox.question(
            self.panel, "确认补充样本", f"生成包含 {len(selected)} 张原图的补充批次？"
            "\n已有完整人工真值的图片可直接划分，其余图片可在批次中补标或确认。"
        ) == QMessageBox.StandardButton.Yes:
            self.job.start("正在生成补充批次…", prepare_feedback_batch, self.finished,
                           [record for group in selected for record in group], output,
                           progress=self.job.progress.record, workers=self.workers.value(), show_counts=True)

    def finished(self, result):
        self.result, records, errors = result
        self.catalog.add(self.result)
        pending = sum(row["needs_review"] for row in records)
        self.job.status.setText(f"已生成 {len(records)} 张图片 · {pending} 张待补标或确认 · {self.result.root}")
        if errors:
            QMessageBox.warning(self.panel, "补充批次异常", "\n".join(errors))

    def update_result_actions(self):
        available = self.catalog.contains(self.result)
        self.review_button.setEnabled(available)
        self.next_button.setEnabled(available)

    def open_result(self):
        if self.catalog.contains(self.result):
            self.browse(self.result)

    def open_incremental(self):
        if self.catalog.contains(self.result):
            self.handoff(self.result)

    def close(self):
        self.job.close()
