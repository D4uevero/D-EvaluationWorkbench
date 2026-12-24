"""Browse inference records and start operations on saved detection results."""

from PySide6.QtCore import Qt

from .qt_widgets import button, label
from .review_panel import ReviewPanel


class InferencePage(ReviewPanel):
    def __init__(self, store, layout, calculate, export_annotations=None, calculate_classification=None,
                 classify_saved=None, *, open_defects):
        super().__init__(store, layout, calculate, export_annotations=export_annotations,
                         calculate_classification=calculate_classification)
        self.classify_saved = classify_saved
        self.inference_busy = False
        self.reuse_detections_button = button("检测-分类", self.start_saved_classification)
        self.reuse_detections_button.setToolTip("从此记录的原图和检测框裁图，仅运行分类模型。")
        self.record_toolbar.insertWidget(self.record_toolbar.indexOf(self.classification_button), self.reuse_detections_button)
        self.record_toolbar.addWidget(button("查看缺陷复核", open_defects))
        self.weights_path = label("", "muted", wrap=True)
        self.weights_path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.weights_path.hide()
        layout.insertWidget(layout.indexOf(self.review_toolbar), self.weights_path)
        self.update_classification_action()

    @staticmethod
    def describe_run(run):
        when = run["created_at"][:19].replace("T", " ")
        weight = run["weights"]
        mode = ("补分类" if "source_run_id" in run else "2×3测试文件" if run.get("tile_comparison") else
                "检测后分类" if run.get("classification_models") else "检测")
        return f"{when}  ·  {weight}  ·  {run['total']} 张  ·  {mode}", weight

    def set_runs(self, records, preferred=None):
        super().set_runs(records, preferred, describe_run=self.describe_run)

    def change_run(self):
        super().change_run()
        weight = self.run["weights"] if self.run else ""
        self.weights_path.setText(f"权重文件路径　{weight}" if weight else "")
        self.weights_path.setVisible(bool(weight))
        self.update_classification_action()

    def set_inference_busy(self, busy):
        self.inference_busy = busy
        self.update_classification_action()

    def update_classification_action(self):
        images = self.run["images"] if self.run else ()
        self.reuse_detections_button.setEnabled(
            not self.inference_busy and any(record["state"] == "ok" and record.get("boxes") for record in images)
        )

    def start_saved_classification(self):
        if self.classify_saved and self.run and not self.inference_busy:
            self.classify_saved(self.run["id"])
