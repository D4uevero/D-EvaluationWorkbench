"""Browse inference records and start operations on saved detection results."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QInputDialog

from .qt_widgets import button, label
from .review_panel import ReviewPanel


class InferencePage(ReviewPanel):
    def __init__(self, store, layout, calculate, export_annotations=None, calculate_classification=None,
                 classify_saved=None, *, open_defects, records_changed):
        super().__init__(store, layout, calculate, export_annotations=export_annotations,
                         calculate_classification=calculate_classification)
        self.classify_saved = classify_saved
        self.records_changed = records_changed
        self.records = {}
        self.inference_busy = False
        self.reuse_detections_button = button("检测-分类", self.start_saved_classification)
        self.reuse_detections_button.setToolTip("从此记录的原图和检测框裁图，仅运行分类模型。")
        self.record_toolbar.insertWidget(self.record_toolbar.indexOf(self.classification_button), self.reuse_detections_button)
        self.record_toolbar.addWidget(button("查看缺陷复核", open_defects))

        management = QHBoxLayout()
        self.edit_name = button("编辑显示名称", self.edit_display_name)
        self.archive = button("归档记录", self.toggle_archive)
        self.show_archived = QCheckBox("显示已归档")
        self.show_archived.toggled.connect(lambda: self.refresh_record_choices())
        management.addWidget(self.edit_name)
        management.addWidget(self.archive)
        management.addStretch(1)
        management.addWidget(self.show_archived)
        layout.insertLayout(layout.indexOf(self.review_toolbar), management)

        self.weights_path = label("", "muted", wrap=True)
        self.weights_path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.weights_path.hide()
        layout.insertWidget(layout.indexOf(self.review_toolbar), self.weights_path)
        self.update_classification_action()
        self.update_record_actions()

    @staticmethod
    def describe_run(run):
        when = run["created_at"][:19].replace("T", " ")
        weight = run["weights"]
        mode = ("补分类" if "source_run_id" in run else "2×3测试文件" if run.get("tile_comparison") else
                "检测后分类" if run.get("classification_models") else "检测")
        parts = ["已归档"] if run["archived"] else []
        if run["display_name"]:
            parts.append(run["display_name"])
        caption = "  ·  ".join([*parts, when, weight, f"{run['total']} 张", mode])
        return caption, weight

    def set_runs(self, records, preferred=None):
        self.records = {run["id"]: run for run in records if run["status"] == "completed"}
        self.refresh_record_choices(preferred)

    def refresh_record_choices(self, preferred=None):
        records = [run for run in self.records.values() if self.show_archived.isChecked() or not run["archived"]]
        super().set_runs(records, preferred, describe_run=self.describe_run)
        self.update_record_actions()

    def change_run(self):
        super().change_run()
        weight = self.run["weights"] if self.run else ""
        self.weights_path.setText(f"权重文件路径　{weight}" if weight else "")
        self.weights_path.setVisible(bool(weight))
        self.update_classification_action()
        self.update_record_actions()

    def update_record_actions(self):
        run = self.records.get(self.runs.currentData())
        self.edit_name.setEnabled(run is not None)
        self.archive.setEnabled(run is not None)
        self.archive.setText("恢复记录" if run and run["archived"] else "归档记录")

    def edit_display_name(self):
        run = self.records[self.runs.currentData()]
        name, accepted = QInputDialog.getText(self.runs, "编辑显示名称", "显示名称（留空使用默认名称）",
                                              text=run["display_name"])
        if not accepted:
            return
        try:
            self.store.set_display_name(run["id"], name)
        except (OSError, ValueError) as error:
            self.show_notice(f"无法保存显示名称：{error}")
            return
        self.records_changed()
        self.show_notice("已保存显示名称。")

    def toggle_archive(self):
        run = self.records[self.runs.currentData()]
        archived = not run["archived"]
        try:
            self.store.set_archived(run["id"], archived)
        except (OSError, ValueError) as error:
            self.show_notice(f"无法更新归档状态：{error}")
            return
        self.records_changed()
        self.show_notice("已归档。勾选「显示已归档」可查看或恢复。" if archived else "已恢复记录。")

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
