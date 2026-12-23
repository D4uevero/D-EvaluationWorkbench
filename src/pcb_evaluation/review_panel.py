"""Review images, boxes, and annotations in evaluation and production records."""

from copy import deepcopy
from pathlib import Path
import sqlite3

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup, QComboBox, QHBoxLayout, QHeaderView, QInputDialog, QLineEdit, QSplitter, QVBoxLayout, QWidget,
)

from .classification import CLASSIFICATION_OUTCOMES, NORMAL, STATUS_NAMES, classification_outcome, display_label, fine_label
from .evaluation import CLASSES, read_prediction_data
from .manual_review import ReviewConflict, ReviewStore, new_review, production_label, validate_review, validated_fine_truth
from .preview import PREDICTION_COLORS, SELECTED_COLOR, preview_frame
from .qt_widgets import ImagePreview, TableReviewKeys, button, card, fill_table, image_shortcuts, label, table
from .tasks import TaskExecutor


PAGE_SIZE = 100
DECISIONS = {None: "待判定", "tp": "正确检出", "fp": "误检", "fn": "漏检", "wrong_class": "类别判错"}
DECISION_COLORS = {"tp": "#55e3a4", "fp": "#ff777d", "fn": "#ff93cb", "wrong_class": "#ffb067"}
CLASSIFICATION_REVIEWABLE = ("normal", "defect", "manual")
CLASSIFICATION_KEYS = {"Q": "correct", "E": "false_alarm", "R": "missed_defect", "F": "wrong_class"}


def load_prediction_preview(run_dir, source, record):
    from PIL.ImageQt import ImageQt

    boxes, classifications = read_prediction_data(run_dir, record)
    retry = "请重新导入生产结果" if "production_boxes" in record else "请重新运行推理"
    frame, _map_box = preview_frame(Path(source) / record["image"], record["version"],
                                    maximum_size=(4600, 4600), retry=retry)
    return boxes, classifications, ImageQt(frame)


class ReviewPanel:
    def __init__(self, store, layout, calculate, *, export_annotations=None, calculate_classification=None,
                 production=False, review_saved=None):
        self.store = store
        self.production = production
        self.calculate = calculate
        self.export_annotations = export_annotations
        self.calculate_classification = calculate_classification
        self.review_saved = review_saved
        self.run = None
        self.entries = []
        self.page = 0
        self.record = None
        self.boxes = []
        self.classifications = []
        self.classification_total = 0
        self.classification_labels = []
        self.classification_indices = {}
        self.selected_box = None
        self.detail = False
        self.review_store = None
        self.reviews = {}
        self.draft = None
        self.revision = 0
        self.calculating = False
        self.classifying = False
        self.exporting = False
        self.preview_loader = TaskExecutor(None, store.tasks, thread_name_prefix="image-preview")
        self.pending_preview = None
        self.pending_box = None
        self.preview_timer = QTimer(layout.parentWidget())
        self.preview_timer.setInterval(30)
        self.preview_timer.timeout.connect(self.finish_preview)

        toolbar = self.record_toolbar = QHBoxLayout()
        run_label = label("生产导入记录" if production else "推理记录", "fieldLabel")
        toolbar.addWidget(run_label)
        self.runs = QComboBox()
        run_label.setBuddy(self.runs)
        self.runs.setMinimumContentsLength(18)
        self.runs.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        toolbar.addWidget(self.runs, 1)
        self.manual = button("人工复核", role="segmented")
        self.manual.setCheckable(True)
        self.manual.toggled.connect(self.toggle_review)
        toolbar.addWidget(self.manual)
        self.classification_button = button("计算分类指标", self.open_classification_report, "primary")
        self.classification_button.hide()
        toolbar.addWidget(self.classification_button)
        layout.addLayout(toolbar)
        self.review_toolbar = QWidget()
        review_toolbar = QHBoxLayout(self.review_toolbar)
        review_toolbar.setContentsMargins(0, 0, 0, 0)
        self.review_progress = label("", "muted")
        review_toolbar.addWidget(self.review_progress, 1)
        self.export_annotations_button = button("导出人工标注", self.export_review)
        review_toolbar.addWidget(self.export_annotations_button)
        self.calculate_button = button("计算生产指标" if production else "计算检测复核指标",
                                       self.calculate_review, "primary")
        review_toolbar.addWidget(self.calculate_button)
        self.review_toolbar.hide()
        layout.addWidget(self.review_toolbar)
        self.classification_fields = self.make_classification_controls()
        layout.addWidget(self.classification_fields)
        self.notice = label("", "muted", wrap=True)
        self.notice.hide()
        layout.addWidget(self.notice)

        panel = QSplitter(Qt.Orientation.Horizontal)
        left, listing = card()
        left.setMinimumWidth(250)
        self.scope = QComboBox()
        self.scope.setAccessibleName("图片筛选")
        self.set_review_scope()
        listing.addWidget(self.scope)
        self.search = QLineEdit()
        self.search.setPlaceholderText("搜索图片文件名")
        self.search.setAccessibleName("搜索图片文件名")
        self.search.setClearButtonEnabled(True)
        listing.addWidget(self.search)
        image_headers = ("图片文件名", "检测框", "复核")
        self.images = table((*image_headers, "生产判定") if production else image_headers)
        self.images.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.images.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.images.setColumnHidden(2, True)
        if production:
            self.images.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        listing.addWidget(self.images, 1)
        pager = QHBoxLayout()
        self.previous = button("上一页", lambda: self.change_page(-1))
        self.count = label("", "muted")
        self.count.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.next = button("下一页", lambda: self.change_page(1))
        for widget, stretch in ((self.previous, 0), (self.count, 1), (self.next, 0)):
            pager.addWidget(widget, stretch)
        listing.addLayout(pager)
        panel.addWidget(left)

        right, viewer = card()
        self.title = label("模型预测", "cardTitle", wrap=True)
        viewer.addWidget(self.title)
        controls = QHBoxLayout()
        self.view_buttons = QButtonGroup(right)
        self.full = button("整图", lambda: self.change_view(False), "segmented")
        self.zoom = button("局部", lambda: self.change_view(True), "segmented")
        for option in (self.full, self.zoom):
            option.setCheckable(True)
            self.view_buttons.addButton(option)
            controls.addWidget(option)
        self.full.setChecked(True)
        self.key_hint = label("A 上一张  ·  D 下一张  ·  Ctrl + 滚轮缩放", "muted", wrap=True)
        self.key_hint.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        controls.addWidget(self.key_hint, 1)
        viewer.addLayout(controls)
        self.preview = ImagePreview()
        viewer.addWidget(self.preview, 1)
        self.details = label("", "muted", wrap=True)
        viewer.addWidget(self.details)
        self.detections = table(("类别", "置信度", "原图框坐标 [x1, y1, x2, y2]", "检测判定", "分类结果",
                                 "真实类别" if production else "真实细类"))
        self.detections.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.detections.setColumnHidden(3, True)
        self.detections.setColumnHidden(4, True)
        self.detections.setColumnHidden(5, True)
        self.detections.setFixedHeight(131)
        viewer.addWidget(self.detections)
        self.review_controls = self.make_review_controls()
        viewer.addWidget(self.review_controls)
        panel.addWidget(right)
        if production:
            panel.setMinimumHeight(535)
        panel.setStretchFactor(0, 2)
        panel.setStretchFactor(1, 4)
        layout.addWidget(panel, 1)

        self.runs.currentIndexChanged.connect(self.change_run)
        self.scope.currentIndexChanged.connect(self.filter_images)
        self.search.textChanged.connect(self.filter_images)
        self.images.currentCellChanged.connect(self.open_image)
        self.detections.currentCellChanged.connect(self.select_box)
        self.detections.cellClicked.connect(self.click_detection_row)
        self.detections.cellDoubleClicked.connect(self.zoom_box)
        self.preview.box_drawn.connect(self.add_miss)
        self.preview.box_clicked.connect(self.select_image_box_row)
        self.preview.point_clicked.connect(self.select_image_box)
        review_buttons = (("Q", self.true_detection), ("E", self.false_detection), ("R", self.draw_miss),
                          *((key, self.classification_decisions[outcome]) for key, outcome in CLASSIFICATION_KEYS.items()))
        if production:
            review_buttons = (("Q", self.true_detection), ("E", self.false_detection),
                              ("R", self.draw_miss), ("F", self.wrong_class))
        review_shortcuts = [(key, control.parentWidget(), control.click) for key, control in review_buttons]
        review_shortcuts.append(("Space", self.review_toolbar, self.advance_review))
        self.shortcuts = image_shortcuts(
            layout.parentWidget(), self.navigate_by_key, self.search, review_shortcuts,
            suspend_in_text_fields=production,
        )
        self.table_keys = TableReviewKeys(
            self.detections,
            {Qt.Key.Key_Q: lambda: self.review_table_shortcut("Q"), Qt.Key.Key_E: lambda: self.review_table_shortcut("E")},
            {Qt.Key.Key_Space: self.advance_review, Qt.Key.Key_R: lambda: self.review_table_shortcut("R"),
             Qt.Key.Key_D: lambda: self.navigate_by_key(1)},
            self.manual.isChecked,
        )
        if production:
            self.manual.setChecked(True)
            self.manual.hide()
        else:
            self.render_list()

    def make_review_controls(self):
        panel = QWidget()
        actions = QVBoxLayout(panel)
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(5)
        first = QHBoxLayout()
        self.true_detection = button("正确检出 (Q)", lambda: self.decide("tp"))
        self.false_detection = button("误检 (E)", lambda: self.decide("fp"))
        self.clear_decision = button("清除判定", lambda: self.decide(None))
        self.wrong_class = button("类别判错 (F)", self.correct_production_class)
        self.wrong_class.setVisible(self.production)
        for widget in (self.true_detection, self.false_detection, self.wrong_class, self.clear_decision):
            first.addWidget(widget)
        first.addStretch()
        self.confirm = button("确认本图 (空格)", self.advance_review, "primary")
        first.addWidget(self.confirm)
        actions.addLayout(first)
        second = QHBoxLayout()
        self.miss_class = QComboBox()
        self.miss_class.setAccessibleName("漏检类别")
        self.miss_class.setEditable(self.production)
        if self.production:
            self.miss_class.lineEdit().setPlaceholderText("选择或填写")
        self.miss_class.addItems(CLASSES)
        self.draw_miss = button("画漏检框 (R)", role="segmented")
        self.draw_miss.setCheckable(True)
        self.draw_miss.toggled.connect(self.set_drawing)
        if self.production:
            self.miss_class.lineEdit().returnPressed.connect(lambda: self.draw_miss.setChecked(True))
        self.remove_miss = button("删除选中漏检框", self.delete_miss)
        for widget in (label("漏检类别", "fieldLabel"), self.miss_class, self.draw_miss, self.remove_miss):
            second.addWidget(widget)
        second.addStretch()
        actions.addLayout(second)
        panel.hide()
        return panel

    def make_classification_controls(self):
        panel = QWidget()
        row = QHBoxLayout(panel)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(label("分类复核", "fieldLabel"))
        self.classification_verdict = label("", "muted")
        row.addWidget(self.classification_verdict)
        row.addStretch()
        self.classification_decisions = {}
        for key, text, help_text in (
            ("Q", "正确分类", "模型的分类结论与实际一致。"),
            ("F", "错误分类", "模型判错缺陷类别，填写实际类别。"),
            ("R", "漏检", "分类模型判为无缺陷，填写框内实际的缺陷类型。"),
            ("E", "误检", "分类模型判为缺陷，框内实际无缺陷。"),
        ):
            outcome = CLASSIFICATION_KEYS[key]
            control = button(f"{text} ({key})", lambda _checked=False, choice=outcome: self.decide_classification(choice))
            control.setToolTip(help_text)
            self.classification_decisions[outcome] = control
            row.addWidget(control)
        self.clear_classification = button("清除分类判定", lambda: self.decide_classification(None))
        row.addWidget(self.clear_classification)
        panel.hide()
        return panel

    def set_runs(self, records, preferred=None, *, describe_run):
        current = self.runs.currentData()
        self.runs.blockSignals(True)
        self.runs.clear()
        for run in records:
            if run["status"] == "completed":
                caption, detail = describe_run(run)
                self.runs.addItem(caption, run["id"])
                self.runs.setItemData(self.runs.count() - 1, detail, Qt.ItemDataRole.ToolTipRole)
        chosen = self.runs.findData(preferred or current)
        if chosen >= 0:
            self.runs.setCurrentIndex(chosen)
        self.runs.setEnabled(self.runs.count() > 0)
        self.runs.blockSignals(False)
        if self.runs.currentData() != current:
            self.change_run()

    def change_run(self):
        self.run = None
        self.review_store = None
        self.reviews = {}
        self.classification_indices.clear()
        self.notice.hide()
        run_id = self.runs.currentData()
        if run_id:
            try:
                self.run = self.store.manifest(run_id)
                self.review_store = ReviewStore(self.store.directory(run_id))
                self.reviews = self.review_store.load()
            except (OSError, ValueError, sqlite3.Error) as error:
                self.notice.setText(f"无法读取{'生产' if self.production else '推理'}记录：{error}")
                self.notice.show()
        self.refresh_classification_options()
        if self.production:
            names = set(CLASSES)
            if self.run:
                names.update(box["label"] for row in self.run["images"] for box in row["production_boxes"]
                             if production_label(box["label"]))
            for _revision, draft in self.reviews.values():
                names.update(draft.get("fine_truth", {}).values())
                names.update(box["label"] for box in draft["missed"])
            self.classification_labels = sorted(names)
            self.miss_class.clear()
            self.miss_class.addItems(self.classification_labels)
            self.miss_class.setCurrentIndex(-1)
        self.set_review_scope()
        self.update_review_visibility()
        self.filter_images()

    @property
    def classification_run(self):
        return bool(self.run and self.run.get("classification_models"))

    @property
    def detection_review(self):
        return self.manual.isChecked() and not self.classification_run

    def refresh_classification_options(self):
        models = self.run.get("classification_models", {}) if self.run else {}
        records = self.run["images"] if models else []
        self.classification_total = sum(self.classification_candidates(record) for record in records)
        names = {fine_label(name) for spec in models.values() for name in spec.get("names", [])} - {NORMAL}
        self.classification_labels = sorted(names)

    @staticmethod
    def classification_candidates(record):
        return sum(count for status, count in record.get("classification_counts", {}).items() if status != "unrouted")

    def set_review_scope(self):
        if self.classification_run:
            scopes = [("参与分类", "classified")]
        else:
            scopes = [("有检测框", "boxed"), ("无检测框", "empty"), ("全部成功图片", "all")]
        if self.production:
            scopes = [("全部可复判帧", "all"), ("生产判 OK", "OK"), ("生产判 NG", "NG"), *scopes[:2]]
        if self.manual.isChecked():
            scopes.append(("待复核", "pending"))
        self.scope.blockSignals(True)
        self.scope.clear()
        for title, scope in scopes:
            self.scope.addItem(title, scope)
        self.scope.setCurrentIndex(self.scope.findData("all") if self.detection_review else 0)
        self.scope.blockSignals(False)

    def filter_images(self, *_signal, keep_image=None):
        self.page = 0
        scope = self.scope.currentData()
        query = self.search.text().strip().replace("\\", "/").casefold()
        records = self.run["images"] if self.run else []
        self.entries = [
            record for record in records
            if record["state"] == "ok" and query in record["image"].casefold()
            and (scope == "all" or (scope == "classified" and self.classification_candidates(record))
                 or (scope == "pending" and self.needs_review(record))
                 or (self.production and scope in ("OK", "NG") and record["decision"] == scope)
                 or (scope in ("boxed", "empty") and (record["boxes"] > 0) == (scope == "boxed")))
        ]
        position = next((index for index, record in enumerate(self.entries) if record["image"] == keep_image), 0)
        self.page, row = divmod(position, PAGE_SIZE)
        self.render_list(row)

    def change_page(self, offset):
        self.page += offset
        self.render_list()

    def move_image(self, step):
        position = self.page * PAGE_SIZE + self.images.currentRow() + step
        if not 0 <= position < len(self.entries):
            return
        page, row = divmod(position, PAGE_SIZE)
        if page == self.page:
            self.images.setCurrentCell(row, 0)
        else:
            self.page = page
            self.render_list(row)

    def navigate_by_key(self, step):
        if step > 0 and self.manual.isChecked() and self.classification_run and self.selected_box is not None:
            pending = self.pending_classifications()
            if pending:
                self.select_pending_row(pending)
            else:
                self.next_review_image()
            return
        if step > 0 and self.manual.isChecked() and self.review_in_progress():
            self.select_next_pending()
        else:
            self.move_image(step)

    def review_in_progress(self):
        draft = self.draft
        return self.detection_review and draft is not None and not draft["confirmed"] and (
            self.selected_box is not None or bool(draft["missed"])
            or any(decision is not None for decision in draft["decisions"])
        )

    def select_next_pending(self):
        if self.draft is None:
            return
        pending = [row for row, decision in enumerate(self.draft["decisions"]) if decision is None]
        if not pending:
            if self.confirm.isEnabled():
                self.show_notice("本图已判定完，按空格继续。")
            return
        self.select_pending_row(pending)

    def select_pending_row(self, pending):
        current = self.selected_box if self.selected_box is not None else -1
        row = next((row for row in pending if row > current), pending[0])
        self.detections.setCurrentCell(row, 0)
        self.select_detection_row(row)

    def pending_classifications(self):
        if self.draft is None:
            return []
        truth = self.draft.get("fine_truth", {})
        return [i for i, result in enumerate(self.classifications) if result and result.get("label") and str(i) not in truth]

    def has_next_image(self):
        return self.page * PAGE_SIZE + self.images.currentRow() + 1 < len(self.entries)

    def render_list(self, selected_row=0):
        total = len(self.entries)
        start = self.page * PAGE_SIZE
        entries = self.entries[start:start + PAGE_SIZE]
        rows = [(Path(entry["image"]).name, self.review_box_count(entry), self.review_status(entry))
                for entry in entries]
        if self.production:
            rows = [(*row, entry["decision"]) for row, entry in zip(rows, entries)]
        self.images.blockSignals(True)
        fill_table(self.images, rows)
        for row, entry in enumerate(entries):
            self.images.item(row, 0).setToolTip(entry["image"])
        self.images.setCurrentCell(-1, -1)
        self.images.blockSignals(False)
        page_count = (total + PAGE_SIZE - 1) // PAGE_SIZE
        self.count.setText(f"{self.page + 1} / {page_count} 页  ·  {total} 张" if total else "0 张")
        self.previous.setEnabled(self.page > 0)
        self.next.setEnabled(self.page + 1 < page_count)
        self.clear_image()
        self.update_review_progress()
        if total and self.images.isVisible():
            self.images.setCurrentCell(selected_row, 0)

    def focus_first_image(self):
        if self.images.rowCount() and self.images.currentRow() == -1:
            self.images.setCurrentCell(0, 0)

    def focus_production_issue(self, name, box):
        self.search.blockSignals(True)
        self.search.clear()
        self.search.blockSignals(False)
        self.scope.blockSignals(True)
        self.scope.setCurrentIndex(self.scope.findData("all"))
        self.scope.blockSignals(False)
        self.filter_images(keep_image=name)
        self.pending_box = box

    def clear_image(self):
        self.cancel_preview()
        self.record = None
        self.boxes = []
        self.classifications = []
        self.draft = None
        self.revision = 0
        self.selected_box = None
        self.detail = False
        self.full.setChecked(True)
        self.full.setEnabled(False)
        self.zoom.setEnabled(False)
        self.title.setText("生产结果" if self.production else "模型预测")
        self.title.setToolTip("")
        self.details.clear()
        self.detections.blockSignals(True)
        fill_table(self.detections, [])
        self.detections.blockSignals(False)
        self.draw_miss.setChecked(False)
        self.update_controls()
        empty_task = "请选择生产会话目录并导入" if self.production else "请先完成一次推理"
        text = empty_task if self.run is None else "当前筛选条件下没有图片"
        self.preview.reset(text)

    def open_image(self, row, _column, previous, _previous_column):
        if row < 0 or row == previous:
            return
        self.clear_image()
        self.record = self.entries[self.page * PAGE_SIZE + row]
        self.title.setText(Path(self.record["image"]).name)
        self.title.setToolTip(self.record["image"])
        self.preview.reset("正在加载原图…")
        self.pending_preview = self.preview_loader.submit(
            load_prediction_preview, self.store.directory(self.run["id"]), self.run["source"], self.record,
        )
        self.preview_timer.start()

    def cancel_preview(self):
        self.preview_timer.stop()
        self.pending_box = None
        if self.pending_preview is not None:
            self.pending_preview.cancel()
            self.pending_preview = None

    def close(self):
        self.cancel_preview()
        self.preview_loader.shutdown(wait=False, cancel_futures=True)

    def finish_preview(self):
        pending = self.pending_preview
        if pending is None or not pending.done():
            return
        self.pending_preview = None
        self.preview_timer.stop()
        try:
            self.boxes, self.classifications, image = pending.result()
            pixmap = QPixmap.fromImage(image)
            if pixmap.isNull():
                raise ValueError("无法读取原图像素。")
            self.preview.set_image(pixmap, *self.record["size"])
        except (OSError, ValueError, OverflowError) as error:
            self.preview.reset(f"无法显示原图：{error}")
            return
        try:
            self.revision, self.draft = self.reviews.get(self.record["image"], (0, new_review(self.boxes)))
            self.validate_current_review(self.draft)
        except (ValueError, KeyError, TypeError) as error:
            self.draft = None
            self.show_notice(f"人工复核记录无法读取：{error}")
        self.full.setEnabled(True)
        self.show_image_details()
        self.update_detections()
        if self.pending_box is not None:
            if self.pending_box < len(self.displayed_boxes()[0]):
                self.select_image_box_row(self.pending_box)
            self.pending_box = None

    def show_image_details(self):
        width, height = self.record["size"]
        hint = "单击表格选框，双击放大" if self.manual.isChecked() else "点选下方检测框可放大"
        context = f"生产判定 {self.record['decision']}  ·  " if self.production else ""
        self.details.setText(f"{context}原图 {width} × {height}  ·  {len(self.boxes)} 个检测框"
                             + (f"  ·  {hint}" if self.boxes else ""))

    def displayed_boxes(self):
        if self.detection_review and self.draft:
            return self.boxes + self.draft["missed"], self.draft["decisions"] + ["fn"] * len(self.draft["missed"])
        return self.boxes, [None] * len(self.boxes)

    def update_detections(self):
        boxes, decisions = self.displayed_boxes()
        self.detections.blockSignals(True)
        truths = self.draft.get("fine_truth", {}) if self.draft else {}
        rows = []
        for index, (box, decision) in enumerate(zip(boxes, decisions)):
            result = self.classifications[index] if index < len(self.classifications) else None
            rows.append((
                box["label"], f"{box['score']:.2%}" if "score" in box else "—",
                ", ".join(f"{coordinate:g}" for coordinate in box["xyxy"]), DECISIONS[decision],
                self.classification_text(result), display_label(truths.get(str(index))),
            ))
        fill_table(self.detections, rows)
        for index, (box, decision) in enumerate(zip(boxes, decisions)):
            self.detections.item(index, 0).setIcon(self.colored_marker(self.box_color(box, decision)))
            if index < len(self.classifications) and self.classifications[index]:
                reason = self.classifications[index].get("reason")
                if reason:
                    self.detections.item(index, 4).setToolTip(reason)
        self.detections.setCurrentCell(self.selected_box if self.selected_box is not None else -1, 0)
        self.detections.blockSignals(False)
        self.zoom.setEnabled(bool(boxes))
        self.refresh_boxes()
        self.update_controls()

    @staticmethod
    def classification_text(result):
        if not result:
            return "—"
        status = result["status"]
        if "confidence" not in result:
            return STATUS_NAMES[status]
        name = display_label(fine_label(result["label"]))
        suffix = f" · {STATUS_NAMES[status]}" if status == "manual" else ""
        return f"{name} {result['confidence']:.1%}{suffix}"

    @staticmethod
    def colored_marker(color):
        mark = QPixmap(10, 10)
        mark.fill(QColor(color))
        return QIcon(mark)

    @staticmethod
    def box_color(box, decision):
        return DECISION_COLORS.get(decision, PREDICTION_COLORS.get(box["label"], "#a6edba"))

    def select_box(self, row, _column, previous, _previous_column):
        if row >= 0 and row != previous:
            self.select_detection_row(row)

    def click_detection_row(self, row, _column):
        self.detections.setFocus(Qt.FocusReason.MouseFocusReason)
        self.select_detection_row(row)

    def select_detection_row(self, row):
        if self.manual.isChecked() and not self.detail:
            if self.selected_box != row:
                self.selected_box = row
                self.refresh_boxes()
                self.update_controls()
        else:
            self.zoom_box(row, 0)

    def zoom_box(self, row, _column):
        if self.selected_box != row or not self.detail:
            self.selected_box = row
            self.change_view(True)

    def select_image_box(self, point):
        boxes, _decisions = self.displayed_boxes()
        tolerance = 3 / self.preview.transform().m11()
        candidates = []
        for index, box in enumerate(boxes):
            x1, y1, x2, y2 = box["xyxy"]
            if x1 - tolerance <= point.x() <= x2 + tolerance and y1 - tolerance <= point.y() <= y2 + tolerance:
                outside = not (x1 <= point.x() <= x2 and y1 <= point.y() <= y2)
                candidates.append((outside, (x2 - x1) * (y2 - y1), index))
        if candidates:
            self.select_image_box_row(min(candidates)[2])

    def select_image_box_row(self, row):
        if row != self.detections.currentRow():
            self.detections.setCurrentCell(row, 0)
        self.zoom_box(row, 0)

    def change_view(self, detail):
        if detail and self.selected_box is None:
            if not self.detections.rowCount():
                return
            self.detections.setCurrentCell(0, 0)
            if self.detail:
                return
        self.detail = detail
        (self.zoom if detail else self.full).setChecked(True)
        boxes, _decisions = self.displayed_boxes()
        coordinates = boxes[self.selected_box]["xyxy"] if detail else None
        self.preview.fit_image(coordinates)
        self.refresh_boxes()
        self.update_controls()

    def refresh_boxes(self):
        boxes, decisions = self.displayed_boxes()
        entries = []
        for index, (box, decision) in enumerate(zip(boxes, decisions)):
            selected = index == self.selected_box
            caption = box["label"]
            if "score" in box:
                caption += f" {box['score']:.1%}"
            if decision:
                caption += f" · {DECISIONS[decision]}"
            entries.append((box["xyxy"], caption, SELECTED_COLOR if selected else self.box_color(box, decision),
                            selected, decision == "fn"))
        self.preview.set_boxes(entries)

    def show_notice(self, text):
        self.notice.setText(text)
        self.notice.setVisible(bool(text))

    def toggle_review(self, _enabled):
        keep_image = self.record["image"] if self.record else None
        self.show_notice("")
        self.update_review_visibility()
        self.set_review_scope()
        self.filter_images(keep_image=keep_image)

    def update_review_visibility(self):
        enabled = self.manual.isChecked()
        classification = self.classification_run
        self.manual.setText("分类复核" if classification else "检测复核")
        self.review_toolbar.setVisible(enabled)
        self.review_controls.setVisible(self.detection_review)
        self.calculate_button.setVisible(not classification)
        self.export_annotations_button.setVisible(not classification and not self.production)
        self.classification_button.setVisible(classification)
        self.classification_fields.setVisible(enabled and classification)
        self.images.setColumnHidden(2, not enabled)
        self.images.horizontalHeaderItem(1).setText("分类框" if classification else "检测框")
        self.detections.setColumnHidden(3, not self.detection_review)
        self.detections.setColumnHidden(4, not classification)
        self.detections.setColumnHidden(5, not (enabled and (classification or self.production)))
        if classification or self.production:
            self.table_keys.manual_actions[Qt.Key.Key_F] = lambda: self.review_table_shortcut("F")
        else:
            self.table_keys.manual_actions.pop(Qt.Key.Key_F, None)
        space_action = "空格继续" if classification else "空格确认"
        self.key_hint.setText(
            f"A 上一张  ·  D 下一张 / 待判定框  ·  {space_action}  ·  Ctrl + 滚轮缩放" if enabled
            else "A 上一张  ·  D 下一张  ·  Ctrl + 滚轮缩放"
        )

    def confirmed(self, record):
        return self.reviews.get(record["image"], (0, {}))[1].get("confirmed", False)

    def review_box_count(self, record):
        if not self.classification_run:
            return record["boxes"]
        counts = record.get("classification_counts", {})
        return sum(counts.get(status, 0) for status in CLASSIFICATION_REVIEWABLE)

    def classification_review_count(self, record):
        name = record["image"]
        truth = self.reviews.get(name, (0, {}))[1].get("fine_truth", {})
        total = self.review_box_count(record)
        if not truth or not total:
            return 0
        if total == record["boxes"]:
            return min(len(truth), total)
        if name not in self.classification_indices:
            try:
                _, results = read_prediction_data(self.store.directory(self.run["id"]), record)
            except (OSError, ValueError, KeyError, OverflowError):
                return 0
            self.classification_indices[name] = {str(i) for i, result in enumerate(results)
                                                 if result and result.get("label")}
        return len(self.classification_indices[name].intersection(truth))

    def needs_review(self, record):
        if self.classification_run:
            return self.classification_review_count(record) < self.review_box_count(record)
        return not self.confirmed(record)

    def review_status(self, record):
        if self.needs_review(record):
            return "待复核"
        if self.classification_run:
            return "已复核" if self.review_box_count(record) else "无可复核框"
        return "已确认"

    def update_review_progress(self):
        eligible = [item for item in self.run["images"] if item["state"] == "ok"] if self.run else []
        idle = not self.calculating and not self.exporting and not self.classifying
        if self.classification_run:
            done = sum(self.classification_review_count(record) for record in eligible)
            total = sum(self.review_box_count(record) for record in eligible)
            self.review_progress.setText(f"分类已复核 {done} / {total} 框  ·  逐框保存")
        else:
            done = sum(self.confirmed(record) for record in eligible)
            self.review_progress.setText(f"检测已确认 {done} / {len(eligible)} 张  ·  逐图保存")
        allow_detection_report = self.detection_review and done > 0 and idle
        self.calculate_button.setEnabled(allow_detection_report)
        self.export_annotations_button.setEnabled(allow_detection_report)
        self.classification_button.setEnabled(bool(self.classification_total) and idle)

    def update_controls(self):
        ready = self.manual.isChecked() and self.draft is not None
        selected = self.selected_box
        predicted = ready and selected is not None and selected < len(self.boxes)
        classification = (self.classifications[selected] if self.classification_run and predicted
                          and selected < len(self.classifications) else None)
        truth = self.draft.get("fine_truth", {}).get(str(selected)) if classification else None
        predicted_label = fine_label(classification["label"]) if classification and classification.get("label") else None
        self.classification_decisions["correct"].setEnabled(predicted_label is not None)
        self.classification_decisions["wrong_class"].setEnabled(predicted_label not in (NORMAL, None))
        self.classification_decisions["missed_defect"].setEnabled(predicted_label == NORMAL)
        self.classification_decisions["false_alarm"].setEnabled(predicted_label not in (NORMAL, None))
        self.clear_classification.setEnabled(truth is not None)
        verdict = ""
        if classification and classification["status"] != "unrouted":
            if predicted_label is not None:
                outcome = classification_outcome(truth, predicted_label)
                verdict = CLASSIFICATION_OUTCOMES.get(outcome, "待判定")
            else:
                verdict = STATUS_NAMES[classification["status"]]
        self.classification_verdict.setText(verdict)
        detection_ready = ready and self.detection_review
        for widget in (self.true_detection, self.false_detection, self.clear_decision, self.wrong_class):
            widget.setEnabled(detection_ready and predicted)
        self.remove_miss.setEnabled(detection_ready and selected is not None and selected >= len(self.boxes))
        self.draw_miss.setEnabled(detection_ready)
        self.miss_class.setEnabled(detection_ready)
        if self.classification_run:
            return
        if not ready:
            self.confirm.setEnabled(False)
            self.confirm.setText("确认本图 (空格)")
            self.confirm.setToolTip("")
            return
        remaining = self.draft["decisions"].count(None)
        checked = self.draft["confirmed"]
        following = self.has_next_image() or (self.scope.currentData() == "pending" and len(self.entries) > 1)
        self.confirm.setEnabled(not remaining and (not checked or following))
        if checked:
            self.confirm.setText("下一张 (空格)" if following else "本图已确认")
        else:
            self.confirm.setText("确认并下一张 (空格)" if following else "确认本图 (空格)")
        self.confirm.setToolTip(f"还剩 {remaining} 个模型框待判定，按 D 选中下一个" if remaining else "")

    def save_review(self, draft):
        try:
            self.validate_current_review(draft)
            revision = self.review_store.save(self.record["image"], self.revision, draft)
        except ReviewConflict as error:
            self.reviews = self.review_store.load()
            self.revision, self.draft = self.reviews[self.record["image"]]
            self.selected_box = None
            self.change_view(False)
            self.show_notice(str(error))
            self.update_detections()
            self.update_review_progress()
            if self.review_saved:
                self.review_saved()
            return False
        except (OSError, ValueError, sqlite3.Error) as error:
            self.show_notice(f"保存复核失败：{error}")
            return False
        self.revision, self.draft = revision, draft
        self.reviews[self.record["image"]] = revision, draft
        self.show_notice("")
        self.update_detections()
        self.update_review_progress()
        row = self.images.currentRow()
        if row >= 0:
            self.images.item(row, 2).setText(self.review_status(self.record))
        if self.review_saved:
            self.review_saved()
        return True

    def validate_current_review(self, draft):
        if self.classification_run:
            validated_fine_truth(self.boxes, draft)
        else:
            validate_review(self.record, self.boxes, draft, production=self.production)

    def decide(self, decision, actual=None):
        if not self.detection_review or self.draft is None or self.selected_box is None or self.selected_box >= len(self.boxes):
            return
        index = str(self.selected_box)
        if (self.draft["decisions"][self.selected_box] == decision
                and (not self.production or self.draft.get("fine_truth", {}).get(index) == actual)):
            return
        changed = deepcopy(self.draft)
        changed["decisions"][self.selected_box] = decision
        if self.production:
            answers = changed.setdefault("fine_truth", {})
            if actual is None:
                answers.pop(index, None)
            else:
                answers[index] = actual
        changed["confirmed"] = False
        self.save_review(changed)

    def review_table_shortcut(self, key):
        if key == "R" and not self.classification_run:
            self.draw_miss.click()
            return
        if not self.manual.isChecked():
            if not self.classification_run:
                self.show_notice("请先开启「检测复核」，再按 Q 或 E 判定。")
            return
        selection = self.detections.selectionModel().selectedRows()
        if not selection:
            self.show_notice("请先单击表格中的一行模型框。")
            return
        row = selection[0].row()
        if row >= len(self.boxes):
            self.show_notice("这行是手绘漏检框。Q 和 E 用于判定模型框。")
            return
        if self.draft is None:
            self.show_notice("当前图片的人工复核记录不可用。")
            return
        self.select_detection_row(row)
        if self.classification_run:
            self.classification_decisions[CLASSIFICATION_KEYS[key]].click()
        elif key == "F" and self.production:
            self.wrong_class.click()
        else:
            self.decide("tp" if key == "Q" else "fp")

    def correct_production_class(self):
        if not self.production or not self.wrong_class.isEnabled():
            return
        index = self.selected_box
        actual = self.choose_actual_defect("wrong_class", self.boxes[index]["label"],
                                           self.draft.get("fine_truth", {}).get(str(index)))
        if production_label(actual):
            self.decide("wrong_class", actual)

    def decide_classification(self, outcome):
        control = self.clear_classification if outcome is None else self.classification_decisions[outcome]
        if not control.isEnabled():
            return
        index = str(self.selected_box)
        current = self.draft.get("fine_truth", {}).get(index)
        value = None
        if outcome is not None:
            predicted = fine_label(self.classifications[self.selected_box]["label"])
            if outcome == "correct":
                value = predicted
            elif outcome == "false_alarm":
                value = NORMAL
            else:
                value = self.choose_actual_defect(outcome, predicted, current)
                if value is None:
                    return
        if current == value:
            return
        changed = deepcopy(self.draft)
        truths = changed.setdefault("fine_truth", {})
        if value is None:
            truths.pop(index, None)
        else:
            truths[index] = value
        self.save_review(changed)

    def choose_actual_defect(self, outcome, predicted, current):
        choices = ["", *(name for name in self.classification_labels if name != predicted)]
        initial = 0
        if current not in (None, NORMAL, predicted):
            if current not in choices:
                choices.append(current)
            initial = choices.index(current)
        title, prompt = ("错误分类", "填写正确的缺陷类别。") if outcome == "wrong_class" else ("分类漏检", "填写缺陷类型。")
        actual, accepted = QInputDialog.getItem(self.classification_fields, title, prompt, choices, initial, True)
        if not accepted:
            return None
        actual = fine_label(actual)
        if not actual or actual in (NORMAL, "正常", "无缺陷") or actual.casefold() == predicted.casefold():
            self.show_notice("请选择或填写实际缺陷类别。")
            return None
        return next((name for name in self.classification_labels if name.casefold() == actual.casefold()), actual)

    def set_drawing(self, drawing):
        if drawing and self.production and not production_label(self.miss_class.currentText()):
            self.draw_miss.setChecked(False)
            self.show_notice("请选择或填写漏检类别，再画框。")
            self.miss_class.setFocus()
            return
        self.preview.set_drawing(drawing)
        if drawing:
            if self.production:
                self.preview.setFocus()
            self.details.setText("在图上按住鼠标左键拖出漏检框 · Ctrl + 滚轮可缩放")
        elif self.record is not None:
            self.show_image_details()

    def add_miss(self, coordinates):
        if not self.detection_review or self.draft is None:
            return
        changed = deepcopy(self.draft)
        name = self.miss_class.currentText().strip()
        if self.production:
            name = next((label for label in self.classification_labels if label.casefold() == name.casefold()), name)
        changed["missed"].append({"label": name, "xyxy": coordinates})
        changed["confirmed"] = False
        self.draw_miss.setChecked(False)
        self.save_review(changed)

    def delete_miss(self):
        if not self.detection_review or self.draft is None or self.selected_box is None or self.selected_box < len(self.boxes):
            return
        changed = deepcopy(self.draft)
        del changed["missed"][self.selected_box - len(self.boxes)]
        changed["confirmed"] = False
        self.selected_box = None
        self.change_view(False)
        self.save_review(changed)

    def advance_review(self):
        if not self.manual.isChecked() or self.draft is None:
            return
        if self.detection_review:
            self.confirm_review()
            return
        pending = self.pending_classifications()
        if pending:
            self.select_pending_row(pending)
            self.show_notice(f"还有 {len(pending)} 个分类框待判定。")
        else:
            self.next_review_image()

    def confirm_review(self):
        if not self.detection_review or self.draft is None or None in self.draft["decisions"]:
            return
        if self.draft["confirmed"]:
            self.show_notice("")
            self.move_image(1)
            return
        changed = deepcopy(self.draft)
        changed["confirmed"] = True
        if not self.save_review(changed):
            return
        self.next_review_image()

    def next_review_image(self):
        if self.scope.currentData() == "pending":
            following = self.page * PAGE_SIZE + self.images.currentRow() + 1
            next_image = self.entries[following]["image"] if self.has_next_image() else None
            self.filter_images(keep_image=next_image)
        else:
            self.move_image(1)

    def set_calculating(self, calculating):
        self.calculating = calculating
        self.update_review_progress()

    def set_classifying(self, classifying):
        self.classifying = classifying
        self.update_review_progress()

    def open_classification_report(self):
        if self.classification_run and not self.classifying:
            self.calculate_classification(self.run["id"])

    def calculate_review(self):
        if self.run and self.detection_review and not self.calculating:
            self.calculate(self.run["id"])

    def set_exporting(self, exporting):
        self.exporting = exporting
        self.export_annotations_button.setText("正在导出…" if exporting else "导出人工标注")
        self.update_review_progress()

    def export_review(self):
        if self.run and self.detection_review and not self.exporting:
            self.export_annotations(self.run["id"])
