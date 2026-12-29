"""Data preprocessing, model pre-annotation, and training format controls."""

from collections import Counter
import csv
from pathlib import Path

from PySide6.QtCore import QItemSelectionModel, QSignalBlocker, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGridLayout, QHBoxLayout,
    QLineEdit, QMessageBox, QRadioButton, QScrollArea, QSpinBox, QSplitter, QVBoxLayout, QWidget,
)

from .augmentation_options import AugmentationOptions
from .blank_review import BlankReview, show_candidate_preview
from .dataset_processing import (
    ANNOTATED_BATCH, OK_CANDIDATE_BATCH, AnnotationBatchCollision, LabelOutput,
    cleanup_candidates, export_annotation_batches, preprocess_dataset, recycle_candidate_images,
    recycle_candidates, rename_labels,
)
from .detection_formats import export_classification, export_detection_format, load_roi_dataset, read_roi_result
from .preannotation import PreannotationSettings, preannotate, preannotation_images
from .qt_widgets import ImagePreview, PathField, button, card, fill_table, image_shortcuts, label, table
from .training_export import AugmentedExportPlan, YoloExportPlan, export_planned_split, export_yolo, load_augmented_plan
from .training_export_dialog import YoloExportOptions
from .training_split import ASSIGNMENTS, EXCLUDED
from .workbench_widgets import DatasetPicker, WorkbenchTask


def choice(options):
    combo = QComboBox()
    for title, value in options:
        combo.addItem(title, value)
    return combo


def integer(minimum, maximum, value):
    widget = QSpinBox()
    widget.setRange(minimum, maximum)
    widget.setValue(value)
    return widget


def fraction(value):
    widget = QDoubleSpinBox()
    widget.setRange(0, 1)
    widget.setSingleStep(0.05)
    widget.setValue(value)
    return widget


def form_page(parent):
    page = QWidget(parent)
    form = QFormLayout(page)
    form.setContentsMargins(0, 0, 0, 0)
    return form


class ParameterArea(QScrollArea):
    def sizeHint(self):
        return self.widget().sizeHint() if self.widget() else super().sizeHint()

    def minimumSizeHint(self):
        size = super().minimumSizeHint()
        size.setHeight(min(self.sizeHint().height(), 100))
        return size


PREPROCESS_OPERATIONS = (
    ("行列裁剪", "grid", "开始裁剪"),
    ("按标注 ROI 裁剪", "roi", "开始裁剪"),
    ("标签拆分", "labels", "拆分标签"),
    ("图像增强", "augment", "生成增强图"),
    ("批量标签重命名", "rename", "批量重命名"),
    ("数据检查", "inspect", "扫描候选"),
    ("按标注状态分批导出", "annotation_batches", "导出批次"),
)


class PreprocessingPage:
    def __init__(self, layout, catalog, tasks, output, handoff):
        self.panel = layout.parentWidget()
        self.catalog = catalog
        self.handoff = handoff
        self.candidate_dataset = None
        self.candidates = []
        self.ok_candidates = None
        self.controls = QWidget()
        controls = QVBoxLayout(self.controls)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(9)
        layout.addWidget(self.controls, 1)
        self.dataset = DatasetPicker(catalog)
        controls.addWidget(self.dataset.with_import())

        controls.addWidget(label("处理方式", "fieldLabel"))
        methods = QGridLayout()
        self.operation = QButtonGroup(self.controls)
        self.operation.setExclusive(True)
        for index, (title, _, _) in enumerate(PREPROCESS_OPERATIONS):
            option = QRadioButton(title)
            option.setObjectName("workflowOption")
            self.operation.addButton(option, index)
            methods.addWidget(option, index // 3, index % 3)
        for column in range(3):
            methods.setColumnStretch(column, 1)
        controls.addLayout(methods)

        parameters, parameter_layout = card()
        parameter_layout.setContentsMargins(12, 9, 12, 9)
        parameter_layout.setSpacing(0)
        self.parameter_area = ParameterArea()
        self.parameter_area.setWidgetResizable(True)
        self.parameter_area.setFrameShape(QScrollArea.Shape.NoFrame)
        self.parameter_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.parameter_area.setWidget(parameters)
        controls.addWidget(self.parameter_area)

        self.destination = PathField("结果保存位置", "选择处理结果目录", inline=True)
        self.destination.input.setText(str(output))
        self.start_button = button("", self.start, "primary")
        output_row = QHBoxLayout()
        output_row.addWidget(self.destination, 1)
        output_row.addWidget(self.start_button, alignment=Qt.AlignmentFlag.AlignRight)
        controls.addLayout(output_row)

        grid = form_page(parameters)
        self.rows, self.columns = integer(1, 100, 2), integer(1, 100, 3)
        dimensions = QHBoxLayout()
        for title, field in (("行数", self.rows), ("列数", self.columns)):
            caption = label(title)
            caption.setBuddy(field)
            field.setMaximumWidth(110)
            dimensions.addWidget(caption)
            dimensions.addWidget(field)
            dimensions.addSpacing(12)
        dimensions.addStretch()
        grid.addRow(dimensions)
        self.keep_empty = QCheckBox("保留无框裁片，写出空标注")
        self.keep_empty.setToolTip("保存裁剪后没有标注的小图，并生成 shapes 为空的 JSON，可供背景样本训练使用。")
        self.keep_empty.setChecked(True)
        grid.addRow(self.keep_empty)
        roi = form_page(parameters)
        self.padding = integer(0, 10000, 0)
        self.padding.setMaximumWidth(110)
        roi.addRow("向外扩展像素", self.padding)
        roi.addRow(label("按原标签生成分类目录，ROI 保存为 PNG。", "muted"))
        labels = form_page(parameters)
        self.separator = QLineEdit(";")
        self.separator.setMaximumWidth(160)
        labels.addRow("分隔符", self.separator)
        self.label_options = {}
        for part, title in (("before", "前标签输出"), ("after", "后标签输出")):
            settings = QHBoxLayout()
            enable = QCheckBox(title)
            enable.setChecked(True)
            retain = choice((("保留前标签", "before"), ("保留后标签", "after"), ("保留完整标签", "both")))
            retain.setCurrentIndex(int(part == "after"))
            folder = choice((("保留原目录结构", ""), ("按前标签建目录", "before"), ("按后标签建目录", "after")))
            self.label_options[part] = enable, retain, folder
            for field in (enable, retain, folder):
                settings.addWidget(field)
            labels.addRow(settings)
        self.augmentation = AugmentationOptions(all_samples=True)
        rename = form_page(parameters)
        self.old_name, self.new_name = QLineEdit(), QLineEdit()
        for field in (self.old_name, self.new_name):
            field.setMaximumWidth(480)
        rename.addRow("当前完整标签", self.old_name)
        rename.addRow("新的完整标签", self.new_name)
        inspect = form_page(parameters)
        self.check_mode = choice((("缺少配对 JSON", "missing"), ("疑似空白 PCB", "blank")))
        self.check_mode.setMaximumWidth(300)
        self.minimum_area = integer(1, 999999, 100)
        self.minimum_area.setMaximumWidth(125)
        inspect.addRow("检查规则", self.check_mode)
        inspect.addRow("最小边缘连通域面积", self.minimum_area)
        inspect.setRowVisible(self.minimum_area, False)
        self.check_mode.currentIndexChanged.connect(lambda: self.update_check_parameters(inspect))
        batches = form_page(parameters)
        batch_options = QHBoxLayout()
        self.include_annotated = QCheckBox(ANNOTATED_BATCH)
        self.include_ok = QCheckBox(OK_CANDIDATE_BATCH)
        for option in (self.include_annotated, self.include_ok):
            option.setChecked(True)
            batch_options.addWidget(option)
        batch_options.addStretch(1)
        batches.addRow("导出批次", batch_options)
        self.batch_layout = choice((("保留子目录", False), ("平铺输出", True)))
        self.batch_layout.setMaximumWidth(300)
        batches.addRow("目录结构", self.batch_layout)
        self.option_pages = {
            "grid": grid.parentWidget(), "roi": roi.parentWidget(), "labels": labels.parentWidget(),
            "augment": self.augmentation, "rename": rename.parentWidget(), "inspect": inspect.parentWidget(),
            "annotation_batches": batches.parentWidget(),
        }
        for page in self.option_pages.values():
            page.hide()
            parameter_layout.addWidget(page)

        self.details = table(("图片或文件", "状态", "详情"))
        self.details.setMinimumHeight(108)
        self.details.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.details_area = QSplitter(Qt.Orientation.Horizontal)
        self.details_area.setChildrenCollapsible(False)
        self.details_area.addWidget(self.details)
        self.missing_preview_panel = QWidget()
        missing_preview_layout = QVBoxLayout(self.missing_preview_panel)
        missing_preview_layout.setContentsMargins(6, 0, 0, 0)
        self.missing_preview = ImagePreview()
        self.missing_preview.setAccessibleName("缺少配对 JSON 的图片预览")
        self.missing_preview.setToolTip("A 上一张，D 下一张。Ctrl + 滚轮缩放，拖动查看图片。")
        self.missing_file_info = label("", "muted", wrap=True)
        missing_preview_layout.addWidget(self.missing_preview, 1)
        missing_preview_layout.addWidget(self.missing_file_info)
        self.details_area.addWidget(self.missing_preview_panel)
        self.details_area.setSizes([500, 620])
        self.details_area.setStretchFactor(0, 5)
        self.details_area.setStretchFactor(1, 6)
        self.missing_preview_shortcuts = image_shortcuts(self.details_area, self.move_missing_preview)
        self.details.selectionModel().currentRowChanged.connect(self.show_missing_preview)
        controls.addWidget(self.details_area, 1)
        self.blank_review = BlankReview(self.recycle_review_items)
        self.blank_review.hide()
        controls.addWidget(self.blank_review, 1)

        actions = QHBoxLayout()
        self.recycle_button = button("确认所选并移入回收站…", self.recycle)
        self.recycle_button.setEnabled(False)
        actions.addWidget(self.recycle_button)
        self.result_picker = QComboBox()
        self.result_picker.setAccessibleName("处理结果数据集")
        self.result_picker.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.result_picker.setMinimumContentsLength(18)
        actions.addWidget(self.result_picker, 1)
        self.next_button = button("使用处理结果", self.open_result)
        self.next_button.setEnabled(False)
        actions.addWidget(self.next_button)
        self.ok_button = button("去筛选 OK 样本", self.open_ok_candidates)
        actions.addWidget(self.ok_button)
        self.retry_batch_button = button("批量改名并重新导出", lambda: self.start(rename_conflicts=True))
        self.retry_batch_button.setToolTip("给重名的导出副本添加编号并同步更新配对标注。")
        self.retry_batch_button.hide()
        actions.addWidget(self.retry_batch_button)
        actions.addStretch(1)
        controls.addLayout(actions)
        self.job = WorkbenchTask(layout, "数据预处理", tasks, controls=self.controls)
        self.operation.idToggled.connect(self.change_operation)
        self.dataset.currentIndexChanged.connect(self.clear_candidates)
        for changed in (self.dataset.currentIndexChanged, self.destination.input.textChanged,
                        self.batch_layout.currentIndexChanged, self.include_annotated.toggled, self.include_ok.toggled):
            changed.connect(self.retry_batch_button.hide)
        self.result_picker.currentIndexChanged.connect(self.update_result_actions)
        self.catalog.changed.connect(self.update_result_actions)
        self.check_mode.currentIndexChanged.connect(self.clear_candidates)
        self.minimum_area.valueChanged.connect(self.clear_candidates)
        self.details.itemSelectionChanged.connect(self.update_recycle)
        self.operation.button(0).setChecked(True)
        self.update_result_actions()

    def current_operation(self):
        return PREPROCESS_OPERATIONS[self.operation.checkedId()][1]

    def update_check_parameters(self, form):
        form.setRowVisible(self.minimum_area, self.check_mode.currentData() == "blank")
        self.parameter_area.updateGeometry()

    def change_operation(self, index, checked):
        if not checked:
            return
        _, operation, action = PREPROCESS_OPERATIONS[index]
        for name, page in self.option_pages.items():
            page.setVisible(name == operation)
        self.parameter_area.updateGeometry()
        self.parameter_area.verticalScrollBar().setValue(0)
        self.destination.setVisible(operation not in {"inspect", "rename"})
        self.start_button.setText(action)
        self.retry_batch_button.hide()
        self.clear_candidates()
        self.update_result_actions()

    def select(self, dataset):
        self.dataset.select(dataset)

    def clear_candidates(self, *_signal):
        if self.candidates:
            self.details.setRowCount(0)
        self.candidates = []
        self.candidate_dataset = None
        self.blank_review.clear()
        self.set_missing_preview_visible(False)
        self.missing_preview.reset("请选择候选图片")
        self.missing_file_info.clear()
        blank_check = self.is_blank_check()
        self.blank_review.setVisible(blank_check)
        self.details_area.setVisible(not blank_check)
        self.update_recycle()

    def is_blank_check(self):
        return self.current_operation() == "inspect" and self.check_mode.currentData() == "blank"

    def set_missing_preview_visible(self, visible):
        self.missing_preview_panel.setVisible(visible)
        for shortcut in self.missing_preview_shortcuts:
            shortcut.setEnabled(visible)

    def show_missing_preview(self, *_signal):
        if self.missing_preview_panel.isHidden():
            return
        row = self.details.currentRow()
        if self.candidate_dataset is not None and 0 <= row < len(self.candidates):
            show_candidate_preview(self.missing_preview, self.missing_file_info,
                                   self.candidate_dataset, self.candidates[row])
        else:
            self.missing_preview.reset("请选择候选图片")
            self.missing_file_info.clear()

    def move_missing_preview(self, step):
        if self.candidates:
            row = max(0, min(self.details.currentRow() + step, len(self.candidates) - 1))
            self.details.setCurrentCell(row, 0, QItemSelectionModel.SelectionFlag.NoUpdate)

    def update_recycle(self):
        self.recycle_button.setVisible(bool(self.candidates) and not self.is_blank_check())
        self.recycle_button.setEnabled(any(index.row() < len(self.candidates)
                                           for index in self.details.selectionModel().selectedRows()))

    def start(self, *, rename_conflicts=False):
        dataset = self.dataset.currentData()
        if dataset is None:
            self.job.status.setText("请先选择已登记的数据集。")
            return
        operation = self.current_operation()
        self.clear_candidates()
        self.details.setRowCount(0)
        progress = self.job.progress.record
        if operation == "inspect":
            self.job.start("正在检查候选图片…", cleanup_candidates,
                           lambda result: self.show_candidates(dataset, result), dataset,
                           self.check_mode.currentData(), self.minimum_area.value(), progress=progress)
            return
        if operation == "rename":
            old, new = self.old_name.text().strip(), self.new_name.text().strip()
            if not old or not new or new == old:
                self.job.status.setText("请填写两个不同的完整标签。")
                return
            if QMessageBox.question(self.panel, "确认批量重命名", f"将原 JSON 中的「{old}」精确替换为「{new}」？"
                                    ) == QMessageBox.StandardButton.Yes:
                self.job.start("正在检查并写入标签…", rename_labels, self.renamed, dataset, old, new, progress=progress)
            return
        destination = self.destination.input.text().strip()
        if not destination:
            self.job.status.setText("请选择结果保存位置。")
            return
        if operation == "annotation_batches":
            if not (self.include_annotated.isChecked() or self.include_ok.isChecked()):
                self.job.status.setText("请至少选择一个导出批次。")
                return
            self.ok_candidates = None
            self.result_picker.clear()
            self.update_result_actions()
            self.retry_batch_button.hide()
            self.job.start("正在扫描标注状态…", export_annotation_batches, self.show_annotation_batches,
                           dataset, destination, flatten=self.batch_layout.currentData(), rename_conflicts=rename_conflicts,
                           include_annotated=self.include_annotated.isChecked(), include_ok=self.include_ok.isChecked(),
                           progress=progress, phase=self.job.record_phase, failed=self.show_batch_failure)
            return
        settings = {"rows": self.rows.value(), "columns": self.columns.value(), "padding": self.padding.value(),
                    "keep_empty": self.keep_empty.isChecked(), "separator": self.separator.text(),
                    "outputs": tuple(LabelOutput(part, retain.currentData(), folder.currentData())
                                     for part, (enabled, retain, folder) in self.label_options.items()
                                     if enabled.isChecked())}
        if operation == "augment":
            try:
                settings["augmentation"] = self.augmentation.settings()[0]
            except ValueError as error:
                self.job.status.setText(str(error))
                return
        self.job.start("正在生成处理结果…", preprocess_dataset, self.show_result, dataset, destination, operation,
                       progress=progress, **settings)

    def renamed(self, result):
        self.job.status.setText(f"已更新 {result[0]} 个 JSON 中的 {result[1]} 个标签。")

    def show_result(self, result):
        directory, datasets, count, issues = result
        self.catalog.add(*datasets)
        self.ok_candidates = None
        self.result_picker.clear()
        for dataset in datasets:
            self.result_picker.addItem(dataset.name, dataset)
        fill_table(self.details, [(item["file"], item["type"], item["detail"]) for item in issues])
        self.job.status.setText(f"已生成 {count:,} 张图片 · {len(issues):,} 条异常 · {directory}")

    def show_annotation_batches(self, result):
        self.catalog.add(*(dataset for dataset in (result.annotated, result.ok_candidates) if dataset is not None))
        self.ok_candidates = result.ok_candidates
        if result.annotated is not None:
            self.result_picker.addItem(result.annotated.name, result.annotated)
        self.update_result_actions()
        fill_table(self.details, [(item["file"], item["type"], item["detail"]) for item in result.issues]
                   + [(source, "已改名导出", target) for source, target in result.renamed.items()])
        summary = (f"{ANNOTATED_BATCH} {result.annotated_count:,} 张 · {OK_CANDIDATE_BATCH} {result.ok_count:,} 张"
                   f" · {len(result.issues):,} 条异常")
        if result.renamed:
            summary += f" · {len(result.renamed):,} 张已改名"
        self.job.status.setText(f"{summary}\n{result.directory}")

    def show_batch_failure(self, error):
        if isinstance(error, AnnotationBatchCollision):
            self.job.status.setText(f"{error}请查看下表的源路径。")
            self.retry_batch_button.setVisible(error.flatten)
            fill_table(self.details, [(source, "文件名冲突", f"输出：{target}\n标注：{annotation}" if annotation else
                                      f"输出：{target}") for source, target, annotation in error.rows])

    def update_result_actions(self):
        has_results = self.result_picker.count() > 0
        self.result_picker.setVisible(has_results)
        self.next_button.setVisible(has_results)
        self.next_button.setEnabled(self.catalog.contains(self.result_picker.currentData()))
        self.ok_button.setVisible(self.current_operation() == "annotation_batches"
                                  and self.catalog.contains(self.ok_candidates))

    def open_result(self):
        dataset = self.result_picker.currentData()
        if self.catalog.contains(dataset):
            self.handoff(dataset, "export" if dataset.kind == "classification" else "stats")

    def open_ok_candidates(self):
        if self.catalog.contains(self.ok_candidates):
            self.handoff(self.ok_candidates, "ok_samples")

    def show_candidates(self, dataset, result):
        self.candidate_dataset = dataset
        self.candidates, issues = result
        count = len(self.candidates)
        if self.is_blank_check():
            self.blank_review.set_results(dataset, self.candidates, issues)
            self.job.status.setText(f"{count:,} 张图片待复核 · {len(issues):,} 张检查失败。")
        else:
            with QSignalBlocker(self.details.selectionModel()):
                fill_table(self.details, [(item.image, item.reason, item.annotation or "") for item in self.candidates]
                           + [("", "检查失败", error) for error in issues])
                if self.candidates:
                    self.details.setCurrentCell(0, 0, QItemSelectionModel.SelectionFlag.NoUpdate)
            self.set_missing_preview_visible(bool(self.candidates))
            if self.candidates:
                self.show_missing_preview()
                self.details.setFocus(Qt.FocusReason.OtherFocusReason)
            self.job.status.setText(f"找到 {count:,} 张候选图片。请选中要移入回收站的条目。")
        self.update_recycle()

    def recycle_review_items(self, candidates):
        selected = tuple(item for item in candidates if item is not None)
        if not selected or self.candidate_dataset is None or self.job.pending is not None:
            return
        target = f"「{selected[0].image}」" if len(selected) == 1 else f"{len(selected):,} 张勾选图片"
        if QMessageBox.question(
            self.panel, "确认移入回收站", f"将 {target} 及已配对 JSON 移入系统回收站？"
        ) == QMessageBox.StandardButton.Yes:
            self.job.start("正在复查配对并移入回收站…", recycle_candidate_images, self.review_recycled,
                           self.candidate_dataset, selected, progress=self.job.progress.record)

    def review_recycled(self, result):
        recycled, issues = result
        self.blank_review.finish_recycling(recycled, issues)
        self.candidates = list(self.blank_review.candidates)
        self.job.status.setText(
            f"已回收 {len(recycled):,} 张 · 剩余 {len(self.candidates):,} 张待复核 · {len(issues):,} 条需查看的结果"
        )

    def recycle(self):
        selected = [self.candidates[index.row()] for index in self.details.selectionModel().selectedRows()
                    if index.row() < len(self.candidates)]
        if selected and QMessageBox.question(
            self.panel, "确认移入回收站", f"将 {len(selected)} 张所选图片及已配对 JSON 移入系统回收站？"
        ) == QMessageBox.StandardButton.Yes:
            self.job.start("正在复查配对并移入回收站…", recycle_candidates, self.recycled,
                           self.candidate_dataset, selected, progress=self.job.progress.record)

    def recycled(self, result):
        self.clear_candidates()
        count, issues = result
        fill_table(self.details, [("", "保留或处理失败", error) for error in issues])
        self.job.status.setText(f"已回收 {count} 张图片 · {len(issues)} 条需查看的结果")

    def close(self):
        self.job.close()


class PreannotationPage:
    def __init__(self, layout, catalog, tasks, output, browse):
        self.catalog, self.browse = catalog, browse
        self.result = None
        self.result_images = None
        controls = QWidget()
        form = QFormLayout(controls)
        self.dataset = DatasetPicker(catalog)
        self.weights = PathField("模型权重", "选择检测或分割权重", "YOLO 模型 (*.pt *.torchscript *.onnx *.engine)")
        self.output = PathField("预标注保存位置", "请选择输出目录")
        self.output.input.setText(str(output))
        self.task = choice((("目标检测", "detect"), ("实例分割", "segment")))
        self.size = integer(32, 4096, 640)
        self.confidence, self.iou = fraction(0.25), fraction(0.7)
        self.batch = integer(1, 32, 4)
        self.device = QLineEdit(placeholderText="自动，或填写 cpu / 0")
        self.only_missing = QCheckBox("仅处理缺少 JSON 的图片")
        self.only_missing.setChecked(True)
        form.addRow(self.dataset.with_import())
        form.addRow(self.weights)
        form.addRow(self.output)
        form.addRow("模型任务", self.task)
        parameters = QHBoxLayout()
        for title, widget in (("推理尺寸", self.size), ("置信度", self.confidence), ("NMS IoU", self.iou),
                              ("批量大小", self.batch)):
            parameters.addWidget(label(title))
            parameters.addWidget(widget, 1)
        form.addRow(parameters)
        form.addRow("运行设备", self.device)
        form.addRow(self.only_missing)
        actions = QHBoxLayout()
        actions.addWidget(button("生成预标注", self.start, "primary"))
        self.review = button("浏览并确认结果", self.open_result)
        self.review.setEnabled(False)
        self.catalog.changed.connect(self.update_review)
        actions.addWidget(self.review)
        form.addRow(actions)
        layout.addWidget(controls)
        self.issues = table(("预标注失败明细",))
        layout.addWidget(self.issues, 1)
        self.job = WorkbenchTask(layout, "模型预标注", tasks, controls=controls)
        for dataset in reversed(self.catalog.catalog.entries.values()):
            if images := preannotation_images(dataset):
                self.result, self.result_images = dataset, images
                self.job.status.setText(f"上次预标注结果 · {Path(dataset.root).parent}")
                break
        self.update_review()

    def start(self):
        dataset, weights, output = self.dataset.currentData(), self.weights.input.text().strip(), self.output.input.text().strip()
        if not dataset or not weights or not output:
            self.job.status.setText("请选择数据集、权重和保存位置。")
            return
        settings = PreannotationSettings(self.task.currentData(), self.size.value(), self.confidence.value(),
                                         self.iou.value(), self.batch.value(), self.device.text(),
                                         self.only_missing.isChecked())
        self.job.start("正在批量推理并生成 LabelMe 标注…", preannotate, self.finished, dataset, weights, output,
                       settings, progress=self.job.progress.record)

    def finished(self, result):
        path, datasets, count, issues = result
        self.catalog.add(*datasets)
        self.result = datasets[0]
        self.result_images = preannotation_images(self.result)
        self.update_review()
        fill_table(self.issues, [(item,) for item in issues])
        self.job.status.setText(f"已生成 {count:,} 份待确认标注 · {len(issues)} 条推理异常 · {path}")

    def update_review(self):
        self.review.setEnabled(self.catalog.contains(self.result))

    def open_result(self):
        if self.catalog.contains(self.result):
            self.browse(self.result, review=True, review_images=self.result_images)

    def close(self):
        self.job.close()


EXPORT_FORMATS = (
    ("YOLO 检测", "YOLO"),
    ("COCO", "COCO"),
    ("Pascal VOC", "VOC"),
    ("分类样本目录", "classification"),
)


class FormatExportPage:
    def __init__(self, layout, catalog, tasks, output, split_page):
        self.split_page = split_page
        self.result = None
        layout.setSpacing(8)
        controls = QWidget()
        content = QVBoxLayout(controls)
        content.setContentsMargins(0, 0, 0, 0)
        content.setSpacing(8)
        layout.addWidget(controls)

        row = QHBoxLayout()
        row.addWidget(label("训练格式", "fieldLabel"))
        self.formats = QButtonGroup(controls)
        for index, (title, _) in enumerate(EXPORT_FORMATS):
            option = QRadioButton(title)
            option.setObjectName("workflowOption")
            self.formats.addButton(option, index)
            row.addWidget(option, 1)
        self.formats.button(0).setChecked(True)
        content.addLayout(row)

        source_panel, source_layout = card()
        source_layout.setContentsMargins(12, 7, 12, 7)
        source_layout.setSpacing(4)
        self.source = choice((("使用当前划分清单", "current"), ("从文件读取", "file")))
        self.manifest = PathField("划分清单", "选择 CSV 清单或增强划分计划", "划分清单 (*.csv *.json)", inline=True)
        self.detection_source = QHBoxLayout()
        self.detection_source.addWidget(self.source, 1)
        self.detection_source.addWidget(self.manifest, 2)
        self.classification = DatasetPicker(catalog, kinds=("classification",))
        self.classification_row = self.classification.with_import(from_directory=load_roi_dataset)
        source_fields = QFormLayout()
        source_fields.addRow("划分来源", self.detection_source)
        source_fields.addRow(self.classification_row)
        source_layout.addLayout(source_fields)
        self.source_fields = source_fields
        self.summary = label("", "muted", wrap=True)
        source_layout.addWidget(self.summary)
        self.plan_source = QLineEdit()
        self.plan_source.setObjectName("exportPlanSource")
        self.plan_source.setAccessibleName("划分清单的数据目录")
        self.plan_source.setReadOnly(True)
        source_layout.addWidget(self.plan_source)
        content.addWidget(source_panel)

        self.yolo_options = YoloExportOptions(compact=True)
        self.full = QCheckBox("保留完整标签")
        self.full.setToolTip("关闭时使用 PCB 固定大类，开启时保留完整标签名称")
        self.detection_parameters, detection_layout = card()
        detection_layout.setContentsMargins(12, 9, 12, 9)
        detection_layout.addWidget(self.full)
        content.addWidget(self.detection_parameters)
        self.yolo_area = ParameterArea()
        self.yolo_area.setWidgetResizable(True)
        self.yolo_area.setFrameShape(QScrollArea.Shape.NoFrame)
        self.yolo_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.yolo_area.setWidget(self.yolo_options)
        content.addWidget(self.yolo_area, 1)
        self.output = PathField("导出保存位置", "选择数据集目录外的位置", inline=True)
        self.output.input.setText(str(output))

        actions = QHBoxLayout()
        actions.addWidget(self.yolo_options.thread_controls)
        actions.addWidget(self.output, 1)
        self.open_button = button("打开结果目录", self.open_result)
        self.open_button.hide()
        actions.addWidget(self.open_button)
        self.export_button = button("导出", self.start, "primary")
        actions.addWidget(self.export_button)
        content.addLayout(actions)
        self.job = WorkbenchTask(layout, "训练格式导出", tasks, controls=controls)
        self.job.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addStretch(1)
        self.formats.idToggled.connect(self.change_format)
        self.source.currentIndexChanged.connect(self.update_fields)
        self.classification.currentIndexChanged.connect(self.update_fields)
        self.manifest.input.textChanged.connect(self.update_fields)
        self.update_fields()

    def current_format(self):
        return EXPORT_FORMATS[self.formats.checkedId()][1]

    def change_format(self, _index, checked):
        if checked:
            self.update_fields()

    def current_plan(self):
        if self.source.currentData() == "current":
            return self.split_page.export_plan()
        filename = self.manifest.input.text().strip()
        if not filename:
            return None
        if Path(filename).suffix.lower() == ".json":
            return load_augmented_plan(filename)
        return YoloExportPlan.from_csv(filename)

    def update_fields(self, *_signal):
        target = self.current_format()
        detecting = target != "classification"
        self.source_fields.setRowVisible(self.detection_source, detecting)
        self.manifest.setVisible(detecting and self.source.currentData() == "file")
        self.source_fields.setRowVisible(self.classification_row, not detecting)
        yolo = target == "YOLO"
        self.yolo_area.setVisible(yolo)
        self.yolo_options.thread_controls.setVisible(yolo)
        self.detection_parameters.setVisible(target in {"COCO", "VOC"})
        self.export_button.setText(f"导出 {target}" if detecting else "导出分类样本")

        if not detecting:
            self.plan_source.hide()
            dataset = self.classification.currentData()
            if dataset is None:
                self.summary.setText("请选择 ROI 裁剪生成的分类数据集。")
                return
            try:
                count = len(read_roi_result(Path(dataset.root))["samples"])
            except (OSError, ValueError, RecursionError) as error:
                self.summary.setText(str(error))
            else:
                self.summary.setText(f"分类样本 {count:,} 张 · {dataset.root}")
            return

        try:
            plan = self.current_plan()
        except (OSError, ValueError, csv.Error, RecursionError) as error:
            self.summary.setText(f"无法读取清单：{error}")
            plan = None
        else:
            if plan is None:
                self.summary.setText("请在划分页生成清单，或从文件读取已有清单。")
            else:
                planned = isinstance(plan, AugmentedExportPlan)
                counts = Counter(row["split"] for row in plan.samples) if planned else Counter(
                    entry.split for entry in plan.entries
                )
                partitions = ("排除" if part == EXCLUDED else part for part in ASSIGNMENTS)
                totals = " · ".join(f"{name} {counts[part]:,}" for name, part in zip(partitions, ASSIGNMENTS))
                modified = " · 含未保存调整" if self.source.currentData() == "current" and self.split_page.dirty else ""
                description = " · 增强参数取自计划" if planned else ""
                self.summary.setText(f"{totals}{modified}{description}")
        self.plan_source.setVisible(plan is not None)
        source_path = str(plan.source) if plan is not None else ""
        self.plan_source.setText(source_path)
        self.plan_source.setCursorPosition(0)
        self.plan_source.setToolTip(source_path)
        planned = isinstance(plan, AugmentedExportPlan)
        self.yolo_options.set_planned(planned)
        self.yolo_area.setVisible(yolo and not planned)

    def select_yolo(self):
        self.formats.button(0).setChecked(True)
        plan = self.split_page.export_plan()
        self.source.setCurrentIndex(self.source.findData("current" if plan is not None else "file"))
        if plan is None and self.split_page.path and self.split_page.reports is None:
            self.manifest.input.setText(str(self.split_page.path))
        self.update_fields()

    def select(self, dataset):
        self.formats.button(len(EXPORT_FORMATS) - 1).setChecked(True)
        self.classification.select(dataset)
        self.update_fields()

    def start(self):
        target = self.current_format()
        destination = self.output.input.text().strip()
        if not destination:
            self.job.status.setText("请选择导出保存位置。")
            return
        options = {"progress": self.job.progress.record}
        completed = self.finished
        if target == "classification":
            dataset = self.classification.currentData()
            if not dataset:
                self.classification.setFocus()
                return
            worker, args = export_classification, (dataset, destination)
        else:
            try:
                plan = self.current_plan()
                if plan is None:
                    raise ValueError("请选择划分清单。")
                planned = isinstance(plan, AugmentedExportPlan)
                if target == "YOLO":
                    worker, args, params = self.yolo_task(plan, destination, planned)
                    options.update(params)
                    if self.source.currentData() == "current":
                        completed = lambda path: self.finished(path, plan)
                else:
                    worker, args = export_detection_format, (plan.source, plan.entries, destination, target)
                    options.update(full_labels=self.full.isChecked(), augmented_plan=plan if planned else None)
            except (OSError, ValueError, csv.Error, RecursionError) as error:
                self.job.status.setText(str(error))
                return
        self.result = None
        self.open_button.hide()
        self.job.start("正在按选定格式导出…", worker, completed, *args, failed=self.failed, **options)

    def yolo_task(self, plan, destination, planned):
        options = {
            "workers": self.yolo_options.export_threads.value(),
            "on_phase": self.job.record_phase,
        }
        if planned:
            return export_planned_split, (plan, destination), options
        previous = self.yolo_options.previous_path()
        if previous == "":
            raise ValueError("请选择已有 YOLO 导出目录。")
        options["previous_export"] = previous
        return export_yolo, (plan, destination), {**options, "settings": self.yolo_options.settings()}

    def finished(self, path, plan=None):
        if plan is not None:
            self.split_page.export_finished(plan, path)
        self.result = path
        self.job.progress.hide()
        self.open_button.show()
        self.job.status.setText(f"已导出至 {path}")
        self.update_fields()

    def failed(self, error):
        self.result = getattr(error, "intermediate_output", None)
        if self.result is not None:
            self.open_button.show()
            self.job.status.setText(f"{self.job.status.text()}\n已保留中间结果 · {self.result / 'intermediate'}")

    def open_result(self):
        if self.result is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.result)))

    def close(self):
        self.job.close()
