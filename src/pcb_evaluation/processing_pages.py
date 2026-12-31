"""Data preprocessing, model pre-annotation, and training format controls."""

from collections import Counter
import csv
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGridLayout, QHBoxLayout,
    QLineEdit, QMessageBox, QRadioButton, QScrollArea, QSpinBox, QTabWidget, QVBoxLayout, QWidget,
)

from .augmentation_options import AugmentationOptions
from .blank_review import CandidateReview
from .dataset_processing import (
    ANNOTATED_BATCH, OK_CANDIDATE_BATCH, AnnotationBatchCollision, LabelOutput,
    cleanup_candidates, export_annotation_batches, preprocess_dataset, recycle_candidate_images, rename_labels,
)
from .dataset_splits import DATASET_SPLITS, DEFAULT_SPLIT_RATIOS
from .detection_formats import (
    export_classification, export_detection_format, export_direct_yolo, load_roi_dataset, prepare_direct_yolo,
    read_roi_result,
)
from .preannotation import PreannotationSettings, preannotate, preannotation_images
from .qt_widgets import PathField, button, card, fill_table, label, table
from .training_export import (
    AugmentedExportPlan, YoloExportPlan, YoloExportSettings, export_counts, export_planned_split, export_yolo,
    load_augmented_plan,
)
from .training_export_dialog import YoloExportOptions
from .training_split import ASSIGNMENTS, DEFAULT_SPLIT_SEED, EXCLUDED
from .workbench_widgets import DatasetPicker, WorkbenchTask, add_processing_threads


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
    ("导出 YOLO 检测", "yolo", "导出 YOLO 检测"),
)


class PreprocessingPage:
    def __init__(self, layout, catalog, tasks, output, handoff):
        self.panel = layout.parentWidget()
        self.catalog = catalog
        self.handoff = handoff
        self.ok_candidates = None
        self.yolo_result = None
        self.controls = QWidget()
        controls = QVBoxLayout(self.controls)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(9)
        layout.addWidget(self.controls, 1)
        self.dataset = DatasetPicker(catalog)
        controls.addWidget(self.dataset.with_import(register=False))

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
        output_row.addStretch()
        self.workers = add_processing_threads(output_row, "preprocessing/processingThreads")
        self.workers.setToolTip("同时处理图片或标注的后台线程数")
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
        yolo = form_page(parameters)
        self.yolo_tabs = QTabWidget()
        ratios_form = form_page(self.yolo_tabs)
        ratios = QHBoxLayout()
        self.yolo_ratios = {}
        for split, default in zip(DATASET_SPLITS, (100, 0, 0)):
            caption = label(split, "fieldLabel")
            field = integer(0, 100, default)
            field.setAccessibleName(f"{split} 比例")
            caption.setBuddy(field)
            ratios.addWidget(caption)
            ratios.addWidget(field)
            self.yolo_ratios[split] = field
        ratios.addStretch()
        ratios_form.addRow("导出比例", ratios)
        self.yolo_seed = integer(0, 2_147_483_647, DEFAULT_SPLIT_SEED)
        ratios_form.addRow("划分种子", self.yolo_seed)
        ratios_form.addRow(label("只导出比例大于 0 的集合。同一原图的样本留在同一集合。", "muted", wrap=True))
        self.yolo_tabs.addTab(ratios_form.parentWidget(), "划分设置")
        self.yolo_augmentation = AugmentationOptions(augmentation=None, splits=(), compact=True)
        self.yolo_tabs.addTab(self.yolo_augmentation, "增强设置")
        yolo.addRow(self.yolo_tabs)
        yolo.addRow(button("预览与检查", self.preview_yolo))
        self.option_pages = {
            "grid": grid.parentWidget(), "roi": roi.parentWidget(), "labels": labels.parentWidget(),
            "augment": self.augmentation, "rename": rename.parentWidget(), "inspect": inspect.parentWidget(),
            "annotation_batches": batches.parentWidget(), "yolo": yolo.parentWidget(),
        }
        for page in self.option_pages.values():
            page.hide()
            parameter_layout.addWidget(page)

        self.details = table(("图片或文件", "状态", "详情"))
        self.details.setMinimumHeight(108)
        self.details.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        controls.addWidget(self.details, 1)
        self.candidate_review = CandidateReview(self.recycle_review_items, tasks)
        self.candidate_review.hide()
        controls.addWidget(self.candidate_review, 1)

        actions = QHBoxLayout()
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
        self.open_yolo_button = button("打开导出目录", self.open_yolo_result)
        actions.addWidget(self.open_yolo_button)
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
        for field in self.yolo_ratios.values():
            field.valueChanged.connect(self.refresh_yolo_scopes)
        self.yolo_seed.valueChanged.connect(self.clear_candidates)
        self.yolo_augmentation.changed.connect(self.clear_candidates)
        self.operation.button(0).setChecked(True)
        self.refresh_yolo_scopes()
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
        self.clear_candidates(reset_details=True)
        self.update_result_actions()

    def select(self, dataset):
        self.dataset.select(dataset)

    def clear_candidates(self, *_signal, reset_details=False):
        self.candidate_review.clear()
        operation = self.current_operation()
        inspecting = operation == "inspect"
        exporting_yolo = operation == "yolo"
        self.candidate_review.setVisible(inspecting)
        self.details.setVisible(not inspecting)
        if exporting_yolo:
            self.yolo_result = None
            self.open_yolo_button.hide()
        if reset_details or exporting_yolo:
            self.details.setRowCount(0)
        if self.job.pending is None and (reset_details or inspecting or exporting_yolo):
            self.job.progress.hide()
            self.job.status.clear()

    def start(self, *, rename_conflicts=False):
        dataset = self.dataset.currentData()
        if dataset is None:
            self.job.status.setText("请选择数据集或导入临时数据。")
            return
        operation = self.current_operation()
        self.clear_candidates()
        self.details.setRowCount(0)
        progress = self.job.progress.record
        workers = self.workers.value()
        if operation == "inspect":
            self.job.start("正在扫描目录并配对标注…", cleanup_candidates,
                           lambda result: self.show_candidates(dataset, result), dataset,
                           self.check_mode.currentData(), self.minimum_area.value(), progress=progress,
                           phase=self.job.record_phase, workers=workers, show_counts=True)
            return
        if operation == "rename":
            old, new = self.old_name.text().strip(), self.new_name.text().strip()
            if not old or not new or new == old:
                self.job.status.setText("请填写两个不同的完整标签。")
                return
            if QMessageBox.question(self.panel, "确认批量重命名", f"将原 JSON 中的「{old}」精确替换为「{new}」？"
                                    ) == QMessageBox.StandardButton.Yes:
                self.job.start("正在扫描目录并配对标注…", rename_labels, self.renamed, dataset, old, new,
                               progress=progress, phase=self.job.record_phase, workers=workers, show_counts=True)
            return
        destination = self.destination.input.text().strip()
        if not destination:
            self.job.status.setText("请选择结果保存位置。")
            return
        if operation == "yolo":
            try:
                ratios, seed, settings = self.direct_yolo_settings()
            except ValueError as error:
                self.job.status.setText(str(error))
                return
            self.job.start("正在扫描并导出 YOLO 检测数据…", export_direct_yolo, self.show_yolo_result,
                           dataset, destination, ratios, seed, settings, progress=progress,
                           on_phase=self.job.record_phase, workers=workers, show_counts=True)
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
                           progress=progress, phase=self.job.record_phase, workers=workers, show_counts=True,
                           failed=self.show_batch_failure)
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
        self.job.start("正在扫描目录并配对标注…", preprocess_dataset, self.show_result, dataset, destination, operation,
                       progress=progress, phase=self.job.record_phase, workers=workers, show_counts=True, **settings)

    def renamed(self, result):
        self.job.status.setText(f"已更新 {result[0]} 个 JSON 中的 {result[1]} 个标签。")

    def refresh_yolo_scopes(self):
        for split, control in self.yolo_augmentation.splits.items():
            available = self.yolo_ratios[split].value() > 0
            control.setEnabled(available)
            if not available:
                control.setChecked(False)
        self.clear_candidates()

    def direct_yolo_settings(self):
        ratios = tuple(field.value() for field in self.yolo_ratios.values())
        if not any(ratios):
            raise ValueError("请至少为一个集合填写大于 0 的比例。")
        augmentation, splits = self.yolo_augmentation.settings()
        return ratios, self.yolo_seed.value(), YoloExportSettings(augmentation=augmentation, augment_splits=splits)

    def preview_yolo(self):
        dataset = self.dataset.currentData()
        if dataset is None:
            self.job.status.setText("请选择数据集或导入临时数据。")
            return
        try:
            ratios, seed, settings = self.direct_yolo_settings()
        except ValueError as error:
            self.job.status.setText(str(error))
            return
        self.clear_candidates()
        self.job.start("正在扫描 LabelMe 数据…", prepare_direct_yolo,
                       lambda result: self.show_yolo_preview(dataset, settings, result),
                       dataset, ratios, seed, progress=self.job.progress.record,
                       workers=self.workers.value(), show_counts=True)

    def show_yolo_preview(self, dataset, settings, result):
        if self.current_operation() != "yolo":
            self.clear_candidates(reset_details=True)
            return
        if dataset != self.dataset.currentData():
            self.job.progress.hide()
            self.job.status.setText("数据来源已更改，请重新预览。")
            return
        plan, issues = result
        rows = [(item["file"], item["type"], item["detail"]) for item in issues]
        rows.extend((entry.image, f"待转换至 {entry.split}", entry.annotation) for entry in plan.entries)
        fill_table(self.details, rows)
        summary = self.yolo_count_summary(export_counts(plan, settings))
        status = f"已配对待转换 {len(plan.entries):,} 张 · {len(issues):,} 条异常"
        self.job.status.setText(f"{status}\n{summary}" if summary else status)

    @staticmethod
    def yolo_count_summary(counts):
        parts = []
        for split, tally in counts.items():
            if tally["originals"]:
                part = f"{split} {tally['originals']:,} 张原图"
                if tally["augmented"]:
                    part += f" + {tally['augmented']:,} 张增强图"
                parts.append(part)
        return " · ".join(parts)

    def show_yolo_result(self, result):
        self.yolo_result, counts, issues = result
        fill_table(self.details, [(item["file"], item["type"], item["detail"]) for item in issues])
        if self.yolo_result is None:
            self.job.status.setText(f"没有可转换的图片 · {len(issues):,} 条异常")
        else:
            self.job.status.setText(f"已导出 · {self.yolo_count_summary(counts)} · {len(issues):,} 条异常\n"
                                    f"{self.yolo_result}")
        self.update_result_actions()

    def open_yolo_result(self):
        if self.yolo_result is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.yolo_result)))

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
        direct = self.current_operation() == "yolo"
        has_results = not direct and self.result_picker.count() > 0
        self.open_yolo_button.setVisible(direct and self.yolo_result is not None)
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
        if self.dataset.currentData() != dataset or self.current_operation() != "inspect":
            self.job.status.setText("数据来源或处理方式已更改，请重新扫描候选。")
            return
        candidates, issues = result
        self.candidate_review.set_results(dataset, candidates, issues)
        self.job.status.setText(f"{len(candidates):,} 张图片待复核 · {len(issues):,} 张检查失败。")

    def recycle_review_items(self, candidates):
        selected = tuple(item for item in candidates if item is not None)
        dataset = self.candidate_review.dataset
        if not selected or dataset is None or self.job.pending is not None:
            return
        target = f"「{selected[0].image}」" if len(selected) == 1 else f"{len(selected):,} 张勾选图片"
        if any(item.annotation for item in selected):
            target += "及已配对 JSON"
        if QMessageBox.question(
            self.panel, "确认移入回收站", f"将 {target} 移入系统回收站？"
        ) == QMessageBox.StandardButton.Yes:
            self.job.start("正在复查配对并移入回收站…", recycle_candidate_images, self.review_recycled,
                           dataset, selected, progress=self.job.progress.record, phase=self.job.record_phase,
                           workers=self.workers.value(), show_counts=True)

    def review_recycled(self, result):
        recycled, issues = result
        self.candidate_review.finish_recycling(recycled, issues)
        self.job.status.setText(
            f"已回收 {len(recycled):,} 张 · 剩余 {len(self.candidate_review.candidates):,} 张待复核"
            f" · {len(issues):,} 条需查看的结果"
        )

    def close(self):
        self.job.close()
        self.candidate_review.close_preview()


class PreannotationPage:
    def __init__(self, layout, catalog, tasks, output, browse):
        self.catalog, self.browse = catalog, browse
        self.result = None
        self.result_images = None
        controls = QWidget()
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.setSpacing(12)
        self.dataset = DatasetPicker(catalog)
        self.weights = PathField("模型权重", "选择检测或分割权重", "YOLO 模型 (*.pt *.torchscript *.onnx *.engine)",
                                 inline=True)
        self.output = PathField("保存位置", "请选择预标注输出目录", inline=True)
        self.output.input.setText(str(output))
        self.output.input.setCursorPosition(0)
        self.task = choice((("目标检测", "detect"), ("实例分割", "segment")))
        self.size = integer(32, 4096, 640)
        self.confidence, self.iou = fraction(0.25), fraction(0.7)
        self.batch = integer(1, 32, 4)
        self.batch.setToolTip("整图模式下每批的图片数，分块模式下每批的裁片数。")
        self.device = QLineEdit(placeholderText="自动 / cpu / 0")
        self.tiled_inference = QCheckBox("启用分块预标注")
        self.tiled_inference.setToolTip("在内存中划分原图，将预测坐标映射回原图。")
        self.tile_rows, self.tile_columns = integer(1, 100, 2), integer(1, 100, 3)
        self.only_missing = QCheckBox("仅处理缺少 JSON 的图片")
        self.only_missing.setChecked(True)

        inputs, input_layout = card()
        input_layout.setContentsMargins(16, 10, 16, 12)
        input_layout.setSpacing(8)
        input_layout.addWidget(label("数据与模型", "cardTitle"))
        for field in (self.dataset.with_import(), self.weights, self.output):
            input_layout.addWidget(field)
        controls_layout.addWidget(inputs)
        options = QHBoxLayout()
        options.setSpacing(12)
        options.addWidget(self.inference_panel(), 3)
        options.addWidget(self.scope_panel(), 2)
        controls_layout.addLayout(options)

        actions = QHBoxLayout()
        self.workers = add_processing_threads(actions, "preannotation/processingThreads")
        self.workers.setToolTip("扫描原图和标注、写出预标注时使用的线程数")
        actions.addStretch()
        actions.addWidget(button("生成预标注", self.start, "primary"))
        self.review = button("浏览并确认结果", self.open_result)
        self.review.setEnabled(False)
        self.catalog.changed.connect(self.update_review)
        actions.addWidget(self.review)
        controls_layout.addLayout(actions)
        layout.addWidget(controls)
        self.job = WorkbenchTask(layout, "模型预标注", tasks, controls=controls)
        self.issues = table(("预标注失败明细",))
        layout.addWidget(self.issues, 1)
        for dataset in reversed(self.catalog.catalog.entries.values()):
            if images := preannotation_images(dataset):
                self.result, self.result_images = dataset, images
                self.job.status.setText(f"上次预标注结果 · {Path(dataset.root).parent}")
                break
        self.update_review()

    def inference_panel(self):
        panel, layout = card()
        layout.setContentsMargins(16, 10, 16, 12)
        layout.setSpacing(8)
        layout.addWidget(label("推理参数", "cardTitle"))
        parameters = QGridLayout()
        parameters.setHorizontalSpacing(12)
        parameters.setVerticalSpacing(4)
        fields = (("模型任务", self.task), ("推理尺寸", self.size), ("批量大小", self.batch),
                  ("置信度", self.confidence), ("NMS IoU", self.iou), ("运行设备", self.device))
        for index, (title, field) in enumerate(fields):
            row, column = divmod(index, 3)
            caption = label(title, "fieldLabel")
            caption.setBuddy(field)
            field.setAccessibleName(title)
            parameters.addWidget(caption, row * 2, column)
            parameters.addWidget(field, row * 2 + 1, column)
            parameters.setColumnStretch(column, 1)
        layout.addLayout(parameters)
        return panel

    def scope_panel(self):
        panel, layout = card()
        layout.setContentsMargins(16, 10, 16, 12)
        layout.setSpacing(8)
        layout.addWidget(label("处理范围", "cardTitle"))
        layout.addWidget(self.only_missing)
        layout.addWidget(self.tiled_inference)
        grid_options = QWidget()
        grid = QHBoxLayout(grid_options)
        grid.setContentsMargins(0, 0, 0, 0)
        for title, control in (("行数", self.tile_rows), ("列数", self.tile_columns)):
            caption = label(title, "fieldLabel")
            caption.setBuddy(control)
            control.setAccessibleName(f"分块{title}")
            control.setMaximumWidth(76)
            control.setEnabled(False)
            self.tiled_inference.toggled.connect(control.setEnabled)
            grid.addWidget(caption)
            grid.addWidget(control)
        grid.addStretch()
        grid_options.hide()
        self.tiled_inference.toggled.connect(grid_options.setVisible)
        layout.addWidget(grid_options)
        layout.addStretch()
        return panel

    def start(self):
        dataset, weights, output = self.dataset.currentData(), self.weights.input.text().strip(), self.output.input.text().strip()
        if not dataset or not weights or not output:
            self.job.status.setText("请选择数据集、权重和保存位置。")
            return
        settings = PreannotationSettings(self.task.currentData(), self.size.value(), self.confidence.value(),
                                         self.iou.value(), self.batch.value(), self.device.text(),
                                         self.only_missing.isChecked(), tiled_inference=self.tiled_inference.isChecked(),
                                         tile_rows=self.tile_rows.value(), tile_columns=self.tile_columns.value())
        self.job.start("正在扫描目录并配对标注…", preannotate, self.finished, dataset, weights, output,
                       settings, progress=self.job.progress.record, phase=self.job.record_phase,
                       workers=self.workers.value(), show_counts=True)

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
    ("分类模型", "classification"),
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
        self.classification.import_button.setText("选择 ROI 裁剪结果…")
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
        self.classification_area = ParameterArea()
        self.classification_area.setWidgetResizable(True)
        self.classification_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.classification_area.setWidget(self.create_classification_options())
        content.addWidget(self.classification_area, 1)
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

    def create_classification_options(self):
        panel = QWidget()
        controls = QVBoxLayout(panel)
        controls.setContentsMargins(2, 2, 2, 2)
        settings, settings_layout = card()
        self.classification_split = QCheckBox("按比例划分")
        settings_layout.addWidget(self.classification_split)
        ratio_panel = QWidget()
        ratios = QHBoxLayout(ratio_panel)
        ratios.setContentsMargins(0, 0, 0, 0)
        self.classification_ratios = []
        for title, default in zip(DATASET_SPLITS, DEFAULT_SPLIT_RATIOS):
            field = integer(0, 100, default)
            caption = label(title, "fieldLabel")
            caption.setBuddy(field)
            ratios.addWidget(caption)
            ratios.addWidget(field)
            self.classification_ratios.append(field)
        self.classification_seed = integer(0, 2_147_483_647, 42)
        seed = label("划分种子", "fieldLabel")
        seed.setBuddy(self.classification_seed)
        ratios.addWidget(seed)
        ratios.addWidget(self.classification_seed)
        ratios.addStretch()
        settings_layout.addWidget(ratio_panel)
        settings_layout.addWidget(label("划分时，同一原图的所有 ROI 裁片进入同一集合。", "muted", wrap=True))
        controls.addWidget(settings)
        self.classification_augmentation = AugmentationOptions(augmentation=None, splits=(), compact=True)
        self.classification_augmentation.set_unpartitioned(True)
        controls.addWidget(self.classification_augmentation)
        controls.addStretch()
        ratio_panel.hide()
        self.classification_split.toggled.connect(ratio_panel.setVisible)
        self.classification_split.toggled.connect(
            lambda checked: self.classification_augmentation.set_unpartitioned(not checked)
        )
        return panel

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
        self.classification_area.setVisible(not detecting)
        yolo = target == "YOLO"
        self.yolo_area.setVisible(yolo)
        self.detection_parameters.setVisible(target in {"COCO", "VOC"})
        self.export_button.setText(f"导出 {target}" if detecting else "导出分类模型数据")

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
                mismatch = self.source.currentData() == "current" and self.split_page.source_differs_from_manifest()
                note = "\n划分页已选其他待划分数据，导出将使用下方清单来源。" if mismatch else ""
                self.summary.setText(f"{totals}{modified}{description}{note}")
        self.plan_source.setVisible(plan is not None)
        source_path = str(plan.source) if plan is not None else ""
        if plan is not None and self.source.currentData() == "current":
            source_path = self.split_page.manifest_source_name()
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
        options = {"progress": self.job.progress.record, "workers": self.yolo_options.export_threads.value(),
                   "show_counts": True}
        completed = self.finished
        if target == "classification":
            dataset = self.classification.currentData()
            if not dataset:
                self.classification.setFocus()
                return
            try:
                augmentation, splits = self.classification_augmentation.settings()
            except ValueError as error:
                self.job.status.setText(str(error))
                return
            ratios = (tuple(field.value() for field in self.classification_ratios)
                      if self.classification_split.isChecked() else None)
            options.update(ratios=ratios, split_seed=self.classification_seed.value(),
                           augmentation=augmentation, augment_splits=splits)
            worker, args = export_classification, (dataset, destination)
        else:
            try:
                plan = self.current_plan()
                if plan is None:
                    raise ValueError("请选择划分清单。")
                if self.source.currentData() == "current" and self.split_page.source_differs_from_manifest():
                    buttons = QMessageBox.StandardButton
                    answer = QMessageBox.question(
                        self.job.controls, "确认导出当前清单",
                        f"划分页已选择其他待划分数据。本次将按当前清单导出：\n"
                        f"{self.split_page.manifest_source_name()}\n\n是否继续？",
                        buttons.Yes | buttons.No, buttons.No,
                    )
                    if answer != buttons.Yes:
                        return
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
