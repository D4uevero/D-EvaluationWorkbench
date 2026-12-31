"""Native Windows interface for the PCB evaluation workflow."""

from importlib.resources import files
import os
from pathlib import Path
import sys

from PySide6.QtCore import QEventLoop, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QFont, QFontDatabase, QIcon
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFrame, QHBoxLayout, QMainWindow, QMessageBox,
    QScrollArea, QSpinBox, QStackedWidget, QTabWidget, QToolButton, QVBoxLayout, QWidget,
)

from .classification import ROUTES
from .classification_report import calculate_classification_report
from .classification_ui import ClassificationReportDialog, configure_classifiers, default_models, editable_models
from .catalog_page import CatalogPage
from .dataset_catalog import DatasetCatalog
from .dataset_stats_page import DatasetStatsPage
from .detection_report_pages import DetectionReportPages
from .evaluation import INFERENCE, MATCH_IOU, REPORT_VERSION
from .evaluation_feedback import FeedbackQueue, classification_feedback
from .feedback_page import FeedbackPage
from .inference_page import InferencePage
from .manual_confirmation_page import ManualConfirmationPage
from .manual_review import calculate_manual_report, export_review_annotations
from .ok_crop_page import OkCropPage
from .ok_distribution_page import OkDistributionPage
from .ok_samples_page import OkSamplesPage
from .ok_split_page import OkSplitPage
from .paths import configure_runtime, default_run_dir
from .processing_pages import FormatExportPage, PreannotationPage, PreprocessingPage
from .production_page import ProductionPage
from .project_page import ProjectDatasetsPage
from .qt_widgets import (
    ALIGN, PathField, WorkProgress, button, card, fill_table, inference_caption, label, metric_tile,
    show_skipped_manifests, table,
)
from .sample_search_page import SampleSearchPage
from .store import Runs
from .supplemental_data_page import SupplementalDataPage
from .tasks import TaskExecutor
from .training_split_page import TrainingSplitPage
from .workbench_widgets import CatalogController, DatasetPicker, WorkbenchTask
from .yolo_test_dialog import YoloTestDialog


WORKBENCH_ICON = Path(__file__).with_name("pcb-workbench.ico")


class EvaluationWindow(QMainWindow):
    def __init__(self, store):
        super().__init__()
        self.store = store
        self.tasks = store.tasks
        runtime = store.root.parent
        output = runtime / "dataset-outputs"
        self.catalog = CatalogController(DatasetCatalog(runtime / "datasets.json"))
        self.feedback_queue = FeedbackQueue(runtime / "supplemental-data" / "evaluation-feedback.json")
        self.closing = False
        self.active_run = None
        self.comparison_run_id = None
        self.calculation = None
        self.classification_calculation = None
        self.classifier_settings = default_models()
        self.manual_calculation = False
        self.annotation_export = None
        self.executor = TaskExecutor("指标计算或标注导出", self.tasks)
        self.setWindowTitle("PCB 数据与评估工作台")
        self.resize(1270, 820)
        self.setMinimumSize(980, 650)

        root = QWidget()
        root.setObjectName("workspace")
        self.setCentralWidget(root)
        shell = QHBoxLayout(root)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)
        self.stack = QStackedWidget()
        shell.addWidget(self.create_sidebar())
        content = QVBoxLayout()
        content.setSpacing(0)
        self.run_warnings = label("", "taskStatus", wrap=True)
        self.run_warnings.hide()
        content.addWidget(self.run_warnings)
        content.addWidget(self.stack, 1)
        shell.addLayout(content, 1)
        self.management_index, self.management_tabs = self.group()
        projects, projects_layout = self.page()
        self.project_page = ProjectDatasetsPage(projects_layout, self.catalog, self.tasks)
        self.projects_tab = self.management_tabs.addTab(projects, "项目与数据集")
        catalog = QWidget()
        catalog.setObjectName("page")
        catalog_layout = QVBoxLayout(catalog)
        catalog_layout.setContentsMargins(14, 12, 14, 12)
        catalog_layout.setSpacing(8)
        self.catalog_page = CatalogPage(catalog_layout, self.catalog, self.tasks, self.dataset_handoff)
        self.catalog_tab = self.management_tabs.addTab(catalog, "图片与标注")
        preannotation, preannotation_layout = self.page(scroll=True)
        self.preannotation_page = PreannotationPage(preannotation_layout, self.catalog, self.tasks, output, self.browse_dataset)
        self.preannotation_tab = self.management_tabs.addTab(preannotation, "模型预标注")
        self.management_tabs.currentChanged.connect(self.activate_management_tab)

        preprocess, preprocess_layout = self.page("数据预处理")
        self.preprocessing_page = PreprocessingPage(preprocess_layout, self.catalog, self.tasks, output, self.dataset_handoff)
        self.preprocessing_index = self.stack.addWidget(preprocess)

        self.stats_group, self.stats_tabs = self.group()
        dataset, dataset_layout = self.page("类别统计")
        self.dataset_stats_page = DatasetStatsPage(dataset_layout, tasks=self.tasks, catalog=self.catalog)
        self.dataset_stats_index = self.stats_tabs.addTab(dataset, "类别统计")
        training_split, training_split_layout = self.page("训练集划分")
        self.training_split_page = TrainingSplitPage(training_split_layout, tasks=self.tasks, catalog=self.catalog,
                                                    show_export=self.open_training_export)
        self.training_split_index = self.stats_tabs.addTab(training_split, "训练集划分")
        formats, formats_layout = self.page("训练格式导出")
        self.format_export_page = FormatExportPage(formats_layout, self.catalog, self.tasks, output, self.training_split_page)
        self.formats_index = self.stats_tabs.addTab(formats, "训练格式导出")
        self.stats_tabs.currentChanged.connect(self.activate_stats_tab)

        self.evaluation_index, self.evaluation_tabs = self.group()
        self.evaluation_tabs.addTab(self.create_tasks(), "推理任务")
        results, results_layout = self.page("推理结果", "浏览原图上的模型框、类别和置信度。", scroll=True)
        results_layout.setSpacing(10)
        self.manual_progress = WorkProgress("检测复核指标", show_name=True)
        self.annotation_progress = WorkProgress("导出人工标注", show_name=True)
        self.classification_progress = WorkProgress("分类指标", show_name=True)
        self.saved_classification_progress = WorkProgress("已有检测框分类", show_name=True)
        for progress in (self.manual_progress, self.annotation_progress, self.classification_progress,
                         self.saved_classification_progress):
            results_layout.addWidget(progress)
        self.inference_page = InferencePage(store, results_layout, self.start_manual_evaluation,
                                            self.start_annotation_export, self.start_classification_evaluation,
                                            self.start_saved_classification, open_defects=self.open_inference_defects,
                                            records_changed=lambda: self.refresh_runs(metadata_only=True))
        self.results_index = self.evaluation_tabs.addTab(results, "推理结果")
        report, metrics_layout = self.page("指标报告", scroll=True)
        review, review_layout = self.page("缺陷复核", "按原图检查模型框和人工框。")
        self.detection_report = DetectionReportPages(
            self, metrics_layout, review_layout, add_feedback=self.feedback_queue.add, open_feedback=self.open_feedback,
        )
        self.report_index = self.evaluation_tabs.addTab(report, "指标报告")
        self.defect_review_index = self.evaluation_tabs.addTab(review, "缺陷复核")
        production, production_layout = self.page("生产评估", scroll=True)
        self.production_page = ProductionPage(store.root.parent / "production-runs", production_layout, tasks=self.tasks,
                                              add_feedback=self.feedback_queue.add)
        self.production_index = self.evaluation_tabs.addTab(production, "生产评估")
        self.evaluation_tabs.currentChanged.connect(self.activate_evaluation_tab)

        self.supplemental_index, self.supplemental_tabs = self.group()
        ok_samples, ok_layout = self.page("OK 样本")
        self.ok_tabs = QTabWidget()
        collect_tab, reject_tab, dataset_tab, split_tab = QWidget(), QWidget(), QWidget(), QWidget()
        self.ok_collection_page = ManualConfirmationPage(QVBoxLayout(collect_tab), collect=True, tasks=self.tasks)
        self.manual_confirmation_page = ManualConfirmationPage(QVBoxLayout(reject_tab), tasks=self.tasks)
        self.ok_samples_page = OkSamplesPage(QVBoxLayout(dataset_tab), self.remove_ok_images, tasks=self.tasks)
        self.ok_dataset_picker = DatasetPicker(self.catalog)
        dataset_tab.layout().insertWidget(0, self.ok_dataset_picker.with_import())
        self.ok_dataset_picker.bind(self.ok_samples_page.images, part="images")
        self.ok_dataset_picker.bind(self.ok_samples_page.labels, part="annotations")
        self.ok_split_page = OkSplitPage(QVBoxLayout(split_tab), tasks=self.tasks)
        crop_tab = QWidget()
        self.ok_crop_page = OkCropPage(QVBoxLayout(crop_tab), tasks=self.tasks)
        distribution_tab = QWidget()
        self.ok_distribution_page = OkDistributionPage(QVBoxLayout(distribution_tab), tasks=self.tasks)
        self.ok_tabs.addTab(collect_tab, "收集 OK 样本")
        self.ok_tabs.addTab(reject_tab, "剔除非 OK")
        self.ok_dataset_index = self.ok_tabs.addTab(dataset_tab, "从数据集筛选")
        self.ok_tabs.addTab(split_tab, "比例导出")
        self.ok_crop_index = self.ok_tabs.addTab(crop_tab, "裁剪2*3")
        self.ok_tabs.addTab(distribution_tab, "OK 分布")
        ok_layout.addWidget(self.ok_tabs, 1)
        self.ok_samples_index = self.supplemental_tabs.addTab(ok_samples, "OK 样本")
        supplemental, supplemental_layout = self.page("原图与裁片")
        self.supplemental_page = SupplementalDataPage(supplemental_layout, store.root.parent / "supplemental-data",
                                                      tasks=self.tasks)
        self.supplemental_work_index = self.supplemental_tabs.addTab(supplemental, "原图与裁片")
        feedback, feedback_layout = self.page("评估样本回流")
        self.feedback_page = FeedbackPage(feedback_layout, self.feedback_queue, self.catalog, self.tasks, output,
                                          self.feedback_incremental, self.browse_dataset)
        self.feedback_index = self.supplemental_tabs.addTab(feedback, "评估样本回流")
        self.ok_tabs.currentChanged.connect(self.activate_ok_tab)
        self.supplemental_tabs.currentChanged.connect(self.activate_supplemental_tab)

        self.auxiliary_index, self.auxiliary_tabs = self.group()
        samples, sample_layout = self.page()
        self.sample_search_page = SampleSearchPage(sample_layout, self.tasks, self.sample_files_recycled)
        self.auxiliary_tabs.addTab(samples, "样本查找")
        self.stack.currentChanged.connect(self.page_changed)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(350)
        initial = self.refresh_runs()
        if initial:
            self.weights.input.setText(initial["weights"])
            self.set_inference_inputs(initial["inference"])
            if initial.get("classification_models"):
                self.set_classifier_settings(editable_models(initial["classification_models"]))
            if initial["status"] == "running":
                self.track_inference(initial)
            elif initial["status"] != "completed" or not self.run_selector.currentData():
                self.show_progress(initial)
        self.activate_management_tab(self.management_tabs.currentIndex())

    def create_sidebar(self):
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(210)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(17, 25, 17, 20)
        layout.setSpacing(8)
        brand = QHBoxLayout()
        mark = label("PCB", "brandMark")
        mark.setAlignment(ALIGN.AlignCenter)
        mark.setFixedSize(43, 32)
        brand.addWidget(mark)
        brand.addWidget(label("数据与评估", "brand"), 1)
        layout.addLayout(brand)
        layout.addSpacing(23)
        self.navigation = QButtonGroup(self)
        for index, title in enumerate(("数据管理", "数据预处理", "统计与划分", "模型评估", "补充数据", "辅助功能")):
            item = button(title, lambda checked=False, i=index: self.open_group(i), "nav")
            item.setCheckable(True)
            self.navigation.addButton(item, index)
            layout.addWidget(item)
        self.navigation.button(0).setChecked(True)
        layout.addStretch()
        return sidebar

    def group(self):
        page = QWidget()
        page.setObjectName("page")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(16, 16, 16, 10)
        tabs = QTabWidget()
        layout.addWidget(tabs)
        return self.stack.addWidget(page), tabs

    def page(self, title="", subtitle="", scroll=False):
        page = QWidget()
        page.setObjectName("page")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(14)
        if title or subtitle:
            heading = QVBoxLayout()
            heading.setSpacing(4)
            if title:
                heading.addWidget(label(title, "pageTitle"))
            if subtitle:
                heading.addWidget(label(subtitle, "muted"))
            layout.addLayout(heading)
        if not scroll:
            return page, layout
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setWidget(page)
        return area, layout

    def create_tasks(self):
        page, layout = self.page("推理任务", "运行模型后，在推理结果中逐图复核并计算指标。", scroll=True)
        self.task_status = label("", "taskStatus", wrap=True)
        self.task_status.hide()
        layout.addWidget(self.task_status)

        panels = QHBoxLayout()
        left, inference = card()
        inference.addWidget(label("检测模型", "cardTitle"))
        self.source = PathField("测试数据", "选择包含测试图片的目录")
        self.weights = PathField("检测模型权重", "选择 .pt 目标检测权重", "PyTorch 权重 (*.pt)")
        self.inference_datasets = DatasetPicker(self.catalog)
        self.inference_datasets.bind(self.source, part="images")
        inference.addWidget(self.inference_datasets.with_import())
        inference.addWidget(self.source)
        inference.addWidget(self.weights)
        inference.addLayout(self.create_inference_inputs())
        self.run_button = button("运行推理", self.start_inference, "primary")
        run_actions = QHBoxLayout()
        run_actions.addWidget(self.run_button)
        run_actions.addWidget(button("恢复默认参数", lambda: self.set_inference_inputs(INFERENCE)))
        run_actions.addStretch()
        inference.addLayout(run_actions)
        inference.addStretch()
        panels.addWidget(left, 1)

        panels.addWidget(self.create_classification_panel(), 1)
        layout.addLayout(panels)
        test_panel, test_layout = card()
        test_layout.setContentsMargins(16, 5, 16, 5)
        test_button = QToolButton()
        test_button.setObjectName("yoloTestAction")
        test_button.setText("YOLO 检测模型：测试集评估")
        test_button.setCursor(Qt.CursorShape.PointingHandCursor)
        test_button.clicked.connect(self.open_yolo_test)
        test_layout.addWidget(test_button, alignment=ALIGN.AlignLeft)
        layout.addWidget(test_panel)
        layout.addWidget(self.create_annotation_comparison())
        layout.addWidget(self.create_saved_classification_panel())

        activity, activity_layout = card()
        progress_heading = QHBoxLayout()
        progress_heading.addWidget(label("推理进度", "cardTitle"), 1)
        self.results_button = button("查看推理结果", self.open_inference_results)
        self.results_button.setEnabled(False)
        progress_heading.addWidget(self.results_button)
        activity_layout.addLayout(progress_heading)
        self.progress_status = label("选择测试数据和检测权重后运行推理。", "muted", wrap=True)
        activity_layout.addWidget(self.progress_status)
        self.progress_settings = label("", "muted", wrap=True)
        self.progress_settings.hide()
        activity_layout.addWidget(self.progress_settings)
        self.progress_bar = WorkProgress("推理进度")
        activity_layout.addWidget(self.progress_bar)
        totals = QHBoxLayout()
        self.inference_counts = [
            metric_tile(totals, title, "count") for title in ("原图总数", "有检测框", "无检测框", "推理失败")
        ]
        activity_layout.addLayout(totals)
        self.failures = table(("原图相对路径", "推理失败原因"))
        self.failures.setMaximumHeight(146)
        self.failures.hide()
        activity_layout.addWidget(self.failures)
        layout.addWidget(activity)
        layout.addStretch()
        return page

    def open_yolo_test(self):
        dialog = YoloTestDialog(self, self.store.root.parent / "yolo-test-runs", tasks=self.tasks,
                                add_feedback=self.feedback_queue.add)
        dialog.exec()
        dialog.deleteLater()

    def create_classification_panel(self):
        panel, layout = card()
        heading = QHBoxLayout()
        heading.addWidget(label("分类模型", "cardTitle"), 1)
        heading.addWidget(button("分类参数…", self.edit_classifiers))
        layout.addLayout(heading)

        mode = QHBoxLayout()
        self.classify_after_detection = QCheckBox("运行")
        self.classify_after_detection.setAccessibleName("运行分类模型")
        self.classify_after_detection.setToolTip("勾选后，本次推理会在检测完成后对检测框分类。")
        mode.addWidget(self.classify_after_detection)
        hint = label("本次推理将在检测后运行分类模型", "muted", wrap=True)
        hint.hide()
        mode.addWidget(hint, 1)
        self.classify_after_detection.toggled.connect(hint.setVisible)
        layout.addLayout(mode)

        self.classifier_weights = {}
        for route in ROUTES:
            weights = PathField(f"{route} 分类权重", "选择 .pt 分类权重", "PyTorch 权重 (*.pt)")
            self.classifier_weights[route] = weights
            layout.addWidget(weights)
        self.set_classifier_settings(self.classifier_settings)
        return panel

    def collapsible_task(self, title, name):
        panel, layout = card()
        layout.setContentsMargins(16, 5, 16, 5)
        layout.setSpacing(6)
        disclosure = QToolButton()
        disclosure.setObjectName(name)
        disclosure.setText(title)
        disclosure.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        disclosure.setArrowType(Qt.ArrowType.RightArrow)
        disclosure.setCheckable(True)
        disclosure.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(disclosure, alignment=ALIGN.AlignLeft)

        body = QWidget()
        content = QVBoxLayout(body)
        content.setContentsMargins(3, 0, 3, 8)
        content.setSpacing(8)
        body.hide()
        disclosure.toggled.connect(body.setVisible)
        disclosure.toggled.connect(lambda expanded: disclosure.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        ))
        layout.addWidget(body)
        return panel, content

    def create_annotation_comparison(self):
        panel, comparison_layout = self.collapsible_task("人工标注比对", "annotationDisclosure")
        self.comparison_tabs = QTabWidget()
        tiles, existing = QWidget(), QWidget()
        self.create_tile_comparison(QVBoxLayout(tiles))
        self.create_saved_comparison(QVBoxLayout(existing))
        self.comparison_tabs.addTab(tiles, "裁片推理并比对")
        self.comparison_tabs.addTab(existing, "已有推理记录比对")
        comparison_layout.addWidget(self.comparison_tabs)
        return panel

    def create_saved_comparison(self, layout):
        inputs = QHBoxLayout()

        self.run_selector = QComboBox()
        self.run_selector.setMinimumContentsLength(16)
        self.run_selector.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        run_label = label("推理记录", "fieldLabel")
        run_label.setBuddy(self.run_selector)
        run_field = QVBoxLayout()
        run_field.setSpacing(4)
        run_field.addWidget(run_label)
        run_field.addWidget(self.run_selector)
        inputs.addLayout(run_field, 1)
        self.annotations = PathField("人工标注目录", "选择与原图子目录结构一致的标注目录")
        inputs.addWidget(self.annotations, 1)
        self.annotation_datasets = DatasetPicker(self.catalog)
        self.annotation_datasets.bind(self.annotations, part="annotations")
        layout.addWidget(self.annotation_datasets.with_import())
        layout.addLayout(inputs)
        self.comparison_source = label("", "muted", wrap=True)
        layout.addWidget(self.comparison_source)
        footer = QHBoxLayout()
        footer.addWidget(label(f"同图同类 · 匹配 IoU ≥ {MATCH_IOU:.2f} · 同批缺 JSON 按 OK 统计", "muted", wrap=True), 1)
        self.check_comparison_button = button("校验配对", self.check_comparison)
        footer.addWidget(self.check_comparison_button)
        self.calculate_button = button("计算比对指标", self.start_evaluation, "primary")
        footer.addWidget(self.calculate_button)
        layout.addLayout(footer)
        self.comparison_progress = WorkProgress("人工标注比对进度")
        layout.addWidget(self.comparison_progress)
        self.comparison_preview = WorkbenchTask(layout, "已有记录配对校验", self.tasks)
        self.checked_comparison = None
        self.annotations.input.textChanged.connect(self.reset_comparison_check)
        self.annotation_datasets.currentIndexChanged.connect(self.reset_comparison_check)
        self.run_selector.currentIndexChanged.connect(self.change_run)

    def create_tile_comparison(self, layout):
        self.tile_datasets = DatasetPicker(self.catalog)
        layout.addWidget(self.tile_datasets.with_import())
        self.tile_source = label("", "muted", wrap=True)
        layout.addWidget(self.tile_source)
        tiles = QHBoxLayout()
        self.tile_weights = PathField("检测权重", "选择直接检测裁片的模型权重", "PyTorch 权重 (*.pt)", inline=True)
        tiles.addWidget(self.tile_weights, 1)
        self.tile_button = button("推理并比对", self.start_tile_comparison, "primary")
        tiles.addWidget(self.tile_button)
        layout.addLayout(tiles)
        settings, settings_layout = self.collapsible_task("裁片推理参数", "tileInferenceDisclosure")
        self.tile_inference_inputs = {}
        settings_layout.addLayout(self.create_inference_inputs(self.tile_inference_inputs))
        layout.addWidget(settings)
        self.tile_status = label("每张已裁剪图片直接推理。空标注和缺配对 JSON 的裁片均按 OK 统计。",
                                 "muted", wrap=True)
        layout.addWidget(self.tile_status)
        self.tile_progress = WorkProgress("裁片推理与人工标注比对进度")
        layout.addWidget(self.tile_progress)
        self.tile_preview = WorkbenchTask(layout, "裁片样本校验", self.tasks,
                                         status_actions=(button("校验裁片", self.check_tiles),))
        self.tile_datasets.currentIndexChanged.connect(self.show_tile_source)
        self.show_tile_source()

    def show_tile_source(self):
        dataset = self.tile_datasets.selected_dataset()
        if dataset:
            root = Path(dataset.root)
            self.tile_source.setText(f"裁片目录　{root / dataset.images}\n人工 JSON　{root / dataset.annotations}")
        else:
            self.tile_source.setText("请选择包含已裁剪图片的人工标注数据集。")
        self.tile_preview.status.clear()

    @staticmethod
    def pairing_summary(counts):
        paired = counts["labelled"] + counts["empty"]
        return (f"有效配对 {paired:,} / {counts['total']:,} 张 · 空标注 {counts['empty']:,} 张"
                f" · 缺 JSON {counts['missing']:,} 张 · 待确认 {counts['pending']:,} 张"
                f" · 无效标注 {counts['invalid']:,} 张")

    def check_tiles(self):
        dataset = self.tile_datasets.selected_dataset()
        if dataset is None:
            self.tile_preview.status.setText("请先选择裁片数据集。")
            return
        self.tile_preview.start("正在校验裁片和人工 JSON…", self.store.preview_tile_comparison,
                                lambda counts: self.tile_preview.status.setText(self.pairing_summary(counts)
                                if self.tile_datasets.selected_dataset() == dataset else ""),
                                dataset, progress=self.tile_preview.progress.record)

    def create_saved_classification_panel(self):
        panel, layout = self.collapsible_task("使用已有检测模型进行分类", "savedClassificationDisclosure")
        self.saved_run_selector = QComboBox()
        self.saved_run_selector.setMinimumContentsLength(16)
        self.saved_run_selector.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.saved_run_selector.setPlaceholderText("暂无含检测框的记录")
        run_label = label("检测记录", "fieldLabel")
        run_label.setBuddy(self.saved_run_selector)
        layout.addWidget(run_label)
        actions = QHBoxLayout()
        actions.addWidget(self.saved_run_selector, 1)
        self.saved_classification_button = button(
            "配置并分类…", lambda: self.start_saved_classification(self.saved_run_selector.currentData()), "primary",
        )
        self.saved_classification_button.setToolTip("直接对所选记录的检测框运行分类模型。")
        actions.addWidget(self.saved_classification_button)
        layout.addLayout(actions)
        return panel

    def create_inference_inputs(self, controls=None):
        dimensions = QSpinBox()
        dimensions.setRange(1, 2**31 - 1)
        dimensions.setSingleStep(32)
        if controls is None:
            controls = self.inference_inputs = {}
        controls.update(imgsz=dimensions, conf=QDoubleSpinBox(), iou=QDoubleSpinBox())
        row = QHBoxLayout()
        fields = (
            ("imgsz", "推理尺寸 (imgsz)", "传给模型的推理尺寸。"),
            ("conf", "置信度", "保留检测框所需的最低置信度。"),
            ("iou", "NMS IoU", "模型预测框去重使用的重叠阈值。"),
        )
        for key, title, hint in fields:
            control = controls[key]
            control.setKeyboardTracking(False)
            control.setToolTip(hint)
            control.setAccessibleName(title)
            if isinstance(control, QDoubleSpinBox):
                control.setRange(0.0, 1.0)
                control.setDecimals(3)
                control.setSingleStep(0.01)
            control.setValue(INFERENCE[key])
            name = label(title, "fieldLabel")
            name.setBuddy(control)
            field = QVBoxLayout()
            field.setSpacing(4)
            field.addWidget(name)
            field.addWidget(control)
            row.addLayout(field, 1)
        return row

    def set_inference_inputs(self, settings):
        for key, control in self.inference_inputs.items():
            control.setValue(settings.get(key, INFERENCE[key]))

    def edit_classifiers(self):
        settings = configure_classifiers(self, self.current_classifier_settings(), edit_weights=False)
        if settings is not None:
            self.set_classifier_settings(settings)

    def current_classifier_settings(self):
        return {route: {**self.classifier_settings.get(route, {}), "weights": field.input.text().strip()}
                for route, field in self.classifier_weights.items()}

    def set_classifier_settings(self, settings):
        self.classifier_settings = settings
        for route, field in self.classifier_weights.items():
            field.input.setText(settings.get(route, {}).get("weights", ""))
            field.input.setCursorPosition(0)

    def open_group(self, index):
        self.navigation.button(index).setChecked(True)
        self.stack.setCurrentIndex(index)

    def navigate(self, index):
        self.evaluation_tabs.setCurrentIndex(index)
        self.open_group(self.evaluation_index)

    def page_changed(self, index):
        if index == self.management_index:
            self.activate_management_tab(self.management_tabs.currentIndex())
        elif index == self.evaluation_index:
            self.activate_evaluation_tab(self.evaluation_tabs.currentIndex())
        elif index == self.stats_group:
            self.activate_stats_tab(self.stats_tabs.currentIndex())
        elif index == self.supplemental_index:
            self.activate_supplemental_tab(self.supplemental_tabs.currentIndex())

    def activate_management_tab(self, index):
        if index == self.projects_tab:
            self.project_page.refresh()
        elif index == self.catalog_tab and self.stack.currentIndex() == self.management_index:
            self.catalog_page.activate()

    def activate_evaluation_tab(self, index):
        if self.stack.currentIndex() != self.evaluation_index:
            return
        if index == self.results_index:
            self.inference_page.focus_first_image()
        elif index == self.production_index:
            self.production_page.focus_review(self.production_page.tabs.currentIndex())

    def activate_stats_tab(self, index):
        if self.stack.currentIndex() == self.stats_group and index == self.dataset_stats_index:
            self.dataset_stats_page.activate()
        elif self.stack.currentIndex() == self.stats_group and index == self.formats_index:
            self.format_export_page.update_fields()

    def activate_supplemental_tab(self, index):
        if self.stack.currentIndex() != self.supplemental_index:
            return
        if index == self.ok_samples_index:
            self.activate_ok_tab(self.ok_tabs.currentIndex())
        elif index == self.supplemental_work_index:
            self.supplemental_page.activate()
        elif index == self.feedback_index:
            self.feedback_page.refresh()

    def activate_ok_tab(self, index):
        if self.stack.currentIndex() == self.supplemental_index and self.supplemental_tabs.currentIndex() == self.ok_samples_index:
            if index == 0:
                self.ok_collection_page.activate()
            elif index == 1:
                self.manual_confirmation_page.activate()
            elif index == self.ok_crop_index:
                self.ok_crop_page.activate(self.ok_collection_page.destination.input.text().strip())

    def browse_dataset(self, dataset, *, review=False, review_images=None):
        self.catalog_page.select(dataset, show_all=True, review=review, review_images=review_images)
        self.open_group(self.management_index)
        self.management_tabs.setCurrentIndex(self.catalog_tab)

    def open_training_export(self):
        self.format_export_page.select_yolo()
        self.stats_tabs.setCurrentIndex(self.formats_index)
        self.open_group(self.stats_group)

    def dataset_handoff(self, dataset, target):
        if target == "preprocess":
            self.preprocessing_page.select(dataset)
            self.open_group(self.preprocessing_index)
        elif target == "export":
            self.format_export_page.select(dataset)
            self.stats_tabs.setCurrentIndex(self.formats_index)
            self.open_group(self.stats_group)
        elif target == "ok_samples":
            if self.ok_samples_page.pending is not None:
                QMessageBox.information(self, "OK 样本正在处理", "请在当前 OK 样本任务结束后再带入该批次。")
                return
            self.ok_dataset_picker.select(dataset)
            self.ok_tabs.setCurrentIndex(self.ok_dataset_index)
            self.supplemental_tabs.setCurrentIndex(self.ok_samples_index)
            self.open_group(self.supplemental_index)
            self.ok_samples_page.start_scan()
        else:
            self.dataset_stats_page.dataset_picker.select(dataset)
            self.training_split_page.dataset_picker.select(dataset)
            self.stats_tabs.setCurrentIndex(self.dataset_stats_index)
            self.open_group(self.stats_group)
            self.dataset_stats_page.start_scan()

    def open_feedback(self):
        self.supplemental_tabs.setCurrentIndex(self.feedback_index)
        self.open_group(self.supplemental_index)
        self.feedback_page.refresh()

    def feedback_incremental(self, dataset):
        self.stats_tabs.setCurrentIndex(self.training_split_index)
        self.open_group(self.stats_group)
        self.training_split_page.open_incremental(dataset)

    def add_classification_feedback(self, report, records):
        return self.feedback_queue.add(classification_feedback(report, records, self.store.manifest(report["run_id"])))

    def remove_ok_images(self, deleted):
        self.ok_collection_page.remove_deleted_images(deleted)
        self.manual_confirmation_page.remove_deleted_images(deleted)

    def sample_files_recycled(self, paths):
        self.remove_ok_images(paths)
        page = self.catalog_page
        if page.scan and any(path.is_relative_to(page.scan.root) for path in paths):
            page.start_scan(selected_image=page.current.image if page.current else None)

    def open_inference_results(self):
        self.inference_page.set_runs(self.list_runs(), self.run_selector.currentData())
        self.navigate(self.results_index)

    def open_inference_defects(self):
        run_id = self.inference_page.runs.currentData()
        report = self.store.latest_detection_report(run_id) if run_id else None
        if report is None or self.report is None or report["id"] != self.report["id"]:
            self.set_report(report)
        if not run_id:
            self.detection_report.show_notice("请先在「推理结果」选择一条已完成的推理记录。")
        elif not report and self.inference_page.classification_run:
            self.detection_report.show_notice("这条记录还没有检测评估报告。请在「推理任务 → 人工标注比对」计算比对指标。")
        elif not report:
            self.detection_report.show_notice("这条记录还没有检测评估报告。可计算人工标注比对指标，"
                                              "或在「推理结果 → 检测复核」确认图片后计算检测复核指标。")
        self.navigate(self.defect_review_index)

    @property
    def report(self):
        return self.detection_report.report

    def set_report(self, report):
        self.detection_report.set_report(report)

    def notice(self, text=""):
        self.task_status.setText(text)
        self.task_status.setVisible(bool(text))

    def list_runs(self):
        skipped = []
        records = self.store.list(skipped=skipped)
        show_skipped_manifests(self.run_warnings, skipped)
        return records

    def refresh_runs(self, preferred=None, *, metadata_only=False):
        records = self.list_runs()
        self.inference_page.set_runs(records, preferred)
        visible = [run for run in records if not run["archived"]]
        completed = [run for run in visible if run["status"] == "completed"]
        with_boxes = [run for run in completed if run["succeeded"] > run["empty"]]
        compared_run = self.run_selector.currentData()
        for selector, choices in ((self.run_selector, completed), (self.saved_run_selector, with_boxes)):
            previous = preferred or selector.currentData()
            selector.blockSignals(True)
            selector.clear()
            for run in choices:
                when = run["created_at"][:19].replace("T", " ")
                name = Path(run["weights"]).name
                mode = "  ·  补分类" if "source_run_id" in run else ("  ·  2×3测试文件" if run.get("tile_comparison") else "")
                title = f"{run['display_name']}  ·  " if run["display_name"] else ""
                selector.addItem(f"{title}{when}  ·  {name}  ·  {run['total']} 张{mode}", run["id"])
            index = selector.findData(previous)
            if selector.count():
                selector.setCurrentIndex(max(index, 0))
            comparing = selector is self.run_selector and self.calculation is not None and not self.manual_calculation
            selector.setEnabled(selector.count() > 0 and not comparing)
            selector.blockSignals(False)
        self.update_inference_controls()
        if not metadata_only or self.run_selector.currentData() != compared_run:
            self.change_run()
        return visible[0] if visible else None

    def change_run(self):
        run_id = self.run_selector.currentData()
        if run_id != self.comparison_run_id:
            self.comparison_run_id = run_id
            self.annotation_datasets.setCurrentIndex(-1)
            self.annotations.input.clear()
        self.reset_comparison_check()
        self.set_report(None)
        if not run_id:
            self.comparison_source.setText("暂无已完成的推理记录。")
            if self.active_run is None:
                self.results_button.setEnabled(False)
                self.progress_bar.hide()
                self.progress_settings.hide()
                self.failures.hide()
                for target in self.inference_counts:
                    target.setText("—")
                self.progress_status.setText("选择测试数据和检测权重后运行推理。")
            return
        run = self.store.status(run_id)
        mode = "裁片直接推理" if run.get("tile_comparison") else "原图六宫格推理"
        self.comparison_source.setText(f"{mode} · {run['total']:,} 张\n本次推理的图片目录：{run['source']}")
        if self.active_run is None:
            self.show_progress(run)
        saved = self.store.report(run_id, "latest")
        report = self.store.latest_detection_report(run_id)
        if report:
            self.set_report(report)
        elif saved and saved.get("version") != REPORT_VERSION:
            self.notice("这次推理已有旧口径报告，展开「人工标注比对」可重新计算。")

    def comparison_selection(self):
        return (self.run_selector.currentData(), self.annotations.input.text().strip(),
                self.annotation_datasets.selected_dataset())

    def reset_comparison_check(self):
        self.checked_comparison = None
        self.calculate_button.setEnabled(False)
        run_id, annotations, _dataset = self.comparison_selection()
        self.check_comparison_button.setEnabled(bool(run_id and annotations) and self.calculation is None)
        self.comparison_preview.status.clear()

    def check_comparison(self):
        selection = self.comparison_selection()
        run_id, annotations, dataset = selection
        if not run_id or not annotations or self.calculation is not None:
            return
        self.calculate_button.setEnabled(False)
        self.checked_comparison = None

        def checked(result):
            if selection != self.comparison_selection():
                self.comparison_preview.status.clear()
                return
            counts, safe = result
            message = self.pairing_summary(counts)
            if safe and counts["labelled"] + counts["empty"] + counts["missing"]:
                self.checked_comparison = selection
                self.calculate_button.setEnabled(self.calculation is None)
            elif not safe:
                message += "\n零配对。请核对推理图片目录，或选择对应的已登记数据集。"
            self.comparison_preview.status.setText(message)

        self.comparison_preview.start("正在校验推理记录和人工 JSON…", self.store.preview_comparison, checked,
                                      run_id, {"annotations": annotations, "dataset": dataset},
                                      progress=self.comparison_preview.progress.record)

    def detection_settings(self, controls=None):
        settings = {}
        for key, control in (self.inference_inputs if controls is None else controls).items():
            control.interpretText()
            settings[key] = control.value()
        return settings

    def start_tile_comparison(self):
        if self.active_run or self.calculation is not None:
            self.tile_status.setText("请等待当前推理或比对任务结束。")
            return
        dataset = self.tile_datasets.selected_dataset()
        if dataset is None:
            self.tile_status.setText("请在上方选择人工标注数据集。")
            return
        try:
            run = self.store.start_tile_comparison(dataset, self.tile_weights.input.text(),
                                                   self.detection_settings(self.tile_inference_inputs))
        except (ValueError, OSError) as error:
            self.tile_status.setText(str(error))
            return
        self.notice()
        self.track_inference(run)

    def start_inference(self):
        settings = self.detection_settings()
        classifiers = None
        if self.classify_after_detection.isChecked():
            classifiers = {route: spec for route, spec in self.current_classifier_settings().items() if spec["weights"]}
        try:
            run = self.store.start({
                "source": self.source.input.text(), "weights": self.weights.input.text(),
                "inference": settings, "classification_models": classifiers,
            })
        except (ValueError, OSError) as error:
            self.notice(str(error))
            return
        self.notice()
        self.track_inference(run)

    def start_saved_classification(self, run_id):
        if not run_id or self.active_run:
            return
        settings = configure_classifiers(self, self.current_classifier_settings(), apply_text="开始分类")
        if settings is None:
            return
        try:
            run = self.store.start_classification(run_id, settings)
        except (ValueError, OSError) as error:
            if self.stack.currentIndex() == self.evaluation_index and self.evaluation_tabs.currentIndex() == self.results_index:
                self.inference_page.show_notice(str(error))
            else:
                self.notice(str(error))
            return
        self.notice()
        self.set_classifier_settings(settings)
        self.track_inference(run)

    def track_inference(self, run):
        self.active_run = run["id"]
        self.update_inference_controls()
        self.show_progress(run)

    def update_inference_controls(self):
        busy = self.active_run is not None
        self.run_button.setEnabled(not busy)
        self.tile_button.setEnabled(not busy)
        self.saved_classification_button.setEnabled(not busy and bool(self.saved_run_selector.currentData()))
        self.inference_page.set_inference_busy(busy)

    def show_progress(self, run):
        status = run["status"]
        saved = "source_run_id" in run
        tiles = run.get("tile_comparison") and not saved
        classifiers = run.get("classification_models", {})
        mode = f"  ·  分类模型 {'、'.join(classifiers)}" if classifiers else ""
        self.progress_settings.setText(inference_caption(run["inference"]) + mode + ("  ·  裁片直接推理" if tiles else ""))
        self.progress_settings.show()
        self.results_button.setEnabled(status == "completed")
        self.progress_bar.setVisible(status in ("running", "completed"))
        self.failures.hide()
        for target in self.inference_counts:
            target.setText("—")
        if status == "running":
            total = run["total"]
            self.progress_bar.record(run["completed"], total or None)
            self.progress_bar.refresh()
            self.progress_status.setText(
                f"已处理 {run['completed']} / {total} 张  ·  {run['current']}" if total
                else ("正在读取检测记录并加载分类模型…" if saved else
                      "正在扫描裁片并加载模型…" if tiles else "正在扫描原图并加载模型…")
            )
            if tiles:
                self.tile_progress.record(run["completed"], total or None)
                self.tile_progress.refresh()
                self.tile_progress.show()
                self.tile_status.setText(self.progress_status.text())
            if saved:
                self.saved_classification_progress.record(run["completed"], total or None)
                self.saved_classification_progress.refresh()
                self.saved_classification_progress.show()
                progress = (f"使用已有检测结果进行分类 · {run['completed']} / {total} 张有框图"
                            if total else "正在读取检测记录并加载分类模型…")
                self.inference_page.show_notice(progress)
        elif status == "completed":
            self.progress_bar.complete()
            self.progress_status.setText("已有检测框分类完成" if saved else "推理完成 · 仅为有检测框的图片保存预测 JSON")
            for target, value in zip(self.inference_counts, (
                run["total"], run["succeeded"] - run["empty"], run["empty"], run["failed"],
            )):
                target.setText(f"{value:,}")
            if run["failures"]:
                fill_table(self.failures, [(f["image"], f["error"]) for f in run["failures"]])
                self.failures.show()
            if tiles:
                self.tile_progress.complete()
                self.tile_status.setText("裁片推理和人工标注比对完成，预测结果已单独保存。")
        else:
            self.progress_status.setText(run.get("error", "推理未完成。"))
            if tiles:
                self.tile_progress.hide()
                self.tile_status.setText(self.progress_status.text())

    def start_evaluation(self):
        selection = self.comparison_selection()
        run_id, annotations, dataset = selection
        if not run_id or self.calculation is not None or self.checked_comparison != selection:
            return
        self.notice()
        self.calculate_button.setEnabled(False)
        self.calculate_button.setText("正在计算…")
        self.run_selector.setEnabled(False)
        self.check_comparison_button.setEnabled(False)
        self.comparison_progress.begin()
        self.calculation = self.executor.submit(
            self.store.calculate, run_id, {"annotations": annotations, "dataset": dataset},
            progress=self.comparison_progress.record,
        )

    def start_manual_evaluation(self, run_id):
        if self.calculation is not None:
            self.inference_page.show_notice("已有指标计算任务正在运行。")
            return
        self.manual_calculation = True
        self.inference_page.set_calculating(True)
        self.inference_page.show_notice("正在计算检测复核指标…")
        self.manual_progress.begin()
        self.calculation = self.executor.submit(calculate_manual_report, self.store, run_id,
                                                progress=self.manual_progress.record)

    def start_annotation_export(self, run_id):
        if self.annotation_export is not None:
            return
        self.inference_page.set_exporting(True)
        self.inference_page.show_notice("正在导出已确认图片的标注…")
        self.annotation_progress.begin()
        self.annotation_export = self.executor.submit(export_review_annotations, self.store, run_id,
                                                      progress=self.annotation_progress.record)

    def start_classification_evaluation(self, run_id):
        if self.classification_calculation is not None:
            return
        self.inference_page.set_classifying(True)
        self.inference_page.show_notice("正在计算分类指标…")
        self.classification_progress.begin()
        self.classification_calculation = self.executor.submit(calculate_classification_report, self.store, run_id,
                                                                progress=self.classification_progress.record)

    def poll(self):
        if self.closing:
            if not self.tasks.has_work():
                self.close()
            return
        if self.active_run:
            run = self.store.status(self.active_run)
            self.show_progress(run)
            if run["status"] != "running":
                self.active_run = None
                self.update_inference_controls()
                if run["status"] == "completed":
                    if self.calculation is None:
                        self.refresh_runs(run["id"])
                        if run.get("tile_comparison") and "source_run_id" not in run:
                            self.navigate(self.report_index)
                    elif "source_run_id" in run:
                        self.inference_page.set_runs(self.list_runs(), run["id"])
                if "source_run_id" in run:
                    if run["status"] == "completed":
                        self.saved_classification_progress.complete()
                    else:
                        self.saved_classification_progress.hide()
                    self.inference_page.show_notice(
                        "已有检测框分类完成，结果已保存到新记录。" if run["status"] == "completed"
                        else run.get("error", "分类未完成。")
                    )
        calculation_progress = self.manual_progress if self.manual_calculation else self.comparison_progress
        for pending, progress in ((self.calculation, calculation_progress),
                                  (self.annotation_export, self.annotation_progress),
                                  (self.classification_calculation, self.classification_progress)):
            if pending is not None:
                progress.refresh()
        if self.calculation and self.calculation.done():
            pending = self.calculation
            self.calculation = None
            manual = self.manual_calculation
            self.manual_calculation = False
            if manual:
                self.inference_page.set_calculating(False)
                self.inference_page.show_notice("")
            else:
                self.calculate_button.setText("计算比对指标")
            self.refresh_runs()
            try:
                self.set_report(pending.result())
            except Exception as error:
                calculation_progress.hide()
                if manual:
                    self.inference_page.show_notice(str(error))
                else:
                    self.notice(str(error))
            else:
                calculation_progress.complete()
                self.navigate(self.report_index)
        if self.annotation_export and self.annotation_export.done():
            pending = self.annotation_export
            self.annotation_export = None
            self.inference_page.set_exporting(False)
            try:
                folder, count = pending.result()
            except Exception as error:
                self.annotation_progress.hide()
                self.inference_page.show_notice(f"导出人工标注失败：{error}")
            else:
                self.annotation_progress.complete()
                self.inference_page.show_notice(f"已导出 {count} 张图的人工标注：{folder}")
                QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))
        if self.classification_calculation and self.classification_calculation.done():
            pending = self.classification_calculation
            self.classification_calculation = None
            self.inference_page.set_classifying(False)
            try:
                report = pending.result()
            except Exception as error:
                self.classification_progress.hide()
                self.inference_page.show_notice(f"计算分类指标失败：{error}")
            else:
                self.classification_progress.complete()
                self.inference_page.show_notice("")
                ClassificationReportDialog(self, report, add_feedback=self.add_classification_feedback).exec()

    def closeEvent(self, event):
        if not self.closing:
            names = self.tasks.active_names()
            if names:
                jobs = "\n".join(names)
                choice = QMessageBox.question(
                    self, "退出 PCB 模型评估",
                    f"仍有任务在运行\n{jobs}\n\n退出时会取消可停止的任务，并等待正在处理的任务安全结束。确定退出？",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if choice != QMessageBox.StandardButton.Yes:
                    event.ignore()
                    return
            if not self.training_split_page.confirm_discard():
                event.ignore()
                return
            self.closing = True
            self.tasks.request_stop()
            self.close_workers()
        if self.tasks.has_work():
            self.centralWidget().setEnabled(False)
            self.statusBar().showMessage("正在结束后台任务，处理完成后将自动退出…")
            event.ignore()
            return
        self.timer.stop()
        super().closeEvent(event)

    def close_workers(self):
        self.store.close()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.tile_preview.close()
        self.comparison_preview.close()
        self.inference_page.close()
        self.production_page.close()
        self.dataset_stats_page.close()
        self.ok_samples_page.close()
        self.sample_search_page.close()
        self.ok_split_page.close()
        self.ok_crop_page.close()
        self.ok_distribution_page.close()
        self.training_split_page.close()
        self.supplemental_page.close()
        self.ok_collection_page.close()
        self.manual_confirmation_page.close()
        self.project_page.close()
        self.catalog_page.close()
        self.preprocessing_page.close()
        self.preannotation_page.close()
        self.format_export_page.close()
        self.feedback_page.close()


def create_application(arguments):
    if sys.platform == "win32":
        from .windows_shell import set_process_app_id

        set_process_app_id()
    app = QApplication(arguments)
    app.setApplicationName("PCB 模型评估")
    app.setWindowIcon(QIcon(str(WORKBENCH_ICON)))
    app.setStyle("Fusion")
    family = "Microsoft YaHei UI"
    windows = os.environ.get("WINDIR")
    if windows and family not in QFontDatabase.families():
        for font_file in ("msyh.ttc", "msyhbd.ttc"):
            candidate = Path(windows) / "Fonts" / font_file
            if candidate.is_file():
                QFontDatabase.addApplicationFont(str(candidate))
    if family in QFontDatabase.families():
        app.setFont(QFont(family, 10))
    app.setStyleSheet(files("pcb_evaluation").joinpath("theme.qss").read_text(encoding="utf-8"))
    return app


def show_main_window(app, window):
    window.ensurePolished()
    window.layout().activate()
    if app.platformName() != "windows":
        window.show()
        return

    from ctypes import byref, sizeof, windll, wintypes

    from .windows_shell import set_window_taskbar_properties

    hwnd = wintypes.HWND(int(window.winId()))
    set_window_taskbar_properties(hwnd, WORKBENCH_ICON)
    cloak_attribute = 13  # DWMWA_CLOAK keeps the window composed but invisible.
    cloaked = wintypes.BOOL(True)
    set_attribute = windll.dwmapi.DwmSetWindowAttribute
    if set_attribute(hwnd, cloak_attribute, byref(cloaked), sizeof(cloaked)) != 0:
        window.show()
        return
    try:
        window.show()
        app.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        window.repaint()
    finally:
        cloaked.value = False
        set_attribute(hwnd, cloak_attribute, byref(cloaked), sizeof(cloaked))


def main():
    import cv2

    cv2.setNumThreads(1)
    app = create_application(sys.argv)
    root = default_run_dir()
    configure_runtime(root)
    window = EvaluationWindow(Runs(root))
    show_main_window(app, window)
    return app.exec()
