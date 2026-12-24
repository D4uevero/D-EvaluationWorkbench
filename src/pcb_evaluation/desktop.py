"""Native Windows interface for the PCB evaluation workflow."""

from importlib.resources import files
import os
from pathlib import Path
import sys

from PySide6.QtCore import QEventLoop, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QFont, QFontDatabase
from PySide6.QtWidgets import (
    QApplication, QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QHBoxLayout,
    QHeaderView, QMainWindow, QMessageBox, QScrollArea,
    QSpinBox, QSplitter, QStackedWidget, QTabWidget, QToolButton, QVBoxLayout, QWidget,
)

from .classification import ROUTES
from .classification_report import calculate_classification_report
from .classification_ui import ClassificationReportDialog, configure_classifiers, default_models, editable_models
from .catalog_page import CatalogPage
from .dataset_catalog import Dataset, DatasetCatalog
from .dataset_stats_page import DatasetStatsPage
from .evaluation import INFERENCE, MATCH_IOU, REPORT_VERSION
from .evaluation_feedback import FeedbackQueue, classification_feedback, detection_feedback
from .feedback_page import FeedbackPage
from .file_io import write_json
from .inference_page import InferencePage
from .manual_confirmation_page import ManualConfirmationPage
from .manual_review import MANUAL_MODE, calculate_manual_report, export_review_annotations
from .ok_crop_page import OkCropPage
from .ok_samples_page import OkSamplesPage
from .ok_split_page import OkSplitPage
from .paths import configure_runtime, default_run_dir
from .preview import review_image
from .processing_pages import FormatExportPage, PreannotationPage, PreprocessingPage
from .production_page import ProductionPage
from .qt_widgets import (
    ALIGN, ImagePreview, PathField, WorkProgress, button, card, fill_table, image_shortcuts, label, percentage,
    show_skipped_manifests, table,
)
from .store import Runs
from .supplemental_data_page import SupplementalDataPage
from .tasks import TaskExecutor
from .training_split_page import TrainingSplitPage
from .workbench_widgets import CatalogController, DatasetPicker
from .yolo_test_dialog import YoloTestDialog


ISSUE_NAMES = {"fp": "误检", "fn": "漏检"}
ISSUE_COLORS = {"fp": "#934b00", "fn": "#ad2457"}
PAGE_SIZE = 80


def inference_caption(settings):
    return (f"imgsz {settings['imgsz']}  ·  置信度 {settings['conf']:.3f}"
            f"  ·  NMS IoU {settings['iou']:.3f}")


class EvaluationWindow(QMainWindow):
    def __init__(self, store):
        super().__init__()
        self.store = store
        self.tasks = store.tasks
        runtime = store.root.parent
        output = runtime / "dataset-outputs"
        self.catalog = CatalogController(DatasetCatalog(runtime / "datasets.json"))
        self.project_manager = None
        self.feedback_queue = FeedbackQueue(runtime / "supplemental-data" / "evaluation-feedback.json")
        self.closing = False
        self.report = None
        self.active_run = None
        self.calculation = None
        self.classification_calculation = None
        self.classifier_settings = default_models()
        self.manual_calculation = False
        self.annotation_export = None
        self.executor = TaskExecutor("指标计算或标注导出", self.tasks)
        self.issue_page = 0
        self.visible_issues = []
        self.selected_issue = None
        self.preview_mode = "detail"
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
        catalog = QWidget()
        catalog.setObjectName("page")
        catalog_layout = QVBoxLayout(catalog)
        catalog_layout.setContentsMargins(14, 12, 14, 12)
        catalog_layout.setSpacing(8)
        self.catalog_page = CatalogPage(catalog_layout, self.catalog, self.tasks, self.dataset_handoff)
        self.catalog_tab = self.management_tabs.addTab(catalog, "图片与标注")
        preannotation, preannotation_layout = self.page(scroll=True)
        self.preannotation_page = PreannotationPage(preannotation_layout, self.catalog, self.tasks, output, self.browse_dataset)
        self.management_tabs.addTab(preannotation, "模型预标注")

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
                                            self.start_saved_classification, open_defects=self.open_inference_defects)
        self.results_index = self.evaluation_tabs.addTab(results, "推理结果")
        self.report_index = self.evaluation_tabs.addTab(self.create_report(), "指标报告")
        self.defect_review_index = self.evaluation_tabs.addTab(self.create_review(), "缺陷复核")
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
        ok_datasets = DatasetPicker(self.catalog)
        dataset_tab.layout().insertWidget(0, ok_datasets.with_import())
        ok_datasets.bind(self.ok_samples_page.images, part="images")
        ok_datasets.bind(self.ok_samples_page.labels, part="annotations")
        self.ok_split_page = OkSplitPage(QVBoxLayout(split_tab), tasks=self.tasks)
        crop_tab = QWidget()
        self.ok_crop_page = OkCropPage(QVBoxLayout(crop_tab), tasks=self.tasks)
        self.ok_tabs.addTab(collect_tab, "收集 OK 样本")
        self.ok_tabs.addTab(reject_tab, "剔除非 OK")
        self.ok_tabs.addTab(dataset_tab, "从数据集筛选")
        self.ok_tabs.addTab(split_tab, "比例导出")
        self.ok_crop_index = self.ok_tabs.addTab(crop_tab, "裁剪2*3")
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
        self.stack.currentChanged.connect(self.page_changed)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(350)
        initial = self.refresh_runs()
        if initial:
            self.source.input.setText(initial["source"])
            self.weights.input.setText(initial["weights"])
            self.set_inference_inputs(initial["inference"])
            if initial.get("classification_models"):
                self.set_classifier_settings(editable_models(initial["classification_models"]))
            if initial["status"] == "running":
                self.track_inference(initial)
            elif initial["status"] != "completed" or not self.run_selector.currentData():
                self.show_progress(initial)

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
        for index, title in enumerate(("数据管理", "数据预处理", "统计与划分", "模型评估", "补充数据")):
            item = button(title, lambda checked=False, i=index: self.open_group(i), "nav")
            item.setCheckable(True)
            self.navigation.addButton(item, index)
            layout.addWidget(item)
        self.navigation.button(0).setChecked(True)
        layout.addStretch()
        layout.addWidget(button("项目管理与模型测试", self.open_project_manager, "nav"))
        return sidebar

    def open_project_manager(self):
        if self.tasks.has_work():
            QMessageBox.information(self, "任务正在运行", "请等待工作台的后台任务完成后再打开项目管理。")
            return
        if self.project_manager is None:
            from dataset_manager.main import create_window

            try:
                manager = create_window(open_in_workbench=self.import_project_dataset)
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, "项目管理打开失败", str(error))
                return
            manager.setParent(self, Qt.WindowType.Window)
            manager.setWindowModality(Qt.WindowModality.WindowModal)
            manager.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
            manager.destroyed.connect(self.project_manager_closed)
            self.project_manager = manager
        self.project_manager.show()
        self.project_manager.raise_()
        self.project_manager.activateWindow()

    def project_manager_closed(self, *_args):
        self.project_manager = None
        if self.isVisible() and not self.closing:
            self.raise_()
            self.activateWindow()

    def import_project_dataset(self, source):
        if source.data_format.casefold() != "labelme":
            raise ValueError("PCB 工作台的数据集登记需要 LabelMe 格式。")
        root = Path(source.root_path).expanduser().resolve()
        images = root / source.image_directory
        annotations = root / source.annotation_directory
        dataset = Dataset.from_paths(root, source.name, images, annotations)
        dataset.directories()
        existing = self.catalog.catalog.entries.get(dataset.key)
        if existing is None:
            self.catalog.add(dataset)
        self.browse_dataset(existing or dataset)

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
            self.add_tile(totals, title, "count") for title in ("原图总数", "有检测框", "无检测框", "推理失败")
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
        annotation_datasets = DatasetPicker(self.catalog)
        annotation_datasets.bind(self.annotations, part="annotations")
        comparison_layout.addWidget(annotation_datasets.with_import())
        comparison_layout.addLayout(inputs)
        footer = QHBoxLayout()
        matching = label(f"同图同类  ·  IoU ≥ {MATCH_IOU:.2f}  ·  缺少人工 JSON 时，模型框计为误检", "muted", wrap=True)
        matching.setToolTip("同一张图中的同类检测框和人工标注框按 IoU 做一对一匹配。")
        footer.addWidget(matching, 1)
        self.calculate_button = button("计算比对指标", self.start_evaluation)
        footer.addWidget(self.calculate_button)
        comparison_layout.addLayout(footer)
        self.comparison_progress = WorkProgress("人工标注比对进度")
        comparison_layout.addWidget(self.comparison_progress)
        self.run_selector.currentIndexChanged.connect(self.change_run)
        return panel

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

    def create_inference_inputs(self):
        dimensions = QSpinBox()
        dimensions.setRange(1, 2**31 - 1)
        dimensions.setSingleStep(32)
        self.inference_inputs = {"imgsz": dimensions, "conf": QDoubleSpinBox(), "iou": QDoubleSpinBox()}
        row = QHBoxLayout()
        fields = (
            ("imgsz", "推理尺寸 (imgsz)", "传给模型的推理尺寸。"),
            ("conf", "置信度", "保留检测框所需的最低置信度。"),
            ("iou", "NMS IoU", "模型预测框去重使用的重叠阈值。"),
        )
        for key, title, hint in fields:
            control = self.inference_inputs[key]
            control.setKeyboardTracking(False)
            control.setToolTip(hint)
            control.setAccessibleName(title)
            if isinstance(control, QDoubleSpinBox):
                control.setRange(0.0, 1.0)
                control.setDecimals(3)
                control.setSingleStep(0.01)
            name = label(title, "fieldLabel")
            name.setBuddy(control)
            field = QVBoxLayout()
            field.setSpacing(4)
            field.addWidget(name)
            field.addWidget(control)
            row.addLayout(field, 1)
        self.set_inference_inputs(INFERENCE)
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

    def create_report(self):
        page, layout = self.page("指标报告", scroll=True)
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
            self.add_tile(metrics, title, "metric") for title in ("查准率  Precision", "检出率  Recall", "F1 分数")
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
        return page

    def create_review(self):
        page, layout = self.page("缺陷复核", "按原图检查模型框和人工框。")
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
        self.issue_kind.currentIndexChanged.connect(self.change_class)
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
        list_box.addWidget(button("查看评估补充清单", self.open_feedback))
        split.addWidget(list_panel)

        preview_panel, display = card()
        self.preview_title = label("原图预览", "cardTitle", wrap=True)
        display.addWidget(self.preview_title)
        tools = QHBoxLayout()
        self.view_switch = QButtonGroup(self)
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
        self.review_shortcuts = image_shortcuts(page, self.move_issue_image)
        self.render_issue_page()
        return page

    @staticmethod
    def add_tile(layout, title, role):
        tile = QFrame()
        tile.setObjectName("metricTile" if role == "metric" else "countTile")
        content = QVBoxLayout(tile)
        content.setContentsMargins(14, 10, 14, 10)
        content.setSpacing(3)
        content.addWidget(label(title, "fieldLabel"))
        value = label("—", role)
        content.addWidget(value)
        layout.addWidget(tile, 1)
        return value

    def open_group(self, index):
        self.navigation.button(index).setChecked(True)
        self.stack.setCurrentIndex(index)

    def navigate(self, index):
        self.evaluation_tabs.setCurrentIndex(index)
        self.open_group(self.evaluation_index)

    def page_changed(self, index):
        if index == self.evaluation_index:
            self.activate_evaluation_tab(self.evaluation_tabs.currentIndex())
        elif index == self.stats_group:
            self.activate_stats_tab(self.stats_tabs.currentIndex())
        elif index == self.supplemental_index:
            self.activate_supplemental_tab(self.supplemental_tabs.currentIndex())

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
        self.open_group(self.management_index)
        self.management_tabs.setCurrentIndex(self.catalog_tab)
        self.catalog_page.select(dataset, show_all=True, review=review, review_images=review_images)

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

    def add_detection_feedback(self):
        indices = [self.visible_issues[self.issue_page * PAGE_SIZE + row.row()]
                   for row in self.issue_table.selectionModel().selectedRows()]
        if indices and self.report:
            try:
                added = self.feedback_queue.add(detection_feedback(self.report, indices))
            except (OSError, ValueError, KeyError) as error:
                QMessageBox.warning(self, "加入补充清单失败", str(error))
                return
            self.defect_notice.setText(f"已加入 {added} 条评估记录。可在「补充数据 → 评估样本回流」确认样本。")
            self.defect_notice.show()

    def feedback_incremental(self, dataset):
        self.stats_tabs.setCurrentIndex(self.training_split_index)
        self.open_group(self.stats_group)
        self.training_split_page.open_incremental(dataset)

    def add_classification_feedback(self, report, records):
        return self.feedback_queue.add(classification_feedback(report, records, self.store.manifest(report["run_id"])))

    def remove_ok_images(self, deleted):
        self.ok_collection_page.remove_deleted_images(deleted)
        self.manual_confirmation_page.remove_deleted_images(deleted)

    def open_inference_results(self):
        self.inference_page.set_runs(self.list_runs(), self.run_selector.currentData())
        self.navigate(self.results_index)

    def open_inference_defects(self):
        run_id = self.inference_page.runs.currentData()
        report = self.store.latest_detection_report(run_id) if run_id else None
        if report is None or self.report is None or report["id"] != self.report["id"]:
            self.set_report(report)
        if not run_id:
            self.defect_notice.setText("请先在「推理结果」选择一条已完成的推理记录。")
        elif not report and self.inference_page.classification_run:
            self.defect_notice.setText("这条记录还没有检测评估报告。请在「推理任务 → 人工标注比对」计算比对指标。")
        elif not report:
            self.defect_notice.setText("这条记录还没有检测评估报告。可计算人工标注比对指标，"
                                       "或在「推理结果 → 检测复核」确认图片后计算检测复核指标。")
        self.defect_notice.setVisible(bool(self.defect_notice.text()))
        self.navigate(self.defect_review_index)

    def notice(self, text=""):
        self.task_status.setText(text)
        self.task_status.setVisible(bool(text))

    def list_runs(self):
        skipped = []
        records = self.store.list(skipped=skipped)
        show_skipped_manifests(self.run_warnings, skipped)
        return records

    def refresh_runs(self, preferred=None):
        records = self.list_runs()
        self.inference_page.set_runs(records, preferred)
        completed = [run for run in records if run["status"] == "completed"]
        with_boxes = [run for run in completed if run["succeeded"] > run["empty"]]
        for selector, choices in ((self.run_selector, completed), (self.saved_run_selector, with_boxes)):
            previous = preferred or selector.currentData()
            selector.blockSignals(True)
            selector.clear()
            for run in choices:
                when = run["created_at"][:19].replace("T", " ")
                name = Path(run["weights"]).name
                mode = "  ·  补分类" if "source_run_id" in run else ""
                selector.addItem(f"{when}  ·  {name}  ·  {run['total']} 张{mode}", run["id"])
            index = selector.findData(previous)
            if selector.count():
                selector.setCurrentIndex(max(index, 0))
            selector.setEnabled(selector.count() > 0)
            selector.blockSignals(False)
        self.update_inference_controls()
        self.change_run()
        return records[0] if records else None

    def change_run(self):
        run_id = self.run_selector.currentData()
        self.calculate_button.setEnabled(bool(run_id) and self.calculation is None)
        self.set_report(None)
        if not run_id:
            return
        if self.active_run is None:
            self.show_progress(self.store.status(run_id))
        saved = self.store.report(run_id, "latest")
        if saved:
            self.annotations.input.setText(saved["annotations"])
        report = self.store.latest_detection_report(run_id)
        if report:
            self.set_report(report)
        elif saved and saved.get("version") != REPORT_VERSION:
            self.notice("这次推理已有旧口径报告，展开「人工标注比对」可重新计算。")

    def start_inference(self):
        settings = {}
        for key, control in self.inference_inputs.items():
            control.interpretText()
            settings[key] = control.value()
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
        self.saved_classification_button.setEnabled(not busy and bool(self.saved_run_selector.currentData()))
        self.inference_page.set_inference_busy(busy)

    def show_progress(self, run):
        status = run["status"]
        saved = "source_run_id" in run
        classifiers = run.get("classification_models", {})
        mode = f"  ·  分类模型 {'、'.join(classifiers)}" if classifiers else ""
        self.progress_settings.setText(inference_caption(run["inference"]) + mode)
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
                else ("正在读取检测记录并加载分类模型…" if saved else "正在扫描原图并加载模型…")
            )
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
        else:
            self.progress_status.setText(run.get("error", "推理未完成。"))

    def start_evaluation(self):
        run_id = self.run_selector.currentData()
        if not run_id or self.calculation is not None:
            return
        self.notice()
        self.calculate_button.setEnabled(False)
        self.calculate_button.setText("正在计算…")
        self.run_selector.setEnabled(False)
        self.comparison_progress.begin()
        self.calculation = self.executor.submit(
            self.store.calculate, run_id, {"annotations": self.annotations.input.text()},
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

    def set_report(self, report):
        self.report = report
        message = ""
        if report is None:
            message = "计算检测评估指标后，可在这里查看对应的误检和漏检。"
        elif not report["issues"]:
            message = "当前报告中误检 0 项，漏检 0 项。"
        self.defect_notice.setText(message)
        self.defect_notice.setVisible(bool(message))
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
            settings = f"2×3  ·  {inference_caption(parameters)}"
            if manual:
                pending = summary.get("review_pending", summary["inferred"] - summary["evaluated"])
                reviewed_empty = summary.get("reviewed_empty_predictions", summary["empty_predictions"])
                self.report_summary.setText(f"人工复核  ·  已确认 {summary['evaluated']} / {summary['inferred']} 张"
                                            f"  ·  待确认 {pending} 张")
                self.coverage.setText(f"无框图已复核 {reviewed_empty} 张  ·  推理失败 {summary['inference_failed']} 张")
                self.metadata.setText(f"模型权重　{report['weights']}\n逐图确认模型框和手绘漏检框\n{settings}")
            else:
                self.report_summary.setText(f"人工标注比对  ·  参与统计 {summary['evaluated']} 张  ·  有模型框 "
                                            f"{summary['with_predictions']} 张  ·  扫描原图 {summary['images']} 张")
                self.coverage.setText(f"纳入模型无框图 {summary['evaluated_empty_predictions']} 张"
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
        self.issue_category.setText(category or "全部类别")
        self.issue_page = 0
        self.visible_issues = []
        rows = []
        score = {}
        if self.report:
            classes = self.report["classes"]
            rows = [entry for entry in classes if entry["label"] == category] if category else [
                {"label": "总体", **self.report["overall"]}, *classes,
            ]
            score = rows[0]
            choice = self.issue_kind.currentData()
            for index, item in enumerate(self.report["issues"]):
                if (not choice or item["type"] == choice) and (not category or self.issue_box(item)["label"] == category):
                    self.visible_issues.append(index)
        for key, widget in zip(("precision", "recall", "f1"), self.metric_values):
            widget.setText(percentage(score.get(key)))
        fill_table(self.scores, [
            (row["label"], row["tp"], row["fp"], row["fn"],
             percentage(row["precision"]), percentage(row["recall"]), percentage(row["f1"]))
            for row in rows
        ])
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
        path, _ = QFileDialog.getSaveFileName(self, "导出评估报告", filename, "JSON 文件 (*.json)")
        if path:
            try:
                write_json(Path(path), self.report)
            except OSError as error:
                QMessageBox.warning(self, "导出失败", str(error))

    def closeEvent(self, event):
        if not self.closing:
            if self.project_manager is not None and self.project_manager.isVisible():
                if not self.project_manager.close():
                    event.ignore()
                    return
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
        self.inference_page.close()
        self.production_page.close()
        self.dataset_stats_page.close()
        self.ok_samples_page.close()
        self.ok_split_page.close()
        self.ok_crop_page.close()
        self.training_split_page.close()
        self.supplemental_page.close()
        self.ok_collection_page.close()
        self.manual_confirmation_page.close()
        self.catalog_page.close()
        self.preprocessing_page.close()
        self.preannotation_page.close()
        self.format_export_page.close()
        self.feedback_page.close()


def create_application(arguments):
    app = QApplication(arguments)
    app.setApplicationName("PCB 模型评估")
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

    hwnd = wintypes.HWND(int(window.winId()))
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
    app = create_application(sys.argv)
    root = default_run_dir()
    configure_runtime(root)
    window = EvaluationWindow(Runs(root))
    show_main_window(app, window)
    return app.exec()
