from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout,
    QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton, QSpinBox,
    QTextEdit, QVBoxLayout, QWidget,
)

from dataset_manager.application.model_testing.models import ModelTestConfig, ModelType
from dataset_manager.application.model_testing.review import REVIEW_FILENAME
from dataset_manager.application.model_testing.service import ModelTestService
from dataset_manager.application.services.project_service import ProjectService
from dataset_manager.ui.dialogs.model_review_dialog import ModelReviewDialog
from dataset_manager.ui.workers.model_test_worker import ModelTestWorker


class ModelTestPage(QWidget):
    def __init__(self, project_service: ProjectService, service: ModelTestService) -> None:
        super().__init__()
        self._project_service = project_service
        self._service = service
        self._worker: ModelTestWorker | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(12)
        title = QLabel("模型测试")
        title.setStyleSheet("font-size: 25px; font-weight: 700;")
        note = QLabel("选择模型和已扫描数据集，生成 LabelMe 标注及带框结果图，并逐张人工评判。")
        note.setStyleSheet("color: #7b8491;")
        root.addWidget(title)
        root.addWidget(note)
        backend_available = importlib.util.find_spec("ultralytics") is not None
        backend_status = QLabel(
            ("推理后端可用" if backend_available else "推理后端不可用")
            + f"　Python：{sys.executable}"
        )
        backend_status.setWordWrap(True)
        backend_status.setStyleSheet(
            "color: #2e7d32;" if backend_available else "color: #c62828; font-weight: 600;"
        )
        backend_status.setToolTip(
            "若后端不可用，请在项目根目录运行 setup_environment.bat，"
            r"再执行 .\.venv\Scripts\python.exe -m dataset_manager。"
        )
        root.addWidget(backend_status)

        card = QFrame()
        card.setObjectName("card")
        form = QFormLayout(card)
        self._project = QComboBox()
        self._dataset = QComboBox()
        self._project.currentIndexChanged.connect(self._reload_datasets)
        form.addRow("项目", self._project)
        form.addRow("数据集", self._dataset)

        self._model_path = QLineEdit()
        self._model_path.setPlaceholderText("推荐选择开箱即用的 YOLO .pt 模型")
        model_row = QHBoxLayout()
        model_row.addWidget(self._model_path, 1)
        model_browse = QPushButton("浏览")
        model_browse.clicked.connect(self._browse_model)
        model_row.addWidget(model_browse)
        form.addRow("模型路径", model_row)
        model_note = QLabel(
            ".pt 和 TorchScript 使用项目自带的 PyTorch 环境；ONNX/TensorRT 需要额外后端依赖。"
        )
        model_note.setStyleSheet("color: #7b8491;")
        model_note.setWordWrap(True)
        form.addRow("", model_note)

        self._model_type = QComboBox()
        self._model_type.addItem("YOLO 目标检测", ModelType.YOLO_DETECTION)
        self._model_type.addItem("YOLO 实例分割", ModelType.YOLO_SEGMENTATION)
        form.addRow("模型类型", self._model_type)

        size_row = QHBoxLayout()
        self._width = self._dimension_spin()
        self._height = self._dimension_spin()
        size_row.addWidget(QLabel("宽"))
        size_row.addWidget(self._width)
        size_row.addWidget(QLabel("高"))
        size_row.addWidget(self._height)
        form.addRow("模型输入尺寸", size_row)

        parameters = QHBoxLayout()
        self._confidence = QDoubleSpinBox()
        self._confidence.setRange(0.0, 1.0)
        self._confidence.setDecimals(3)
        self._confidence.setSingleStep(0.05)
        self._confidence.setValue(0.25)
        self._iou = QDoubleSpinBox()
        self._iou.setRange(0.0, 1.0)
        self._iou.setDecimals(3)
        self._iou.setSingleStep(0.05)
        self._iou.setValue(0.7)
        self._max_detections = QSpinBox()
        self._max_detections.setRange(1, 10000)
        self._max_detections.setValue(300)
        parameters.addWidget(QLabel("置信度"))
        parameters.addWidget(self._confidence)
        parameters.addWidget(QLabel("IoU"))
        parameters.addWidget(self._iou)
        parameters.addWidget(QLabel("最大目标数"))
        parameters.addWidget(self._max_detections)
        form.addRow("推理参数", parameters)

        self._batch_size = QSpinBox()
        self._batch_size.setRange(1, 64)
        self._batch_size.setValue(4)
        self._batch_size.setToolTip(
            "每次送入模型的图片数量；显存不足时请降低为 2 或 1"
        )
        form.addRow("批量大小（Batch）", self._batch_size)

        self._tiled_inference = QCheckBox("启用内存分块推理")
        self._tiled_inference.setToolTip(
            "按指定行列裁剪原图，每块缩放到模型输入尺寸；裁剪图不会保存到磁盘"
        )
        form.addRow("图片裁剪", self._tiled_inference)
        tile_grid = QHBoxLayout()
        self._tile_rows = QSpinBox()
        self._tile_rows.setRange(1, 100)
        self._tile_rows.setValue(1)
        self._tile_columns = QSpinBox()
        self._tile_columns.setRange(1, 100)
        self._tile_columns.setValue(1)
        tile_grid.addWidget(QLabel("行"))
        tile_grid.addWidget(self._tile_rows)
        tile_grid.addWidget(QLabel("列"))
        tile_grid.addWidget(self._tile_columns)
        tile_grid.addWidget(QLabel("每块缩放到模型输入尺寸"))
        tile_grid.addStretch()
        form.addRow("裁剪网格", tile_grid)
        self._tiled_inference.toggled.connect(self._tiled_inference_toggled)
        self._tiled_inference_toggled(False)

        self._device = QLineEdit()
        self._device.setPlaceholderText("推荐留空自动选择；也可输入 cpu、0、0,1")
        form.addRow("运行设备", self._device)
        device_note = QLabel(
            "CPU 环境请留空或输入 cpu；只有 CUDA 可用时才能填写 0、1 或 0,1。"
        )
        device_note.setStyleSheet("color: #7b8491;")
        device_note.setWordWrap(True)
        form.addRow("", device_note)

        self._overwrite_existing = QCheckBox("覆盖已有 LabelMe JSON")
        self._overwrite_existing.setToolTip("默认跳过已有 JSON；勾选后，模型结果会替换原标注")
        form.addRow("已有标注", self._overwrite_existing)

        self._skip_empty_annotations = QCheckBox("未识别到目标时不生成 JSON")
        self._skip_empty_annotations.setToolTip(
            "勾选后，没有任何有效检测框或分割区域的图片不会新增空 LabelMe JSON"
        )
        form.addRow("空结果", self._skip_empty_annotations)

        self._generate_visualizations = QCheckBox("生成带标注框的结果图（用于人工评判）")
        self._generate_visualizations.setToolTip(
            "结果图宽高缩放为原图的 50%，只绘制醒目矩形框，不显示标签名"
        )
        form.addRow("结果图", self._generate_visualizations)
        self._visualization_output = QLineEdit()
        self._visualization_output.setPlaceholderText("默认保存到数据集根目录旁的独立文件夹")
        visualization_row = QHBoxLayout()
        visualization_row.addWidget(self._visualization_output, 1)
        self._visualization_browse = QPushButton("浏览")
        self._visualization_browse.clicked.connect(self._browse_visualization_output)
        visualization_row.addWidget(self._visualization_browse)
        form.addRow("结果图目录", visualization_row)
        self._truth_directory = QLineEdit()
        self._truth_directory.setPlaceholderText("可选：独立人工标注目录，按图片相对路径放置同名 JSON")
        truth_row = QHBoxLayout()
        truth_row.addWidget(self._truth_directory, 1)
        truth_browse = QPushButton("浏览")
        truth_browse.clicked.connect(self._browse_truth_directory)
        truth_row.addWidget(truth_browse)
        form.addRow("人工标注比对", truth_row)
        self._match_iou = QDoubleSpinBox()
        self._match_iou.setRange(0.01, 1.0)
        self._match_iou.setDecimals(2)
        self._match_iou.setSingleStep(0.05)
        self._match_iou.setValue(0.5)
        self._match_iou.setToolTip("同图同类的预测框与人工框一对一匹配所需的最小 IoU")
        form.addRow("匹配 IoU", self._match_iou)
        self._suggested_visualization_output = ""
        self._generate_visualizations.toggled.connect(self._visualization_toggled)
        self._dataset.currentIndexChanged.connect(self._sync_visualization_output)
        self._generate_visualizations.setChecked(True)
        warning = QLabel(
            "默认跳过已有 JSON。结果图保存到数据集外部，保留相对目录；"
            "全部图片推理结束后才统一写入，中途取消不会写入任何结果。"
        )
        warning.setWordWrap(True)
        warning.setStyleSheet("color: #b26a00;")
        form.addRow("", warning)
        root.addWidget(card)

        action_row = QHBoxLayout()
        self._start = QPushButton()
        self._generate_visualizations.toggled.connect(self._update_start_button_text)
        self._update_start_button_text(self._generate_visualizations.isChecked())
        self._start.clicked.connect(self._start_test)
        self._cancel = QPushButton("取消")
        self._cancel.setEnabled(False)
        self._cancel.clicked.connect(self._cancel_test)
        self._open_review = QPushButton("打开人工评判")
        self._open_review.clicked.connect(self._show_review)
        action_row.addWidget(self._start)
        action_row.addWidget(self._cancel)
        action_row.addWidget(self._open_review)
        action_row.addStretch()
        root.addLayout(action_row)

        self._progress = QProgressBar()
        self._progress.setRange(0, 1)
        self._progress.setValue(0)
        self._status = QLabel("等待测试")
        self._report = QTextEdit()
        self._report.setReadOnly(True)
        self._report.setLineWrapMode(QTextEdit.LineWrapMode.NoWrap)
        self._report.setPlaceholderText("完成后在此显示 LabelMe 标注生成结果")
        root.addWidget(self._progress)
        root.addWidget(self._status)
        root.addWidget(self._report, 1)
        self.reload_sources()

    @staticmethod
    def _dimension_spin() -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(32, 8192)
        spin.setSingleStep(32)
        spin.setValue(640)
        return spin

    def reload_sources(self) -> None:
        selected = self._project.currentData()
        self._project.blockSignals(True)
        self._project.clear()
        for project in self._project_service.list_projects():
            self._project.addItem(project.name, project.id)
        index = self._project.findData(selected)
        self._project.setCurrentIndex(index if index >= 0 else (0 if self._project.count() else -1))
        self._project.blockSignals(False)
        self._reload_datasets()

    def set_dataset(self, project_id: str | None, dataset_id: str | None) -> None:
        self.reload_sources()
        if project_id:
            project_index = self._project.findData(project_id)
            if project_index >= 0:
                self._project.setCurrentIndex(project_index)
        if dataset_id:
            dataset_index = self._dataset.findData(dataset_id)
            if dataset_index >= 0:
                self._dataset.setCurrentIndex(dataset_index)

    def _reload_datasets(self) -> None:
        selected = self._dataset.currentData()
        self._dataset.clear()
        project_id = self._project.currentData()
        if project_id:
            try:
                project = self._project_service.get_project(project_id)
            except KeyError:
                project = None
            if project is not None:
                for dataset in project.datasets:
                    suffix = "" if dataset.active_scan_id else "（未扫描）"
                    self._dataset.addItem(dataset.name + suffix, dataset.id)
        index = self._dataset.findData(selected)
        self._dataset.setCurrentIndex(index if index >= 0 else (0 if self._dataset.count() else -1))

    def _browse_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择模型", self._model_path.text(),
            "推荐模型 (*.pt *.torchscript);;导出模型 (*.onnx *.engine);;所有文件 (*)",
        )
        if path:
            self._model_path.setText(path)

    def _browse_visualization_output(self) -> None:
        start = self._visualization_output.text().strip()
        if start and not Path(start).is_dir():
            start = str(Path(start).parent)
        path = QFileDialog.getExistingDirectory(self, "选择结果图保存目录", start)
        if path:
            self._visualization_output.setText(path)

    def _browse_truth_directory(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self, "选择人工标注目录", self._truth_directory.text().strip()
        )
        if path:
            self._truth_directory.setText(path)

    def _visualization_toggled(self, checked: bool) -> None:
        self._visualization_output.setEnabled(checked)
        self._visualization_browse.setEnabled(checked)
        if checked:
            self._sync_visualization_output()

    def _tiled_inference_toggled(self, checked: bool) -> None:
        self._tile_rows.setEnabled(checked)
        self._tile_columns.setEnabled(checked)

    def _update_start_button_text(self, generate_visualizations: bool) -> None:
        self._start.setText(
            "开始推理并生成标注及带框图片"
            if generate_visualizations else "开始推理并生成标注"
        )

    def _sync_visualization_output(self) -> None:
        if not self._generate_visualizations.isChecked():
            return
        project_id = self._project.currentData()
        dataset_id = self._dataset.currentData()
        if not project_id or not dataset_id:
            return
        try:
            dataset = self._project_service.get_project(project_id).find_dataset(dataset_id)
        except (KeyError, ValueError):
            return
        root = Path(dataset.root_path).expanduser().resolve()
        suggestion = str(root.parent / f"{root.name}_model_results")
        current = self._visualization_output.text().strip()
        if not current or current == self._suggested_visualization_output:
            self._visualization_output.setText(suggestion)
        self._suggested_visualization_output = suggestion

    def _build_config(self) -> ModelTestConfig:
        project_id = self._project.currentData()
        dataset_id = self._dataset.currentData()
        model_type = self._model_type.currentData()
        if not project_id or not dataset_id:
            raise ValueError("请选择项目和已扫描的数据集")
        if not isinstance(model_type, ModelType):
            model_type = ModelType(model_type)
        return ModelTestConfig(
            project_id=project_id,
            dataset_id=dataset_id,
            model_path=self._model_path.text().strip(),
            model_type=model_type,
            image_width=self._width.value(),
            image_height=self._height.value(),
            confidence=self._confidence.value(),
            iou_threshold=self._iou.value(),
            max_detections=self._max_detections.value(),
            device=self._device.text().strip(),
            overwrite_existing=self._overwrite_existing.isChecked(),
            generate_visualizations=self._generate_visualizations.isChecked(),
            visualization_output=self._visualization_output.text().strip(),
            batch_size=self._batch_size.value(),
            skip_empty_annotations=self._skip_empty_annotations.isChecked(),
            tiled_inference=self._tiled_inference.isChecked(),
            tile_rows=self._tile_rows.value(),
            tile_columns=self._tile_columns.value(),
            truth_directory=self._truth_directory.text().strip(),
            match_iou=self._match_iou.value(),
        )

    def _start_test(self) -> None:
        try:
            config = self._build_config()
        except ValueError as error:
            QMessageBox.warning(self, "配置错误", str(error))
            return
        if config.overwrite_existing:
            answer = QMessageBox.question(
                self,
                "确认覆盖已有标注",
                "已勾选覆盖已有 LabelMe JSON。模型生成的标注将替换数据集中的原标注，"
                "但原图片不会被修改。是否继续？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self._worker = ModelTestWorker(self._service, config, self)
        self._worker.progress_changed.connect(self._update_progress)
        self._worker.succeeded.connect(self._completed)
        self._worker.failed.connect(self._failed)
        self._worker.finished.connect(self._worker_finished)
        self._set_running(True)
        self._status.setText("正在加载模型…")
        self._report.clear()
        self._worker.start()

    def _update_progress(self, progress) -> None:
        self._progress.setRange(0, max(progress.total, 1))
        self._progress.setValue(progress.processed)
        self._status.setText(
            f"已处理 {progress.processed}/{progress.total}，成功 {progress.succeeded}，"
            f"跳过已有 {progress.skipped}，失败 {progress.failed}："
            f"{Path(progress.current_image).name}"
        )

    def _completed(self, result) -> None:
        if result.cancelled:
            self._status.setText("已取消，未写入任何标注或结果图")
            self._report.setPlainText(
                f"已处理 {result.succeeded + result.failed + result.skipped_existing}/"
                f"{result.total} 张图片。由于任务被取消，本次推理结果均未写入。"
            )
            return
        summary = (
            f"模型测试完成：共 {result.total} 张，成功推理 {result.succeeded} 张，"
            f"生成 LabelMe JSON {result.generated_annotations} 个，"
            f"空结果未生成 {result.skipped_empty_annotations} 个，"
            f"生成带框结果图 {result.generated_visualizations} 张，"
            f"跳过已有标注 {result.skipped_existing} 个，失败 {result.failed} 张。"
        )
        self._status.setText(summary)
        self._report.setPlainText(
            summary
            + self._evaluation_report(result)
            + (
                "\n\n标注文件已保存到对应原图片所在目录。"
                "\n请返回项目首页重新扫描该数据集，以刷新有效标注数量和类别。"
                if result.generated_annotations else ""
            )
            + (
                f"\n带框结果图目录：{result.visualization_output}"
                if result.visualization_output else ""
            )
            + ("\n点击“打开人工评判”逐张填写误检和漏检。" if result.review_path else "")
            + (
                "\n\n失败详情（最多显示 20 条）：\n"
                + "\n".join(result.failure_messages)
                if result.failure_messages else ""
            )
        )
        if result.review_path:
            self._show_review(Path(result.review_path))

    @staticmethod
    def _evaluation_report(result) -> str:
        if not result.evaluated_images and not result.evaluation_skipped:
            return ""
        precision_denominator = result.evaluation_tp + result.evaluation_fp
        recall_denominator = result.evaluation_tp + result.evaluation_fn
        precision = (
            f"{result.evaluation_tp / precision_denominator:.2%}"
            if precision_denominator else "无定义"
        )
        recall = (
            f"{result.evaluation_tp / recall_denominator:.2%}"
            if recall_denominator else "无定义"
        )
        return (
            f"\n\n人工标注自动比对：已比对 {result.evaluated_images} 张，"
            f"跳过 {result.evaluation_skipped} 张；正确检出 {result.evaluation_tp}，"
            f"误检 {result.evaluation_fp}，漏检 {result.evaluation_fn}。"
            f"\n查准率（Precision）：{precision}；召回率（Recall）：{recall}。"
            + (
                "\n比对跳过详情（最多 20 条）：\n" + "\n".join(result.evaluation_messages)
                if result.evaluation_messages else ""
            )
            + (
                "\n误检或漏检图片（最多 20 条）：\n" + "\n".join(result.evaluation_details)
                if result.evaluation_details else ""
            )
        )

    def _show_review(self, path: Path | bool | None = None) -> None:
        if not isinstance(path, Path):
            output = self._visualization_output.text().strip()
            path = Path(output).expanduser().resolve() / REVIEW_FILENAME if output else None
        if path is None or not path.is_file():
            QMessageBox.information(self, "暂无评判结果", "请先生成带框结果图。")
            return
        try:
            dialog = ModelReviewDialog(path, self, save_review=self._service.save_review)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "无法打开评判结果", str(error))
            return
        dialog.exec()

    def _failed(self, message: str) -> None:
        self._status.setText("模型测试失败")
        self._report.setPlainText(message)
        QMessageBox.critical(self, "模型测试失败", message)

    def _worker_finished(self) -> None:
        self._set_running(False)
        if self._worker is not None:
            self._worker.deleteLater()
            self._worker = None

    def _set_running(self, running: bool) -> None:
        self._start.setEnabled(not running)
        self._cancel.setEnabled(running)

    def _cancel_test(self) -> None:
        if self._worker is not None:
            self._worker.request_cancel()
            self._status.setText("正在取消，将在当前图片完成后停止…")

    def has_active_task(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def shutdown(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
            self._worker.wait(5000)
