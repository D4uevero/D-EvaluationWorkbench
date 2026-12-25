"""Desktop entry point for running and comparing YOLO test evaluations."""

from concurrent.futures import CancelledError
from pathlib import Path
from threading import Event

from PySide6.QtCore import QSignalBlocker, QTimer, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView, QComboBox, QDialog, QDoubleSpinBox, QFileDialog, QGridLayout, QHBoxLayout, QHeaderView,
    QLineEdit, QListWidget, QMenu, QSpinBox, QSplitter, QVBoxLayout, QWidget,
)

from .evaluation_feedback import FINDINGS, test_split_feedback
from .file_io import read_json
from .qt_widgets import PathField, button, card, fill_table, label, percentage, table
from .yolo_test import MAP_CONF, YoloTestSettings, run_yolo_tests, scan_test_split
from .yolo_test_export import export_yolo_test_csv
from .tasks import TaskExecutor


DEFAULT_DATA = Path("D:/yolov8/dataset/data.yaml")
SCORES = ("precision", "recall", "map50", "map")
SCORE_HEADERS = ("Precision", "Recall", "mAP50", "mAP50–95")
DETECTION_HEADERS = ("正确检出", "误检", "漏检", "查准率", "检出率", "F1")


class YoloTestDialog(QDialog):
    phase_changed = Signal(str)

    def __init__(self, parent, output, *, tasks=None, add_feedback=None):
        super().__init__(parent)
        self.output = output
        self.cancel = Event()
        self.executor = TaskExecutor("YOLO 测试集评估", tasks, cancel=self.cancel.set,
                                     thread_name_prefix="yolo-test")
        self.pending = None
        self.report = None
        self.add_feedback = add_feedback
        self.setWindowTitle("YOLO 测试集评估")
        self.resize(1080, 810)
        self.setMinimumSize(820, 670)
        self.finished.connect(self.shutdown)

        layout = QVBoxLayout(self)
        toolbar = QHBoxLayout()
        caption = label("评估记录", "fieldLabel")
        self.history = QComboBox()
        self.history.setPlaceholderText("暂无评估记录")
        caption.setBuddy(self.history)
        self.history.setMinimumContentsLength(18)
        self.history.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.view = QComboBox()
        self.view.setAccessibleName("指标口径")
        self.view.addItem("检测评估", True)
        self.view.addItem("YOLO 原生指标", False)
        self.open_report = button("打开结果目录", self.open_result)
        self.export_button = button("导出 CSV")
        self.export_button.setAutoDefault(False)
        export_menu = QMenu(self.export_button)
        export_menu.addAction("当前评估记录…", lambda: self.export_csv())
        export_menu.addAction("全部评估记录…", lambda: self.export_csv(all_records=True))
        self.export_button.setMenu(export_menu)
        self.settings_toggle = button("展开评估设置", role="segmented")
        self.settings_toggle.setCheckable(True)
        self.settings_toggle.setAutoDefault(False)
        self.stop = button("关闭", self.reject)
        toolbar.addWidget(caption)
        toolbar.addWidget(self.history, 1)
        toolbar.addWidget(self.view)
        toolbar.addWidget(self.export_button)
        toolbar.addWidget(self.open_report)
        toolbar.addWidget(self.settings_toggle)
        toolbar.addWidget(self.stop)
        layout.addLayout(toolbar)

        form = self.build_settings()
        self.settings_toggle.toggled.connect(form.setVisible)
        self.settings_toggle.toggled.connect(lambda expanded: self.settings_toggle.setText(
            "收起评估设置" if expanded else "展开评估设置"))
        form.hide()
        layout.addWidget(form)

        self.status = label("", "muted", wrap=True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.status.hide()
        layout.addWidget(self.status)
        self.summary = label("", "muted", wrap=True)
        layout.addWidget(self.summary)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setObjectName("yoloResultsSplitter")
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(8)
        layout.addWidget(splitter, 1)

        comparison = QWidget()
        comparison_layout = QVBoxLayout(comparison)
        comparison_layout.setContentsMargins(0, 0, 0, 0)
        comparison_layout.setSpacing(4)
        comparison_layout.addWidget(label("权重对比", "fieldLabel"))
        self.results = table(("权重路径", *DETECTION_HEADERS, "OK 图误报"))
        self.results.setAccessibleName("权重对比")
        self.results.setWordWrap(False)
        self.results.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        comparison_layout.addWidget(self.results, 1)
        splitter.addWidget(comparison)

        details = QWidget()
        details.setMinimumHeight(200)
        details_layout = QVBoxLayout(details)
        details_layout.setContentsMargins(0, 6, 0, 0)
        details_layout.setSpacing(4)
        detail_heading = QHBoxLayout()
        detail_heading.setSpacing(12)
        detail_heading.addWidget(label("分类明细", "cardTitle"), 0, Qt.AlignmentFlag.AlignTop)
        self.detail = label("", "muted", wrap=True)
        self.detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        detail_heading.addWidget(self.detail, 1)
        self.findings_button = None
        if add_feedback is not None:
            self.findings_button = button("查看误检和漏检…", self.open_findings)
            self.findings_button.setEnabled(False)
            detail_heading.addWidget(self.findings_button)
        details_layout.addLayout(detail_heading)
        self.classes = table(("类别", *DETECTION_HEADERS))
        self.classes.setAccessibleName("分类明细")
        details_layout.addWidget(self.classes, 1)
        splitter.addWidget(details)
        splitter.handle(1).setToolTip("上下拖动，调整权重对比和分类明细的高度")
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

        self.timer = QTimer(self, interval=100)
        self.timer.timeout.connect(self.poll)
        self.phase_changed.connect(self.show_phase)
        self.config.input.textChanged.connect(self.config_changed)
        self.weights.itemSelectionChanged.connect(self.update_buttons)
        self.history.currentIndexChanged.connect(self.show_report)
        self.view.currentIndexChanged.connect(lambda: self.render_results(self.results.currentRow()))
        self.results.currentCellChanged.connect(self.show_checkpoint)
        self.refresh_history()
        self.settings_toggle.setChecked(self.report is None)
        self.update_buttons()

        visible_rows = min(max(self.results.rowCount(), 1), 3)
        comparison_height = (comparison_layout.itemAt(0).sizeHint().height() + comparison_layout.spacing()
                             + self.results.horizontalHeader().sizeHint().height() + 2 * self.results.frameWidth()
                             + visible_rows * self.results.verticalHeader().defaultSectionSize())
        splitter.setSizes([comparison_height, self.height() - comparison_height])

    def build_settings(self):
        form, fields = card()
        fields.setContentsMargins(14, 10, 14, 10)
        columns = QHBoxLayout()
        columns.setSpacing(16)
        options = QVBoxLayout()
        options.setSpacing(8)
        weights = QVBoxLayout()
        weights.setSpacing(6)
        columns.addLayout(options, 3)
        columns.addLayout(weights, 2)
        fields.addLayout(columns)
        self.config = PathField("数据集 YAML", "选择包含 test 目录的 data.yaml", "YOLO 配置 (*.yaml *.yml)")
        if DEFAULT_DATA.is_file():
            self.config.input.setText(str(DEFAULT_DATA))
        options.addWidget(self.config)

        heading = QHBoxLayout()
        heading.addWidget(label("检测权重", "fieldLabel"), 1)
        self.pick = button("添加权重…", self.add_weights)
        self.remove = button("移除所选", self.remove_weights)
        heading.addWidget(self.pick)
        heading.addWidget(self.remove)
        weights.addLayout(heading)
        self.weights = QListWidget()
        self.weights.setAccessibleName("待测权重完整路径")
        self.weights.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.weights.setFixedHeight(64)
        weights.addWidget(self.weights)

        parameters = QGridLayout()
        self.imgsz = QSpinBox(minimum=32, maximum=4096, value=640, singleStep=32)
        self.batch = QSpinBox(minimum=1, maximum=512, value=8)
        self.iou = QDoubleSpinBox(minimum=0, maximum=1, value=0.70, decimals=3, singleStep=0.01)
        self.ok_conf = QDoubleSpinBox(minimum=MAP_CONF, maximum=1, value=0.25, decimals=3, singleStep=0.01)
        self.device = QLineEdit("auto")
        self.device.setToolTip("auto 自动选择设备，cpu 用 CPU，也可输入 GPU 编号，例如 0。")
        self.ok_conf.setToolTip("检测评估和 OK 图误报率使用同一个置信度阈值。")
        controls = (("输入尺寸", self.imgsz), ("批大小", self.batch), ("NMS IoU", self.iou),
                    ("评估置信度", self.ok_conf), ("设备", self.device))
        for column, (title, widget) in enumerate(controls):
            caption = label(title, "fieldLabel")
            caption.setBuddy(widget)
            widget.setAccessibleName(title)
            parameters.addWidget(caption, 0, column)
            parameters.addWidget(widget, 1, column)
        options.addLayout(parameters)
        options.addStretch()

        actions = QHBoxLayout()
        self.scan = button("预检测试集", self.start_scan)
        self.run = button("开始评估", self.start_run, "primary")
        actions.addWidget(self.scan)
        actions.addWidget(self.run)
        actions.addStretch()
        weights.addLayout(actions)
        self.inputs = [self.config, self.weights, self.pick, *(widget for _, widget in controls)]
        return form

    def add_weights(self):
        start = self.weights.item(self.weights.count() - 1)
        directory = Path(start.text()).parent if start else DEFAULT_DATA.parent.parent / "runs"
        paths, _ = QFileDialog.getOpenFileNames(self, "选择 YOLO 检测权重", str(directory), "PyTorch 权重 (*.pt)")
        existing = {Path(self.weights.item(index).text()) for index in range(self.weights.count())}
        for path in paths:
            candidate = Path(path).resolve()
            if candidate not in existing:
                self.weights.addItem(str(candidate))
                existing.add(candidate)
        self.update_buttons()

    def remove_weights(self):
        for item in self.weights.selectedItems():
            self.weights.takeItem(self.weights.row(item))
        self.update_buttons()

    def config_changed(self):
        self.set_status("")
        self.update_buttons()

    def set_status(self, text):
        self.status.setText(text)
        self.status.setVisible(bool(text))

    def update_buttons(self):
        idle = self.pending is None
        ready = idle and bool(self.config.input.text().strip())
        self.scan.setEnabled(ready)
        self.run.setEnabled(ready and self.weights.count() > 0)
        self.remove.setEnabled(idle and bool(self.weights.selectedItems()))
        for widget in self.inputs:
            widget.setEnabled(idle)
        self.export_button.setEnabled(idle and self.report is not None)
        self.stop.setText("停止" if not idle else "关闭")

    def start_scan(self):
        self.set_status("预检测试图片和 YOLO 标签…")
        self.cancel.clear()
        self.pending = self.executor.submit(scan_test_split, self.config.input.text().strip(), self.cancel)
        self.update_buttons()
        self.timer.start()

    def start_run(self):
        try:
            settings = YoloTestSettings(self.imgsz.value(), self.batch.value(), self.iou.value(), self.ok_conf.value(),
                                        self.device.text().strip().lower())
        except ValueError as error:
            self.set_status(str(error))
            return
        self.set_status("准备测试集评估…")
        self.cancel.clear()
        paths = [self.weights.item(index).text() for index in range(self.weights.count())]
        self.pending = self.executor.submit(run_yolo_tests, self.config.input.text().strip(), paths, settings,
                                            self.output, self.cancel, progress=self.phase_changed.emit)
        self.update_buttons()
        self.timer.start()

    def show_phase(self, phase):
        if self.pending is not None and not self.cancel.is_set():
            self.set_status(phase)

    def poll(self):
        if not self.pending.done():
            return
        future, self.pending = self.pending, None
        self.timer.stop()
        self.update_buttons()
        try:
            result = future.result()
        except CancelledError:
            self.set_status("已停止。")
        except Exception as error:
            self.set_status(f"处理失败 · {error}")
        else:
            if isinstance(result, Path):
                self.refresh_history(result)
                stopped = self.report and self.report["status"] == "cancelled"
                if stopped:
                    self.set_status("已停止，已完成的权重结果可查看。")
                elif self.report:
                    success = sum("error" not in item for item in self.report["results"])
                    self.set_status(f"测试集评估结束 · {success} / {len(self.report['results'])} 份权重成功")
                    if success:
                        self.settings_toggle.setChecked(False)
            else:
                self.set_status(self.sample_summary(result))

    @staticmethod
    def sample_summary(dataset):
        return (f"测试图 {dataset['total']:,} 张 · 有缺陷 {dataset['total'] - dataset['ok']:,} 张 · "
                f"OK {dataset['ok']:,} 张（无标签文件 {dataset['missing_labels']:,} 张）")

    def refresh_history(self, preferred=None):
        if not self.output.is_dir():
            self.show_report()
            return
        paths = sorted(self.output.glob("*/comparison.json"), key=lambda path: path.stat().st_mtime, reverse=True)
        with QSignalBlocker(self.history):
            self.history.clear()
            for path in paths:
                try:
                    report = read_json(path)
                    when = report["created_at"][:19].replace("T", " ")
                    self.history.addItem(f"{when} · {len(report['results'])} 份权重", str(path.parent))
                except (OSError, ValueError, KeyError, TypeError):
                    continue
            index = self.history.findData(str(preferred)) if preferred is not None else -1
            self.history.setCurrentIndex(index if index >= 0 else 0)
        self.show_report()

    def show_report(self):
        directory = self.history.currentData()
        self.report = None
        self.open_report.setEnabled(directory is not None)
        if directory is not None:
            try:
                self.report = read_json(Path(directory) / "comparison.json")
            except (OSError, ValueError) as error:
                self.set_status(f"无法打开评估记录 · {error}")
        self.export_button.setEnabled(self.pending is None and self.report is not None)
        self.render_results()

    def render_results(self, selected=0):
        fixed = self.view.currentData()
        headers = (("权重路径", *DETECTION_HEADERS, "OK 图误报") if fixed else
                   ("权重路径", *SCORE_HEADERS, "OK 图误报", "推理 ms/图"))
        class_headers = ("类别", *DETECTION_HEADERS) if fixed else ("类别", "标注框数", *SCORE_HEADERS)
        self.set_columns(self.results, headers, fit_metrics=True)
        self.set_columns(self.classes, class_headers)
        self.summary.setVisible(self.report is not None)
        if self.report is None:
            self.summary.clear()
            fill_table(self.results, [])
            self.show_checkpoint()
            return

        settings = self.report["settings"]
        threshold = f"OK 置信度 {settings['ok_conf']:.3f}"
        if fixed and "match_iou" in settings:
            threshold = f"评估置信度 {settings['ok_conf']:.3f} · 匹配 IoU ≥ {settings['match_iou']:.2f}"
        self.summary.setText(f"{self.sample_summary(self.report)} · 输入 {settings['imgsz']} · 批大小 {settings['batch']} · "
                             f"NMS IoU {settings['iou']:.3f} · {threshold} · {settings['device']}")
        self.summary.setToolTip(self.report["images"])
        rows = []
        total_ok = self.report["ok"]
        for result in self.report["results"]:
            if "error" in result:
                rows.append((result["weights"], "失败", *(["—"] * (len(headers) - 2))))
            else:
                count = result["ok_false_alarm_count"]
                rate = percentage(result["ok_false_alarm_rate"])
                ok_rate = f"{count} / {total_ok}（{rate}）" if total_ok else "—"
                if fixed:
                    total = result.get("detection", {}).get("total", {})
                    rows.append((result["weights"], *self.detection_cells(total), ok_rate))
                else:
                    rows.append((result["weights"], *self.scores(result["metrics"]), ok_rate,
                                 f"{result['inference_ms']:.2f}"))
        with QSignalBlocker(self.results):
            fill_table(self.results, rows)
            self.results.setCurrentCell(min(max(selected, 0), len(rows) - 1), 0)
        self.show_checkpoint()

    @staticmethod
    def set_columns(widget, headers, *, fit_metrics=False):
        widget.setColumnCount(len(headers))
        widget.setHorizontalHeaderLabels(headers)
        if fit_metrics:
            for column in range(1, len(headers)):
                widget.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)

    @staticmethod
    def scores(values):
        return tuple(percentage(values.get(key)) for key in SCORES)

    @staticmethod
    def detection_cells(values):
        counts = tuple(values.get(key, "—") for key in ("tp", "fp", "fn"))
        rates = tuple(percentage(values.get(key)) for key in ("precision", "recall", "f1"))
        return counts + rates

    def show_checkpoint(self, *_):
        index = self.results.currentRow()
        if self.report is None or not 0 <= index < len(self.report["results"]):
            self.detail.clear()
            fill_table(self.classes, [])
            if self.findings_button:
                self.findings_button.setEnabled(False)
            return
        result = self.report["results"][index]
        if self.findings_button:
            self.findings_button.setEnabled(bool(result.get("issues")))
        self.detail.setText(result.get("error", result["weights"]))
        rows = []
        if "error" not in result:
            if self.view.currentData():
                detection = result.get("detection")
                if detection is None:
                    self.detail.setText(f"{result['weights']}\n重新评估可生成固定置信度下的检测指标。")
                else:
                    rows = [("全部类别", *self.detection_cells(detection["total"]))]
                    rows.extend((name, *self.detection_cells(values))
                                for name, values in zip(self.report["names"], detection["classes"]))
            else:
                records = result["classes"]
                counts = self.report["counts"]
                rows = [(name, counts.get(str(index), 0), *self.scores(records.get(str(index), {})))
                        for index, name in enumerate(self.report["names"])]
        fill_table(self.classes, rows)

    def open_findings(self):
        result = self.report["results"][self.results.currentRow()]
        issues = result["issues"]
        directory = self.history.currentData()
        dialog = QDialog(self)
        dialog.setWindowTitle("测试集误检与漏检")
        dialog.resize(790, 520)
        layout = QVBoxLayout(dialog)
        items = table(("图片相对路径", "问题", "类别", "框序号"))
        items.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        fill_table(items, [(row["image"], FINDINGS[row["type"]], self.report["names"][row["label"]],
                            row["box"] + 1) for row in issues])
        layout.addWidget(items, 1)
        status = label("", "muted", wrap=True)
        layout.addWidget(status)

        def add():
            selected = [issues[item.row()] for item in items.selectionModel().selectedRows()]
            if not selected:
                return
            try:
                added = self.add_feedback(test_split_feedback(self.report, result, directory, selected))
            except (OSError, ValueError, KeyError) as error:
                status.setText(f"加入补充清单失败：{error}")
            else:
                status.setText(f"已加入 {added} 条。可在「评估样本回流」确认。")

        layout.addWidget(button("所选条目加入补充清单", add, "primary"))
        dialog.exec()

    def open_result(self):
        directory = self.history.currentData()
        if directory is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory)))

    def export_csv(self, *, all_records=False):
        if self.report is None:
            return
        current = Path(self.history.currentData())
        if all_records:
            directories = [Path(self.history.itemData(index)) for index in range(self.history.count())]
            name = "YOLO评估历史.csv"
        else:
            directories = [current]
            name = f"YOLO评估-{current.name}.csv"

        dialog = QFileDialog(self, "导出 YOLO 测试集评估")
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setNameFilter("CSV 文件 (*.csv)")
        dialog.setDefaultSuffix("csv")
        dialog.selectFile(name)
        if not dialog.exec():
            return
        path = Path(dialog.selectedFiles()[0])
        try:
            export_yolo_test_csv(path, directories)
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.set_status(f"导出 CSV 失败 · {error}")
        else:
            self.set_status(f"已导出 {len(directories)} 条评估记录 · {path}")

    def reject(self):
        if self.pending is not None:
            self.cancel.set()
            self.set_status("正在停止…")
        else:
            super().reject()

    def shutdown(self):
        self.timer.stop()
        self.cancel.set()
        self.executor.shutdown(wait=False, cancel_futures=True)
