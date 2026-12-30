"""Show a read-only summary of OK images in a YOLO training dataset."""

from PySide6.QtWidgets import QFileDialog, QHBoxLayout

from .ok_distribution import OkDistributionRow, scan_ok_distribution
from .qt_widgets import PathField, button, card, fill_table, label, table
from .workbench_widgets import WorkbenchTask, add_processing_threads


SPLIT_LABELS = {"train": "训练集", "val": "验证集", "test": "测试集", "total": "合计"}


class OkDistributionPage:
    def __init__(self, layout, *, tasks=None):
        controls, filters = card()
        self.source = PathField("训练数据", "选择包含 images/train 等子目录的根目录，或选择 YOLO YAML", inline=True)
        self.start_button = button("开始统计", self.start, "primary")
        self.start_button.setEnabled(False)
        row = QHBoxLayout()
        row.addWidget(self.source, 1)
        row.addWidget(button("选择 YAML…", self.browse_config))
        self.workers = add_processing_threads(row, "okDistribution/scanThreads", caption="扫描线程")
        row.addWidget(self.start_button)
        filters.addLayout(row)
        layout.addWidget(controls)
        layout.addWidget(label("缺少同名 TXT 或 TXT 为空计为 OK。文件名末尾带 _aN 的图片计为增强图。", "muted", wrap=True))
        self.job = WorkbenchTask(layout, "OK 数据分布统计", tasks, controls=controls)
        self.summary = table(("数据划分", "图片总数", "OK 合计", "OK 占比", "OK 原图", "OK 增强图",
                              "缺少 TXT", "空 TXT", "异常图片"))
        self.summary.setAccessibleName("OK 数据分布")
        self.summary.horizontalHeaderItem(3).setToolTip("OK 合计占该集合全部图片的比例")
        self.summary.horizontalHeaderItem(8).setToolTip("图片或标签无法读取，或多张图片共用同名标签")
        layout.addWidget(self.summary, 1)
        self.source.input.textChanged.connect(self.source_changed)
        self.source.input.returnPressed.connect(self.start)

    def browse_config(self):
        path, _ = QFileDialog.getOpenFileName(self.source, "选择 YOLO 配置", self.source.input.text(),
                                              "YOLO 配置 (*.yaml *.yml)")
        if path:
            self.source.input.setText(path)

    def source_changed(self, text):
        self.start_button.setEnabled(bool(text.strip()))
        self.summary.setRowCount(0)
        self.job.progress.hide()
        self.job.status.clear()

    def start(self):
        location = self.source.input.text().strip()
        if not location or self.job.pending is not None:
            return
        self.summary.setRowCount(0)
        self.job.start("正在查找训练数据目录…", scan_ok_distribution, self.show_result, location,
                       progress=self.job.progress.record, on_phase=self.job.record_phase,
                       workers=self.workers.value(), show_counts=True)

    def show_result(self, rows):
        total = OkDistributionRow("total", sum(row.images for row in rows), sum(row.originals for row in rows),
                                  sum(row.augmented for row in rows), sum(row.missing_labels for row in rows),
                                  sum(row.excluded for row in rows))
        fill_table(self.summary, [(SPLIT_LABELS[row.split], f"{row.images:,}", f"{row.ok:,}",
                                   f"{row.ok / row.images:.2%}" if row.images else "—",
                                   f"{row.originals:,}", f"{row.augmented:,}", f"{row.missing_labels:,}",
                                   f"{row.empty_labels:,}", f"{row.excluded:,}") for row in (*rows, total)])
        self.job.status.setText("统计完成。" if total.images else "所选集合中没有图片。")

    def close(self):
        self.job.close()
