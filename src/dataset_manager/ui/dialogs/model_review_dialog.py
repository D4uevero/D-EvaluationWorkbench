from __future__ import annotations

from pathlib import Path
from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton,
    QScrollArea, QSpinBox, QVBoxLayout, QWidget,
)

from dataset_manager.application.model_testing.review import load_review, review_totals


class ModelReviewDialog(QDialog):
    def __init__(
        self,
        review_path: Path,
        parent: QWidget | None = None,
        *,
        save_review: Callable[[Path, list[dict]], None],
    ) -> None:
        super().__init__(parent)
        self._path = review_path
        self._save_review = save_review
        self._items = load_review(review_path)
        self._index = 0
        self.setWindowTitle("模型测试人工评判")
        self.resize(1050, 760)
        layout = QVBoxLayout(self)
        self._position = QLabel()
        layout.addWidget(self._position)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self._image = QLabel()
        self._image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        scroll.setWidget(self._image)
        layout.addWidget(scroll, 1)

        counts = QHBoxLayout()
        self._predictions = QLabel()
        self._automatic = QLabel()
        self._false_positives = QSpinBox()
        self._false_positives.setRange(0, 100000)
        self._false_negatives = QSpinBox()
        self._false_negatives.setRange(0, 100000)
        self._reviewed = QCheckBox("已完成此图评判")
        counts.addWidget(self._predictions)
        counts.addWidget(self._automatic)
        counts.addWidget(QLabel("误检"))
        counts.addWidget(self._false_positives)
        counts.addWidget(QLabel("漏检"))
        counts.addWidget(self._false_negatives)
        counts.addWidget(self._reviewed)
        counts.addStretch()
        layout.addLayout(counts)
        hint = QLabel("误检：预测框中实际不是目标的数量；漏检：图中存在但模型未框出的目标数量。")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self._summary = QLabel()
        self._summary.setWordWrap(True)
        layout.addWidget(self._summary)
        navigation = QHBoxLayout()
        self._previous = QPushButton("上一张")
        self._next = QPushButton("下一张")
        save = QPushButton("保存当前评判")
        self._previous.clicked.connect(lambda: self._navigate(-1))
        self._next.clicked.connect(lambda: self._navigate(1))
        save.clicked.connect(self._save_current)
        navigation.addWidget(self._previous)
        navigation.addWidget(self._next)
        navigation.addWidget(save)
        navigation.addStretch()
        layout.addLayout(navigation)
        self._show_current()

    def _show_current(self) -> None:
        if not self._items:
            self._position.setText("没有可评判的结果图")
            self._image.clear()
            self._previous.setEnabled(False)
            self._next.setEnabled(False)
            self._false_positives.setEnabled(False)
            self._false_negatives.setEnabled(False)
            self._reviewed.setEnabled(False)
            self._update_summary()
            return
        item = self._items[self._index]
        self._position.setText(
            f"{self._index + 1}/{len(self._items)}　{item['image_path']}"
        )
        pixmap = QPixmap(item["visualization_path"])
        if pixmap.isNull():
            self._image.setText("结果图不存在或无法打开")
        else:
            self._image.setPixmap(pixmap.scaled(
                960, 540, Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))
        self._predictions.setText(f"预测目标：{item['predictions']}")
        automatic = item.get("automatic_evaluation")
        self._automatic.setText(
            f"自动比对：正确 {automatic['tp']} / 误检 {automatic['fp']} / 漏检 {automatic['fn']}"
            if isinstance(automatic, dict) else ""
        )
        self._false_positives.setMaximum(item["predictions"])
        self._false_positives.setValue(item["false_positives"])
        self._false_negatives.setValue(item["false_negatives"])
        self._reviewed.setChecked(item["reviewed"])
        self._previous.setEnabled(self._index > 0)
        self._next.setEnabled(self._index < len(self._items) - 1)
        self._update_summary()

    def _save_current(self) -> bool:
        if not self._items:
            return True
        item = self._items[self._index]
        item["false_positives"] = self._false_positives.value()
        item["false_negatives"] = self._false_negatives.value()
        item["reviewed"] = self._reviewed.isChecked()
        try:
            self._save_review(self._path, self._items)
        except OSError as error:
            QMessageBox.critical(self, "保存评判失败", str(error))
            return False
        self._update_summary()
        return True

    def _navigate(self, direction: int) -> None:
        if self._save_current():
            self._index += direction
            self._show_current()

    def _update_summary(self) -> None:
        totals = review_totals(self._items)
        precision = "无定义" if totals.precision is None else f"{totals.precision:.2%}"
        recall = "无定义" if totals.recall is None else f"{totals.recall:.2%}"
        self._summary.setText(
            f"已评判 {totals.reviewed}/{totals.total} 张；预测 {totals.predictions}，"
            f"正确 {totals.true_positives}，误检 {totals.false_positives}，"
            f"漏检 {totals.false_negatives}。\n"
            f"准确率（Precision）= 正确/(正确+误检) = {precision}；"
            f"召回率（Recall）= 正确/(正确+漏检) = {recall}。"
        )

    def closeEvent(self, event) -> None:
        if self._save_current():
            event.accept()
        else:
            event.ignore()

    def reject(self) -> None:
        if self._save_current():
            super().reject()
