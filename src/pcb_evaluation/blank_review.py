"""Preview and select data-check candidates for manual cleanup."""

from pathlib import Path

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QSignalBlocker, Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QHeaderView, QHBoxLayout, QSplitter, QTableView, QVBoxLayout, QWidget,
)

from .grid import IMAGE_SUFFIXES
from .preview import preview_frame
from .qt_widgets import ImagePreview, button, image_shortcuts, label
from .tasks import TaskExecutor
from .training_export import source_file


class CandidateTable(QAbstractTableModel):
    headers = ("勾选", "图片", "复核原因")

    def __init__(self, review):
        super().__init__(review)
        self.review = review

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.review.candidates) + len(self.review.issues)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.headers)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return self.headers[section]
        return super().headerData(section, orientation, role)

    def is_checkbox(self, index):
        return index.isValid() and index.column() == 0 and index.row() < len(self.review.candidates)

    def flags(self, index):
        flags = super().flags(index)
        return flags | Qt.ItemFlag.ItemIsUserCheckable if self.is_checkbox(index) else flags

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        row, column = index.row(), index.column()
        if role == Qt.ItemDataRole.CheckStateRole and self.is_checkbox(index):
            checked = self.review.candidates[row].image in self.review.checked
            return Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            if row < len(self.review.candidates):
                candidate = self.review.candidates[row]
                return ("", candidate.image, candidate.reason)[column]
            return ("", "检查或回收失败", self.review.issues[row - len(self.review.candidates)])[column]
        return None

    def setData(self, index, value, role=Qt.ItemDataRole.EditRole):
        if role != Qt.ItemDataRole.CheckStateRole or not self.is_checkbox(index):
            return False
        image = self.review.candidates[index.row()].image
        if Qt.CheckState(value) == Qt.CheckState.Checked:
            self.review.checked.add(image)
        else:
            self.review.checked.discard(image)
        self.dataChanged.emit(index, index, [Qt.ItemDataRole.CheckStateRole])
        self.review.update_selection()
        return True


def candidate_preview(dataset, candidate):
    path = source_file(Path(dataset.root), candidate.image, IMAGE_SUFFIXES)
    frame, _ = preview_frame(path, candidate.versions[0], retry="请重新扫描候选")
    return frame


class CandidateReview(QSplitter):
    def __init__(self, recycle, tasks):
        super().__init__(Qt.Orientation.Horizontal)
        self.setChildrenCollapsible(False)
        self.dataset = None
        self.candidates = ()
        self.issues = ()
        self.checked = set()
        self.preview_executor = TaskExecutor(None, tasks, thread_name_prefix="candidate-preview")
        self.pending_preview = None
        self.preview_timer = QTimer(self, interval=30)
        self.preview_timer.timeout.connect(self.finish_preview)

        list_panel = QWidget()
        list_layout = QVBoxLayout(list_panel)
        list_layout.setContentsMargins(0, 0, 6, 0)
        selection = QHBoxLayout()
        self.select_all = QCheckBox("全选")
        self.select_all.setTristate(True)
        self.select_all.clicked.connect(self.toggle_all)
        selection.addWidget(self.select_all)
        self.selection_count = label("", "muted")
        selection.addWidget(self.selection_count, 1)
        self.recycle_checked = button("删除所选项", lambda: recycle(self.selected_candidates()))
        selection.addWidget(self.recycle_checked)
        list_layout.addLayout(selection)
        self.results = QTableView()
        self.model = CandidateTable(self)
        self.results.setModel(self.model)
        self.results.verticalHeader().hide()
        self.results.verticalHeader().setDefaultSectionSize(33)
        self.results.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.results.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.results.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.results.setAlternatingRowColors(True)
        self.results.setAccessibleName("数据检查待复核图片")
        self.results.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.results.setWordWrap(False)
        self.results.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.results.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.results.setColumnWidth(0, 60)
        self.results.selectionModel().currentRowChanged.connect(self.show_preview)
        list_layout.addWidget(self.results, 1)
        self.addWidget(list_panel)

        preview_panel = QWidget()
        preview_layout = QVBoxLayout(preview_panel)
        preview_layout.setContentsMargins(6, 0, 0, 0)
        actions = QHBoxLayout()
        self.show_outline = QCheckBox("显示 PCB 轮廓")
        self.show_outline.setChecked(True)
        self.show_outline.toggled.connect(self.update_outline)
        actions.addWidget(self.show_outline)
        actions.addStretch(1)
        self.recycle_current = button("删除当前图片", lambda: recycle((self.current_candidate(),)))
        actions.addWidget(self.recycle_current)
        preview_layout.addLayout(actions)
        self.preview = ImagePreview()
        self.preview.setAccessibleName("待复核图片预览")
        self.preview.setToolTip("A 上一张，D 下一张。Ctrl + 滚轮缩放，拖动查看图片。")
        preview_layout.addWidget(self.preview, 1)
        self.file_info = label("", "muted", wrap=True)
        self.file_info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        preview_layout.addWidget(self.file_info)
        self.addWidget(preview_panel)
        self.setSizes([500, 620])
        self.setStretchFactor(0, 5)
        self.setStretchFactor(1, 6)
        image_shortcuts(self, self.move_candidate)
        self.clear()

    def clear(self):
        self.set_results(None, (), ())

    def set_results(self, dataset, candidates, issues, *, checked=(), row=0):
        with QSignalBlocker(self.results.selectionModel()):
            self.model.beginResetModel()
            self.dataset = dataset
            self.candidates = tuple(candidates)
            self.issues = tuple(issues)
            self.checked = {item.image for item in self.candidates if item.image in checked}
            self.model.endResetModel()
            row = min(row, len(self.candidates) - 1)
            self.results.setCurrentIndex(self.model.index(row, 1))
        self.update_selection()
        self.show_preview()
        if row >= 0:
            self.results.setFocus(Qt.FocusReason.OtherFocusReason)

    def toggle_all(self):
        all_checked = bool(self.candidates) and len(self.checked) == len(self.candidates)
        self.checked = set() if all_checked else {item.image for item in self.candidates}
        if self.candidates:
            self.model.dataChanged.emit(self.model.index(0, 0), self.model.index(len(self.candidates) - 1, 0),
                                        [Qt.ItemDataRole.CheckStateRole])
        self.update_selection()

    def update_selection(self):
        checked, count = len(self.checked), len(self.candidates)
        state = Qt.CheckState.Unchecked
        if checked:
            state = Qt.CheckState.Checked if checked == count else Qt.CheckState.PartiallyChecked
        self.select_all.setCheckState(state)
        self.select_all.setEnabled(bool(count))
        self.selection_count.setText(f"已勾选 {checked:,} / {count:,}")
        self.recycle_checked.setEnabled(bool(checked))

    def selected_candidates(self):
        return tuple(item for item in self.candidates if item.image in self.checked)

    def current_candidate(self):
        row = self.results.currentIndex().row()
        return self.candidates[row] if 0 <= row < len(self.candidates) else None

    def move_candidate(self, step):
        if self.candidates:
            row = max(0, min(self.results.currentIndex().row() + step, len(self.candidates) - 1))
            self.results.setCurrentIndex(self.model.index(row, 1))

    def show_preview(self, *_signal):
        self.cancel_preview()
        self.recycle_current.setEnabled(False)
        self.show_outline.hide()
        candidate = self.current_candidate()
        if candidate is None or self.dataset is None:
            self.file_info.clear()
            if self.candidates:
                self.preview.reset("请选择待复核图片")
            else:
                self.preview.reset("没有待复核图片" if self.dataset else "扫描后预览待复核图片")
            return
        info = [candidate.image, candidate.reason]
        if candidate.annotation:
            info.append(f"配对 JSON：{candidate.annotation}")
        self.file_info.setText("\n".join(info))
        self.preview.reset("正在加载图片…")
        self.pending_preview = self.preview_executor.submit(candidate_preview, self.dataset, candidate)
        self.preview_timer.start()

    def finish_preview(self):
        if self.pending_preview is None or not self.pending_preview.done():
            return
        future, self.pending_preview = self.pending_preview, None
        self.preview_timer.stop()
        candidate = self.current_candidate()
        try:
            self.preview.show_rgb_frame(future.result(), size=candidate.image_size)
        except (OSError, ValueError, RuntimeError) as error:
            self.preview.reset("无法显示图片")
            self.file_info.setText(f"{self.file_info.text()}\n{error}")
            return
        self.show_outline.setVisible(bool(candidate.outlines))
        self.update_outline()
        self.recycle_current.setEnabled(True)

    def cancel_preview(self):
        self.preview_timer.stop()
        if self.pending_preview is not None:
            self.pending_preview.cancel()
            self.pending_preview = None

    def close_preview(self):
        self.cancel_preview()
        self.preview_executor.shutdown(wait=False, cancel_futures=True)

    def update_outline(self, *_signal):
        candidate = self.current_candidate()
        outlines = candidate.outlines if candidate and not self.show_outline.isHidden() and self.show_outline.isChecked() else ()
        self.preview.set_outlines(outlines, "#48d9ff")

    def finish_recycling(self, recycled, issues):
        recycled = set(recycled)
        old_row = self.results.currentIndex().row()
        row = sum(item.image not in recycled for item in self.candidates[:max(0, old_row)])
        remaining = [item for item in self.candidates if item.image not in recycled]
        self.set_results(self.dataset, remaining, (*self.issues, *issues), checked=self.checked, row=row)
