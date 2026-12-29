"""Preview and select suspected blank PCB images for manual cleanup."""

from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QCheckBox, QHeaderView, QHBoxLayout, QSplitter, QVBoxLayout, QWidget

from .grid import IMAGE_SUFFIXES
from .preview import preview_frame
from .qt_widgets import ImagePreview, button, fill_table, image_shortcuts, label, table
from .training_export import source_file


def show_candidate_preview(preview, file_info, dataset, candidate):
    info = [candidate.image, candidate.reason]
    if candidate.annotation:
        info.append(f"配对 JSON：{candidate.annotation}")
    try:
        path = source_file(Path(dataset.root), candidate.image, IMAGE_SUFFIXES)
        frame, _ = preview_frame(path, candidate.versions[0], retry="请重新扫描候选")
        preview.show_rgb_frame(frame, size=candidate.image_size)
    except (OSError, ValueError, RuntimeError) as error:
        preview.reset("无法显示图片")
        file_info.setText("\n".join((*info, str(error))))
        return False
    file_info.setText("\n".join(info))
    return True


class BlankReview(QSplitter):
    def __init__(self, recycle):
        super().__init__(Qt.Orientation.Horizontal)
        self.setChildrenCollapsible(False)
        self.dataset = None
        self.candidates = ()
        self.issues = ()
        self.checked = set()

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
        self.results = table(("勾选", "图片", "复核原因"))
        self.results.setAccessibleName("疑似空白 PCB 待复核图片")
        self.results.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.results.setWordWrap(False)
        self.results.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.results.itemChanged.connect(self.row_checked)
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
        self.preview.setAccessibleName("待复核 PCB 图片预览")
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
        self.dataset = dataset
        self.candidates = tuple(candidates)
        self.issues = tuple(issues)
        self.checked = {item.image for item in self.candidates if item.image in checked}
        with QSignalBlocker(self.results), QSignalBlocker(self.results.selectionModel()):
            fill_table(self.results, [("", item.image, item.reason) for item in self.candidates]
                       + [("", "检查或回收失败", issue) for issue in self.issues])
            for index, candidate in enumerate(self.candidates):
                item = self.results.item(index, 0)
                item.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                item.setCheckState(Qt.CheckState.Checked if candidate.image in self.checked else Qt.CheckState.Unchecked)
            row = min(row, len(self.candidates) - 1)
            self.results.setCurrentCell(row, 1 if row >= 0 else -1)
        self.update_selection()
        self.show_preview()
        if row >= 0:
            self.results.setFocus(Qt.FocusReason.OtherFocusReason)

    def row_checked(self, item):
        if item.column() != 0 or not 0 <= item.row() < len(self.candidates):
            return
        image = self.candidates[item.row()].image
        if item.checkState() == Qt.CheckState.Checked:
            self.checked.add(image)
        else:
            self.checked.discard(image)
        self.update_selection()

    def toggle_all(self):
        all_checked = bool(self.candidates) and len(self.checked) == len(self.candidates)
        self.checked = set() if all_checked else {item.image for item in self.candidates}
        state = Qt.CheckState.Unchecked if all_checked else Qt.CheckState.Checked
        with QSignalBlocker(self.results):
            for row in range(len(self.candidates)):
                self.results.item(row, 0).setCheckState(state)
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
        row = self.results.currentRow()
        return self.candidates[row] if 0 <= row < len(self.candidates) else None

    def move_candidate(self, step):
        if self.candidates:
            row = max(0, min(self.results.currentRow() + step, len(self.candidates) - 1))
            self.results.setCurrentCell(row, 1)

    def show_preview(self, *_signal):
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
        if not show_candidate_preview(self.preview, self.file_info, self.dataset, candidate):
            return
        self.show_outline.setVisible(bool(candidate.outlines))
        self.update_outline()
        self.recycle_current.setEnabled(True)

    def update_outline(self, *_signal):
        candidate = self.current_candidate()
        outlines = candidate.outlines if candidate and not self.show_outline.isHidden() and self.show_outline.isChecked() else ()
        self.preview.set_outlines(outlines, "#48d9ff")

    def finish_recycling(self, recycled, issues):
        recycled = set(recycled)
        old_row = self.results.currentRow()
        row = sum(item.image not in recycled for item in self.candidates[:max(0, old_row)])
        remaining = [item for item in self.candidates if item.image not in recycled]
        self.set_results(self.dataset, remaining, (*self.issues, *issues), checked=self.checked, row=row)
