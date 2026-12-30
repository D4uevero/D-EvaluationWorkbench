"""Auxiliary tools page for finding and handling matching dataset files."""

import json
from pathlib import Path

from PIL.Image import DecompressionBombError
from PySide6.QtCore import QItemSelectionModel, QSignalBlocker, QTimer, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFontDatabase, QTextCharFormat, QTextCursor, QTextFormat
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QMessageBox,
    QPlainTextEdit, QSplitter, QTextEdit, QVBoxLayout, QWidget,
)

from .preview import preview_frame
from .qt_widgets import ImagePreview, PathField, button, card, fill_table, label, table
from .sample_search import (
    AUTO, FORMAT_NAMES, LABELME, SAMPLE_SUFFIXES, YOLO, SearchRequest, export_samples, find_samples, recycle_samples,
    verify_file,
)
from .tasks import TaskExecutor
from .workbench_widgets import WorkbenchTask, add_processing_threads


ANNOTATION_PREVIEW_BYTES = 128 * 1024


class SampleNamesEdit(QPlainTextEdit):
    files_dropped = Signal()

    def __init__(self):
        super().__init__()
        self.cursorPositionChanged.connect(self.highlight_current_line)
        self.highlight_current_line()

    def highlight_current_line(self):
        cursor = self.textCursor()
        cursor.clearSelection()
        formatting = QTextCharFormat()
        formatting.setBackground(QColor("#edf7f6"))
        formatting.setProperty(QTextFormat.Property.FullWidthSelection, True)
        line = QTextEdit.ExtraSelection()
        line.cursor = cursor
        line.format = formatting
        self.setExtraSelections([line])

    @staticmethod
    def local_names(mime):
        names = {}
        for url in mime.urls():
            if not url.isLocalFile():
                continue
            path = Path(url.toLocalFile())
            if path.suffix.lower() in SAMPLE_SUFFIXES:
                names.setdefault(path.name.casefold(), path.name)
        return tuple(names.values())

    def append_names(self, names):
        existing = {line.strip().casefold() for line in self.toPlainText().splitlines()}
        added = [name for name in names if name.casefold() not in existing]
        if added:
            self.appendPlainText("\n".join(added))
            self.moveCursor(QTextCursor.MoveOperation.End)

    def remove_lines(self):
        cursor = self.textCursor()
        document = self.document()
        first = document.findBlock(cursor.selectionStart())
        last_position = cursor.selectionEnd() - 1 if cursor.hasSelection() else cursor.position()
        following = document.findBlock(last_position).next()
        start = first.position()
        end = following.position() if following.isValid() else document.characterCount() - 1
        if not following.isValid() and start:
            start -= 1
        cursor.setPosition(start)
        cursor.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
        cursor.removeSelectedText()
        self.setTextCursor(cursor)

    def canInsertFromMimeData(self, source):
        if source.hasUrls():
            return bool(self.local_names(source))
        return super().canInsertFromMimeData(source)

    def insertFromMimeData(self, source):
        if source.hasUrls():
            self.append_names(self.local_names(source))
        else:
            super().insertFromMimeData(source)

    def dropEvent(self, event):
        source = event.mimeData()
        if not source.hasUrls():
            super().dropEvent(event)
            return
        names = self.local_names(source)
        if not names or not event.possibleActions() & Qt.DropAction.CopyAction:
            event.ignore()
            return
        self.append_names(names)
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()
        self.files_dropped.emit()


def load_sample_preview(root, sample):
    frame, image_status = None, "缺少图片"
    annotation_text, annotation_status = "", "缺少配套标注"
    if sample.image:
        try:
            path = verify_file(root, sample.image)
            frame, _ = preview_frame(path, list(sample.image.version[2:4]), retry="请重新查询")
        except (OSError, ValueError, DecompressionBombError):
            image_status = "无法预览图片，请检查文件后重新查询"
    if sample.annotation:
        try:
            path = verify_file(root, sample.annotation)
            with path.open("rb") as stream:
                data = stream.read(ANNOTATION_PREVIEW_BYTES + 1)
            verify_file(root, sample.annotation)
        except (OSError, ValueError):
            annotation_status = "无法读取标注，请检查文件后重新查询"
        else:
            annotation_text = data[:ANNOTATION_PREVIEW_BYTES].decode("utf-8-sig", errors="replace")
            annotation_status = "" if annotation_text.strip() else "标注文件为空"
            if len(data) > ANNOTATION_PREVIEW_BYTES:
                annotation_status = "显示文件开头 128 KiB，可打开原文件查看完整内容"
            elif path.suffix.lower() == ".json" and annotation_text:
                try:
                    annotation_text = json.dumps(json.loads(annotation_text), ensure_ascii=False, indent=2)
                except (ValueError, RecursionError):
                    pass
    return frame, image_status, annotation_text, annotation_status


class SampleSearchPage:
    def __init__(self, layout, tasks, on_recycled):
        self.panel = layout.parentWidget()
        self.on_recycled = on_recycled
        self.result = None
        self.search_request = None
        self.queued_search = False
        self.checked_rows = set()
        self.bulk_rows = set()
        self.preview_loader = TaskExecutor(None, tasks, thread_name_prefix="sample-preview")
        self.preview_future = None
        self.preview_timer = QTimer(self.panel, interval=35)
        self.preview_timer.timeout.connect(self.finish_preview)
        controls = QWidget(self.panel)
        body = QVBoxLayout(controls)
        body.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(controls, 1)

        filters, filter_layout = card()
        location = QHBoxLayout()
        self.source = PathField("数据目录", "选择目录或 YOLO 配置文件", inline=True)
        location.addWidget(self.source, 1)
        location.addWidget(button("选择 YAML…", self.browse_config))
        filter_layout.addLayout(location)

        options = QHBoxLayout()
        mode_label = label("数据格式", "fieldLabel")
        self.mode = QComboBox()
        mode_label.setBuddy(self.mode)
        self.mode.setAccessibleName("数据格式")
        for title, mode in (("自动识别", AUTO), ("YOLO", YOLO), ("图片与 JSON 同目录", LABELME)):
            self.mode.addItem(title, mode)
        self.augment = QCheckBox("同时查找同源增强图")
        self.augment.setToolTip("优先使用结果清单关联原图。按增强文件名推测的结果会单独标出。")
        options.addWidget(mode_label)
        options.addWidget(self.mode)
        options.addWidget(self.augment)
        options.addStretch()
        self.workers = add_processing_threads(options, "sampleSearch/processingThreads")
        filter_layout.addLayout(options)

        query = QHBoxLayout()
        self.names = SampleNamesEdit()
        self.names.setAccessibleName("查询文件名")
        self.names.setPlaceholderText("每行输入一个文件名，或一次拖入多张图片")
        self.names.setFixedHeight(self.names.fontMetrics().lineSpacing() * 3 + 16)
        self.search_button = button("查询", self.search, "primary")
        self.remove_names_button = button("移除行", self.remove_query_lines)
        self.remove_names_button.setToolTip("移除光标所在行或选中的多行")
        self.remove_names_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.clear_names_button = button("清空查询", self.clear_query)
        self.clear_names_button.setToolTip("清空文件名和查询结果")
        query.addWidget(self.names, 1)
        for action in (self.remove_names_button, self.clear_names_button, self.search_button):
            query.addWidget(action)
        filter_layout.addLayout(query)
        body.addWidget(filters)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.results = table(("", "集合", "样本相对路径", "配对状态", "来源"))
        header = self.results.horizontalHeader()
        self.select_all = QCheckBox("全选", header.viewport())
        self.select_all.setTristate(True)
        self.select_all.setToolTip("勾选可处理的结果。疑似增强可单独勾选。")
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        header.resizeSection(0, self.select_all.sizeHint().width() + 14)
        for column in (1, 3, 4):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        header.geometriesChanged.connect(self.position_select_all)
        self.results.horizontalScrollBar().valueChanged.connect(self.position_select_all)
        self.select_all.clicked.connect(self.toggle_all)
        self.position_select_all()
        splitter.addWidget(self.results)
        details = QWidget()
        detail_layout = QVBoxLayout(details)
        detail_layout.setContentsMargins(0, 0, 0, 0)
        self.preview = ImagePreview()
        self.preview.setAccessibleName("样本图片预览")
        self.file_info = label("", "muted", wrap=True)
        self.file_info.setTextFormat(Qt.TextFormat.PlainText)
        self.file_info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        detail_layout.addWidget(self.file_info)
        preview_splitter = QSplitter(Qt.Orientation.Vertical)
        preview_splitter.addWidget(self.preview)
        annotation_panel = QWidget()
        annotation_layout = QVBoxLayout(annotation_panel)
        annotation_layout.setContentsMargins(0, 4, 0, 0)
        annotation_header = QHBoxLayout()
        annotation_header.addWidget(label("标注内容", "fieldLabel"), 1)
        self.open_annotation_button = button("打开标注文件", self.open_annotation)
        annotation_header.addWidget(self.open_annotation_button)
        annotation_layout.addLayout(annotation_header)
        self.annotation_text = QPlainTextEdit(readOnly=True, placeholderText="选择样本后显示配套 TXT 或 JSON")
        self.annotation_text.setAccessibleName("配套 TXT 或 JSON 内容")
        self.annotation_text.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.annotation_text.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.annotation_text.setMinimumHeight(60)
        annotation_layout.addWidget(self.annotation_text, 1)
        self.annotation_status = label("", "muted", wrap=True)
        self.annotation_status.hide()
        annotation_layout.addWidget(self.annotation_status)
        preview_splitter.addWidget(annotation_panel)
        preview_splitter.setChildrenCollapsible(False)
        preview_splitter.setStretchFactor(0, 3)
        preview_splitter.setStretchFactor(1, 2)
        detail_layout.addWidget(preview_splitter, 1)
        splitter.addWidget(details)
        splitter.setChildrenCollapsible(False)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        body.addWidget(splitter, 1)

        actions = QHBoxLayout()
        self.count = label("", "muted")
        self.folder_button = button("打开所在文件夹", self.open_folder)
        self.export_button = button("导出所选…", self.export_selection)
        self.recycle_button = button("移入回收站…", self.recycle_selection)
        actions.addWidget(self.count, 1)
        for control in (self.folder_button, self.export_button, self.recycle_button):
            actions.addWidget(control)
        body.addLayout(actions)

        self.job = WorkbenchTask(layout, "样本查找", tasks, controls=controls)
        self.job.status.setTextFormat(Qt.TextFormat.PlainText)
        self.job.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.source.input.returnPressed.connect(self.search)
        self.source.input.textChanged.connect(self.clear_results)
        self.names.textChanged.connect(self.clear_results)
        self.names.files_dropped.connect(self.search_dropped_files)
        self.mode.currentIndexChanged.connect(self.clear_results)
        self.augment.toggled.connect(self.clear_results)
        self.results.currentCellChanged.connect(self.show_preview)
        self.results.itemChanged.connect(self.row_checked)
        self.clear_results()

    def browse_config(self):
        path, _ = QFileDialog.getOpenFileName(
            self.panel, "选择 YOLO 数据配置", self.source.input.text(), "YOLO 配置 (*.yaml *.yml)"
        )
        if path:
            if self.mode.currentData() == LABELME:
                self.mode.setCurrentIndex(self.mode.findData(AUTO))
            self.source.input.setText(path)

    def clear_results(self, *_signal):
        self.queued_search = False
        if self.search_request is not None:
            self.job.cancel.set()
        self.job.progress.hide()
        self.job.status.clear()
        self.job.status.setToolTip("")
        self.show_results(None)

    def show_results(self, result):
        self.cancel_preview()
        self.result = result
        rows = result.matches if result else ()
        self.checked_rows.clear()
        self.bulk_rows = {row for row, sample in enumerate(rows)
                          if not sample.issue and sample.relation != "疑似增强"}
        with QSignalBlocker(self.results):
            fill_table(self.results, [("", sample.split or "—", sample.path.as_posix(), sample.status, sample.relation)
                                      for sample in rows])
            for row, sample in enumerate(rows):
                item = self.results.item(row, 0)
                item.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable
                              | (Qt.ItemFlag.NoItemFlags if sample.issue else Qt.ItemFlag.ItemIsEnabled))
                item.setCheckState(Qt.CheckState.Unchecked)
                item.setToolTip(sample.issue or "勾选后可导出或移入回收站")
            self.results.clearSelection()
            if rows:
                self.results.setCurrentCell(0, 2, QItemSelectionModel.SelectionFlag.NoUpdate)
            else:
                self.results.setCurrentCell(-1, -1)
        if rows:
            self.show_preview(0, 2, -1, -1)
        else:
            self.file_info.clear()
            self.annotation_text.clear()
            self.annotation_status.hide()
            self.annotation_text.setPlaceholderText("选择样本后显示配套 TXT 或 JSON")
            self.preview.reset("没有找到匹配结果" if result else "查询后预览图片")
        self.update_actions()

    def query_request(self):
        return SearchRequest(self.source.input.text(), self.names.toPlainText(), self.mode.currentData(),
                             self.augment.isChecked())

    def search(self):
        request = self.query_request()
        if not request.location.strip() or not request.names.strip():
            return
        if self.job.pending is not None:
            if self.search_request is not None and (request != self.search_request or self.job.cancel.is_set()):
                self.queued_search = True
                self.job.cancel.set()
            return
        self.search_request = request
        self.show_results(None)
        self.job.start("正在查找样本…", find_samples, self.finish_query, request,
                       failed=lambda _error: self.finish_query(), lock_controls=False,
                       progress=self.job.progress.record, workers=self.workers.value(), show_counts=True)

    def finish_query(self, result=None):
        request, self.search_request = self.search_request, None
        if self.queued_search:
            self.queued_search = False
            self.search()
        elif request != self.query_request():
            self.clear_results()
        elif result is not None:
            self.search_finished(result)

    def remove_query_lines(self):
        refresh = self.result is not None or self.search_request is not None
        self.names.remove_lines()
        self.names.setFocus()
        if refresh:
            self.search()

    def clear_query(self):
        cursor = self.names.textCursor()
        cursor.select(QTextCursor.SelectionType.Document)
        cursor.removeSelectedText()
        self.names.setFocus()

    def search_dropped_files(self):
        self.names.setFocus()
        if self.source.input.text().strip():
            self.search()
        else:
            self.job.status.setText("已加入文件名，请选择数据目录后查询。")

    def search_finished(self, result, summary=""):
        self.show_results(result)
        parts = [f"已识别：{FORMAT_NAMES[result.source.mode]}",
                 f"匹配 {len(result.matches):,} 条"]
        if result.missing:
            names = "、".join(result.missing[:5])
            suffix = "…" if len(result.missing) > 5 else ""
            parts.append(f"未精确找到 {len(result.missing):,} 个：{names}{suffix}")
        if result.rejected:
            parts.append(f"已跳过 {len(result.rejected):,} 项无效输入")
        status = " · ".join(parts)
        self.job.status.setText(f"{summary}\n{status}" if summary else status)
        details = [f"未找到：{name}" for name in result.missing]
        details.extend(f"无效输入：{entry}" for entry in result.rejected)
        self.job.status.setToolTip("\n".join(details))

    def active_sample(self):
        row = self.results.currentRow()
        return self.result.matches[row] if self.result and 0 <= row < len(self.result.matches) else None

    def cancel_preview(self):
        if self.preview_future is not None:
            self.preview_future.cancel()
            self.preview_future = None
        self.preview_timer.stop()

    def show_preview(self, row, _column, previous_row, _previous_column):
        if row == previous_row:
            return
        self.cancel_preview()
        sample = self.active_sample()
        self.update_actions()
        self.annotation_text.clear()
        self.annotation_status.hide()
        if sample is None:
            self.file_info.clear()
            self.preview.reset("请选择样本")
            self.annotation_text.setPlaceholderText("选择样本后显示配套 TXT 或 JSON")
            return
        self.file_info.setText("\n".join((
            f"图片：{sample.image.path.as_posix() if sample.image else '—'}",
            f"标注：{sample.annotation.path.as_posix() if sample.annotation else '—'}",
        )))
        self.preview.reset("正在加载图片…" if sample.image else "缺少图片")
        self.annotation_text.setPlaceholderText("正在加载标注…" if sample.annotation else "缺少配套标注")
        self.preview_future = self.preview_loader.submit(load_sample_preview, self.result.source.root, sample)
        self.preview_timer.start()

    def finish_preview(self):
        if self.preview_future is None or not self.preview_future.done():
            return
        future, self.preview_future = self.preview_future, None
        self.preview_timer.stop()
        frame, image_status, annotation_text, annotation_status = future.result()
        if frame is not None:
            self.preview.show_rgb_frame(frame)
        else:
            self.preview.reset(image_status)
        self.annotation_text.setPlaceholderText(annotation_status)
        self.annotation_text.setPlainText(annotation_text)
        self.annotation_status.setText(annotation_status)
        self.annotation_status.setVisible(bool(annotation_text and annotation_status))

    def selection(self):
        if self.result is None:
            return ()
        return tuple(self.result.matches[row] for row in sorted(self.checked_rows))

    def update_actions(self):
        selected = self.selection()
        count = len(self.result.matches) if self.result else 0
        suspicious = sum(sample.relation == "疑似增强" for sample in selected)
        names = self.names.toPlainText()
        self.search_button.setEnabled(bool(self.source.input.text().strip() and names.strip()))
        self.remove_names_button.setEnabled(bool(names))
        self.clear_names_button.setEnabled(bool(names))
        checked_bulk = self.checked_rows & self.bulk_rows
        state = Qt.CheckState.Unchecked
        if checked_bulk:
            state = Qt.CheckState.Checked if checked_bulk == self.bulk_rows else Qt.CheckState.PartiallyChecked
        self.select_all.setCheckState(state)
        self.select_all.setEnabled(bool(self.bulk_rows))
        sample = self.active_sample()
        self.folder_button.setEnabled(sample is not None)
        self.open_annotation_button.setEnabled(sample is not None and sample.annotation is not None)
        self.export_button.setEnabled(bool(selected))
        self.recycle_button.setEnabled(bool(selected))
        summary = f"已选 {len(selected):,} / {count:,} 条"
        if suspicious:
            summary += f" · {suspicious:,} 条疑似增强"
        self.count.setText(summary)

    def position_select_all(self, *_signal):
        header = self.results.horizontalHeader()
        size = self.select_all.sizeHint()
        x = header.sectionViewportPosition(0) + (header.sectionSize(0) - size.width()) // 2
        y = (header.viewport().height() - size.height()) // 2
        self.select_all.setGeometry(x, y, size.width(), size.height())

    def row_checked(self, item):
        if item.column() != 0 or not item.flags() & Qt.ItemFlag.ItemIsEnabled:
            return
        if item.checkState() == Qt.CheckState.Checked:
            self.checked_rows.add(item.row())
        else:
            self.checked_rows.discard(item.row())
        self.update_actions()

    def toggle_all(self):
        if not self.bulk_rows:
            return
        rows = set() if self.bulk_rows <= self.checked_rows else self.checked_rows | self.bulk_rows
        with QSignalBlocker(self.results):
            for row in self.checked_rows ^ rows:
                self.results.item(row, 0).setCheckState(
                    Qt.CheckState.Checked if row in rows else Qt.CheckState.Unchecked
                )
        self.checked_rows = rows
        self.update_actions()

    def open_folder(self):
        sample = self.active_sample()
        if sample is not None:
            folder = self.result.source.root / sample.path.parent
            try:
                path = verify_file(self.result.source.root, sample.image or sample.annotation)
                if QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent))):
                    return
            except (OSError, ValueError):
                pass
            self.job.status.setText(f"无法打开目录：{folder}")

    def open_annotation(self):
        sample = self.active_sample()
        if sample and sample.annotation:
            try:
                path = verify_file(self.result.source.root, sample.annotation)
                if QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
                    return
            except (OSError, ValueError):
                pass
            self.job.status.setText("无法打开配套标注文件，请检查文件后重新查询。")

    def export_selection(self):
        selected = self.selection()
        if not any(not sample.issue for sample in selected):
            return
        destination = QFileDialog.getExistingDirectory(
            self.panel, "选择样本导出位置", str(self.result.source.root.parent)
        )
        if destination:
            self.job.start("正在校验和导出样本…", export_samples, self.export_finished,
                           self.result, selected, Path(destination), progress=self.job.progress.record,
                           workers=self.workers.value(), show_counts=True)

    def export_finished(self, result):
        summary = f"已导出 {result.completed:,} 条样本"
        if result.output is not None:
            summary += f"\n导出目录：{result.output}"
            if self.result.source.mode == YOLO and not result.has_config:
                summary += "\n样本文件已按原结构导出，未生成训练配置。"
        self.report_batch(summary, result.issues)

    def recycle_selection(self):
        selected = self.selection()
        eligible = tuple(sample for sample in selected if not sample.issue)
        if not eligible:
            return
        images = sum(sample.image is not None for sample in eligible)
        annotations = sum(sample.annotation is not None for sample in eligible)
        splits = "、".join(sorted({sample.split for sample in eligible if sample.split}))
        summary = f"将以下目录中的 {images:,} 张图片和 {annotations:,} 个标注移入回收站？\n{self.result.source.root}"
        if splits:
            summary += f"\n集合：{splits}"
        suspicious = sum(sample.relation == "疑似增强" for sample in eligible)
        if suspicious:
            summary += f"\n包含 {suspicious:,} 条根据命名推测的增强样本。"
        if len(selected) > len(eligible):
            summary += f"\n将跳过 {len(selected) - len(eligible):,} 条配对异常。"
        if self.result.source.mode == YOLO and (self.result.source.root / "result_manifest.json").is_file():
            summary += "\n移动文件后，已有导出清单会指向缺失文件，可能影响后续复用。"
        dialog = QMessageBox(QMessageBox.Icon.Question, "确认移入回收站", summary,
                             QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, self.panel)
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setDefaultButton(QMessageBox.StandardButton.No)
        dialog.setDetailedText("\n".join(item.path.as_posix() for sample in eligible for item in sample.files))
        if dialog.exec() == QMessageBox.StandardButton.Yes:
            self.job.start("正在校验和回收样本…", recycle_samples, self.recycle_finished,
                           self.result, selected, progress=self.job.progress.record,
                           workers=self.workers.value(), show_counts=True)

    def recycle_finished(self, result):
        request = self.result.request
        self.on_recycled(set(result.recycled))
        summary = f"已移入回收站 {len(result.recycled):,} 个文件"
        if result.cancelled:
            summary += " · 任务已取消"
        if result.recycled:
            self.show_results(None)
        summary = self.report_batch(summary, result.issues)
        if result.recycled:
            self.job.start("正在刷新查询结果…", find_samples, lambda found: self.search_finished(found, summary),
                           request, progress=self.job.progress.record, workers=self.workers.value(), show_counts=True)

    def report_batch(self, summary, issues):
        if issues:
            summary += f" · {len(issues):,} 条跳过或处理失败"
        self.job.status.setText(summary)
        if issues:
            dialog = QMessageBox(QMessageBox.Icon.Warning, "样本处理结果", summary, parent=self.panel)
            dialog.setTextFormat(Qt.TextFormat.PlainText)
            dialog.setDetailedText("\n".join(issues))
            dialog.exec()
        return summary

    def close(self):
        self.cancel_preview()
        self.preview_loader.shutdown(wait=False, cancel_futures=True)
        self.job.close()
