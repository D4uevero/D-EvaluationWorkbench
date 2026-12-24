"""Preview filename changes and let the user confirm their scope."""

from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QHBoxLayout, QInputDialog, QPlainTextEdit, QVBoxLayout

from .qt_widgets import button, fill_table, label, table


class PinyinRenameDialog(QDialog):
    def __init__(self, parent, preview):
        super().__init__(parent)
        self.preview = preview
        self.names = {}
        self.rows = []
        self.setWindowTitle("文件名转拼音")
        self.resize(900, 570)
        layout = QVBoxLayout(self)
        options = QHBoxLayout()
        scope_label = label("改名范围", "fieldLabel")
        options.addWidget(scope_label)
        self.scope = QComboBox()
        if preview.current:
            self.scope.addItem("当前图片", False)
        self.scope.addItem("整个数据集", True)
        scope_label.setBuddy(self.scope)
        options.addWidget(self.scope)
        self.edit_name = button("调整拼音…", self.edit_selected_name)
        options.addWidget(self.edit_name)
        options.addStretch()
        layout.addLayout(options)

        self.summary = label("", "muted", wrap=True)
        layout.addWidget(self.summary)
        self.files = table(("原图片（相对路径）", "新图片文件名", "状态"))
        layout.addWidget(self.files, 2)
        layout.addWidget(label("改名详情", "fieldLabel"))
        self.details = QPlainTextEdit(readOnly=True, placeholderText="选择一行查看 JSON 改名和 imagePath")
        self.details.setAccessibleName("改名详情")
        layout.addWidget(self.details, 1)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.confirm = buttons.addButton("确认改名", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setDefault(True)
        layout.addWidget(buttons)
        self.scope.currentIndexChanged.connect(self.refresh_rows)
        self.files.currentCellChanged.connect(lambda row, *_: self.show_row(row))
        self.refresh_rows()

    def refresh_rows(self):
        selected = max(0, self.files.currentRow())
        self.rows = self.preview.rows(self.scope.currentData(), self.names)
        ready = sum(row.image is not None for row in self.rows)
        if self.rows:
            self.summary.setText(f"待改名 {ready:,} 张 · 跳过 {len(self.rows) - ready:,} 张")
        else:
            self.summary.setText("所选范围内没有中文文件名。")
        fill_table(self.files, [
            (row.source.image.relative_to(self.preview.root), row.image.name if row.image else "",
             row.reason.splitlines()[0] if row.reason else "同步改名图片和 JSON" if row.annotation else "仅改名图片 · 缺少 JSON")
            for row in self.rows
        ])
        self.confirm.setEnabled(bool(ready))
        if self.rows:
            selected = min(selected, len(self.rows) - 1)
            self.files.setCurrentCell(selected, 0)
        self.show_row(selected)

    def show_row(self, index):
        self.edit_name.setEnabled(0 <= index < len(self.rows) and not self.rows[index].source.reason)
        if not 0 <= index < len(self.rows):
            self.details.clear()
            return
        row = self.rows[index]
        lines = [f"原图片：{row.source.image}"]
        if row.source.annotation:
            lines.append(f"原 JSON：{row.source.annotation}")
        if row.reason:
            lines.extend(("", row.reason))
        elif row.annotation:
            lines.extend((f"新图片：{row.image}", f"新 JSON：{row.annotation}", f"新 imagePath：{row.image_path}"))
        else:
            lines.extend((f"新图片：{row.image}", "当前图片缺少标注 JSON。"))
        self.details.setPlainText("\n".join(lines))

    def edit_selected_name(self):
        index = self.files.currentRow()
        if not 0 <= index < len(self.rows):
            return
        row = self.rows[index]
        current = self.names.get(row.source.image, row.source.stem)
        stem, accepted = QInputDialog.getText(self, "调整拼音", "新文件名（不含扩展名）", text=current)
        if accepted:
            self.names[row.source.image] = stem.strip()
            self.refresh_rows()


def show_pinyin_result(parent, results, log, log_error):
    renamed = [row for row in results if not row.reason]
    dialog = QDialog(parent)
    dialog.setWindowTitle("拼音改名结果")
    dialog.resize(820, 460)
    layout = QVBoxLayout(dialog)
    layout.addWidget(label(f"已改名 {len(renamed):,} 张 · 跳过 {len(results) - len(renamed):,} 张", "fieldLabel"))
    lines = []
    if log:
        lines.extend((f"改名记录：{log}", ""))
    elif log_error:
        lines.extend((f"改名记录保存失败：{log_error}", ""))
    for row in results:
        if row.reason:
            lines.append(f"{row.source.image}\n{row.reason}")
        else:
            lines.append(f"{row.source.image}\n→ {row.image}")
        lines.append("")
    details = QPlainTextEdit(readOnly=True)
    details.setAccessibleName("改名结果详情")
    details.setPlainText("\n".join(lines))
    layout.addWidget(details, 1)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    dialog.exec()
