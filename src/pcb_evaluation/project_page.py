"""Project and dataset selection inside the PCB workbench."""

from html import escape
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QTextOption
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QFrame, QHBoxLayout, QInputDialog, QMessageBox, QSplitter, QTextEdit, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout, QWidget,
)

from .dataset_catalog import scan_labelme
from .progress import DEFAULT_DATA_WORKERS
from .project_manager import ProjectDirectory
from .qt_widgets import button, card, label
from .workbench_widgets import DatasetPicker, WorkbenchTask, choose_dataset


class ProjectDatasetsPage:
    def __init__(self, layout, catalog, tasks):
        self.catalog = catalog
        self.directory = ProjectDirectory()
        self.projects = {}
        self.scan_summaries = {}
        controls = QWidget()
        controls_layout = QVBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        actions = QHBoxLayout()
        actions.addWidget(button("新建项目", self.create_project, "primary"))
        self.add_button = button("添加数据集", self.add_dataset)
        self.add_button.setEnabled(False)
        actions.addWidget(self.add_button)
        self.remove_button = button("移除数据集", self.remove_dataset)
        self.remove_button.setEnabled(False)
        actions.addWidget(self.remove_button)
        self.refresh_button = button("刷新项目", self.refresh_selected)
        self.refresh_button.setToolTip("重新读取项目登记，并重新扫描选中的数据集。")
        actions.addWidget(self.refresh_button)
        actions.addStretch()
        controls_layout.addLayout(actions)

        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setChildrenCollapsible(False)
        self.tree = QTreeWidget()
        self.tree.setObjectName("projectDatasetsTree")
        self.tree.setAccessibleName("项目与数据集")
        self.tree.setHeaderLabel("项目 / 数据集")
        self.tree.setIndentation(22)
        self.tree.setMinimumHeight(125)
        self.tree.setAlternatingRowColors(True)
        self.tree.currentItemChanged.connect(self.selection_changed)
        splitter.addWidget(self.tree)

        details, detail_layout = card()
        details.setMinimumHeight(205)
        detail_layout.setContentsMargins(18, 12, 18, 12)
        detail_layout.setSpacing(6)
        detail_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.detail_name = label("", "projectDetailsTitle", wrap=True)
        self.detail_context = label("", "muted", wrap=True)
        detail_layout.addWidget(self.detail_name)
        detail_layout.addWidget(self.detail_context)
        self.detail_paths = QTextEdit()
        self.detail_paths.setObjectName("projectDatasetPaths")
        self.detail_paths.setAccessibleName("数据集路径")
        self.detail_paths.setReadOnly(True)
        self.detail_paths.setFrameShape(QFrame.Shape.NoFrame)
        self.detail_paths.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        self.detail_paths.document().setDocumentMargin(0)
        detail_layout.addWidget(self.detail_paths, 1)
        splitter.addWidget(details)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([385, 200])
        controls_layout.addWidget(splitter, 1)
        layout.addWidget(controls, 1)

        self.job = WorkbenchTask(layout, "项目数据集扫描", tasks, controls=controls)
        self.status = self.job.status
        self.show_details()

    def refresh(self, *, selection=None):
        current = self.tree.currentItem()
        if selection is None and current is not None:
            selection = current.data(0, Qt.ItemDataRole.UserRole)
        try:
            self.projects = {project.id: project for project in self.directory.list()}
        except (OSError, KeyError, TypeError, ValueError) as error:
            self.status.setText(f"无法读取项目：{error}")
            return False

        selected = None
        datasets = []
        with QSignalBlocker(self.tree):
            self.tree.clear()
            for project in self.projects.values():
                project_item = QTreeWidgetItem(self.tree, [project.name])
                font = self.tree.font()
                font.setBold(True)
                project_item.setFont(0, font)
                project_key = (project.id, None)
                project_item.setData(0, Qt.ItemDataRole.UserRole, project_key)
                if selection == project_key:
                    selected = project_item
                for dataset in project.datasets:
                    if dataset.data_format.casefold() != "labelme":
                        continue
                    item = QTreeWidgetItem(project_item, [dataset.name])
                    key = (project.id, dataset.id)
                    item.setData(0, Qt.ItemDataRole.UserRole, key)
                    item.setToolTip(0, dataset.root_path)
                    if selection == key:
                        selected = item
                    try:
                        datasets.append(self.directory.workbench_dataset(dataset))
                    except (OSError, ValueError):
                        continue
                project_item.setExpanded(True)
            if selected is None and self.tree.topLevelItemCount():
                selected = self.tree.topLevelItem(0)
            self.tree.setCurrentItem(selected)
        self.catalog.set_project_datasets(datasets)
        self.selection_changed(selected)
        if self.job.pending is None:
            if self.projects:
                self.status.setText("在各处理页面的「数据来源」中选择已登记的数据集。")
            else:
                self.status.setText("暂无项目，可新建项目后添加数据集。")
        return True

    def refresh_selected(self):
        if self.job.pending is not None or not self.refresh():
            return
        item = self.tree.currentItem()
        if item is None:
            return
        project_id, dataset_id = item.data(0, Qt.ItemDataRole.UserRole)
        if dataset_id is None:
            return
        source = self.projects[project_id].find_dataset(dataset_id)
        try:
            dataset = self.directory.workbench_dataset(source)
        except (OSError, ValueError) as error:
            self.status.setText(f"无法扫描「{source.name}」：{error}")
            return
        self.job.start(f"正在重新扫描「{dataset.name}」…", scan_labelme,
                       lambda result: self.scan_finished(project_id, dataset_id, dataset, result), dataset,
                       progress=self.job.progress.record, workers=DEFAULT_DATA_WORKERS, show_counts=True)

    def scan_finished(self, project_id, dataset_id, dataset, result):
        self.scan_summaries[project_id, dataset_id] = (
            f"{len(result.samples):,} 张图片 · {result.annotations:,} 个 JSON · {len(result.issues):,} 条配对异常"
        )
        self.show_details(self.tree.currentItem())
        self.catalog.dataset_scanned.emit(dataset, result)
        self.job.progress.hide()
        self.status.setText(f"已重新扫描「{dataset.name}」。")

    def show_details(self, item=None):
        self.detail_paths.hide()
        if item is None:
            self.detail_name.setText("项目与数据集")
            self.detail_context.setText("选择项目或数据集查看详情。")
            return
        project_id, dataset_id = item.data(0, Qt.ItemDataRole.UserRole)
        project = self.projects[project_id]
        if dataset_id is None:
            self.detail_name.setText(project.name)
            self.detail_context.setText(f"{item.childCount()} 个 LabelMe 数据集")
            return
        source = project.find_dataset(dataset_id)
        self.detail_name.setText(source.name)
        summary = self.scan_summaries.get((project_id, dataset_id))
        self.detail_context.setText(f"{project.name}　｜　{summary}" if summary else project.name)
        root = Path(source.root_path)
        paths = (("数据集根目录", root), ("图片目录", root / source.image_directory),
                 ("标注目录", root / source.annotation_directory))
        rows = "".join(f'<tr><td width="105"><b>{title}</b></td><td>{escape(str(path))}</td></tr>'
                       for title, path in paths)
        self.detail_paths.setHtml(f'<table width="100%" cellspacing="0" cellpadding="2">{rows}</table>')
        self.detail_paths.show()

    def selection_changed(self, current, _previous=None):
        self.add_button.setEnabled(current is not None)
        self.remove_button.setEnabled(current is not None and current.parent() is not None)
        self.show_details(current)

    def remove_dataset(self):
        item = self.tree.currentItem()
        if item is None or item.parent() is None or self.job.pending is not None:
            return
        project_id, dataset_id = item.data(0, Qt.ItemDataRole.UserRole)
        buttons = QMessageBox.StandardButton
        answer = QMessageBox.question(self.tree, "移除项目数据集",
                                      f"从项目中移除「{item.text(0)}」？原图片和标注文件会保留。",
                                      buttons.Yes | buttons.No, buttons.No)
        if answer != buttons.Yes:
            return
        try:
            result = self.directory.remove_dataset(project_id, dataset_id)
        except (OSError, KeyError, ValueError) as error:
            self.status.setText(f"无法移除数据集：{error}")
            return
        self.scan_summaries.pop((project_id, dataset_id), None)
        if self.refresh(selection=(project_id, None)):
            message = f"已从项目移除「{result.dataset.name}」。"
            if result.cache_cleanup_warning:
                message += f"\n{result.cache_cleanup_warning}"
            self.status.setText(message)

    def create_project(self):
        name, accepted = QInputDialog.getText(self.tree, "新建项目", "项目名称")
        if accepted:
            try:
                project = self.directory.create(name)
            except (OSError, ValueError) as error:
                self.status.setText(f"无法创建项目：{error}")
                return
            self.refresh(selection=(project.id, None))

    def add_dataset(self):
        current = self.tree.currentItem()
        if current is None:
            return
        project_id, _ = current.data(0, Qt.ItemDataRole.UserRole)
        try:
            dataset = self.choose_member()
            if dataset is None:
                return
            member = self.directory.add_dataset(project_id, dataset)
        except (OSError, KeyError, ValueError) as error:
            self.status.setText(f"无法添加数据集：{error}")
            return
        self.refresh(selection=(project_id, member.id))

    def choose_member(self):
        dialog = QDialog(self.tree)
        dialog.setWindowTitle("向项目添加数据集")
        dialog.setMinimumWidth(440)
        layout = QVBoxLayout(dialog)
        picker = DatasetPicker(self.catalog)
        layout.addWidget(picker)
        actions = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        layout.addWidget(actions)
        confirm = actions.button(QDialogButtonBox.StandardButton.Ok)
        confirm.setText("添加所选数据集")
        confirm.setEnabled(False)
        picker.currentIndexChanged.connect(lambda index: confirm.setEnabled(index >= 0))
        actions.accepted.connect(dialog.accept)
        actions.rejected.connect(dialog.reject)
        dataset = None

        def browse():
            nonlocal dataset
            dataset = choose_dataset(dialog, title="登记新数据集目录")
            if dataset is not None:
                dialog.accept()

        actions.addButton("浏览新目录", QDialogButtonBox.ButtonRole.ActionRole).clicked.connect(browse)
        return (dataset or picker.selected_dataset()) if dialog.exec() else None

    def close(self):
        self.job.close()
