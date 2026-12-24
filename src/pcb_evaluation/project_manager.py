"""Pick a registered LabelMe dataset for the PCB workbench."""

from pathlib import Path

from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QMessageBox

from .dataset_catalog import Dataset


def choose_project_dataset(parent) -> Dataset | None:
    from dataset_manager.infrastructure.paths import AppPaths
    from dataset_manager.infrastructure.storage.project_repository import JsonProjectRepository

    projects = []
    for project in JsonProjectRepository(AppPaths.discover().projects).list():
        datasets = [dataset for dataset in project.datasets if dataset.data_format.casefold() == "labelme"]
        if datasets:
            projects.append((project.name, datasets))
    if not projects:
        QMessageBox.information(parent, "从项目导入数据集", "项目中还没有登记 LabelMe 数据集。")
        return None

    dialog = QDialog(parent)
    dialog.setWindowTitle("从项目导入数据集")
    dialog.setMinimumWidth(420)
    form = QFormLayout(dialog)
    project_picker, dataset_picker = QComboBox(), QComboBox()
    path = QLabel()
    path.setWordWrap(True)
    form.addRow("项目", project_picker)
    form.addRow("数据集", dataset_picker)
    form.addRow("数据目录", path)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Open | QDialogButtonBox.StandardButton.Cancel)
    buttons.button(QDialogButtonBox.StandardButton.Open).setText("打开数据集")
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    form.addRow(buttons)

    def show_path():
        dataset = dataset_picker.currentData()
        path.setText(dataset.root_path if dataset is not None else "")

    def load_datasets(index):
        dataset_picker.clear()
        for dataset in projects[index][1]:
            dataset_picker.addItem(dataset.name, dataset)

    project_picker.addItems([name for name, _ in projects])
    project_picker.currentIndexChanged.connect(load_datasets)
    dataset_picker.currentIndexChanged.connect(show_path)
    load_datasets(project_picker.currentIndex())
    if dialog.exec() == QDialog.DialogCode.Accepted:
        return _workbench_dataset(dataset_picker.currentData())
    return None


def _workbench_dataset(source):
    if source.data_format.casefold() != "labelme":
        raise ValueError("PCB 工作台的数据集登记需要 LabelMe 格式。")
    root = Path(source.root_path).expanduser().resolve()
    dataset = Dataset.from_paths(root, source.name, source.image_directory, source.annotation_directory)
    dataset.directories()
    return dataset
