"""Dataset selectors and cancellable tasks for workbench pages."""

from concurrent.futures import CancelledError
from pathlib import Path
from threading import Event

from PySide6.QtCore import QEvent, QObject, QSettings, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout, QLineEdit, QMessageBox, QSpinBox,
    QStyle, QStyleOptionComboBox, QVBoxLayout, QWidget,
)

from .dataset_catalog import Dataset
from .progress import DEFAULT_DATA_WORKERS, MAX_DATA_WORKERS
from .qt_widgets import PathField, WorkProgress, button, label
from .tasks import TaskExecutor


DATASET_SOURCE_HINT = "选择已登记数据集或导入数据目录"


def add_processing_threads(layout, key, *, caption="处理线程", settings=None, fallback_key=None):
    if settings is None:
        settings = QSettings("PCB", "Model Evaluation")
    threads = QSpinBox()
    threads.setAccessibleName(caption)
    threads.setRange(1, MAX_DATA_WORKERS)
    threads.setMaximumWidth(110)
    threads.setKeyboardTracking(False)
    default = settings.value(fallback_key, DEFAULT_DATA_WORKERS, type=int) if fallback_key else DEFAULT_DATA_WORKERS
    threads.setValue(settings.value(key, default, type=int))
    threads.valueChanged.connect(lambda value: settings.setValue(key, value))
    title = label(caption, "fieldLabel")
    title.setBuddy(threads)
    layout.addWidget(title)
    layout.addWidget(threads)
    return threads


def choose_dataset(parent, *, title="导入数据集"):
    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
    layout = QVBoxLayout(dialog)
    root = PathField("数据集根目录", "图片和标注目录的共同上级")
    images = PathField("图片子目录", "留空使用根目录")
    annotations = PathField("标注子目录", "留空使用根目录")
    name = QLineEdit(placeholderText="显示名称（可选）")
    for widget in (root, images, annotations, name):
        layout.addWidget(widget)
    actions = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    layout.addWidget(actions)
    dataset = None

    def accept():
        nonlocal dataset
        directory = root.input.text().strip()
        try:
            if not directory:
                raise ValueError("请选择数据集根目录。")
            dataset = Dataset.from_paths(directory, name.text(), images.input.text().strip(),
                                         annotations.input.text().strip())
            dataset.directories()
        except (OSError, ValueError) as error:
            QMessageBox.warning(dialog, "导入数据失败", str(error))
            return
        dialog.accept()

    actions.accepted.connect(accept)
    actions.rejected.connect(dialog.reject)
    return dataset if dialog.exec() else None


class CatalogController(QObject):
    changed = Signal()
    dataset_scanned = Signal(object, object)

    def __init__(self, catalog):
        super().__init__()
        self.catalog = catalog
        self.project_entries = {}

    @property
    def entries(self):
        return {**self.catalog.entries, **{key: item for key, item in self.project_entries.items()
                                          if key not in self.catalog.entries}}

    def set_project_datasets(self, datasets):
        entries = {dataset.key: dataset for dataset in datasets}
        if entries != self.project_entries:
            self.project_entries = entries
            self.changed.emit()

    def add(self, *datasets):
        if datasets:
            self.catalog.add(*datasets)
            self.changed.emit()

    def contains(self, dataset):
        return dataset is not None and (dataset.key in self.catalog.entries or dataset.key in self.project_entries)

    def remove(self, dataset):
        if self.catalog.remove(dataset):
            self.changed.emit()


class DatasetPicker(QComboBox):
    selection_removed = Signal(object)

    def __init__(self, controller, *, kinds=("labelme",), allow_directory=False):
        super().__init__()
        self.controller, self.kinds = controller, kinds
        self.import_button = None
        self.temporary_dataset = None
        self.setAccessibleName("数据来源")
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(16)
        self.currentIndexChanged.connect(self.update_display)
        if allow_directory:
            self.setEditable(True)
            self.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
            self.setCompleter(None)
            self.lineEdit().setPlaceholderText(DATASET_SOURCE_HINT)
            self.currentTextChanged.connect(self.update_display)
        else:
            self.setPlaceholderText(DATASET_SOURCE_HINT)
        controller.changed.connect(self.refresh)
        self.refresh()

    def refresh(self):
        current = self.selected_dataset()
        directory = self.currentText() if self.isEditable() and current is None else None
        with QSignalBlocker(self):
            self.clear()
            entries = self.controller.entries
            for dataset in entries.values():
                if dataset.kind in self.kinds:
                    self.addItem(dataset.name, dataset)
            temporary = self.temporary_dataset
            if temporary is not None and temporary.key not in entries and temporary.kind in self.kinds:
                self.addItem(f"{temporary.name}（临时）", temporary)
            if current:
                self.select(current)
            elif directory is not None:
                self.set_directory(directory)
            else:
                self.setCurrentIndex(-1)
        self.update_display()
        if current and self.currentData() is None:
            self.selection_removed.emit(current)
            self.currentIndexChanged.emit(self.currentIndex())

    def select(self, dataset):
        index = next((index for index in range(self.count())
                      if (item := self.itemData(index)) is not None and item.key == dataset.key), -1)
        self.setCurrentIndex(index)
        if self.isEditable():
            self.setEditText(self.itemText(index))

    def selected_dataset(self):
        if self.isEditable() and self.currentText() != self.itemText(self.currentIndex()):
            return None
        return self.currentData()

    def set_directory(self, directory):
        self.setCurrentIndex(-1)
        self.setEditText(str(directory))

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            option = QStyleOptionComboBox()
            self.initStyleOption(option)
            arrow = self.style().subControlRect(QStyle.ComplexControl.CC_ComboBox, option,
                                                QStyle.SubControl.SC_ComboBoxArrow, self)
            if not arrow.contains(event.position().toPoint()):
                self.setFocus(Qt.FocusReason.MouseFocusReason)
                event.accept()
                return
        super().mousePressEvent(event)

    def update_display(self, *_signal):
        dataset = self.selected_dataset()
        path = self.currentText() if self.isEditable() else ""
        self.setToolTip(dataset.root if dataset else path or DATASET_SOURCE_HINT)
        if not self.isEditable():
            empty = dataset is None
            if self.property("datasetSourceEmpty") != empty:
                self.setProperty("datasetSourceEmpty", empty)
                self.style().unpolish(self)
                self.style().polish(self)
                self.update()

    def add_to_source_row(self, layout):
        caption = label("数据来源", "fieldLabel")
        caption.setBuddy(self)
        layout.addWidget(caption)
        layout.addWidget(self, 1)

    def with_import(self, *, from_directory=None, on_import=None, register=True):
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        self.add_to_source_row(layout)

        def import_dataset():
            try:
                if from_directory is None:
                    dataset = choose_dataset(row)
                else:
                    directory = QFileDialog.getExistingDirectory(row, "选择要导入的数据集目录")
                    dataset = from_directory(directory) if directory else None
                if dataset is None:
                    return
                if register:
                    self.controller.add(dataset)
                else:
                    self.temporary_dataset = dataset
                    self.refresh()
                self.select(dataset)
            except (OSError, ValueError) as error:
                QMessageBox.warning(row, "导入数据失败", str(error))
                return
            if on_import is not None:
                on_import()

        self.import_button = button("导入数据…", import_dataset)
        if not register:
            self.import_button.setToolTip("导入临时数据，本页使用")
        layout.addWidget(self.import_button)
        return row

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.EnabledChange and getattr(self, "import_button", None) is not None:
            self.import_button.setEnabled(self.isEnabled())

    def bind(self, field, *, part=None):
        def dataset_path(dataset):
            return str(Path(dataset.root) / getattr(dataset, part)) if part else dataset.root

        def select_directory():
            dataset = self.currentData()
            if dataset is not None:
                field.input.setText(dataset_path(dataset))

        def changed(text):
            selected = self.currentData()
            if selected and text != dataset_path(selected):
                self.setCurrentIndex(-1)

        def clear_removed_path(dataset):
            if field.input.text() == dataset_path(dataset):
                field.input.clear()

        self.currentIndexChanged.connect(select_directory)
        self.selection_removed.connect(clear_removed_path)
        field.input.textChanged.connect(changed)
        return lambda: self.currentData() or field.input.text().strip()


class DatasetSourceField(QWidget):
    changed = Signal()

    def __init__(self, catalog, *, default_directory=""):
        super().__init__()
        self.dataset_picker = None
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        if catalog is None:
            field = PathField("数据来源", "选择包含图片和标注 JSON 的目录", inline=True)
            self.input = field.input
            self.input.setText(default_directory)
            self.input.textChanged.connect(self.changed)
            layout.addWidget(field, 1)
            return

        self.dataset_picker = DatasetPicker(catalog, allow_directory=True)
        self.input = self.dataset_picker.lineEdit()
        self.dataset_picker.currentTextChanged.connect(self.changed)
        self.dataset_picker.currentIndexChanged.connect(self.changed)
        controls = self.dataset_picker.with_import()
        self.browse_button = button("浏览目录…", self.browse)
        self.browse_button.setToolTip("直接选择要处理的数据目录")
        controls.layout().insertWidget(controls.layout().indexOf(self.dataset_picker.import_button), self.browse_button)
        layout.addWidget(controls, 1)

    def value(self):
        dataset = self.dataset_picker.selected_dataset() if self.dataset_picker is not None else None
        return dataset or self.input.text().strip()

    def browse(self):
        source = self.value()
        start = source.root if isinstance(source, Dataset) else source
        directory = QFileDialog.getExistingDirectory(self, "选择数据目录", start)
        if directory:
            self.dataset_picker.set_directory(directory)

    def show_directory(self, directory):
        if self.dataset_picker is None:
            self.input.setText(str(directory))
        else:
            dataset = self.dataset_picker.selected_dataset()
            if dataset is None or Path(dataset.root) != Path(directory):
                self.dataset_picker.set_directory(directory)


class WorkbenchTask:
    def __init__(self, layout, name, tasks, *, controls=None, status_actions=()):
        self.controls = controls
        self.cancel = Event()
        self.executor = TaskExecutor(name, tasks, cancel=self.cancel.set)
        self.pending = None
        self.finished = None
        self.progress = WorkProgress(name)
        layout.addWidget(self.progress)
        row = QHBoxLayout()
        self.status = label("", "muted", wrap=True)
        self.stop = button("取消任务", self.request_cancel)
        self.stop.hide()
        row.addWidget(self.status, 1)
        row.addWidget(self.stop)
        for action in status_actions:
            row.addWidget(action)
        layout.addLayout(row)
        self.timer = QTimer(layout.parentWidget(), interval=100)
        self.timer.timeout.connect(self.poll)

    def start(self, title, action, finished, *args, failed=None, lock_controls=True, show_counts=False, **options):
        if self.pending is not None:
            return
        self.cancel.clear()
        self.phase = title
        self.status.setText(title)
        self.progress.show_counts = show_counts
        self.progress.begin()
        self.stop.setEnabled(True)
        self.stop.show()
        self.locked_controls = self.controls if lock_controls else None
        if self.locked_controls is not None:
            self.locked_controls.setEnabled(False)
        self.finished = finished
        self.failed = failed
        self.pending = self.executor.submit(action, *args, cancel=self.cancel, **options)
        self.timer.start()

    def record_phase(self, phase):
        self.phase = phase
        self.progress.record(0, None)

    def request_cancel(self):
        self.cancel.set()
        self.stop.setEnabled(False)
        self.status.setText("正在取消任务，等待当前处理结束…")

    def poll(self):
        if not self.pending.done():
            self.progress.refresh()
            if not self.cancel.is_set():
                self.status.setText(self.phase)
            return
        pending, self.pending = self.pending, None
        self.timer.stop()
        self.stop.hide()
        if self.locked_controls is not None:
            self.locked_controls.setEnabled(True)
        try:
            result = pending.result()
            self.progress.complete()
            self.finished(result)
        except Exception as error:
            self.progress.hide()
            self.status.setText("任务已取消。" if isinstance(error, CancelledError) else f"任务失败：{error}")
            if self.failed:
                self.failed(error)

    def close(self):
        self.timer.stop()
        self.cancel.set()
        self.executor.shutdown(wait=False, cancel_futures=True)
