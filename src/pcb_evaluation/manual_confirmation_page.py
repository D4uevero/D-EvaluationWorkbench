"""Browse local images to collect OK samples or move rejected images."""

from bisect import bisect_left, bisect_right
from hashlib import file_digest
from itertools import count
from os.path import lexists
from pathlib import Path
from threading import Event

from PIL.Image import DecompressionBombError
from PySide6.QtCore import QFile, QSettings, QTimer, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QApplication, QGridLayout, QHBoxLayout, QLineEdit

from .file_io import file_version
from .grid import IMAGE_SUFFIXES
from .ok_samples import ensure_direct_path, image_directories
from .tasks import TaskExecutor, check_cancelled
from .preview import preview_frame
from .progress import data_worker_map, measured
from .qt_widgets import ImagePreview, PathField, WorkProgress, button, card, label
from .workbench_widgets import add_processing_threads


SESSION_KEY = "manual_confirmation/session"
COLLECTION_SESSION_KEY = "ok_samples/collection_session"


def name_order(name):
    return name.casefold(), name


def scan_confirmation_images(entered, target, cancel, progress, *, workers=1):
    source = Path(entered).expanduser().resolve(strict=True)
    if not source.is_dir():
        raise ValueError("请选择一个图片目录。")
    excluded = Path(target).expanduser().resolve() if target else None
    candidates = []
    for folder, names in image_directories(source, cancel, excluded):
        candidates.extend(folder / name for name in names if Path(name).suffix.lower() in IMAGE_SUFFIXES)
    images = []
    def inspect(path):
        check_cancelled(cancel)
        return path if not path.is_symlink() and path.is_file() else None

    with data_worker_map(workers, cancel=cancel) as process:
        for path in measured(process(inspect, candidates), progress, total=len(candidates)):
            if path is not None:
                images.append(path)
    images.sort(key=lambda path: name_order(path.relative_to(source).as_posix()))
    return source, images


def same_image_contents(first, second):
    if first.stat().st_size != second.stat().st_size:
        return False
    with first.open("rb") as source, second.open("rb") as target:
        return file_digest(source, "sha256").digest() == file_digest(target, "sha256").digest()


def transfer_image(image, destination, version, *, copy=False):
    if image.parent.samefile(destination):
        raise ValueError("原图目录和目标目录必须不同。")
    if image.is_symlink() or file_version(image) != version:
        raise ValueError("原图已发生变化，请重新加载图片。")

    # QFile copies and moves across drives without replacing an existing file.
    source = QFile(image.as_posix())
    transfer = source.copy if copy else source.rename
    for number in count(1):
        name = image.name if number == 1 else f"{image.stem}_{number}{image.suffix}"
        target = destination / name
        if lexists(target):
            if copy and not target.is_symlink() and target.is_file() and same_image_contents(image, target):
                if file_version(image) != version:
                    raise ValueError("原图已发生变化，请重新加载图片。")
                return target, False
            continue
        if transfer(target.as_posix()):
            return target, True
        if not lexists(target):
            raise OSError(source.errorString())


class ManualConfirmationPage:
    def __init__(self, layout, *, collect=False, tasks=None):
        self.collect = collect
        self.session_key = COLLECTION_SESSION_KEY if collect else SESSION_KEY
        self.images = []
        self.index = 0
        self.preview_version = None
        self.loaded_source = None
        self.activated = False
        self.cancel = Event()
        self.executor = TaskExecutor("OK 样本图片扫描", tasks, cancel=self.cancel.set,
                                     thread_name_prefix="ok-image-list")
        self.pending_scan = None
        self.settings = QSettings("PCB", "Model Evaluation")
        session = self.settings.value(self.session_key, {})
        self.session = session if isinstance(session, dict) else {}

        folders, folder_layout = card()
        inputs = QHBoxLayout()
        source_name = "原图目录" if collect else "OK 样本目录"
        self.source = PathField(source_name, "选择要逐张查看的图片目录")
        destination_name = "OK 样本目录" if collect else "非 OK 样本目录"
        destination_hint = "图片会直接复制到此目录" if collect else "选择确认后存放图片的目录"
        self.destination = PathField(destination_name, destination_hint)
        self.load_button = button("加载图片", self.load_images)
        inputs.addWidget(self.source, 1)
        inputs.addWidget(self.destination, 1)
        folder_layout.addLayout(inputs)

        scan_row = QGridLayout()
        scan_row.setColumnStretch(0, 1)
        self.progress = WorkProgress("图片扫描进度")
        scan_row.addWidget(self.progress, 0, 0)
        scan_actions = QHBoxLayout()
        key = "okCollection/scanThreads" if collect else "okConfirmation/scanThreads"
        self.workers = add_processing_threads(scan_actions, key, caption="扫描线程", settings=self.settings)
        scan_actions.addWidget(self.load_button)
        scan_row.addLayout(scan_actions, 0, 1)
        folder_layout.addLayout(scan_row)
        layout.addWidget(folders)

        panel, panel_layout = card()
        heading = QHBoxLayout()
        self.filename = label("", "cardTitle", wrap=True)
        self.position = label("", "muted")
        heading.addWidget(self.filename, 1)
        heading.addWidget(self.position)
        panel_layout.addLayout(heading)
        self.preview = ImagePreview()
        self.preview.setAccessibleName("待确认图片预览")
        panel_layout.addWidget(self.preview, 1)
        actions = QHBoxLayout()
        self.previous = button("上一张（A）", lambda: self.step(-1))
        self.restart = button("从头开始", lambda: self.step(-self.index))
        self.keep = button("下一张（D）" if collect else "保留并继续（D）", lambda: self.step(1))
        action = "加入 OK 样本（Q）" if collect else "不符合，移走（E）"
        self.confirm = button(action, self.confirm_image, "primary")
        actions.addWidget(self.previous)
        actions.addWidget(self.restart)
        actions.addStretch()
        actions.addWidget(self.keep)
        actions.addWidget(self.confirm)
        panel_layout.addLayout(actions)
        self.notice = label("", "muted", wrap=True)
        self.notice.setMinimumHeight(self.notice.fontMetrics().height())
        panel_layout.addWidget(self.notice)
        layout.addWidget(panel, 1)

        for key, control in (("A", self.previous), ("D", self.keep), ("Q" if collect else "E", self.confirm)):
            shortcut = QShortcut(QKeySequence(key), control)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(lambda action=control: self.use_shortcut(action))

        self.source.input.textChanged.connect(self.reset_source)
        self.source.input.returnPressed.connect(self.load_images)
        if collect:
            self.source.path_selected.connect(self.load_images)
        self.destination.input.textChanged.connect(self.destination_changed)
        self.timer = QTimer(layout.parentWidget(), interval=100)
        self.timer.timeout.connect(self.finish_scan)
        self.reset_source()

    def activate(self):
        if self.activated:
            return
        self.activated = True
        if self.session.get("source"):
            self.source.input.setText(self.session["source"])
            self.destination.input.setText(self.session.get("destination", ""))
            self.load_images()

    def use_shortcut(self, action):
        if action.isVisible() and not isinstance(QApplication.focusWidget(), QLineEdit):
            action.click()

    def reset_source(self):
        self.loaded_source = None
        self.images = []
        self.index = 0
        self.load_button.setEnabled(bool(self.source.input.text().strip()))
        self.progress.hide()
        self.notice.clear()
        hint = "浏览选择原图目录，或输入路径后点击加载图片" if self.collect else "选择图片目录后，点击加载图片"
        self.show_current(hint)

    def load_images(self):
        if self.pending_scan is not None:
            return
        self.reset_source()
        entered = self.source.input.text().strip()
        if not entered:
            return
        self.source.setEnabled(False)
        self.destination.setEnabled(False)
        self.workers.setEnabled(False)
        self.load_button.setEnabled(False)
        self.progress.begin()
        self.preview.reset("正在扫描图片…")
        self.pending_scan = self.executor.submit(scan_confirmation_images, entered, self.destination.input.text().strip(),
                                                 self.cancel, workers=self.workers.value(), progress=self.progress.record)
        self.timer.start()

    def finish_scan(self):
        if not self.pending_scan.done():
            self.progress.refresh()
            return
        future, self.pending_scan = self.pending_scan, None
        self.timer.stop()
        self.source.setEnabled(True)
        self.destination.setEnabled(True)
        self.workers.setEnabled(True)
        self.load_button.setEnabled(True)
        try:
            source, self.images = future.result()
        except (OSError, ValueError, RuntimeError) as error:
            self.progress.hide()
            self.preview.reset("无法加载图片")
            self.notice.setText(f"无法加载原图目录：{error}")
            return
        self.loaded_source = source
        saved = self.session if source == Path(self.session.get("source", "")) else {}
        anchor = saved.get("image", "")
        after = saved.get("after", False)
        if anchor:
            find = bisect_right if after else bisect_left
            self.index = find(self.images, name_order(anchor), key=lambda path: name_order(self.relative_name(path)))
        self.show_current("已到列表末尾" if self.images else "目录里没有可确认的图片")
        self.save_position(anchor, after=after)
        self.progress.complete()
        if self.images and self.preview.isVisible():
            self.preview.setFocus()

    def save_position(self, anchor="", *, after=False):
        if self.loaded_source is None:
            return
        if self.index < len(self.images):
            anchor = self.relative_name(self.images[self.index])
            after = False
        self.session = {"source": str(self.loaded_source), "destination": self.destination.input.text().strip(),
                        "image": anchor, "after": after}
        self.settings.setValue(self.session_key, self.session)

    def relative_name(self, image):
        return image.relative_to(self.loaded_source).as_posix()

    def destination_changed(self):
        self.update_confirm_button()
        if self.loaded_source is not None:
            self.session["destination"] = self.destination.input.text().strip()
            self.settings.setValue(self.session_key, self.session)

    def step(self, offset):
        anchor = (self.relative_name(self.images[self.index]) if self.index < len(self.images)
                  else self.session.get("image", ""))
        self.index = min(max(0, self.index + offset), len(self.images))
        self.notice.clear()
        self.show_current()
        self.save_position(anchor, after=True)

    def remove_deleted_images(self, deleted):
        if not deleted.intersection(self.images):
            return
        self.index -= sum(path in deleted for path in self.images[:self.index])
        self.images = [path for path in self.images if path not in deleted]
        self.notice.clear()
        self.show_current("已到列表末尾" if self.images else "原图目录里已没有待显示的图片")
        self.save_position(self.session.get("image", ""), after=self.session.get("after", False))

    def show_current(self, empty_message="已到列表末尾"):
        self.preview_version = None
        has_image = self.index < len(self.images)
        self.previous.setEnabled(self.index > 0)
        self.restart.setEnabled(bool(self.images) and self.index > 0)
        self.keep.setEnabled(has_image)
        if has_image:
            image = self.images[self.index]
            self.filename.setText(self.relative_name(image))
            self.position.setText(f"{self.index + 1} / {len(self.images)}")
            try:
                version = file_version(image)
                frame, _ = preview_frame(image, version, retry="请重新加载图片")
                self.preview.show_rgb_frame(frame)
                self.preview_version = version
            except (OSError, ValueError, DecompressionBombError) as error:
                self.preview.reset("无法预览这张图片")
                self.notice.setText(f"无法预览 {image.name}：{error}")
        else:
            self.filename.setText("图片预览")
            self.position.clear()
            self.preview.reset(empty_message)
        self.update_confirm_button()

    def update_confirm_button(self):
        self.confirm.setEnabled(self.preview_version is not None and bool(self.destination.input.text().strip()))

    def confirm_image(self):
        if not self.confirm.isEnabled():
            return
        image = self.images[self.index]
        relative = image.relative_to(self.loaded_source)
        operation = "加入" if self.collect else "移走"
        try:
            destination = Path(self.destination.input.text().strip()).expanduser().resolve(strict=True)
            if not destination.is_dir():
                raise ValueError("请选择一个目标目录。")
            if self.loaded_source.samefile(destination):
                raise ValueError("图片目录和目标目录必须不同。")
            if destination.is_relative_to(self.loaded_source) and image.is_relative_to(destination):
                raise ValueError("当前图片已在目标目录内，请重新加载图片。")
            ensure_direct_path(image.parent)
            output = destination if self.collect else destination / relative.parent
            ensure_direct_path(output)
            output.mkdir(parents=True, exist_ok=True)
            target, transferred = transfer_image(image, output, self.preview_version, copy=self.collect)
        except (OSError, ValueError, RuntimeError) as error:
            self.notice.setText(f"{operation}失败：{error}")
            return
        if self.collect:
            self.step(1)
        else:
            self.images.pop(self.index)
            self.show_current("已到列表末尾" if self.images else "图片目录里已没有待显示的图片")
            self.save_position(relative.as_posix(), after=True)
        status = f"已{operation}" if transferred else "已在 OK 样本目录"
        self.notice.setText(f"{status} {target.relative_to(destination).as_posix()}")

    def close(self):
        self.timer.stop()
        self.cancel.set()
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.settings.sync()
