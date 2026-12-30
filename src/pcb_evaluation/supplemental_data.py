"""Persist PCB crops, directly loaded training images, and their rectangle annotations."""

from concurrent.futures import CancelledError
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from hashlib import file_digest, sha256
import os
from pathlib import Path
from shutil import copy2
import sqlite3
from tempfile import TemporaryDirectory

from PIL import Image

from .file_io import IMAGE_FORMATS, file_version, is_link, read_json, write_json
from .grid import IMAGE_SUFFIXES, grid_bounds
from .paths import available_grid_name, grid_group_stems, grid_tile_name
from .progress import data_worker_map, measured
from .tasks import check_cancelled
from .training_export import CLASS_IDS, YoloExportPlan, copy_image, yolo_text
from .training_split import OK_WITHOUT_JSON, SplitEntry
from .training_transforms import Rectangle, coarse_rectangles, parse_rectangles, save_processed_image
from .xanylabeling import annotation_document, paired_image, rectangle_shape


PENDING = "pending"
ANNOTATED = "annotated"
OK = "ok"
ERROR = "error"
DRAFT_FLAG = "pcb_supplemental_draft"
OK_FLAG = "pcb_supplemental_ok"
SOURCE_REVISION = "pcb_supplemental_image_revision"
DATA_ERRORS = (OSError, ValueError, sqlite3.Error, RecursionError, Image.DecompressionBombError)
BOARD_SCHEMA = "CREATE TABLE IF NOT EXISTS boards (image TEXT PRIMARY KEY, kind TEXT NOT NULL DEFAULT 'pending')"
CURRENT_DIRECT_SCHEMA = "CREATE TABLE IF NOT EXISTS current_direct_images (image TEXT PRIMARY KEY)"
DIRECT_SOURCE_SCHEMA = "CREATE TABLE IF NOT EXISTS direct_image_sources (image TEXT PRIMARY KEY, source TEXT NOT NULL, root TEXT)"
OK_IMAGE_SCHEMA = "CREATE TABLE IF NOT EXISTS confirmed_ok_images (image TEXT PRIMARY KEY)"
BOARD_LOCATION_SCHEMA = "CREATE TABLE IF NOT EXISTS board_locations (image TEXT PRIMARY KEY, original TEXT, crops TEXT)"
FLAT_CROP_SCHEMA = "CREATE TABLE IF NOT EXISTS flat_crops (image TEXT PRIMARY KEY)"
CROP_FOLDER = "裁片"
WINDOWS_MAX_PATH = 260


def path_key(path):
    return sha256(os.fsencode(os.path.normcase(path))).hexdigest()[:24]


def legacy_file_path(path):
    if os.name != "nt":
        return path
    name = str(path.absolute())
    if name.startswith("\\\\?\\"):
        return Path(name)
    if name.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + name[2:])
    return Path("\\\\?\\" + name)


def resolve_image_input(path):
    path = Path(path).expanduser().absolute()
    if os.name == "nt" and len(str(path)) >= WINDOWS_MAX_PATH:
        path = legacy_file_path(path)
    return path.resolve(strict=True)


def checked_label(value):
    value = value.strip()
    major, separator, detail = value.partition(";")
    major, detail = major.strip(), detail.strip()
    if major not in CLASS_IDS or (separator and not detail):
        raise ValueError("请选择板面、贯穿或焊面对应的大类，细类可填为“大类;细类”。")
    return f"{major};{detail}" if separator else major


@dataclass(frozen=True)
class Tile:
    board: Path | None
    image: Path
    status: str = PENDING
    count: int = 0
    error: str = ""
    labels: tuple[str, ...] = ()
    source: Path | None = None
    source_root: Path | None = None

    @property
    def annotation(self):
        return self.image.with_suffix(".json")


@dataclass(frozen=True)
class TileAnnotation:
    size: tuple[int, int]
    boxes: tuple[Rectangle, ...]
    status: str
    version: tuple[int, int] | None
    path: Path | None = None
    image_digest: str | None = None

    @property
    def labels(self):
        return tuple(sorted({box.label for box in self.boxes}))


@dataclass(frozen=True)
class SupplementalExportSample:
    kind: str
    group: Path
    entry: SplitEntry


@dataclass(frozen=True)
class AddedBoards:
    count: int
    saved: dict[Path, Path | None]
    failures: tuple[str, ...]
    cancelled: bool


def directory_images(source, excluded, cancel=None, *, progress=None):
    images = []
    walk_root = legacy_file_path(source)

    def report_walk_error(error):
        raise error

    for folder, subfolders, names in os.walk(walk_root, onerror=report_walk_error):
        check_cancelled(cancel)
        current = Path(folder)
        parent = source / current.relative_to(walk_root)
        subfolders[:] = sorted(name for name in subfolders
                               if parent / name != excluded and not is_link((current / name).lstat())
                               and not name.startswith((".pcb-yolo-", ".pcb-crop-", ".pcb-pick-"))
                               and not (name.startswith("YOLO_") and (current / name / "split_manifest.csv").is_file()))
        for name in sorted(names):
            check_cancelled(cancel)
            path = parent / name
            if path.suffix.lower() in IMAGE_SUFFIXES and not is_link((current / name).lstat()):
                images.append(path.relative_to(source))
        if progress is not None:
            progress(len(images), None)
    return tuple(images)


def scan_source(directory, storage, cancel=None, *, progress=None):
    if not directory:
        raise ValueError("请选择原图目录。")
    source = Path(directory).expanduser().resolve(strict=True)
    excluded = storage.resolve()
    if not source.is_dir() or source.is_relative_to(excluded):
        raise ValueError("请选择补充数据工作目录之外的原图目录。")
    images = directory_images(source, excluded, cancel, progress=progress)
    batch = SupplementalBatch(storage, source)
    return batch, images, batch.crop_queue(), batch.tiles(cancel)


class SupplementalBatch:
    def __init__(self, storage, source):
        storage = Path(storage).expanduser().resolve()
        self.source = Path(source).expanduser().resolve() if source is not None else None
        self.root = storage / (path_key(self.source) if self.source is not None else "standalone")
        if source is not None and not self.root.exists():
            legacy_root = storage / path_key(source)
            if legacy_root.is_dir():
                self.root = legacy_root
        self.crop_root = self.root / "tiles"
        self.direct_root = self.crop_root / "direct"
        self.database = self.root / "batch.sqlite3"

    def boards(self):
        if not self.database.is_file():
            return {}
        with closing(sqlite3.connect(self.database)) as connection:
            columns = {column[1] for column in connection.execute("PRAGMA table_info(boards)")}
            if not columns:
                return {}
            kind_column = "kind" if "kind" in columns else "'pending'"
            rows = connection.execute(f"SELECT image, {kind_column} FROM boards ORDER BY image")
            return {Path(image): kind for image, kind in rows}

    @contextmanager
    def write_batch(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(BOARD_SCHEMA)
            connection.execute(OK_IMAGE_SCHEMA)
            connection.execute(BOARD_LOCATION_SCHEMA)
            connection.execute(FLAT_CROP_SCHEMA)
            if not any(column[1] == "kind" for column in connection.execute("PRAGMA table_info(boards)")):
                connection.execute("ALTER TABLE boards ADD COLUMN kind TEXT NOT NULL DEFAULT 'pending'")
            yield connection

    def board_locations(self):
        if not self.database.is_file():
            return {}
        with closing(sqlite3.connect(self.database)) as connection:
            if not connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'board_locations'").fetchone():
                return {}
            return {Path(image): (Path(original), Path(crops))
                    for image, original, crops in connection.execute("SELECT image, original, crops FROM board_locations")}

    def add(self, images, *, kind=PENDING, destination=None, cancel=None, progress=None):
        return self.add_boards(images, kind=kind, destination=destination, cancel=cancel, progress=progress).count

    def add_boards(self, images, *, kind=PENDING, destination=None, cancel=None, progress=None, keep_partial=False):
        if kind not in (PENDING, OK):
            raise ValueError("请选择待标注或 OK 样本队列。")
        output = Path(destination).expanduser().resolve() if destination else None
        if output is not None and self.source is not None and output.is_relative_to(self.source):
            if not output.is_relative_to(self.root.parent.resolve()):
                raise ValueError("请将样本保存到待选样目录之外，避免再次扫描到副本。")
        crops = self.crop_output(output) if output is not None else None
        used = None
        scan_error = None
        count, saved, failures = 0, {}, []
        cancelled = False
        with self.write_batch() as connection:
            locations = self.board_locations()
            flat_crops = self.completed_flat_crops()
            try:
                for board in measured(tuple(images), progress):
                    check_cancelled(cancel)
                    if self.is_cropped(board, locations, flat_crops):
                        continue
                    previous = locations.get(board)
                    location = previous
                    reuse = previous is not None and previous[0].parent == output
                    if output is not None:
                        if reuse:
                            original = previous[0]
                        else:
                            if used is None and scan_error is None:
                                try:
                                    used = self.reserved_grid_stems(output, crops, locations)
                                except OSError as error:
                                    if not keep_partial:
                                        raise
                                    scan_error = error
                            if scan_error is not None:
                                failures.append(f"{board.as_posix()}：无法读取保存目录：{scan_error}")
                                continue
                            original = output / available_grid_name(Path(board.name), used)
                        location = (original, crops)

                    # Roll back this board on a copy failure without committing once per image.
                    if keep_partial:
                        connection.execute("SAVEPOINT add_board")
                    try:
                        result = connection.execute("""
                            INSERT INTO boards(image, kind) VALUES (?, ?)
                            ON CONFLICT(image) DO UPDATE SET kind = excluded.kind WHERE boards.kind != excluded.kind
                        """, (board.as_posix(), kind))
                        if location != previous:
                            connection.execute("INSERT OR REPLACE INTO board_locations VALUES (?, ?, ?)",
                                               (board.as_posix(), str(location[0]), str(location[1])))
                        if output is not None:
                            self.copy_selected_board(board, original, cancel, include_annotation=kind == PENDING,
                                                     reuse_existing=reuse)
                    except (CancelledError, *DATA_ERRORS) as error:
                        if not keep_partial:
                            raise
                        connection.execute("ROLLBACK TO add_board")
                        connection.execute("RELEASE add_board")
                        if isinstance(error, CancelledError):
                            raise
                        if output is not None and not reuse and legacy_file_path(original).is_file():
                            used.update(grid_group_stems(original))
                        failures.append(f"{board.as_posix()}：{error}")
                        continue

                    if keep_partial:
                        connection.execute("RELEASE add_board")
                    if output is not None:
                        locations[board] = location
                        if not reuse:
                            used.update(grid_group_stems(original))
                    count += int(bool(result.rowcount) or location != previous)
                    saved[board] = location[0] if location is not None else None
            except CancelledError:
                if not keep_partial:
                    raise
                cancelled = True
        return AddedBoards(count, saved, tuple(failures), cancelled)

    def reserved_grid_stems(self, output, crops, locations):
        used = {path.stem.casefold() for folder in {legacy_file_path(output), legacy_file_path(crops)}
                if folder.is_dir() for path in folder.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES | {".json"}}
        for original, directory in locations.values():
            if directory == crops or original.parent == output:
                used.update(grid_group_stems(original))
        return used

    @staticmethod
    def crop_output(directory):
        return directory if directory.name == CROP_FOLDER else directory / CROP_FOLDER

    @staticmethod
    def is_flat_crop(original, directory):
        return directory.name == CROP_FOLDER or original.parent == directory

    def copy_selected_board(self, board, original, cancel, *, include_annotation, reuse_existing):
        source = resolve_image_input(self.source / board)
        if not legacy_file_path(source).is_relative_to(legacy_file_path(self.source)):
            raise ValueError("原图指向导入目录以外的位置。")
        target = legacy_file_path(original)
        target.parent.mkdir(parents=True, exist_ok=True)
        copied = not target.is_file()
        if not copied:
            if not reuse_existing:
                raise FileExistsError(f"保存位置已有同名图片：{original}")
            with source.open("rb") as src, target.open("rb") as dst:
                if file_digest(src, "sha256").digest() != file_digest(dst, "sha256").digest():
                    raise ValueError(f"保存位置已有不同的同名图片：{original}")
        else:
            with TemporaryDirectory(prefix=".pcb-pick-", dir=target.parent) as temporary:
                staged = Path(temporary) / target.name
                copy_image(source, staged)
                check_cancelled(cancel)
                if os.name == "nt":
                    staged.rename(target)
                else:
                    os.link(staged, target)
        if include_annotation:
            try:
                self.copy_selected_annotation(source, target)
            except DATA_ERRORS:
                if copied:
                    target.unlink(missing_ok=True)
                raise

    @staticmethod
    def copy_selected_annotation(source, target):
        label_path = source.with_suffix(".json")
        target_label = target.with_suffix(".json")
        if label_path.is_file() and not target_label.exists():
            try:
                document = read_json(label_path)
            except (ValueError, RecursionError):
                return
            if isinstance(document, dict) and document.get("shapes") and paired_image(document, [source.name]):
                try:
                    document["imagePath"] = target.name
                    write_json(target_label, document, overwrite=False)
                except FileExistsError:
                    pass

    def crop_queue(self):
        locations = self.board_locations()
        flat_crops = self.completed_flat_crops()
        return {board: kind for board, kind in self.boards().items()
                if not self.is_cropped(board, locations, flat_crops)}

    def completed_flat_crops(self):
        if not self.database.is_file():
            return set()
        with closing(sqlite3.connect(self.database)) as connection:
            if not connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'flat_crops'").fetchone():
                return set()
            return {Path(row[0]) for row in connection.execute("SELECT image FROM flat_crops")}

    def is_cropped(self, board, locations, flat_crops):
        location = locations.get(board)
        if location is not None and self.is_flat_crop(*location):
            return board in flat_crops
        return legacy_file_path(self.board_directory(board, locations)).is_dir()

    def legacy_board_directory(self, board):
        folders = (f"d_{part}_" for part in board.parent.parts)
        return self.crop_root.joinpath(*folders, f"b_{board.stem}_{board.suffix[1:]}")

    def compact_board_directory(self, board):
        return self.crop_root / "boards" / path_key(board)

    def board_directory(self, board, locations=None):
        locations = self.board_locations() if locations is None else locations
        if board in locations:
            return locations[board][1]
        directory = self.compact_board_directory(board)
        if not directory.is_dir():
            previous = self.legacy_board_directory(board)
            if legacy_file_path(previous).is_dir():
                return previous
        return directory

    def board_tiles(self, board, directory, *, stored_original=None):
        flat = stored_original is not None and self.is_flat_crop(stored_original, directory)
        external = flat or not directory.is_relative_to(self.crop_root)
        folder = Path("boards") / path_key(board) if external else directory.relative_to(self.crop_root)
        name = Path(board.name) if external else Path(f"{board.stem[:48] if directory == self.compact_board_directory(board) else board.stem}.png")
        if flat:
            name = Path(stored_original.name)
        names = (grid_tile_name(name, row, column) for row in range(1, 3) for column in range(1, 4))
        return tuple(Tile(board, folder / name, source=directory / name if external else None,
                          source_root=directory if flat else None) for name in names)

    def recover_long_crops(self, board, previous_tiles, cancel):
        destination = self.compact_board_directory(board)
        new_tiles = self.board_tiles(board, destination)
        with self.write_batch(), TemporaryDirectory(prefix=".pcb-recover-", dir=self.root) as temporary:
            if destination.is_dir():
                return new_tiles
            staged = Path(temporary) / "tiles"
            staged.mkdir()
            for previous, new in zip(previous_tiles, new_tiles):
                check_cancelled(cancel)
                image = legacy_file_path(self.crop_root / previous.image)
                copy_image(image, staged / new.image.name)
                annotation = legacy_file_path(self.crop_root / previous.annotation)
                if annotation.is_file():
                    saved = staged / new.annotation.name
                    copy2(annotation, saved)
                    if previous.image.name != new.image.name:
                        try:
                            data = read_json(saved)
                        except (ValueError, RecursionError):
                            continue  # Keep the original JSON so its validation error can be shown.
                        if isinstance(data, dict) and paired_image(data, [previous.image.name]) is not None:
                            data["imagePath"] = new.image.name
                            write_json(saved, data)
            check_cancelled(cancel)
            destination.parent.mkdir(parents=True, exist_ok=True)
            staged.rename(destination)
        return new_tiles

    def crop_pending(self, cancel=None, *, kind=PENDING, progress=None, workers=1):
        failures = []
        completed = 0
        queue = [board for board, queued_kind in self.crop_queue().items() if queued_kind == kind]
        def crop(board):
            check_cancelled(cancel)
            try:
                return self.crop_board(board, kind, cancel), None
            except DATA_ERRORS as error:
                return False, f"{board.as_posix()}：{error}"

        with data_worker_map(workers, cancel=cancel) as process:
            for saved, error in measured(process(crop, queue), progress, total=len(queue)):
                completed += saved
                if error is not None:
                    failures.append(error)
        return completed, tuple(failures)

    def crop_board(self, board, kind, cancel):
        locations = self.board_locations()
        original = locations[board][0] if board in locations else self.source / board
        source = resolve_image_input(original)
        if board not in locations and not legacy_file_path(source).is_relative_to(legacy_file_path(self.source)):
            raise ValueError("原图指向导入目录以外的位置。")
        recorded = self.board_directory(board, locations)
        if self.is_cropped(board, locations, self.completed_flat_crops()):
            return False
        flat = board in locations
        destination = recorded
        if flat:
            if recorded.parent.name == CROP_FOLDER and not self.is_flat_crop(original, recorded):
                destination = recorded.parent
            else:
                destination = self.crop_output(recorded)
        final = legacy_file_path(destination)
        staging_parent = final if flat else final.parent
        staging_parent.mkdir(parents=True, exist_ok=True)
        version = file_version(source)
        tiles = self.board_tiles(board, destination, stored_original=original if flat else None)
        with TemporaryDirectory(prefix=".pcb-crop-", dir=staging_parent) as temporary:
            result = Path(temporary) / "tiles"
            result.mkdir()
            with Image.open(source, formats=IMAGE_FORMATS) as original:
                with original.convert("RGB") as image:
                    for tile, bounds in zip(tiles, grid_bounds(*image.size)):
                        check_cancelled(cancel)
                        with image.crop(bounds) as crop:
                            save_processed_image(crop, result / tile.image.name)
            if file_version(source) != version:
                raise ValueError("裁剪期间原图发生变化，请重试。")
            with self.write_batch() as connection:
                check_cancelled(cancel)
                current_locations = self.board_locations()
                if self.is_cropped(board, current_locations, self.completed_flat_crops()):
                    return False
                current = connection.execute("SELECT kind FROM boards WHERE image = ?", (board.as_posix(),)).fetchone()
                if current != (kind,):
                    raise ValueError("原图已改入其他队列，请从对应队列重新裁剪。")
                if current_locations.get(board) != locations.get(board) or self.board_directory(board, current_locations) != recorded:
                    raise ValueError("样本保存位置已变化，请重新裁剪。")
                if kind == OK:
                    connection.executemany("INSERT OR IGNORE INTO confirmed_ok_images VALUES (?)",
                                           ((tile.image.as_posix(),) for tile in tiles))
                if flat:
                    connection.execute("INSERT INTO flat_crops VALUES (?)", (board.as_posix(),))
                    connection.execute("UPDATE board_locations SET crops = ? WHERE image = ?",
                                       (str(destination), board.as_posix()))
                    self.publish_flat_crops(result, final, tiles)
                else:
                    result.rename(final)
        return True

    @staticmethod
    def publish_flat_crops(staging, destination, tiles):
        published = []
        try:
            for tile in tiles:
                target = destination / tile.image.name
                if target.exists() or target.with_suffix(".json").exists():
                    raise FileExistsError(f"保存位置已有同名裁片或标注：{target}")
                temporary = staging / target.name
                if os.name == "nt":
                    temporary.rename(target)
                else:
                    os.link(temporary, target)
                published.append(target)
        except OSError:
            for path in published:
                path.unlink(missing_ok=True)
            raise

    def flatten_saved_crops(self, destination):
        root = Path(destination).resolve(strict=True)
        if not root.is_dir() or root.name != CROP_FOLDER:
            raise ValueError("请选择已有的裁片目录。")
        root = legacy_file_path(root)
        moved = []
        directories = []
        try:
            with self.write_batch() as connection:
                reserved = {path.name.casefold() for path in root.iterdir()}
                mappings = []
                for board, (original, directory) in self.board_locations().items():
                    folder = legacy_file_path(directory)
                    if not folder.is_dir() or legacy_file_path(folder.parent.resolve()) != root:
                        continue
                    if is_link(folder.lstat()) or legacy_file_path(folder.resolve(strict=True).parent) != root:
                        raise ValueError(f"裁片目录指向其他位置：{directory}")
                    names = {tile.image.name for tile in self.board_tiles(board, directory)}
                    allowed = names | {Path(name).with_suffix(".json").name for name in names}
                    files = tuple(folder.iterdir())
                    if not names.issubset({path.name for path in files}) or any(
                        path.name not in allowed or not path.is_file() or is_link(path.lstat()) for path in files
                    ):
                        raise ValueError(f"裁片不完整或含其他文件：{directory}")
                    for path in files:
                        if path.name.casefold() in reserved:
                            raise FileExistsError(f"裁片目录已有同名文件：{path.name}")
                        reserved.add(path.name.casefold())
                        mappings.append((path, root / path.name))
                    directories.append(folder)
                    connection.execute("INSERT OR IGNORE INTO flat_crops VALUES (?)", (board.as_posix(),))
                    connection.execute("UPDATE board_locations SET crops = ? WHERE image = ?",
                                       (str(Path(destination).resolve(strict=True)), board.as_posix()))
                if connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'direct_image_sources'").fetchone():
                    replacements = {before: after for before, after in mappings if before.suffix.lower() in IMAGE_SUFFIXES}
                    for key, source in connection.execute("SELECT image, source FROM direct_image_sources").fetchall():
                        if replacement := replacements.get(legacy_file_path(Path(source))):
                            connection.execute("UPDATE direct_image_sources SET source = ? WHERE image = ?",
                                               (str(Path(destination).resolve(strict=True) / replacement.name), key))
                for before, after in mappings:
                    if after.exists():
                        raise FileExistsError(after)
                    before.rename(after)
                    moved.append((before, after))
        except BaseException:
            for before, after in reversed(moved):
                after.rename(before)
            raise
        for directory in directories:
            directory.rmdir()
        return len(directories), len(moved)

    def import_directory(self, directory, cancel=None, *, progress=None, workers=1):
        source = resolve_image_input(directory)
        if not source.is_dir():
            raise ValueError("请选择包含图片的文件夹。")
        images = directory_images(source, self.root.parent.resolve(), cancel, progress=progress)
        check_cancelled(cancel)
        # Snapshot older batches before copying so cancelled imports cannot appear in their legacy file listing.
        with self.write_batch() as connection:
            self.ensure_direct_selection(connection)

        loaded, failures = {}, []
        selected = []
        locations = self.board_locations()
        flat_crops = self.completed_flat_crops()
        existing = {tile.source: tile.image for board, (original, directory) in locations.items()
                    if self.is_cropped(board, locations, flat_crops)
                    for tile in self.board_tiles(board, directory, stored_original=original)}
        def load(relative):
            check_cancelled(cancel)
            try:
                original = resolve_image_input(source / relative)
                if original in existing:
                    return existing[original], None, None
                return self.cache_direct_image(original, cancel), original, None
            except DATA_ERRORS as error:
                return None, None, f"{relative.as_posix()}：{error}"

        with data_worker_map(workers, cancel=cancel) as process:
            for image, original, error in measured(process(load, images), progress, total=len(images)):
                if error is not None:
                    failures.append(error)
                else:
                    selected.append(image)
                    if original is not None:
                        loaded[image] = original
        direct_root = self.direct_root.resolve()
        with self.write_batch() as connection:
            check_cancelled(cancel)
            connection.execute(DIRECT_SOURCE_SCHEMA)
            if not any(column[1] == "root" for column in connection.execute("PRAGMA table_info(direct_image_sources)")):
                connection.execute("ALTER TABLE direct_image_sources ADD COLUMN root TEXT")
            connection.execute("DELETE FROM current_direct_images")
            connection.executemany("INSERT INTO current_direct_images VALUES (?)",
                                   ((image.as_posix(),) for image in loaded))
            connection.executemany("INSERT OR REPLACE INTO direct_image_sources(image, source, root) VALUES (?, ?, ?)",
                                   ((image.as_posix(), str(original), str(source)) for image, original in loaded.items()
                                    if not original.is_relative_to(direct_root)))
        for image, original in loaded.items():
            check_cancelled(cancel)
            if not original.is_relative_to(direct_root):
                try:
                    self.sync_cached_annotation(Tile(None, image, source=original))
                except DATA_ERRORS as error:
                    failures.append(f"{original}：工作区标注同步失败：{error}")
        return tuple(dict.fromkeys(selected)), tuple(failures)

    def cache_direct_image(self, source, cancel):
        if source.suffix.lower() not in IMAGE_SUFFIXES or not source.is_file():
            raise ValueError("请选择支持的图片文件。")
        direct_root = self.direct_root.resolve()
        if source.is_relative_to(direct_root):
            relative = source.relative_to(direct_root)
            if len(relative.parts) == 2:
                return self.direct_root.relative_to(self.crop_root) / relative
        target = self.direct_root / path_key(source) / source.name
        version = file_version(source)
        if target.is_file():
            if file_version(target) == version:
                return target.relative_to(self.crop_root)
            with source.open("rb") as original, target.open("rb") as cached:
                digest = file_digest(original, "sha256").hexdigest()
                if file_digest(cached, "sha256").hexdigest() == digest:
                    return target.relative_to(self.crop_root)
            target = self.direct_root / path_key(f"{source}:{digest}") / source.name
            if target.is_file():
                return target.relative_to(self.crop_root)
        self.direct_root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".pcb-import-", dir=self.root) as temporary:
            staged = Path(temporary) / "image"
            staged.mkdir()
            copy = staged / source.name
            copy_image(source, copy)
            if file_version(source) != version:
                raise ValueError("加载期间图片发生变化，请重新加载文件夹。")
            with Image.open(copy, formats=IMAGE_FORMATS) as image:
                image.load()
            check_cancelled(cancel)
            try:
                staged.rename(target.parent)
            except OSError:
                if not target.is_file():
                    raise
        return target.relative_to(self.crop_root)

    def remove_direct_images(self, images):
        images = tuple(images)
        if not images:
            return
        direct = self.direct_root.relative_to(self.crop_root)
        if any(not image.is_relative_to(direct) or len(image.parts) != 3 or ".." in image.parts
               or image.suffix.lower() not in IMAGE_SUFFIXES for image in images):
            raise ValueError("请选择从文件夹加载的图片。")
        with self.write_batch() as connection:
            self.ensure_direct_selection(connection)
            connection.executemany("DELETE FROM current_direct_images WHERE image = ?",
                                   ((image.as_posix(),) for image in images))

    def ensure_direct_selection(self, connection):
        if connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'current_direct_images'").fetchone():
            return
        previous = self.direct_selection(connection)
        connection.execute(CURRENT_DIRECT_SCHEMA)
        connection.executemany("INSERT INTO current_direct_images VALUES (?)",
                               ((image.as_posix(),) for image in previous))

    def direct_selection(self, connection=None):
        tables = set()
        if connection is not None:
            tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if "current_direct_images" in tables:
            return tuple(Path(row[0]) for row in connection.execute("SELECT image FROM current_direct_images"))
        removed = set()
        if "removed_direct_images" in tables:
            removed = {Path(row[0]) for row in connection.execute("SELECT image FROM removed_direct_images")}
        return tuple(relative for path in self.direct_root.glob("*/*")
                     if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
                     and (relative := path.relative_to(self.crop_root)) not in removed)

    def tiles(self, cancel=None):
        result = []
        marked_ok = self.confirmed_ok_images()
        locations = self.board_locations()
        flat_crops = self.completed_flat_crops()
        for board in self.boards():
            check_cancelled(cancel)
            directory = self.board_directory(board, locations)
            if not self.is_cropped(board, locations, flat_crops):
                continue
            tiles = self.board_tiles(board, directory, stored_original=locations[board][0] if board in locations else None)
            if os.name == "nt" and directory == self.legacy_board_directory(board) and any(
                len(str((self.crop_root / tile.annotation).absolute())) >= WINDOWS_MAX_PATH for tile in tiles
            ):
                try:
                    tiles = self.recover_long_crops(board, tiles, cancel)
                except DATA_ERRORS as error:
                    result.extend(replace(tile, status=ERROR, error=f"恢复裁片路径失败：{error}") for tile in tiles)
                    continue
            result.extend(self.inspect(tile, marked_ok=marked_ok) for tile in tiles)
        if self.database.is_file():
            with closing(sqlite3.connect(self.database)) as connection:
                direct_paths = self.direct_selection(connection)
                if connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'direct_image_sources'").fetchone():
                    columns = {column[1] for column in connection.execute("PRAGMA table_info(direct_image_sources)")}
                    root = "root" if "root" in columns else "NULL"
                    sources = {Path(image): (Path(source), Path(folder) if folder else None)
                               for image, source, folder in connection.execute(
                                   f"SELECT image, source, {root} FROM direct_image_sources JOIN current_direct_images USING(image)")}
                else:
                    sources = {}
        else:
            direct_paths = self.direct_selection()
            sources = {}
        crop_sources = {tile.source for tile in result if tile.source is not None}
        for path in sorted(direct_paths, key=lambda path: (path.name.casefold(), path.parent.name)):
            check_cancelled(cancel)
            original, folder = sources.get(path, (None, None))
            if original in crop_sources:
                continue
            result.append(self.inspect(Tile(None, path, source=original, source_root=folder), marked_ok=marked_ok))
        return tuple(result)

    def confirmed_ok_images(self):
        if not self.database.is_file():
            return set()
        with closing(sqlite3.connect(self.database)) as connection:
            if not connection.execute("SELECT 1 FROM sqlite_master WHERE name = 'confirmed_ok_images'").fetchone():
                return set()
            return {Path(row[0]) for row in connection.execute("SELECT image FROM confirmed_ok_images")}

    def inspect(self, tile, *, marked_ok=None):
        try:
            annotation = self.read(tile, marked_ok=marked_ok)
        except DATA_ERRORS as error:
            return replace(tile, status=ERROR, count=0, error=str(error), labels=())
        return replace(tile, status=annotation.status, count=len(annotation.boxes), error="", labels=annotation.labels)

    def annotation_path(self, tile):
        return tile.source.with_suffix(".json") if tile.source is not None else self.crop_root / tile.annotation

    def image_path(self, tile):
        if tile.board is not None and tile.source is not None:
            return legacy_file_path(tile.source)
        return self.crop_root / tile.image

    def sync_cached_annotation(self, tile):
        cached = self.crop_root / tile.annotation
        target = legacy_file_path(self.annotation_path(tile))
        if not cached.is_file() or target.exists():
            return False
        annotation = self.read(replace(tile, source=None))
        if annotation.status != ANNOTATED:
            return False
        document = read_json(cached)
        if tuple(file_version(cached)) != annotation.version:
            raise ValueError("工作区标注已变化，请重新加载文件夹。")
        self.verify_direct_source(tile)
        document.setdefault("flags", {}).pop(DRAFT_FLAG, None)
        document[SOURCE_REVISION] = self.image_revision(tile)
        try:
            write_json(target, document, overwrite=False)
        except FileExistsError:
            return False
        return True

    def read(self, tile, *, marked_ok=None):
        if marked_ok is None:
            marked_ok = self.confirmed_ok_images()
        with Image.open(self.image_path(tile), formats=IMAGE_FORMATS) as image:
            size = image.size
        preferred = self.annotation_path(tile)
        path = legacy_file_path(preferred) if tile.source is not None else preferred
        if not path.exists():
            path = self.crop_root / tile.annotation
        try:
            version = tuple(file_version(path))
        except FileNotFoundError:
            return TileAnnotation(size, (), OK if tile.image in marked_ok else PENDING, None, path)
        raw = read_json(path)
        if not isinstance(raw, dict) or paired_image(raw, [tile.image.name]) is None:
            raise ValueError("JSON 标注无效或指向其他图片。")
        digest = None
        revision = raw.get(SOURCE_REVISION)
        if tile.source is not None and isinstance(revision, dict) and isinstance(revision.get("sha256"), str):
            digest = revision["sha256"]
            image = self.image_path(tile)
            if file_version(image) != revision.get("version"):
                with image.open("rb") as stream:
                    if file_digest(stream, "sha256").hexdigest() != digest:
                        return TileAnnotation(size, (), PENDING, version, path)
        flags = raw.get("flags", {})
        if not isinstance(flags, dict):
            raise ValueError("标注 flags 格式无效。")
        boxes = tuple(parse_rectangles(raw, size))
        for box in boxes:
            checked_label(box.label)
        yolo_text(coarse_rectangles(boxes), size)
        if tuple(file_version(path)) != version:
            raise ValueError("标注文件已修改，请刷新后重试。")
        if boxes:
            status = ANNOTATED
        elif tile.image in marked_ok or (flags.get(OK_FLAG) is True and not flags.get(DRAFT_FLAG)):
            status = OK
        else:
            status = PENDING
        return TileAnnotation(size, boxes, status, version, path, digest)

    def save(self, tile, annotation, boxes, status=None):
        if (status == ANNOTATED and not boxes) or (status == OK and boxes):
            raise ValueError("有缺陷框的图片记为已标注，无框图片可确认 OK。")
        if boxes:
            status = ANNOTATED
        elif status != OK:
            status = PENDING
        boxes = tuple(replace(box, label=checked_label(box.label)) for box in boxes)
        yolo_text(coarse_rectangles(boxes), annotation.size)
        preferred = self.annotation_path(tile)
        path = legacy_file_path(preferred) if tile.source is not None else preferred
        with self.write_batch() as connection:
            current = self.read(tile)
            if current.path != annotation.path or current.version != annotation.version:
                raise ValueError("标注文件已更新，请刷新后重新编辑。")
            if tile.source is not None:
                self.verify_direct_source(tile)
            cache = self.crop_root / tile.annotation
            if not boxes:
                if status == OK:
                    connection.execute("INSERT OR IGNORE INTO confirmed_ok_images VALUES (?)", (tile.image.as_posix(),))
                else:
                    connection.execute("DELETE FROM confirmed_ok_images WHERE image = ?", (tile.image.as_posix(),))
                if tile.source is not None and cache != path:
                    cache.unlink(missing_ok=True)
                path.unlink(missing_ok=True)
                return TileAnnotation(annotation.size, (), status, None, cache)
            connection.execute("DELETE FROM confirmed_ok_images WHERE image = ?", (tile.image.as_posix(),))
            shapes = [rectangle_shape(box.label, (box.left, box.top, box.right, box.bottom)) for box in boxes]
            document = annotation_document(tile.image.name, annotation.size, shapes)
            digest = current.image_digest
            if tile.source is not None:
                revision = self.image_revision(tile, digest)
                document[SOURCE_REVISION] = revision
                digest = revision["sha256"]
            write_json(path, document, overwrite=current.path == path and current.version is not None)
            return TileAnnotation(annotation.size, boxes, status, tuple(file_version(path)), path, digest)

    def image_revision(self, tile, digest=None):
        image = self.image_path(tile)
        if digest is None:
            with image.open("rb") as stream:
                digest = file_digest(stream, "sha256").hexdigest()
        return {"version": file_version(image), "sha256": digest}

    def verify_direct_source(self, tile):
        source, cached = legacy_file_path(tile.source), self.image_path(tile)
        if file_version(source) != file_version(cached):
            with source.open("rb") as original, cached.open("rb") as saved:
                if file_digest(original, "sha256").digest() != file_digest(saved, "sha256").digest():
                    raise ValueError("原图已变化，请重新加载文件夹后再处理。")

    def export_plan(self, *, include_ok=False, cancel=None):
        kinds = (ANNOTATED, OK) if include_ok else (ANNOTATED,)
        return YoloExportPlan(self.crop_root, tuple(sample.entry for sample in self.export_samples(kinds, cancel)),
                              allow_source_destination=True, flatten_output=True)

    def export_samples(self, kinds=(ANNOTATED, OK), cancel=None):
        samples = []
        original_groups = {original: self.source / board for board, (original, _) in self.board_locations().items()
                           if self.source is not None}
        for tile in self.tiles(cancel):
            check_cancelled(cancel)
            if tile.status not in kinds:
                continue
            annotation = self.read(tile)
            if annotation.status != tile.status:
                raise ValueError(f"{tile.image.as_posix()} 的标注已变化，请重试。")
            if tile.source is not None and (tile.status == OK or annotation.path == legacy_file_path(self.annotation_path(tile))):
                self.verify_direct_source(tile)
                root = tile.source_root or (tile.source.parent.parent if tile.board is not None else tile.source.parent)
                if not tile.source.is_relative_to(root):
                    root = tile.source.parent
                image = tile.source.relative_to(root)
                sidecar = OK_WITHOUT_JSON if tile.status == OK else image.with_suffix(".json").as_posix()
                entry = SplitEntry(image.as_posix(), sidecar, annotation.labels, source=root)
            else:
                sidecar = OK_WITHOUT_JSON if tile.status == OK else tile.annotation.as_posix()
                entry = SplitEntry(tile.image.as_posix(), sidecar, annotation.labels, source=self.crop_root)
            group = original_groups.get(tile.source, tile.source or self.crop_root / tile.image)
            if tile.board is not None and self.source is not None:
                group = self.source / tile.board
            samples.append(SupplementalExportSample(tile.status, group, entry))
        return tuple(samples)
