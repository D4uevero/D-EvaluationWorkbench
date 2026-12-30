"""Find training images without annotations and operate on selected samples."""

from collections import defaultdict
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from functools import partial
import os
from pathlib import Path
from random import Random
from shutil import copy2
from stat import S_ISREG
from tempfile import mkdtemp
from threading import Lock

from PIL import Image

from .dataset_splits import DATASET_SPLITS, DEFAULT_SPLIT_RATIOS, split_counts
from .file_io import is_link, read_json, write_json
from .grid import IMAGE_SUFFIXES
from .paths import allocate_image_name, augmented_image_name
from .progress import DEFAULT_DATA_WORKERS, MAX_DATA_WORKERS, data_worker_map, measured
from .tasks import check_cancelled
from .training_transforms import augment, augmentation_recipes, save_processed_image
from .xanylabeling import paired_image


LABEL_SUFFIXES = {".txt", ".json"}
DEFAULT_SCAN_WORKERS = DEFAULT_DATA_WORKERS
MAX_SCAN_WORKERS = MAX_DATA_WORKERS
SCAN_THREADS_KEY = "ok_samples/scan_threads"


@dataclass(frozen=True)
class SampleFile:
    path: Path
    version: tuple[int, int, int, int, int]


@dataclass(frozen=True)
class OkSample:
    image: SampleFile
    labels: tuple[SampleFile, ...]


@dataclass(frozen=True)
class SampleScan:
    images: Path
    labels: Path | None
    samples: tuple[OkSample, ...]
    total: int
    excluded: int


@dataclass(frozen=True)
class BatchResult:
    scan: SampleScan
    completed: set[Path]
    skipped: int
    errors: list[str]
    output: Path | None
    splits: dict[str, int] | None = None
    augmented: dict[str, int] | None = None


def selected_directory(entered):
    if not entered:
        raise ValueError("请选择图片目录和标签目录。")
    directory = Path(entered).expanduser().resolve(strict=True)
    if not directory.is_dir():
        raise ValueError(f"请选择目录：{directory}")
    return directory


def stamp(root, relative):
    path = root / relative
    metadata = path.lstat()
    if not S_ISREG(metadata.st_mode) or is_link(metadata):
        raise ValueError(f"无法处理链接或特殊文件：{path}")
    return SampleFile(relative, (
        metadata.st_dev, metadata.st_ino, metadata.st_size, metadata.st_mtime_ns, metadata.st_ctime_ns,
    ))


def ensure_direct_path(path):
    if path.resolve() != path:
        raise ValueError(f"目录指向其他位置：{path}")


def labels_by_stem(folder, suffixes):
    ensure_direct_path(folder)
    result = defaultdict(list)
    try:
        paths = sorted(folder.iterdir(), key=lambda path: (path.name.casefold(), path.name))
    except FileNotFoundError:
        return result
    for path in paths:
        if path.suffix.lower() in suffixes:
            result[path.stem.casefold()].append(path)
    return result


def empty_label(path, image_name):
    if path.suffix.lower() == ".txt":
        with path.open(encoding="utf-8-sig") as stream:
            return not any(line.strip() for line in stream)
    data = read_json(path)
    if (not isinstance(data, dict) or not isinstance(data.get("shapes"), list)
            or paired_image(data, [image_name]) is None):
        raise ValueError(f"JSON 标注无效或指向其他图片：{path}")
    return not data["shapes"]


def image_directories(root, cancel=None, excluded=None):
    def walk_error(error):
        raise error

    for directory, children, names in os.walk(root, onerror=walk_error):
        check_cancelled(cancel)
        folder = Path(directory)
        children[:] = sorted(child for child in children
                             if folder / child != excluded and not is_link((folder / child).lstat()))
        yield folder, names


def index_images(images, labels, cancel, progress, label_suffixes):
    candidates = []
    total = excluded = 0

    for folder, names in image_directories(images, cancel):
        relative = folder.relative_to(images)
        group = defaultdict(list)
        for name in sorted(names, key=lambda name: (name.casefold(), name)):
            stem, suffix = os.path.splitext(name)
            if suffix.lower() in IMAGE_SUFFIXES:
                group[stem.casefold()].append(name)
                total += 1
                if total % 256 == 0:
                    check_cancelled(cancel)
                    if progress is not None:
                        progress(total, None)
        if not group:
            continue
        if progress is not None:
            progress(total, None)
        sidecars = labels_by_stem(labels / relative, label_suffixes) if labels is not None else {}
        for stem, filenames in group.items():
            check_cancelled(cancel)
            matching = tuple(sidecars.get(stem, ()))
            if matching and len(filenames) > 1:
                excluded += len(filenames)
                continue
            candidates.extend((relative / name, matching) for name in filenames)
    return candidates, total, excluded


def inspect_images(images, labels, cancel, batch):
    samples = []
    excluded = 0
    for image, matching in batch:
        check_cancelled(cancel)
        try:
            snapshot = stamp(images, image)
            files = tuple(stamp(labels, path.relative_to(labels)) for path in matching)
            if all(empty_label(path, image.name) for path in matching):
                if any(stamp(labels, item.path) != item for item in files):
                    raise ValueError("标签在扫描时发生变化。")
                samples.append(OkSample(snapshot, files))
        except (OSError, ValueError, RecursionError):
            excluded += 1
    return samples, len(batch), excluded


def scan_ok_samples(image_directory, label_directory, cancel=None, *, workers=1, progress=None,
                    label_suffixes=LABEL_SUFFIXES):
    if not 1 <= workers <= MAX_SCAN_WORKERS:
        raise ValueError(f"扫描线程数必须在 1 到 {MAX_SCAN_WORKERS} 之间。")
    images = selected_directory(image_directory)
    labels = selected_directory(label_directory) if label_directory is not None else None
    check_cancelled(cancel)
    if progress is not None:
        progress(0, None)
    candidates, total, excluded = index_images(images, labels, cancel, progress, label_suffixes)
    checked = excluded
    if progress is not None:
        progress(checked, total)

    # Small batches spread flat datasets across workers and keep queued work bounded.
    batch_size = min(32, max(1, (len(candidates) + workers * 4 - 1) // (workers * 4)))
    window_size = batch_size * workers * 2
    inspect = partial(inspect_images, images, labels, cancel)
    samples = []
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ok-sample-scan") as pool:
        for offset in range(0, len(candidates), window_size):
            check_cancelled(cancel)
            end = min(offset + window_size, len(candidates))
            futures = [pool.submit(inspect, candidates[start:start + batch_size])
                       for start in range(offset, end, batch_size)]
            for future in as_completed(futures):
                _, count, invalid = future.result()
                checked += count
                excluded += invalid
                if progress is not None:
                    progress(checked, total)
            for future in futures:
                samples.extend(future.result()[0])
    return SampleScan(images, labels, tuple(samples), total, excluded)


def verify_sample(scan, sample):
    ensure_direct_path(scan.images / sample.image.path.parent)
    if stamp(scan.images, sample.image.path) != sample.image:
        raise ValueError("图片已发生变化，请重新扫描。")
    if scan.labels is None:
        return
    ensure_direct_path(scan.labels / sample.image.path.parent)
    files = tuple(stamp(scan.labels, item.path) for item in sample.labels)
    if files != sample.labels:
        raise ValueError("标签已发生变化，请重新扫描。")
    expected = {sample.image.path.with_suffix(suffix) for suffix in LABEL_SUFFIXES}
    for relative in expected - {item.path for item in files}:
        try:
            (scan.labels / relative).lstat()
        except FileNotFoundError:
            continue
        raise ValueError("图片或标签已发生变化，请重新扫描。")


def split_samples(selection, ratios):
    unique = {sample.image.path: sample for sample in selection}
    samples = sorted(unique.values(), key=lambda sample: sample.image.path.as_posix())
    Random(42).shuffle(samples)
    offset = 0
    for name, count in zip(DATASET_SPLITS, split_counts(len(samples), ratios)):
        for sample in samples[offset:offset + count]:
            yield sample, name
        offset += count


def export_sample(scan, sample, output, split=""):
    copies = []
    try:
        files = [(scan.labels, output / "labels" / split, item.path) for item in sample.labels]
        files.append((scan.images, output / "images" / split, sample.image.path))
        for origin, directory, relative in files:
            target = directory / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            copies.append(target)
            copy2(origin / relative, target)
    except OSError:
        for path in reversed(copies):
            path.unlink(missing_ok=True)
        raise


def export_augmented_sample(sample, output, split, recipes, cancel):
    image = sample.image.path
    images = output / "images" / split
    labels = output / "labels" / split
    copies = []
    count = 0
    try:
        with Image.open(images / image) as original:
            for name, operations, seed in recipes:
                check_cancelled(cancel)
                saved = images / name
                enhanced, _ = augment(original, (), operations, seed)
                try:
                    copies.append(saved)
                    save_processed_image(enhanced, saved)
                    width, height = enhanced.size
                finally:
                    if enhanced is not original:
                        enhanced.close()
                for item in sample.labels:
                    target = labels / name.with_suffix(item.path.suffix)
                    copies.append(target)
                    source = labels / item.path
                    if target.suffix.lower() == ".txt":
                        copy2(source, target)
                    else:
                        raw = read_json(source)
                        write_json(target, {**raw, "imagePath": name.name, "imageData": None,
                                            "imageWidth": width, "imageHeight": height, "shapes": []})
                count += 1
            check_cancelled(cancel)
    except (OSError, ValueError, RuntimeError, CancelledError, Image.DecompressionBombError):
        for path in reversed(copies):
            path.unlink(missing_ok=True)
        raise
    return count


def recycle_file(path):
    from PySide6.QtCore import QFile

    file = QFile(path.as_posix())
    if not file.moveToTrash():
        raise OSError(f"无法移入回收站，文件仍在原目录：{path}（{file.errorString()}）")


def export_directory(destination, images, labels):
    parent = selected_directory(destination)
    if parent.is_relative_to(images) or (labels is not None and parent.is_relative_to(labels)):
        raise ValueError("请选择图片目录和标签目录以外的导出位置。")
    return parent


def export_split_directory(images, labels, destination, ratios, cancel=None, *, workers=1, progress=None,
                           copying=None, augmentation=None, augment_splits=("train",)):
    split_counts(0, ratios)
    if augmentation is not None and (not augment_splits or any(split not in DATASET_SPLITS for split in augment_splits)):
        raise ValueError("请选择要增强的训练集、验证集或测试集。")
    images = selected_directory(images)
    labels = selected_directory(labels) if labels else None
    parent = export_directory(destination, images, labels)
    fresh = scan_ok_samples(images, labels, cancel, workers=workers, progress=progress)
    if (fresh.images, fresh.labels) != (images, labels):
        raise ValueError("图片或标签目录已发生变化，请重新扫描。")
    return process_verified_samples(fresh, fresh.samples, parent, cancel, ratios, copying=copying,
                                    augmentation=augmentation, augment_splits=augment_splits, workers=workers)


def process_samples(scan, selection, cancel=None, destination=None, *, workers=1, progress=None, split_ratios=None,
                    copying=None):
    if split_ratios is not None:
        if destination is None:
            raise ValueError("请选择划分后的导出位置。")
        split_counts(0, split_ratios)
    parent = export_directory(destination, scan.images, scan.labels) if destination is not None else None

    fresh = scan_ok_samples(scan.images, scan.labels, cancel, workers=workers, progress=progress)
    if (fresh.images, fresh.labels) != (scan.images, scan.labels):
        raise ValueError("图片或标签目录已发生变化，请重新扫描。")
    return process_verified_samples(fresh, selection, parent, cancel, split_ratios, copying=copying, workers=workers)


def process_verified_samples(fresh, selection, parent, cancel, split_ratios, *, copying=None, augmentation=None,
                             augment_splits=(), workers=1):
    current = {sample.image.path: sample for sample in fresh.samples}
    completed, errors, skipped = set(), [], 0
    eligible = []
    for sample in selection:
        check_cancelled(cancel)
        if current.get(sample.image.path) == sample:
            eligible.append(sample)
        else:
            skipped += 1

    splits = dict.fromkeys(DATASET_SPLITS, 0) if split_ratios is not None else None
    work = list(split_samples(eligible, split_ratios)) if splits is not None else [(sample, "") for sample in eligible]
    if parent is not None:
        return export_verified_samples(fresh, work, parent, cancel, skipped, splits, copying, augmentation,
                                       augment_splits, workers)

    for sample, _ in measured(work, copying, stride=1):
        check_cancelled(cancel)
        image = sample.image.path
        try:
            verify_sample(fresh, sample)
            recycle_file(fresh.images / image)
            completed.add(image)
            for item in sample.labels:
                try:
                    ensure_direct_path(fresh.labels / item.path.parent)
                    if stamp(fresh.labels, item.path) != item:
                        raise ValueError("标签已发生变化，已保留该标签。")
                    recycle_file(fresh.labels / item.path)
                except (OSError, ValueError) as error:
                    errors.append(f"{item.path.as_posix()}：{error}")
        except (OSError, ValueError, RuntimeError, Image.DecompressionBombError) as error:
            errors.append(f"{image.as_posix()}：{error}")

    remaining = tuple(item for item in fresh.samples if item.image.path not in completed)
    fresh = replace(fresh, samples=remaining, total=fresh.total - len(completed))
    return BatchResult(fresh, completed, skipped, errors, None, splits, None)


def export_verified_samples(fresh, work, parent, cancel, skipped, splits, copying, augmentation, augment_splits, workers):
    completed, errors = set(), []
    output = None
    output_lock = Lock()
    augmented = dict.fromkeys(DATASET_SPLITS, 0) if augmentation is not None else None
    used = {split: set() for split in augment_splits} if augmented is not None else {}
    paths = []
    for sample, split in work:
        paths.extend((split, kind, item.path)
                     for kind, files in (("images", (sample.image,)), ("labels", sample.labels)) for item in files)
        if split in used:
            used[split].add(sample.image.path.with_suffix("").as_posix().casefold())
    if len(set(paths)) != len(paths):
        workers = 1

    def copy(entry):
        nonlocal output
        sample, split = entry
        try:
            verify_sample(fresh, sample)
            with output_lock:
                check_cancelled(cancel)
                if output is None:
                    folder = Path(mkdtemp(prefix="OK样本-", dir=parent))
                    for directory in ("images", "labels"):
                        for name in (splits if splits is not None else ("",)):
                            (folder / directory / name).mkdir(parents=True, exist_ok=True)
                    output = folder
            export_sample(fresh, sample, output, split)
        except (OSError, ValueError, RuntimeError) as error:
            return sample, split, str(error)
        return sample, split, None

    def enhancements(copied):
        for sample, split, error in copied:
            recipes = []
            if error is None and split in used:
                image = sample.image.path
                for index, operations, seed in augmentation_recipes(augmentation, image.as_posix()):
                    name = allocate_image_name(augmented_image_name(image, index), used[split])
                    recipes.append((name, operations, seed))
            yield sample, split, error, recipes

    def augment_sample(entry):
        sample, split, copy_error, recipes = entry
        saved, error = 0, copy_error
        if recipes:
            try:
                saved = export_augmented_sample(sample, output, split, recipes, cancel)
            except (OSError, ValueError, RuntimeError, Image.DecompressionBombError) as failure:
                error = str(failure)
        return sample, split, copy_error is None, saved, error

    with data_worker_map(workers, cancel=cancel) as process:
        copied = process(copy, work)
        results = process(augment_sample, enhancements(copied)) if augmented is not None else (
            (sample, split, error is None, 0, error) for sample, split, error in copied
        )
        for sample, split, saved, enhanced, error in measured(results, copying, total=len(work), stride=1):
            if saved:
                completed.add(sample.image.path)
                if splits is not None:
                    splits[split] += 1
            if enhanced:
                augmented[split] += enhanced
            if error is not None:
                errors.append(f"{sample.image.path.as_posix()}：{error}")

    return BatchResult(fresh, completed, skipped, errors, output, splits, augmented)
