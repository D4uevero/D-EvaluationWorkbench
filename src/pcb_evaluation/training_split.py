"""Assign labeled images to editable train, validation, and test manifests."""

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, replace
import json
from os.path import normpath
from pathlib import Path, PurePosixPath, PureWindowsPath
from random import Random
from tempfile import NamedTemporaryFile

from .dataset_stats import scan_dataset
from .dataset_splits import DATASET_SPLITS, DEFAULT_SPLIT_RATIOS, split_counts
from .tasks import check_cancelled


DEFAULT_SOURCE = r"D:\01data\datasets_原始备份_未调整具体分类"
DEFAULT_SPLIT_SEED = 42
RARE_IMAGE_LIMIT = 3
EXCLUDED = "exclude"
OK_WITHOUT_JSON = "@ok"
ASSIGNMENTS = (*DATASET_SPLITS, EXCLUDED)
CSV_FIELDS = ("split", "image", "annotation", "labels", "source")


@dataclass(frozen=True)
class SplitEntry:
    image: str
    annotation: str
    labels: tuple[str, ...]
    split: str = "train"
    source: Path | None = None
    origin: str | None = None


def generate_manifest(directory, cancel=None, *, progress=None, workers=1, random_seed=None):
    source, eligible, issues = scan_split_entries(directory, cancel, progress=progress, workers=workers)
    return source, initial_split(eligible, random_seed, cancel=cancel), issues


def initial_split(entries, random_seed=None, *, cancel=None):
    if random_seed is None:
        return stratify(entries, cancel=cancel)
    return random_split(entries, random_seed, cancel=cancel)


def scan_split_entries(directory, cancel=None, *, progress=None, workers=1):
    entries = []

    def record(sample, labels):
        entries.append(SplitEntry(sample.image, sample.annotation, tuple(sorted({label.strip() for label in labels})),
                                  origin=sample.origin))

    report = scan_dataset(directory, cancel, progress=progress, on_record=record, workers=workers)
    issues = [issue for issue in report["issues"] if issue["type"] != "empty_annotation"]
    return Path(report["source"]), entries, issues


def random_split(entries, seed=DEFAULT_SPLIT_SEED, *, cancel=None):
    """Shuffle original images with a reproducible seed and assign exact split quotas."""
    check_cancelled(cancel)
    ordered = sorted(entries, key=lambda entry: entry.image)
    indices = list(range(len(ordered)))
    Random(seed).shuffle(indices)
    splits = [""] * len(ordered)
    offset = 0
    for split, count in zip(DATASET_SPLITS, split_counts(len(ordered), DEFAULT_SPLIT_RATIOS)):
        for index in indices[offset:offset + count]:
            splits[index] = split
        offset += count
    check_cancelled(cancel)
    return [replace(entry, split=split) for entry, split in zip(ordered, splits)]


def stratify(entries, *, cancel=None):
    """Reserve rare labels, then fill holdouts using image-level label quotas."""
    entries = sorted(entries, key=lambda entry: entry.image)
    train, *holdouts = DATASET_SPLITS
    quotas = dict(zip(holdouts, split_counts(len(entries), DEFAULT_SPLIT_RATIOS)[1:]))

    # Treat valid empty annotations as a group so background images can be balanced too.
    labels_by_image = [entry.labels or ("",) for entry in entries]
    label_counts = Counter(label for labels in labels_by_image for label in labels)
    by_label = defaultdict(list)
    order = list(range(len(entries)))
    Random(DEFAULT_SPLIT_SEED).shuffle(order)
    candidates = [index for index in order if all(
        not label or label_counts[label] > RARE_IMAGE_LIMIT for label in labels_by_image[index]
    )]
    for index in candidates:
        for label in labels_by_image[index]:
            by_label[label].append(index)

    train_left = label_counts.copy()
    assignments = [train] * len(entries)
    remaining = {split: Counter() for split in holdouts}
    for label, count in label_counts.items():
        for split, target in zip(holdouts, split_counts(count, DEFAULT_SPLIT_RATIOS)[1:]):
            remaining[split][label] = target

    def gain(index, split):
        return sum(
            (1 if remaining[split][label] > 0 else -1) / label_counts[label]
            for label in labels_by_image[index]
        )

    def place(indices, split, label=None):
        if not quotas[split] or (label is not None and remaining[split][label] <= 0):
            return
        for index in sorted(indices, key=lambda index: gain(index, split), reverse=True):
            check_cancelled(cancel)
            labels = labels_by_image[index]
            if assignments[index] != train or any(name and train_left[name] <= 1 for name in labels):
                continue
            assignments[index] = split
            quotas[split] -= 1
            train_left.subtract(labels)
            remaining[split].subtract(labels)
            if not quotas[split] or (label is not None and remaining[split][label] <= 0):
                break

    # Seed the holdouts with labels that have the fewest movable images, then fill overall quotas.
    for label in sorted(by_label, key=lambda label: (len(by_label[label]), label)):
        check_cancelled(cancel)
        for split in holdouts:
            place(by_label[label], split, label)
    for split in holdouts:
        place(candidates, split)
    return [replace(entry, split=split) for entry, split in zip(entries, assignments)]


def coverage(entries):
    totals = Counter()
    by_label = defaultdict(Counter)
    for entry in entries:
        totals[entry.split] += 1
        for label in entry.labels:
            by_label[label][entry.split] += 1
    return totals, by_label


def train_only_labels(by_label):
    """Return complete labels with training coverage and no validation or test images."""
    rows = []
    for label, counts in by_label.items():
        major, _, minor = label.partition(";")
        if major.strip() and minor.strip() and counts["train"] and not (counts["val"] or counts["test"]):
            rows.append((label, counts))
    return sorted(rows, key=lambda row: (row[1]["train"], row[0]))


def save_train_only_report(path, rows):
    _write_csv(path, ("完整标签", "训练集原图数", "验证集原图数", "测试集原图数", "排除原图数"),
               ((label, *(counts[split] for split in ASSIGNMENTS)) for label, counts in rows))


def save_manifest(path, source, entries):
    entries = tuple(entries)
    fields = (*CSV_FIELDS, "origin") if any(entry.origin for entry in entries) else CSV_FIELDS
    _write_csv(path, fields, ((entry.split, f"./{entry.image}",
                              entry.annotation if entry.annotation == OK_WITHOUT_JSON else f"./{entry.annotation}",
                              json.dumps(entry.labels, ensure_ascii=False), str(entry.source or source),
                              *((entry.origin or "",) if "origin" in fields else ()))
                             for entry in entries))


def _write_csv(path, header, rows):
    path = Path(path)
    temporary = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8-sig", newline="", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def relative_name(value):
    path = PurePosixPath(value)
    if not path.name or ".." in path.parts or path.is_absolute() or "\\" in value or PureWindowsPath(value).drive:
        raise ValueError("图片和标注必须使用数据目录下的相对路径。")
    return path.as_posix()


def load_manifest(path):
    entries = []
    seen = set()
    source = None
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames is None or sorted(reader.fieldnames) not in (
            sorted(CSV_FIELDS), sorted((*CSV_FIELDS, "origin"))
        ):
            raise ValueError("CSV 必须包含 split、image、annotation、labels 和 source 列。")
        for row in reader:
            try:
                if None in row or None in row.values():
                    raise ValueError("列数与表头不一致。")
                row_source = Path(row["source"])
                if not row_source.is_absolute():
                    raise ValueError("source 必须为绝对目录路径。")
                if source is None:
                    source = row_source
                split = row["split"].strip().lower()
                if split not in ASSIGNMENTS:
                    raise ValueError("split 可填 train、val、test 或 exclude。")
                image = relative_name(row["image"])
                annotation = relative_name(row["annotation"])
                image_path = Path(normpath(row_source / image))
                if image_path in seen:
                    raise ValueError(f"图片重复出现：{image_path}")
                labels = json.loads(row["labels"])
                if not isinstance(labels, list) or any(not isinstance(label, str) or not label.strip() for label in labels):
                    raise ValueError("labels 必须是非空标签组成的 JSON 数组，空标注使用 []。")
                if annotation == OK_WITHOUT_JSON and labels:
                    raise ValueError("OK 图片的 labels 应为 []。")
                origin = row.get("origin") or None
                if origin and not Path(origin).is_absolute():
                    raise ValueError("origin 必须为原图的绝对路径。")
                entries.append(SplitEntry(image, annotation, tuple(sorted(set(labels))), split,
                                          None if row_source == source else row_source, origin))
                seen.add(image_path)
            except (ValueError, RecursionError) as error:
                raise ValueError(f"CSV 第 {reader.line_num} 行：{error}") from error
    if source is None:
        raise ValueError("清单里没有图片。")
    return source, entries
