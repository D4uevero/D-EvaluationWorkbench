"""Plan an incremental split with a read-only baseline manifest."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from hashlib import file_digest
from pathlib import Path, PurePosixPath
from tempfile import mkdtemp

from .tasks import check_cancelled
from .training_split import (
    ASSIGNMENTS, RARE_IMAGE_LIMIT, SplitEntry, coverage, initial_split, load_manifest, save_manifest, scan_split_entries,
)


MIN_TRAIN_FOR_HOLDOUT = 2


@dataclass(frozen=True)
class IncrementalPlan:
    source: Path
    baseline: tuple[SplitEntry, ...]
    initial: tuple[SplitEntry, ...]
    suggested: tuple[SplitEntry, ...]
    reasons: dict[str, str]
    issues: tuple
    new_source: Path | None = None

    def counts(self, splits):
        before = preview_coverage(self.baseline)
        return before, preview_coverage((*self.baseline, *self.assigned_entries(splits)))

    def assigned_entries(self, splits):
        entries = []
        for entry in self.suggested:
            split = splits[entry.image]
            if split not in ASSIGNMENTS:
                raise ValueError(f"图片 {entry.image} 的归属无效。")
            entries.append(replace(entry, split=split))
        return entries


def preview_coverage(entries):
    _, counts = coverage(entries)
    empty = Counter(entry.split for entry in entries if not entry.labels)
    if empty:
        counts[""] = empty
    return counts


def unique_additions(source, baseline, new_source, additions, issues, cancel, progress):
    """Detect path duplicates and identical image copies, even under different names."""
    roots = {root: root.resolve() for root in {source, *(entry.source for entry in baseline if entry.source)}}
    old_images = [roots[entry.source or source] / entry.image for entry in baseline]
    seen_paths = {str(path).casefold(): str(path) for path in old_images}
    candidates = []
    for entry in sorted(additions, key=lambda row: row.image):
        check_cancelled(cancel)
        path = new_source / entry.image
        key = str(path).casefold()
        if key in seen_paths:
            issues.append({"type": "existing_image", "file": entry.image, "detail": seen_paths[key]})
        else:
            seen_paths[key] = str(path)
            candidates.append((entry, path, path.stat().st_size))

    if not candidates:
        return []
    sizes = {size for _, _, size in candidates}
    fingerprints = {}
    if progress is not None:
        progress(0, len(baseline) + len(candidates))
    for index, path in enumerate(old_images, 1):
        check_cancelled(cancel)
        try:
            size = path.stat().st_size
            if size in sizes:
                fingerprints.setdefault((size, image_hash(path)), path)
        except OSError as error:
            issues.append({"type": "baseline_image_unavailable", "file": str(path), "detail": str(error)})
        if progress is not None and index % 100 == 0:
            progress(index, len(baseline) + len(candidates))

    unique = []
    for index, (entry, path, size) in enumerate(candidates, len(baseline) + 1):
        check_cancelled(cancel)
        fingerprint = (size, image_hash(path))
        previous = fingerprints.setdefault(fingerprint, path)
        if previous == path:
            unique.append(entry)
        else:
            issues.append({"type": "existing_image", "file": entry.image, "detail": str(previous)})
        if progress is not None and (index % 100 == 0 or index == len(baseline) + len(candidates)):
            progress(index, len(baseline) + len(candidates))
    return unique


def image_hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").digest()


def adjust_rare_labels(baseline, initial, *, cancel=None):
    """Adjust the initial split only where newly scanned rare labels lack coverage."""
    _, old = coverage(baseline)
    _, new = coverage(initial)
    by_label = defaultdict(list)
    assigned = {entry.image: entry for entry in initial}
    reasons = {}
    for entry in initial:
        check_cancelled(cancel)
        for name in entry.labels:
            by_label[name].append(entry.image)
    rare = {name: len(images) for name, images in by_label.items() if len(images) <= RARE_IMAGE_LIMIT}
    ordered_labels = sorted(rare, key=lambda name: (rare[name], name))

    def move(image, split, reason):
        entry = assigned[image]
        assigned[image] = replace(entry, split=split)
        reasons[image] = reason
        for name in entry.labels:
            new[name][entry.split] -= 1
            new[name][split] += 1

    for name in ordered_labels:
        check_cancelled(cancel)
        if not (old[name]["train"] or new[name]["train"]):
            move(by_label[name][0], "train", f"补稀有类训练覆盖：{name}")

    def can_move_to_holdout(entry):
        return entry.split == "train" and all(
            old[name]["train"] + new[name]["train"] > MIN_TRAIN_FOR_HOLDOUT
            and (rare.get(name, 0) < 2 or new[name]["train"] > 1)
            for name in entry.labels
        )

    for name in ordered_labels:
        check_cancelled(cancel)
        target = "val" if not old[name]["val"] else "test"
        if old[name][target] or new[name][target]:
            continue
        image = next((image for image in by_label[name] if can_move_to_holdout(assigned[image])), None)
        if image is not None:
            title = "验证" if target == "val" else "测试"
            move(image, target, f"补稀有类{title}覆盖：{name}")
    return tuple(assigned.values()), reasons


def plan_incremental_split(baseline_path, new_directory, cancel=None, *, progress=None,
                           workers=1, on_phase=None, random_seed=None):
    source, baseline = load_manifest(baseline_path)
    resolved_source = source.resolve()
    new_directory, scanned, issues = scan_split_entries(new_directory, cancel, progress=progress, workers=workers)
    new_source = resolved_source if new_directory.is_relative_to(resolved_source) else new_directory
    prefix = PurePosixPath(new_directory.relative_to(new_source).as_posix())
    additions = [replace(entry, image=(prefix / entry.image).as_posix(),
                         annotation=(prefix / entry.annotation).as_posix()) for entry in scanned]
    for issue in issues:
        issue["file"] = (prefix / issue["file"]).as_posix()
    if on_phase is not None:
        on_phase("正在检查重复图片并生成分配建议…")
    unique = unique_additions(source, baseline, new_source, additions, issues, cancel, progress)
    initial = tuple(initial_split(unique, random_seed, cancel=cancel))
    suggested, reasons = adjust_rare_labels(baseline, initial, cancel=cancel)
    return IncrementalPlan(source, tuple(baseline), initial, suggested, reasons, tuple(issues),
                           None if new_source == resolved_source else new_source)


def save_incremental_manifests(plan, splits, destination):
    entries = plan.assigned_entries(splits)
    if not entries:
        raise ValueError("没有可保存的新增图片。")
    output = Path(mkdtemp(prefix="增量划分-", dir=destination))
    new_csv = output / "新增划分清单.csv"
    merged_csv = output / "合并划分清单.csv"
    try:
        save_manifest(new_csv, plan.new_source or plan.source, entries)
        merged_additions = (replace(entry, source=plan.new_source) for entry in entries)
        save_manifest(merged_csv, plan.source, (*plan.baseline, *merged_additions))
    except OSError:
        new_csv.unlink(missing_ok=True)
        merged_csv.unlink(missing_ok=True)
        output.rmdir()
        raise
    return new_csv, merged_csv
