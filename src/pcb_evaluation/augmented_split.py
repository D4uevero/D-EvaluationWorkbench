"""Shuffle an augmented image pool and report its sample and label coverage."""

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, field, replace
from itertools import combinations
import json
from pathlib import Path
from random import Random

from .dataset_splits import DATASET_SPLITS, DEFAULT_SPLIT_RATIOS, split_counts
from .tasks import check_cancelled
from .training_split import DEFAULT_SPLIT_SEED
from .training_transforms import coarse_label


SAMPLE_MANIFEST = "sample_split_manifest.csv"
DEFECT_COVERAGE = "defect_coverage.csv"
PLAN_FILE = "augmented_split_plan.json"
SPLIT_PAIRS = tuple(combinations(DATASET_SPLITS, 2))
TOTAL = ("total", "", "")
BACKGROUND = ("background", "", "")
COVERAGE_FIELDS = ("images", "original_files", "augmented_files", "unique_source_images", "boxes")
SAMPLE_FIELDS = ("split", "image", "label", "source_image", "source_annotation", "sample_type", "operations",
                 "full_label_counts", "boxes", "source_splits")
SCOPES = ("total", *DATASET_SPLITS)
PAIR_FIELDS = tuple(f"{first}_{second}_shared_sources" for first, second in SPLIT_PAIRS)
DEFECT_FIELDS = ("label_level", "coarse_label", "label",
                 *(f"{scope}_{metric}" for scope in SCOPES for metric in COVERAGE_FIELDS), *PAIR_FIELDS)


@dataclass(frozen=True)
class AugmentedSplit:
    ratios: tuple[int, int, int] = DEFAULT_SPLIT_RATIOS
    seed: int = DEFAULT_SPLIT_SEED

    def __post_init__(self):
        split_counts(0, self.ratios)
        if not self.ratios[0] or not self.ratios[1]:
            raise ValueError("YOLO 导出需要训练集和验证集的比例大于 0。")
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("划分种子必须是非负整数。")

    def counts(self, total):
        counts = list(split_counts(total, self.ratios))
        active = [index for index, ratio in enumerate(self.ratios) if ratio]
        if total < len(active):
            raise ValueError(f"增强后的图片至少需要 {len(active)} 张，才能分配到选定的集合。")
        for index in active:
            if not counts[index]:
                donor = max(active, key=counts.__getitem__)
                counts[donor] -= 1
                counts[index] = 1
        return counts

    def assign(self, samples, cancel):
        shuffled = list(samples)
        Random(self.seed).shuffle(shuffled)
        assigned = []
        offset = 0
        for split, count in zip(DATASET_SPLITS, self.counts(len(shuffled))):
            for sample in shuffled[offset:offset + count]:
                check_cancelled(cancel)
                assigned.append(replace(sample, entry=replace(sample.entry, split=split)))
            offset += count
        return assigned


@dataclass
class Coverage:
    originals: int = 0
    augmented: int = 0
    boxes: int = 0
    sources: set[Path] = field(default_factory=set)

    def add(self, source, augmented, boxes):
        self.originals += not augmented
        self.augmented += augmented
        self.boxes += boxes
        self.sources.add(source)

    def values(self):
        return self.originals + self.augmented, self.originals, self.augmented, len(self.sources), self.boxes


@dataclass(frozen=True)
class SplitReports:
    sample_rows: tuple[dict, ...] = ()
    defect_rows: tuple[dict, ...] = ()

    def write(self, root, cancel):
        for name, fields, rows in ((SAMPLE_MANIFEST, SAMPLE_FIELDS, self.sample_rows),
                                   (DEFECT_COVERAGE, DEFECT_FIELDS, self.defect_rows)):
            with (root / name).open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for row in rows:
                    check_cancelled(cancel)
                    writer.writerow(row)


def read_split_reports(filename):
    """Open either report and pick up the companion CSV when it is alongside it."""
    path = Path(filename)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        fields = next(csv.reader(stream), [])
    rows = {}
    for name, required in ((SAMPLE_MANIFEST, SAMPLE_FIELDS), (DEFECT_COVERAGE, DEFECT_FIELDS)):
        candidate = path if set(required).issubset(fields) else path.with_name(name)
        if candidate != path and not candidate.is_file():
            continue
        with candidate.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            if not set(required).issubset(reader.fieldnames or ()):
                raise ValueError(f"缺少划分报告列：{candidate.name}")
            rows[name] = tuple(reader)
    if not any(set(required).issubset(fields) for required in (SAMPLE_FIELDS, DEFECT_FIELDS)):
        raise ValueError("请选择逐图划分清单或缺陷覆盖汇总 CSV。")
    return SplitReports(rows.get(SAMPLE_MANIFEST, ()), rows.get(DEFECT_COVERAGE, ()))


def split_reports(records, classes, cancel=None):
    coverage = defaultdict(lambda: defaultdict(Coverage))
    source_splits = defaultdict(set)
    sample_rows = []
    for record in records:
        check_cancelled(cancel)
        split = record["split"]
        source_root = Path(record["source_root"])
        source = source_root / record["source_image"]
        annotation = source_root / record["source_annotation"]
        full_labels = Counter(record["full_labels"])
        coarse_boxes = Counter()
        augmented = bool(record["operations"])
        boxes = full_labels.total()
        categories = {TOTAL: boxes}
        if not full_labels:
            categories[BACKGROUND] = 0
        for name, count in full_labels.items():
            coarse = coarse_label(name)
            coarse_boxes[coarse] += count
            if name.partition(";")[2].strip():
                categories["fine", coarse, name] = count
        categories.update({("coarse", coarse, coarse): count for coarse, count in coarse_boxes.items()})
        for category, count in categories.items():
            coverage[category][split].add(source, augmented, count)
            coverage[category]["total"].add(source, augmented, count)
        source_splits[source].add(split)
        values = (split, record["image"], record["label"], str(source), str(annotation),
                  "augmented" if augmented else "original", "|".join(record["operations"]),
                  json.dumps(full_labels, ensure_ascii=False, sort_keys=True), boxes)
        sample_rows.append(dict(zip(SAMPLE_FIELDS, values)))
    for row in sample_rows:
        row["source_splits"] = "|".join(split for split in DATASET_SPLITS if split in source_splits[Path(row["source_image"])])

    ordered = [TOTAL]
    for coarse in classes:
        ordered.append(("coarse", coarse, coarse))
        ordered.extend(sorted(key for key in coverage if key[:2] == ("fine", coarse)))
    if BACKGROUND in coverage:
        ordered.append(BACKGROUND)
    defect_rows = []
    for category in ordered:
        check_cancelled(cancel)
        counts = coverage[category]
        values = (value for scope in SCOPES for value in counts[scope].values())
        overlaps = (len(counts[first].sources & counts[second].sources) for first, second in SPLIT_PAIRS)
        defect_rows.append(dict(zip(DEFECT_FIELDS, (*category, *values, *overlaps))))
    return SplitReports(tuple(sample_rows), tuple(defect_rows))


def write_split_reports(root, records, classes, cancel):
    reports = split_reports(records, classes, cancel)
    reports.write(root, cancel)
    totals = reports.defect_rows[0]
    return {split: {"originals": totals[f"{split}_original_files"], "augmented": totals[f"{split}_augmented_files"]}
            for split in DATASET_SPLITS}
