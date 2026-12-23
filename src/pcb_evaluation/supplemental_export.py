"""Partition supplemental samples and run the shared YOLO exporter for each selected group."""

from collections import Counter, defaultdict
from concurrent.futures import CancelledError
from dataclasses import dataclass, replace
from pathlib import Path
from random import Random

from .dataset_splits import DATASET_SPLITS, split_counts
from .tasks import check_cancelled
from .supplemental_data import ANNOTATED, OK
from .training_export import YoloExportPlan, export_yolo
from .training_split import DEFAULT_SPLIT_SEED


EXPORT_NAMES = {ANNOTATED: "已标注图片", OK: "OK 图片"}


@dataclass(frozen=True)
class SupplementalExportResult:
    kind: str
    output: Path | None
    error: str = ""


def supplemental_plans(source, samples, kinds, ratios):
    groups = defaultdict(list)
    totals = Counter()
    for sample in samples:
        if sample.kind in kinds:
            groups[sample.group].append(sample)
            totals[sample.kind] += 1
    targets = {kind: dict(zip(DATASET_SPLITS, split_counts(totals[kind], ratios))) for kind in kinds}
    splits = [split for split, ratio in zip(DATASET_SPLITS, ratios) if ratio]
    grouped = list(groups.values())
    Random(DEFAULT_SPLIT_SEED).shuffle(grouped)
    grouped.sort(key=len, reverse=True)
    assignments = {kind: [] for kind in kinds}
    for group in grouped:
        counts = Counter(sample.kind for sample in group)

        def score(split):
            gaps = {kind: targets[kind][split] for kind in counts}
            improvement = sum(abs(gap) - abs(gap - counts[kind]) for kind, gap in gaps.items())
            return improvement, sum(gaps.values())

        split = max(splits, key=score)
        for sample in group:
            targets[sample.kind][split] -= 1
            assignments[sample.kind].append(replace(sample.entry, split=split))
    return {kind: YoloExportPlan(source, tuple(entries), allow_source_destination=True, flatten_output=True)
            for kind, entries in assignments.items()}


def export_supplemental(plans, destinations, settings, cancel=None, *, progress=None, on_phase=None, workers=1):
    settings = replace(settings, labels_first=True)
    results = []
    for kind, plan in plans.items():
        try:
            check_cancelled(cancel)
            output = export_yolo(plan, destinations[kind], settings, cancel, progress=progress, workers=workers,
                                 on_phase=(lambda phase: on_phase(f"{EXPORT_NAMES[kind]} · {phase}")) if on_phase else None)
        except CancelledError as error:
            results.append(SupplementalExportResult(kind, getattr(error, "intermediate_output", None), "已取消导出。"))
            break
        except (OSError, ValueError, RuntimeError) as error:
            results.append(SupplementalExportResult(kind, getattr(error, "intermediate_output", None), str(error)))
        else:
            results.append(SupplementalExportResult(kind, output))
    return tuple(results)
