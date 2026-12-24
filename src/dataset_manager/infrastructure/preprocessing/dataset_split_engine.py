from __future__ import annotations

import random
import shutil
from collections.abc import Callable
from pathlib import Path

from dataset_manager.application.preprocessing.models import (
    DatasetSplitConfig, ProcessingRecord,
)
from dataset_manager.infrastructure.preprocessing.common import (
    copy_image_exact, relative_output_path,
)


class DatasetSplitEngine:
    """Deterministically split images while preserving their relative hierarchy."""

    @staticmethod
    def assign(
        records: list[ProcessingRecord], config: DatasetSplitConfig, source_root: str
    ) -> list[tuple[str, ProcessingRecord]]:
        groups: dict[str, list[ProcessingRecord]] = {}
        for record in records:
            relative_parent = relative_output_path(
                record.image_path, source_root
            ).parent.as_posix().casefold()
            groups.setdefault(relative_parent, []).append(record)

        names = ("train", "val", "test")
        ratios = (
            config.train_ratio, config.validation_ratio, config.test_ratio,
        )
        rng = random.Random(config.random_seed)
        assignments: list[tuple[str, ProcessingRecord]] = []
        for group_name in sorted(groups):
            ordered = sorted(
                groups[group_name],
                key=lambda record: str(Path(record.image_path).resolve()).casefold(),
            )
            rng.shuffle(ordered)
            counts = DatasetSplitEngine._allocate_counts(len(ordered), ratios)
            offset = 0
            for name, count in zip(names, counts):
                assignments.extend(
                    (name, record) for record in ordered[offset:offset + count]
                )
                offset += count
        return assignments

    @staticmethod
    def _allocate_counts(
        total: int, ratios: tuple[float, float, float]
    ) -> list[int]:
        active = [index for index, ratio in enumerate(ratios) if ratio > 0.0]
        if total < len(active):
            counts = [0, 0, 0]
            priority = sorted(active, key=lambda index: (-ratios[index], index))
            for index in priority[:total]:
                counts[index] = 1
            return counts

        exact = [total * ratio for ratio in ratios]
        counts = [int(value) for value in exact]
        remaining = total - sum(counts)
        priority = sorted(
            range(3), key=lambda index: (-(exact[index] - counts[index]), index)
        )
        for index in priority[:remaining]:
            counts[index] += 1
        # When a leaf category has enough images, keep every requested split
        # represented even if ordinary rounding would assign it zero samples.
        for empty_index in (index for index in active if counts[index] == 0):
            donors = [index for index in active if counts[index] > 1]
            if not donors:
                break
            donor = max(
                donors,
                key=lambda index: (counts[index] - exact[index], counts[index], -index),
            )
            counts[donor] -= 1
            counts[empty_index] += 1
        return counts

    @staticmethod
    def copy_record(
        split: str,
        record: ProcessingRecord,
        source_root: str,
        output_directory: Path,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> tuple[int, int]:
        if is_cancelled is not None and is_cancelled():
            raise InterruptedError("数据集比例划分任务已取消")
        image_relative = relative_output_path(record.image_path, source_root)
        image_output = output_directory / split / image_relative
        copy_image_exact(record.image_path, image_output)
        annotation_count = 0
        annotation_output: Path | None = None
        try:
            if record.annotation_path and Path(record.annotation_path).is_file():
                annotation_relative = relative_output_path(
                    record.annotation_path, source_root
                )
                annotation_output = output_directory / split / annotation_relative
                annotation_output.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(record.annotation_path, annotation_output)
                annotation_count = 1
        except Exception:
            image_output.unlink(missing_ok=True)
            if annotation_output is not None:
                annotation_output.unlink(missing_ok=True)
            raise
        return 1, annotation_count
