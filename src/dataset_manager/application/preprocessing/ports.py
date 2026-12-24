from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from dataset_manager.application.ports.json_writer import JsonWriter
from dataset_manager.application.preprocessing.models import (
    AnnotationCropConfig,
    AugmentationConfig,
    ConversionConfig,
    CropConfig,
    DatasetSplitConfig,
    LabelRenameConfig,
    LabelSplitConfig,
    ProcessingRecord,
)
from dataset_manager.domain.models.project import TaskType


CancelCallback = Callable[[], bool]


class CropEnginePort(Protocol):
    def process(
        self,
        record: ProcessingRecord,
        dataset_root: str,
        output_directory: Path,
        config: CropConfig,
        is_cancelled: CancelCallback | None = None,
    ) -> tuple[int, int, int]: ...


class AnnotationCropEnginePort(Protocol):
    def process(
        self,
        record: ProcessingRecord,
        dataset_root: str,
        output_directory: Path,
        config: AnnotationCropConfig,
        is_cancelled: CancelCallback | None = None,
    ) -> tuple[int, int, int]: ...


class AugmentationEnginePort(Protocol):
    def process(
        self,
        record: ProcessingRecord,
        dataset_root: str,
        output_directory: Path,
        config: AugmentationConfig,
        is_cancelled: CancelCallback | None = None,
    ) -> tuple[int, int, int]: ...


class LabelSplitEnginePort(Protocol):
    def process(
        self,
        record: ProcessingRecord,
        dataset_root: str,
        output_directory: Path,
        config: LabelSplitConfig,
        is_cancelled: CancelCallback | None = None,
    ) -> tuple[int, int, int]: ...


class ConversionEnginePort(Protocol):
    def process_all(
        self,
        records: list[ProcessingRecord],
        dataset_root: str,
        output_directory: Path,
        task_type: TaskType,
        categories: list[str],
        config: ConversionConfig,
        is_cancelled: CancelCallback | None = None,
        on_record: Callable[[int, str], None] | None = None,
    ) -> tuple[int, int, list[str]]: ...


class DatasetSplitEnginePort(Protocol):
    def assign(
        self,
        records: list[ProcessingRecord],
        config: DatasetSplitConfig,
        source_root: str,
    ) -> list[tuple[str, ProcessingRecord]]: ...

    def copy_record(
        self,
        split: str,
        record: ProcessingRecord,
        source_root: str,
        output_directory: Path,
        is_cancelled: CancelCallback | None = None,
    ) -> tuple[int, int]: ...


class LabelRenameEnginePort(Protocol):
    def rename_in_place(
        self,
        records: list[ProcessingRecord],
        config: LabelRenameConfig,
        is_cancelled: CancelCallback | None = None,
        on_validated: Callable[[int, str], None] | None = None,
    ) -> tuple[int, int]: ...


class BlankDetectorPort(Protocol):
    def analyze(self, image_path: str | Path, min_area: int = 100) -> Any: ...


@dataclass(frozen=True, slots=True)
class PreprocessingDependencies:
    crop: CropEnginePort
    annotation_crop: AnnotationCropEnginePort
    dataset_split: DatasetSplitEnginePort
    augmentation: AugmentationEnginePort
    conversion: ConversionEnginePort
    label_split: LabelSplitEnginePort
    label_rename: LabelRenameEnginePort
    blank_detector: BlankDetectorPort
    json_writer: JsonWriter
