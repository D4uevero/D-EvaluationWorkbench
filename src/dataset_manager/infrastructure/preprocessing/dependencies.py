from __future__ import annotations

from dataset_manager.application.preprocessing.ports import PreprocessingDependencies
from dataset_manager.infrastructure.preprocessing.annotation_crop_engine import (
    AnnotationCropEngine,
)
from dataset_manager.infrastructure.preprocessing.augmentation_engine import AugmentationEngine
from dataset_manager.infrastructure.preprocessing.conversion_engine import ConversionEngine
from dataset_manager.infrastructure.preprocessing.crop_engine import CropEngine
from dataset_manager.infrastructure.preprocessing.dataset_split_engine import DatasetSplitEngine
from dataset_manager.infrastructure.preprocessing.label_rename_engine import LabelRenameEngine
from dataset_manager.infrastructure.preprocessing.label_split_engine import LabelSplitEngine
from dataset_manager.infrastructure.preprocessing.pcb_blank_detector import PcbBlankDetector
from dataset_manager.infrastructure.storage.json_store import AtomicJsonStore


def create_preprocessing_dependencies() -> PreprocessingDependencies:
    """Build concrete preprocessing adapters at the infrastructure boundary."""
    json_store = AtomicJsonStore()
    return PreprocessingDependencies(
        crop=CropEngine(json_store),
        annotation_crop=AnnotationCropEngine(),
        dataset_split=DatasetSplitEngine(),
        augmentation=AugmentationEngine(json_store),
        conversion=ConversionEngine(json_store),
        label_split=LabelSplitEngine(json_store),
        label_rename=LabelRenameEngine(json_store),
        blank_detector=PcbBlankDetector(),
        json_writer=json_store,
    )
