from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class ProcessingScope(str, Enum):
    VALID_ANNOTATIONS = "valid_annotations"
    ALL_IMAGES = "all_images"
    WITHOUT_JSON = "without_json"


class OperationType(str, Enum):
    CROP = "crop"
    ANNOTATION_CROP = "annotation_crop"
    DATASET_SPLIT = "dataset_split"
    AUGMENTATION = "augmentation"
    LABEL_SPLIT = "label_split"
    LABEL_RENAME = "label_rename"
    CONVERSION = "conversion"
    DELETE_UNANNOTATED = "delete_unannotated"
    DELETE_BLANK = "delete_blank"


class ConversionTarget(str, Enum):
    YOLO = "yolo"
    COCO = "coco"
    VOC = "voc"


class LabelRetentionMode(str, Enum):
    BEFORE = "before"
    AFTER = "after"
    BOTH = "both"


class LabelDirectoryMode(str, Enum):
    NONE = "none"
    BEFORE = "before"
    AFTER = "after"


@dataclass(frozen=True, slots=True)
class CropConfig:
    rows: int = 2
    columns: int = 3
    keep_empty: bool = False


@dataclass(frozen=True, slots=True)
class AnnotationCropConfig:
    padding: int = 0

    def __post_init__(self) -> None:
        if self.padding < 0 or self.padding > 100_000:
            raise ValueError("标注区域外扩像素必须在 0 到 100000 之间")


@dataclass(frozen=True, slots=True)
class DatasetSplitConfig:
    train_ratio: float = 0.8
    validation_ratio: float = 0.1
    test_ratio: float = 0.1
    random_seed: int = 42

    def __post_init__(self) -> None:
        ratios = (self.train_ratio, self.validation_ratio, self.test_ratio)
        if any(value < 0.0 or value > 1.0 for value in ratios):
            raise ValueError("训练集、验证集和测试集比例必须在 0% 到 100% 之间")
        if abs(sum(ratios) - 1.0) > 1e-9:
            raise ValueError("训练集、验证集和测试集比例之和必须等于 100%")
        if self.train_ratio <= 0.0:
            raise ValueError("训练集比例必须大于 0%")
        if self.random_seed < 0:
            raise ValueError("随机种子不能小于 0")


@dataclass(frozen=True, slots=True)
class AugmentationConfig:
    horizontal_flip: bool = False
    vertical_flip: bool = False
    rotate_90: bool = False
    rotate_180: bool = False
    rotate_270: bool = False
    brightness: float | None = None
    contrast: float | None = None
    saturation: float | None = None
    gaussian_blur: float | None = None
    gaussian_noise: float | None = None
    outputs_per_image: int = 1
    max_operations_per_output: int = 1
    random_seed: int = 42

    def enabled_operations(self) -> list[str]:
        operations: list[str] = []
        for enabled, name in (
            (self.horizontal_flip, "horizontal_flip"),
            (self.vertical_flip, "vertical_flip"),
            (self.rotate_90, "rotate_90"),
            (self.rotate_180, "rotate_180"),
            (self.rotate_270, "rotate_270"),
        ):
            if enabled:
                operations.append(name)
        for value, name in (
            (self.brightness, "brightness"),
            (self.contrast, "contrast"),
            (self.saturation, "saturation"),
            (self.gaussian_blur, "gaussian_blur"),
            (self.gaussian_noise, "gaussian_noise"),
        ):
            if value is not None:
                operations.append(name)
        return operations


@dataclass(frozen=True, slots=True)
class ConversionConfig:
    target: ConversionTarget = ConversionTarget.YOLO
    validation_ratio: float = 0.0
    test_ratio: float = 0.0
    split_seed: int = 42

    def __post_init__(self) -> None:
        if not isinstance(self.target, ConversionTarget):
            object.__setattr__(self, "target", ConversionTarget(self.target))
        if not 0.0 <= self.validation_ratio < 1.0:
            raise ValueError("验证集比例必须在 0%（含）到 100%（不含）之间")
        if not 0.0 <= self.test_ratio < 1.0:
            raise ValueError("测试集比例必须在 0%（含）到 100%（不含）之间")
        if self.validation_ratio + self.test_ratio >= 1.0:
            raise ValueError("验证集与测试集比例之和必须小于 100%，需保留训练集")
        if self.split_seed < 0:
            raise ValueError("划分随机种子不能小于 0")


@dataclass(frozen=True, slots=True)
class LabelSplitConfig:
    separator: str = ";"
    create_before: bool = True
    create_after: bool = True
    before_retention: LabelRetentionMode = LabelRetentionMode.BEFORE
    after_retention: LabelRetentionMode = LabelRetentionMode.AFTER
    before_directory_mode: LabelDirectoryMode = LabelDirectoryMode.NONE
    after_directory_mode: LabelDirectoryMode = LabelDirectoryMode.AFTER

    def __post_init__(self) -> None:
        for name in ("before_retention", "after_retention"):
            value = getattr(self, name)
            if not isinstance(value, LabelRetentionMode):
                object.__setattr__(self, name, LabelRetentionMode(value))
        for name in ("before_directory_mode", "after_directory_mode"):
            value = getattr(self, name)
            if not isinstance(value, LabelDirectoryMode):
                object.__setattr__(self, name, LabelDirectoryMode(value))


@dataclass(frozen=True, slots=True)
class LabelRenameConfig:
    source_label: str
    target_label: str

    def __post_init__(self) -> None:
        source = self.source_label.strip()
        target = self.target_label.strip()
        if not source:
            raise ValueError("要修改的标签名不能为空")
        if not target:
            raise ValueError("修改后的标签名不能为空")
        if source == target:
            raise ValueError("修改前后的标签名不能相同")
        object.__setattr__(self, "source_label", source)
        object.__setattr__(self, "target_label", target)


@dataclass(frozen=True, slots=True)
class BlankImageConfig:
    min_laplacian_area: int = 100

    def __post_init__(self) -> None:
        if self.min_laplacian_area < 1 or self.min_laplacian_area > 1_000_000:
            raise ValueError("最小边缘连通域面积必须在 1 到 1000000 之间")


@dataclass(frozen=True, slots=True)
class ProcessingConfig:
    project_id: str
    dataset_id: str
    output_root: str
    scope: ProcessingScope
    operation: OperationType
    result_name: str | None = None
    source_root: str | None = None
    crop: CropConfig | None = None
    annotation_crop: AnnotationCropConfig | None = None
    dataset_split: DatasetSplitConfig | None = None
    augmentation: AugmentationConfig | None = None
    label_split: LabelSplitConfig | None = None
    label_rename: LabelRenameConfig | None = None
    conversion: ConversionConfig | None = None
    blank_image: BlankImageConfig | None = None
    worker_count: int = 4

    def __post_init__(self) -> None:
        if self.worker_count < 1 or self.worker_count > 32:
            raise ValueError("并行线程数必须在 1 到 32 之间")

    def parameters(self) -> dict[str, Any]:
        selected = (
            self.crop or self.annotation_crop or self.dataset_split
            or self.augmentation or self.label_split
            or self.label_rename or self.conversion or self.blank_image
        )
        if selected is None:
            return {}
        data = asdict(selected)
        data["worker_count"] = self.worker_count
        return {key: value.value if isinstance(value, Enum) else value for key, value in data.items()}


@dataclass(frozen=True, slots=True)
class ProcessingRecord:
    image_path: str
    annotation_path: str | None
    annotation_valid: bool
    issues: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    output_stem: str | None = None

    @property
    def has_json(self) -> bool:
        return self.annotation_path is not None


@dataclass(frozen=True, slots=True)
class ScopePreview:
    total_images: int
    valid_json: int
    without_json: int
    invalid_json: int
    selected_valid: int
    selected_without_json: int
    selected_invalid_json: int
    skipped: int

    @property
    def selected_total(self) -> int:
        return self.selected_valid + self.selected_without_json + self.selected_invalid_json


@dataclass(frozen=True, slots=True)
class ProcessingProgress:
    total: int
    processed: int
    succeeded: int
    failed: int
    skipped: int
    current_file: str
    status: str


@dataclass(slots=True)
class ProcessingResult:
    output_directory: str
    input_images: int
    selected_images: int
    succeeded: int = 0
    failed: int = 0
    skipped: int = 0
    generated_images: int = 0
    generated_annotations: int = 0
    modified_shapes: int = 0
    deleted_images: int = 0
    deleted_annotations: int = 0
    warnings: list[str] = field(default_factory=list)
    cancelled: bool = False

