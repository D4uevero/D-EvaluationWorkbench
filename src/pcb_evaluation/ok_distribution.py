"""Count YOLO background images by split and augmentation status."""

from dataclasses import dataclass
from pathlib import Path

from .dataset_splits import DATASET_SPLITS
from .ok_samples import DEFAULT_SCAN_WORKERS, ensure_direct_path, scan_ok_samples
from .sample_search import AUGMENTED_NAME, YoloSplit, configured_splits, load_yolo_config
from .tasks import check_cancelled


@dataclass(frozen=True)
class OkDistributionRow:
    split: str
    images: int
    originals: int
    augmented: int
    missing_labels: int
    excluded: int

    @property
    def ok(self):
        return self.originals + self.augmented

    @property
    def empty_labels(self):
        return self.ok - self.missing_labels


def training_split_sources(location):
    if not location.strip():
        raise ValueError("请选择 YOLO 数据集根目录或 YAML 配置。")
    source = Path(location.strip()).expanduser().resolve(strict=True)
    if source.is_dir():
        root = source
        splits = tuple(YoloSplit(name, Path("images", name), Path("labels", name))
                       for name in DATASET_SPLITS if (root / "images" / name).is_dir())
    elif source.suffix.lower() in {".yaml", ".yml"}:
        config = load_yolo_config(source)
        base = config.get("path") or "."
        if not isinstance(base, str):
            raise ValueError("YOLO 配置的 path 应指向数据目录。")
        root = (source.parent / base).resolve(strict=True)
        splits = configured_splits(root, root, config, allow_multiple=True)
    else:
        raise ValueError("请选择 YOLO 数据集根目录或 YAML 配置。")
    if not splits:
        raise ValueError("未找到 train、val 或 test 图片目录。")
    return root, splits


def scan_ok_distribution(location, cancel=None, *, workers=DEFAULT_SCAN_WORKERS, progress=None, on_phase=None):
    check_cancelled(cancel)
    root, sources = training_split_sources(location)
    rows = []
    for name in DATASET_SPLITS:
        splits = tuple(split for split in sources if split.name == name)
        if not splits:
            continue
        images = ok = augmented = missing = excluded = 0
        for split in splits:
            check_cancelled(cancel)
            image_dir, label_dir = root / split.images, root / split.labels
            ensure_direct_path(image_dir)
            ensure_direct_path(label_dir)
            if label_dir.exists() and not label_dir.is_dir():
                raise ValueError(f"YOLO 标签路径不是目录：{label_dir}")
            if on_phase is not None:
                on_phase(f"正在统计 {name} · {split.images.as_posix()}…")
            scan = scan_ok_samples(image_dir, label_dir if label_dir.is_dir() else None, cancel,
                                   workers=workers, progress=progress, label_suffixes={".txt"})
            images += scan.total
            ok += len(scan.samples)
            excluded += scan.excluded
            for sample in scan.samples:
                check_cancelled(cancel)
                augmented += AUGMENTED_NAME.fullmatch(sample.image.path.stem) is not None
                missing += not sample.labels
        rows.append(OkDistributionRow(name, images, ok - augmented, augmented, missing, excluded))
    return tuple(rows)
