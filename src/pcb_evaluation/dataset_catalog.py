"""Registered datasets and LabelMe pairing shared by the data workflow."""

from collections import defaultdict
from dataclasses import asdict, dataclass, field
import math
import os
from pathlib import Path

from .file_io import read_json, write_json
from .grid import IMAGE_SUFFIXES
from .progress import data_worker_map, measured
from .tasks import check_cancelled
from .xanylabeling import paired_image


@dataclass(frozen=True)
class Dataset:
    root: str
    name: str = ""
    images: str = "."
    annotations: str = "."
    kind: str = "labelme"

    @classmethod
    def from_paths(cls, root, name="", images=None, annotations=None, kind="labelme"):
        root = Path(root).expanduser().resolve()
        folders = []
        for folder in (images, annotations):
            path = (root / folder).resolve() if folder else root
            if not path.is_relative_to(root):
                raise ValueError(f"数据子目录超出数据集根目录：{path}")
            folders.append(path.relative_to(root).as_posix())
        return cls(str(root), name.strip() or root.name, *folders, kind)

    @property
    def key(self):
        return self.root, self.images, self.annotations, self.kind

    def directories(self):
        root = Path(self.root).resolve()
        folders = [(root / part).resolve() for part in (self.images, self.annotations)]
        for path in folders:
            if not path.is_relative_to(root) or not path.is_dir():
                raise ValueError(f"数据目录不存在或超出数据集根目录：{path}")
        return root, *folders


class DatasetCatalog:
    def __init__(self, path):
        self.path = Path(path)
        self.entries = {}
        self.load_error = None
        if self.path.exists():
            try:
                records = read_json(self.path)["datasets"]
                loaded = [Dataset(**item) for item in records]
                entries = {dataset.key: dataset for dataset in loaded}
            except (OSError, TypeError, KeyError, ValueError, RecursionError) as error:
                self.load_error = f"数据集登记无法读取：{self.path}（{error}）"
            else:
                self.entries = entries

    def add(self, *datasets):
        pending = {**self.entries, **{dataset.key: dataset for dataset in datasets}}
        self._save_entries(pending)

    def remove(self, dataset):
        if dataset.key not in self.entries:
            return False
        pending = self.entries.copy()
        del pending[dataset.key]
        self._save_entries(pending)
        return True

    def _save_entries(self, pending):
        if self.load_error:
            raise ValueError(self.load_error)
        write_json(self.path, {"version": 1, "datasets": [asdict(item) for item in pending.values()]})
        self.entries = pending


@dataclass
class Sample:
    image: str
    annotation: str | None = None
    shapes: list | None = None
    origin: str | None = None
    ambiguous: bool = False
    pending_review: bool = False
    pairing_issues: list[dict] = field(default_factory=list)


@dataclass
class DatasetScan:
    root: Path
    samples: list[Sample]
    annotations: int
    issues: list[dict]


def shape_points(shape):
    if not isinstance(shape, dict):
        return []
    points = shape.get("points")
    if not isinstance(points, list) or not points:
        return []
    try:
        pairs = [(float(x), float(y)) for x, y in points]
    except (TypeError, ValueError, OverflowError):
        return []
    return pairs if all(math.isfinite(x) and math.isfinite(y) for x, y in pairs) else []


def is_workbench_record(data):
    return isinstance(data, dict) and ("report_type" in data or "workbench_result" in data)


def scan_labelme(directory, cancel=None, *, progress=None, workers=1):
    """Pair images with LabelMe annotations using relative stems and imagePath."""
    if not directory:
        raise ValueError("请选择数据目录。")
    dataset = directory if isinstance(directory, Dataset) else Dataset.from_paths(directory)
    root, image_root, annotation_root = dataset.directories()
    issues = []

    def issue(kind, path, detail="", *, affected_images=()):
        record = {"type": kind, "file": path, "detail": detail}
        issues.append(record)
        for image in affected_images:
            samples[image].pairing_issues.append(record)

    def collect(folder, suffixes):
        def walk_error(error):
            path = Path(error.filename)
            if path == folder:
                raise error
            issue("unreadable_directory", path.relative_to(root).as_posix(), str(error))

        paths = []
        for parent, subfolders, names in os.walk(folder, onerror=walk_error):
            check_cancelled(cancel)
            subfolders[:] = sorted(name for name in subfolders
                                   if not getattr(Path(parent) / name, "is_junction", lambda: False)())
            paths.extend(Path(parent) / name for name in sorted(names) if Path(name).suffix.lower() in suffixes
                         and not (Path(parent) / name).is_symlink())
        return paths

    images = collect(image_root, IMAGE_SUFFIXES)
    annotations = collect(annotation_root, {".json"})
    samples = {path: Sample(path.relative_to(root).as_posix()) for path in images}
    by_stem = defaultdict(list)
    by_path = defaultdict(list)
    for path in images:
        by_stem[path.relative_to(image_root).with_suffix("").as_posix().casefold()].append(path)
        by_path[str(path).casefold()].append(path)
    associated = set()
    count = 0

    def read(path):
        check_cancelled(cancel)
        try:
            data = read_json(path)
            if isinstance(data, dict):
                data.pop("imageData", None)
            return path, data, None
        except (OSError, ValueError, RecursionError) as error:
            return path, None, str(error)

    total = len(images) + len(annotations)
    if progress is not None:
        progress(0, total)
    with data_worker_map(workers) as process:
        for path, raw, error in measured(process(read, annotations), progress, total=total):
            check_cancelled(cancel)
            if is_workbench_record(raw):
                continue
            count += 1
            relative = path.relative_to(root).as_posix()
            candidates = by_stem.get(path.relative_to(annotation_root).with_suffix("").as_posix().casefold(), [])
            if error or not isinstance(raw, dict) or not isinstance(raw.get("shapes"), list):
                associated.update(candidates)
                for candidate in candidates:
                    samples[candidate].ambiguous = True
                issue("unreadable_json" if error else "invalid_annotation", relative,
                      error or "shapes 必须是数组", affected_images=candidates)
                continue
            declared = raw.get("imagePath")
            # Explicit paths take precedence when they resolve inside the image index.
            resolved = set()
            if isinstance(declared, str) and declared:
                target = Path(declared.replace("\\", "/"))
                for candidate in (path.parent / target, image_root / target):
                    resolved.update(by_path.get(str(Path(os.path.abspath(candidate))).casefold(), ()))
            if not resolved:
                paired_name = paired_image(raw, [candidate.name for candidate in candidates])
                resolved = {candidate for candidate in candidates if candidate.name == paired_name}
            if len(resolved) != 1:
                affected = resolved or candidates
                associated.update(affected)
                for candidate in affected:
                    samples[candidate].ambiguous = True
                issue("image_path_mismatch" if affected else "missing_image", relative,
                      "、".join(candidate.name for candidate in sorted(affected)), affected_images=affected)
                continue
            image, = resolved
            associated.add(image)
            sample = samples[image]
            if sample.annotation:
                sample.ambiguous = True
                issue("duplicate_annotation", relative, image.name, affected_images=(image,))
                continue
            sample.annotation = relative
            sample.shapes = raw["shapes"]
            sample.pending_review = bool(raw.get("pcb_preannotation_pending"))
            origin = raw.get("pcb_origin_image")
            sample.origin = origin if isinstance(origin, str) and Path(origin).is_absolute() else None

    for image in measured(images, progress, offset=len(annotations), total=total):
        check_cancelled(cancel)
        if image not in associated:
            issue("missing_annotation", samples[image].image, affected_images=(image,))
    return DatasetScan(root, list(samples.values()), count, issues)
