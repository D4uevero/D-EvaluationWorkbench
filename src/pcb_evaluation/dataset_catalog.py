"""Registered datasets and LabelMe pairing shared by the data workflow."""

from collections import defaultdict
from dataclasses import asdict, dataclass, field
import math
import os
from pathlib import Path
from stat import S_ISREG

from .file_io import is_link, read_json, write_json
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
                data = read_json(self.path)
                loaded = [Dataset(**item) for item in data["datasets"]]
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
        data = {"version": 1, "datasets": [asdict(item) for item in pending.values()]}
        write_json(self.path, data)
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


@dataclass
class LabelMeMembers:
    images: list[Path]
    annotations: list[Path]
    resolve_images_from: set[Path]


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


def result_origins(root, cancel):
    """Read provenance from the manifest beside a batch or inside its result directory."""
    origins = {}
    for directory in (root, root.parent):
        check_cancelled(cancel)
        try:
            manifest = read_json(directory / "result_manifest.json")
        except (OSError, ValueError, RecursionError):
            continue
        if not isinstance(manifest, dict) or manifest.get("workbench_result") not in (
            "grid", "labels", "augment", "annotation_batches"
        ):
            continue
        records = manifest.get("samples")
        if not isinstance(records, list):
            continue
        for record in records:
            check_cancelled(cancel)
            if not isinstance(record, dict):
                continue
            image, origin = record.get("image"), record.get("origin_image")
            if not isinstance(image, str) or not isinstance(origin, str) or not Path(origin).is_absolute():
                continue
            relative = Path(image)
            target = directory / relative
            if not relative.anchor and ".." not in relative.parts and target.is_relative_to(root):
                origins.setdefault(target, origin)
    return origins


def scan_labelme(directory, cancel=None, *, progress=None, workers=1, image_references=None, members=None):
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
            for name in sorted(names):
                check_cancelled(cancel)
                path = Path(parent) / name
                if path.suffix.lower() in suffixes and not path.is_symlink():
                    paths.append(path)
        return paths

    if members is None:
        images = collect(image_root, IMAGE_SUFFIXES)
        annotations = collect(annotation_root, {".json"})
        origins = result_origins(root, cancel)
    else:
        images, annotations = members.images, members.annotations
        origins = {}
    samples = {}
    by_stem = defaultdict(list)
    by_path = defaultdict(list)

    def add_image(path):
        samples[path] = Sample(path.relative_to(root).as_posix(), origin=origins.get(path))
        by_stem[path.relative_to(image_root).with_suffix("").as_posix().casefold()].append(path)
        by_path[str(path).casefold()].append(path)

    for path in images:
        check_cancelled(cancel)
        add_image(path)
    associated = set()
    annotation_matches = defaultdict(list)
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
    with data_worker_map(workers, cancel=cancel) as process:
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
            declared_text = declared if isinstance(declared, str) and declared else (
                "未填写" if declared is None or declared == "" else "不是字符串"
            )
            # Explicit paths take precedence when they resolve inside the image index.
            resolved = set()
            if isinstance(declared, str) and declared:
                target = Path(declared.replace("\\", "/"))
                for candidate in (path.parent / target, image_root / target):
                    candidate = Path(os.path.abspath(candidate))
                    key = str(candidate).casefold()
                    if image_references is not None:
                        image_references.add(key)
                    if (members is not None and path in members.resolve_images_from and key not in by_path
                            and candidate.parent == path.parent
                            and candidate.suffix.lower() in IMAGE_SUFFIXES):
                        try:
                            metadata = candidate.lstat()
                        except OSError:
                            pass
                        else:
                            if S_ISREG(metadata.st_mode) and not is_link(metadata):
                                add_image(candidate)
                    resolved.update(by_path.get(key, ()))
            if resolved:
                match_method = "按 imagePath 路径配对"
            else:
                match_method = "按相对目录和文件名配对"
                paired_name = paired_image(raw, [candidate.name for candidate in candidates])
                resolved = {candidate for candidate in candidates if candidate.name == paired_name}
            if len(resolved) != 1:
                affected = resolved or candidates
                associated.update(affected)
                for candidate in affected:
                    samples[candidate].ambiguous = True
                details = [f"imagePath：{declared_text}"]
                if affected:
                    details.append("候选图片：")
                    details.extend(str(candidate) for candidate in sorted(affected))
                else:
                    details.append("扫描范围内未找到可配对的图片。")
                issue("image_path_mismatch" if affected else "missing_image", relative,
                      "\n".join(details), affected_images=affected)
                continue
            image, = resolved
            associated.add(image)
            annotation_matches[image].append((path, declared_text, match_method))
            sample = samples[image]
            if sample.annotation:
                sample.ambiguous = True
                continue
            sample.annotation = relative
            sample.shapes = raw["shapes"]
            sample.pending_review = bool(raw.get("pcb_preannotation_pending"))
            origin = raw.get("pcb_origin_image")
            if isinstance(origin, str) and Path(origin).is_absolute():
                sample.origin = origin

    for image in measured(samples, progress, offset=len(annotations), total=len(samples) + len(annotations)):
        check_cancelled(cancel)
        sample = samples[image]
        if image not in associated:
            expected = (annotation_root / image.relative_to(image_root)).with_suffix(".json")
            issue("missing_annotation", sample.image, f"默认标注路径：{expected}", affected_images=(image,))
        matches = annotation_matches.get(image, ())
        if len(matches) > 1:
            details = [f"同一张图片匹配到 {len(matches)} 份标注 JSON。"]
            for index, (path, declared_text, match_method) in enumerate(matches, 1):
                preview = "（用于预览）" if index == 1 else ""
                details.extend((f"{index}. {path}{preview}", f"    imagePath：{declared_text} · {match_method}"))
            issue("duplicate_annotation", sample.image, "\n".join(details), affected_images=(image,))
    return DatasetScan(root, list(samples.values()), count, issues)
