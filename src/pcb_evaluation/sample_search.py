"""Find paired samples and process checked copies of the search results."""

from collections import defaultdict
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
from shutil import copystat, copyfileobj
from urllib.parse import unquote, urlsplit

from .dataset_catalog import LabelMeMembers, scan_labelme
from .dataset_processing import result_directory
from .dataset_splits import DATASET_SPLITS
from .file_io import is_link, read_json, write_json
from .grid import IMAGE_SUFFIXES
from .ok_samples import SampleFile, ensure_direct_path, image_directories, recycle_file, stamp
from .progress import DEFAULT_DATA_WORKERS, data_worker_map, measured
from .tasks import check_cancelled
from .yolo_test import class_names


AUTO, YOLO, LABELME = "auto", "yolo", "labelme"
FORMAT_NAMES = {YOLO: "YOLO", LABELME: "图片与 JSON 同目录"}
SAMPLE_SUFFIXES = IMAGE_SUFFIXES | {".txt", ".json"}
AUGMENTED_NAME = re.compile(r"(.+)_a[1-9]\d*(?:_\d+)?", re.IGNORECASE)
FILE_URL_START = re.compile(r"(?=file://)", re.IGNORECASE)
INVALID_FILENAME = re.compile(r'[<>:"|?*\x00-\x1f]')


@dataclass(frozen=True)
class SearchRequest:
    location: str
    names: str
    mode: str = AUTO
    include_augmented: bool = False


@dataclass(frozen=True)
class YoloSplit:
    name: str
    images: Path
    labels: Path


@dataclass(frozen=True)
class SearchSource:
    root: Path
    mode: str
    splits: tuple[YoloSplit, ...] = ()
    classes: tuple[str, ...] = ()


@dataclass(frozen=True)
class SampleOrigin:
    key: str
    original: Path
    augmented: bool
    annotation: Path | None


@dataclass(frozen=True)
class SampleMatch:
    image: SampleFile | None
    annotation: SampleFile | None
    split: str = ""
    issue: str = ""
    relation: str = ""

    @property
    def path(self):
        return (self.image or self.annotation).path

    @property
    def files(self):
        return tuple(item for item in (self.image, self.annotation) if item is not None)

    @property
    def status(self):
        if self.issue:
            return self.issue
        if self.image is None:
            return "缺少图片"
        if self.annotation is None:
            return "缺少标注"
        return "已配对"


@dataclass(frozen=True)
class SearchResult:
    request: SearchRequest
    source: SearchSource
    matches: tuple[SampleMatch, ...]
    missing: tuple[str, ...]
    rejected: tuple[str, ...] = ()


@dataclass(frozen=True)
class BatchResult:
    completed: int
    issues: tuple[str, ...]
    output: Path | None = None
    recycled: tuple[Path, ...] = ()
    cancelled: bool = False
    has_config: bool = False


def path_key(path):
    return path.as_posix().casefold()


def query_keys(path):
    keys = {path_key(path), path.name.casefold()}
    if path.suffix.lower() in SAMPLE_SUFFIXES:
        keys.update((path_key(path.with_suffix("")), path.stem.casefold()))
    return keys


def query_path(entry):
    if len(entry) >= 2 and entry[0] == entry[-1] == '"':
        entry = entry[1:-1].strip()
    if entry.casefold().startswith("file://"):
        entry = unquote(urlsplit(entry).path)
    entry = entry.replace("\\", "/")
    if not entry or entry.endswith("/"):
        raise ValueError("缺少文件名")
    windows_path = PureWindowsPath(entry)
    posix_path = PurePosixPath(entry)
    if windows_path.is_absolute() or posix_path.is_absolute():
        entry = windows_path.name if windows_path.is_absolute() else posix_path.name
    path = Path(entry)
    if path.anchor or path == Path(".") or ".." in path.parts or INVALID_FILENAME.search(entry):
        raise ValueError("无效文件名")
    return path


def parse_names(text):
    names = {}
    rejected = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith('"') and line.endswith('"'):
            line = line[1:-1]
        # Older versions could insert a dragged file URL in the middle of an existing line.
        for entry in FILE_URL_START.split(line):
            entry = entry.strip()
            if not entry:
                continue
            try:
                path = query_path(entry)
            except ValueError:
                rejected.append(entry)
            else:
                names.setdefault(path_key(path), path.as_posix())
    if not names:
        if rejected:
            raise ValueError(f"没有可查询的文件名，请检查输入：{rejected[0]}")
        raise ValueError("请输入至少一个文件名，每行一个。")
    return names, tuple(rejected)


def load_yolo_config(path):
    try:
        import yaml
    except ImportError:
        from ultralytics.utils import YAML
        return YAML.load(path)
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
    except yaml.YAMLError as error:
        raise ValueError(f"无法读取 YOLO 配置：{path}") from error
    if not isinstance(config, dict):
        raise ValueError(f"YOLO 配置应包含目录和类别设置：{path}")
    return config


def configured_splits(root, base, config, *, allow_multiple=False):
    splits = []
    for split in DATASET_SPLITS:
        value = config.get(split)
        if value in (None, ""):
            continue
        directories = value if allow_multiple and isinstance(value, list) else [value]
        if any(not isinstance(item, str) or not item.strip() for item in directories):
            expected = "图片目录或目录列表" if allow_multiple else "一个图片目录"
            raise ValueError(f"YOLO 配置的 {split} 应指向{expected}。")
        for directory in directories:
            folder = Path(os.path.abspath(base / directory))
            if not folder.is_relative_to(root):
                raise ValueError(f"YOLO 图片目录超出所选范围：{folder}")
            ensure_direct_path(folder)
            if not folder.is_dir():
                raise ValueError(f"找不到 YOLO 图片目录：{folder}")
            relative = folder.relative_to(root)
            image_parts = [i for i, part in enumerate(relative.parts)
                           if part.casefold() == "images" or part.casefold().startswith("images_")]
            if not image_parts:
                raise ValueError(f"YOLO 图片目录应包含 images 或 images_ 子目录：{folder}")
            index = next((i for i in reversed(image_parts) if relative.parts[i].casefold() == "images"),
                         image_parts[-1])
            parts = list(relative.parts)
            parts[index] = "labels" + parts[index][len("images"):]
            splits.append(YoloSplit(split, relative, Path(*parts)))
    for index, split in enumerate(splits):
        for other in splits[:index]:
            for first, second in ((split.images, other.images), (split.labels, other.labels)):
                if first.is_relative_to(second) or second.is_relative_to(first):
                    raise ValueError("YOLO 配置的各个集合应使用独立的图片和标签目录。")
    return tuple(splits)


def identify_source(location, mode):
    if not location.strip():
        raise ValueError("请选择数据目录或 YOLO 配置。")
    path = Path(location.strip()).expanduser().resolve(strict=True)
    explicit_config = path.is_file() and path.suffix.lower() in {".yaml", ".yml"}
    root = path.parent if explicit_config else path
    if mode == LABELME and not explicit_config and root.is_dir():
        return SearchSource(root, LABELME)
    if not root.is_dir() or (not path.is_dir() and not explicit_config) or mode == LABELME:
        raise ValueError("请选择数据目录，或切换到自动识别 / YOLO 后选择配置文件。")

    config_path = path if explicit_config else next(
        (root / name for name in ("data.yaml", "data.yml") if (root / name).is_file()), None
    )
    config = load_yolo_config(config_path) if config_path else {}
    base = config.get("path") or "."
    if not isinstance(base, str):
        raise ValueError("YOLO 配置的 path 应指向数据目录。")
    base = Path(os.path.abspath(root / base))
    if explicit_config:
        root = base.resolve(strict=True)
        if not root.is_dir():
            raise ValueError(f"YOLO 的 path 应指向数据目录：{root}")
        base = root
    splits = configured_splits(root, base, config)
    if not splits and (mode == YOLO or explicit_config or (root / "labels").is_dir()):
        splits = tuple(YoloSplit(name, Path("images", name), Path("labels", name))
                       for name in DATASET_SPLITS
                       if (root / "images" / name).is_dir() or (root / "labels" / name).is_dir())
    if not splits and (root / "images").is_dir() and (root / "labels").is_dir():
        splits = (YoloSplit("", Path("images"), Path("labels")),)
    if not splits:
        if mode == YOLO or explicit_config:
            raise ValueError("未找到 YOLO 的 images / labels 目录。")
        return SearchSource(root, LABELME)

    classes = ()
    try:
        classes = class_names(config.get("names"))
    except ValueError:
        classes_file = root / "classes.txt"
        if classes_file.is_file() and not classes_file.is_symlink():
            names = tuple(classes_file.read_text(encoding="utf-8-sig").splitlines())
            if names and all(name.strip() for name in names):
                classes = names
    return SearchSource(root, YOLO, splits, classes)


def snapshot(root, relative):
    ensure_direct_path(root / relative.parent)
    return stamp(root, relative)


def filename_stem(name):
    stem, suffix = os.path.splitext(name)
    return stem if suffix in SAMPLE_SUFFIXES else name


def matches_stem(stem, wanted, variant_bases):
    if stem in wanted:
        return True
    variant = AUGMENTED_NAME.fullmatch(stem) if variant_bases else None
    return variant is not None and variant[1] in variant_bases


def yolo_files(root, base, suffixes, wanted, variant_bases, cancel):
    folder = root / base
    if not folder.exists():
        return
    ensure_direct_path(folder)
    for parent, names in image_directories(folder, cancel):
        for name in names:
            check_cancelled(cancel)
            stem, suffix = os.path.splitext(name.casefold())
            if suffix not in suffixes or not matches_stem(stem, wanted, variant_bases):
                continue
            path = parent / name
            if not is_link(path.lstat()):
                yield path.relative_to(root)


def yolo_matches(source, wanted, variant_bases, cancel, workers):
    for split in source.splits:
        images, labels = defaultdict(list), defaultdict(list)
        with data_worker_map(workers, cancel=cancel) as process:
            for index, base, suffixes in ((images, split.images, IMAGE_SUFFIXES), (labels, split.labels, {".txt"})):
                paths = yolo_files(source.root, base, suffixes, wanted, variant_bases, cancel)
                for item in process(lambda path: stamp(source.root, path), paths):
                    key = path_key(item.path.relative_to(base).with_suffix(""))
                    index[key].append(item)
        for key in images.keys() | labels.keys():
            check_cancelled(cancel)
            image_files, label_files = images[key], labels[key]
            if len(image_files) > 1 or len(label_files) > 1:
                for image in image_files:
                    yield SampleMatch(image, None, split.name, "同名图片或 TXT 存在多份")
                for annotation in label_files:
                    yield SampleMatch(None, annotation, split.name, "同名图片或 TXT 存在多份")
            else:
                yield SampleMatch(next(iter(image_files), None), next(iter(label_files), None), split.name)


def labelme_members(root, wanted, exact, variant_bases, cancel):
    members = LabelMeMembers([], [], set())
    for folder, names in image_directories(root, cancel):
        filenames = [(name, *os.path.splitext(name.casefold())) for name in names]
        matched_images = {stem for _, stem, suffix in filenames
                          if suffix in IMAGE_SUFFIXES and matches_stem(stem, wanted, variant_bases)}
        sidecars = [name for name, stem, suffix in filenames
                    if suffix == ".json" and matches_stem(stem, wanted, variant_bases)]
        if not matched_images and not sidecars:
            continue

        members.resolve_images_from.update(folder / name for name in sidecars)
        # Look for differently named annotations only for directly queried images.
        if (matched_images & exact) - {filename_stem(name.casefold()) for name in sidecars}:
            sidecars = [name for name, _, suffix in filenames if suffix == ".json"]
        members.annotations.extend(folder / name for name in sorted(sidecars)
                                   if not is_link((folder / name).lstat()))
        members.images.extend(folder / name for name, stem, suffix in filenames
                              if suffix in IMAGE_SUFFIXES and stem in matched_images
                              and not is_link((folder / name).lstat()))
    return members


def labelme_matches(source, wanted, exact, variant_bases, cancel, progress, *, workers, verify_all=False):
    members = None if verify_all else labelme_members(source.root, wanted, exact, variant_bases, cancel)
    scan = scan_labelme(source.root, cancel, progress=progress, workers=workers, members=members)
    issue_labels = {}
    for issue in scan.issues:
        if issue["type"] in {"missing_image", "image_path_mismatch", "unreadable_json", "invalid_annotation"}:
            issue_labels[Path(issue["file"])] = {
                "missing_image": "缺少图片或 imagePath 与图片不符",
                "image_path_mismatch": "imagePath 与图片不符",
                "unreadable_json": "无法读取 JSON",
                "invalid_annotation": "无效标注 JSON",
            }[issue["type"]]
    for sample in scan.samples:
        check_cancelled(cancel)
        path = Path(sample.image)
        if wanted is not None and not any(
            value and matches_stem(filename_stem(Path(value).name.casefold()), wanted, variant_bases)
            for value in (sample.image, sample.annotation)
        ):
            continue
        if is_link((source.root / path).lstat()):
            continue
        image = snapshot(source.root, path)
        annotation = snapshot(source.root, Path(sample.annotation)) if sample.annotation else None
        issue = ""
        if sample.ambiguous:
            issue = "JSON 配对异常，请在图片与标注中核对"
        elif annotation and annotation.path.parent != image.path.parent:
            issue = "图片和 JSON 位于不同目录"
        yield SampleMatch(image, annotation, issue=issue)
    for path, issue in issue_labels.items():
        check_cancelled(cancel)
        if wanted is None or matches_stem(filename_stem(path.name.casefold()), wanted, variant_bases):
            yield SampleMatch(None, snapshot(source.root, path), issue=issue)


def origins_for_search(root, cancel):
    origins = {}
    for folder in (root, root.parent):
        try:
            path = folder / "result_manifest.json"
            if is_link(path.lstat()):
                continue
            manifest = read_json(path)
        except (OSError, ValueError, RecursionError):
            continue
        records = manifest.get("samples") if isinstance(manifest, dict) else None
        if not isinstance(records, list):
            continue
        for record in records:
            check_cancelled(cancel)
            if not isinstance(record, dict):
                continue
            output, original = record.get("image"), record.get("source_image")
            if not isinstance(output, str) or not isinstance(original, str):
                continue
            output = Path(output)
            path = folder / output
            if output.anchor or ".." in output.parts or not path.is_relative_to(root):
                continue
            original = Path(original)
            origin = Path(str(record.get("source_root") or manifest.get("source") or folder)) / original
            annotation = record.get("annotation") or record.get("label")
            label = Path(annotation) if isinstance(annotation, str) else None
            origins.setdefault(path.relative_to(root), SampleOrigin(path_key(origin), original,
                                                                    bool(record.get("operations")), label))
    return origins


def related_stems(origins, keys):
    return {path.stem.casefold() for image, origin in origins.items() if origin.key in keys
            for path in (image, origin.annotation) if path is not None}


def find_samples(request, cancel=None, *, progress=None, verify_all=False, workers=DEFAULT_DATA_WORKERS):
    names, rejected = parse_names(request.names)
    source = identify_source(request.location, request.mode)
    exact = {filename_stem(name.rsplit("/", 1)[-1]) for name in names}
    variant_bases = exact if request.include_augmented else set()
    origins = origins_for_search(source.root, cancel) if request.include_augmented else {}
    origin_keys = {origin.key for path, origin in origins.items()
                   if any(filename_stem(candidate.name.casefold()) in exact
                          for candidate in (path, origin.original, origin.annotation) if candidate is not None)}
    wanted = exact | related_stems(origins, origin_keys)
    if source.mode == YOLO:
        candidates = yolo_matches(source, wanted, variant_bases, cancel, workers)
    else:
        candidates = labelme_matches(source, None if verify_all and request.include_augmented else wanted,
                                     exact, variant_bases, cancel, progress, verify_all=verify_all, workers=workers)
        if origins and not verify_all:
            candidates = tuple(candidates)
            # Older manifests may omit the annotation name that led to a matching image.
            linked = {origins[sample.image.path].key for sample in candidates
                      if sample.image and sample.image.path in origins
                      and any(names.keys() & query_keys(item.path) for item in sample.files)}
            additional = related_stems(origins, linked - origin_keys) - wanted
            if additional:
                candidates = labelme_matches(source, wanted | additional, exact, variant_bases, cancel, progress,
                                             workers=workers)

    by_origin, requested_origins = defaultdict(list), set()
    results, found = {}, set()
    for sample in candidates:
        check_cancelled(cancel)
        matched = names.keys() & set().union(*(query_keys(item.path) for item in sample.files))
        if matched:
            results[sample] = sample
            found.update(matched)
        origin = origins.get(sample.image.path) if sample.image else None
        if origin:
            by_origin[origin.key].append((sample, origin.augmented))
            by_source = names.keys() & query_keys(origin.original)
            if matched or by_source:
                requested_origins.add(origin.key)
                found.update(by_source)
        elif request.include_augmented and not matched and sample.image:
            path = sample.image.path
            variant = AUGMENTED_NAME.fullmatch(path.stem)
            if variant and names.keys() & query_keys(path.with_name(variant[1] + path.suffix)):
                results[sample] = replace(sample, relation="疑似增强")
    for key in requested_origins:
        check_cancelled(cancel)
        for sample, augmented in by_origin[key]:
            if augmented or sample not in results:
                results[sample] = replace(sample, relation="同源增强" if augmented else "同源原图")
    matches = sorted(results.values(), key=lambda item: (path_key(item.path), item.path.as_posix(), item.split))
    return SearchResult(request, source, tuple(matches), tuple(names[name] for name in names if name not in found),
                        rejected)


def validate_selection(result, selection, cancel, workers):
    fresh = find_samples(result.request, cancel, verify_all=True, workers=workers)
    if fresh.source != result.source:
        raise ValueError("已加载的数据目录或配置有变化，请重新查询。")
    current = set(fresh.matches)
    available, issues = [], []
    for sample in dict.fromkeys(selection):
        if sample.issue:
            issues.append(f"{sample.path}：{sample.issue}")
        elif sample not in current:
            issues.append(f"{sample.path}：图片、标注或配对已发生变化")
        else:
            available.append(sample)
    return available, issues


def verify_file(root, item):
    if snapshot(root, item.path) != item:
        raise ValueError("文件已变化，请重新查询。")
    return root / item.path


def copy_match(source, sample, output):
    files = [verify_file(source.root, item) for item in sample.files]
    if source.mode == YOLO:
        split = next(group for group in source.splits if group.name == sample.split)
        targets = [Path(kind, sample.split) / item.path.relative_to(base)
                   for kind, base, item in (("images", split.images, sample.image),
                                            ("labels", split.labels, sample.annotation)) if item]
    else:
        targets = [item.path for item in sample.files]
    copied = []
    try:
        for original, target in zip(files, targets):
            target = output / target
            target.parent.mkdir(parents=True, exist_ok=True)
            with original.open("rb") as stream, target.open("xb") as destination:
                copied.append(target)
                copyfileobj(stream, destination)
            if source.mode == LABELME and original.suffix.lower() == ".json":
                data = read_json(target)
                if data.get("imagePath") not in (None, sample.image.path.name):
                    data["imagePath"] = sample.image.path.name
                    write_json(target, data)
            else:
                copystat(original, target)
        for item in sample.files:
            verify_file(source.root, item)
    except (OSError, ValueError):
        for path in copied:
            path.unlink(missing_ok=True)
        raise


def export_samples(result, selection, destination, cancel=None, *, progress=None, workers=DEFAULT_DATA_WORKERS):
    available, issues = validate_selection(result, selection, cancel, workers)
    if not available:
        return BatchResult(0, tuple(issues))
    source = result.source
    completed, splits = 0, set()
    has_config = False
    with result_directory(destination, "样本查找", source.root) as (output, final):
        def copy_sample(sample):
            check_cancelled(cancel)
            try:
                copy_match(source, sample, output)
            except (OSError, ValueError) as error:
                return sample, f"{sample.path}：{error}"
            return sample, None

        paths = [(sample.split, path_key(item.path)) for sample in available for item in sample.files]
        copy_workers = workers if len(set(paths)) == len(paths) else 1
        with data_worker_map(copy_workers, cancel=cancel) as process:
            results = process(copy_sample, available)
            for sample, error in measured(results, progress, total=len(available), stride=1):
                if error is not None:
                    issues.append(error)
                else:
                    completed += 1
                    if sample.split and sample.image:
                        splits.add(sample.split)
        check_cancelled(cancel)
        if not completed:
            raise ValueError(f"没有导出样本。{issues[0]}")
        if source.mode == YOLO and source.classes and splits:
            for split in splits:
                (output / "labels" / split).mkdir(parents=True, exist_ok=True)
            config = {name: f"images/{name}" for name in DATASET_SPLITS if name in splits}
            lines = [f"{name}: {path}" for name, path in config.items()]
            lines.append("names: " + json.dumps(source.classes, ensure_ascii=False))
            (output / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
            has_config = True
    return BatchResult(completed, tuple(issues), final, has_config=has_config)


def recycle_samples(result, selection, cancel=None, *, progress=None, workers=DEFAULT_DATA_WORKERS):
    available, issues = validate_selection(result, selection, cancel, workers)
    completed, recycled = 0, []
    for index, sample in enumerate(available, 1):
        if cancel is not None and cancel.is_set():
            break
        try:
            for item in sample.files:
                verify_file(result.source.root, item)
            for item in sample.files:
                path = verify_file(result.source.root, item)
                recycle_file(path)
                recycled.append(path)
        except (OSError, ValueError) as error:
            issues.append(f"{sample.path}：{error}")
        else:
            completed += 1
        if progress:
            progress(index, len(available))
    return BatchResult(completed, tuple(issues), recycled=tuple(recycled),
                       cancelled=cancel is not None and cancel.is_set())
