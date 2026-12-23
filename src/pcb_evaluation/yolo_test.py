"""Compare detection checkpoints on one snapshot of a YOLO test split."""

from collections import Counter
from concurrent.futures import CancelledError
from dataclasses import asdict, dataclass
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory, mkdtemp

from .evaluation import MATCH_IOU, match_boxes, metrics as detection_metrics, timestamp, yolo_factory
from .file_io import file_version, write_json
from .grid import IMAGE_SUFFIXES
from .tasks import check_cancelled


MAP_CONF = 0.001


@dataclass(frozen=True)
class YoloTestSettings:
    imgsz: int = 640
    batch: int = 8
    iou: float = 0.70
    ok_conf: float = 0.25
    device: str = "auto"

    def __post_init__(self):
        if self.imgsz < 32 or self.batch < 1 or not 0 <= self.iou <= 1 or not MAP_CONF <= self.ok_conf <= 1:
            raise ValueError("请输入有效的推理尺寸、批大小、NMS IoU 和 OK 误报置信度。")
        if self.device not in ("auto", "cpu") and not self.device.isdecimal():
            raise ValueError("设备可填 auto、cpu 或 GPU 编号，例如 0。")


def class_names(values):
    if isinstance(values, list):
        values = dict(enumerate(values))
    if (not isinstance(values, dict) or not values or values.keys() != set(range(len(values)))
            or any(not isinstance(name, str) or not name.strip() for name in values.values())):
        raise ValueError("类别名称必须从 0 开始连续编号。")
    return tuple(values[index] for index in range(len(values)))


def read_test_boxes(path, classes):
    boxes = []
    if not path.is_file():
        if path.exists():
            raise ValueError(f"YOLO 标签路径不是文件：{path}")
        return boxes
    try:
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            parts = line.split()
            if not parts:
                continue
            category, *coordinates = parts
            index = int(category)
            values = [float(value) for value in coordinates]
            if (not 0 <= index < classes or len(values) != 4 or not all(0 <= value <= 1 for value in values)
                    or min(values[2:]) <= 0):
                raise ValueError()
            x, y, width, height = values
            boxes.append({"label": index, "xyxy": (x - width / 2, y - height / 2, x + width / 2, y + height / 2)})
    except (ValueError, OverflowError) as error:
        raise ValueError(f"YOLO 测试标签格式无效：{path}") from error
    return boxes


def resolve_test_label_directory(images):
    parts = images.parts
    candidates = [index for index in reversed(range(len(parts)))
                  if parts[index].casefold() == "images" or parts[index].casefold().startswith("images_")]
    if not candidates:
        raise ValueError(f"test 图片路径需要包含 images 或 images_后缀 目录：{images}")

    # Prefer the standard layout when a path contains both naming conventions.
    candidates.sort(key=lambda index: parts[index].casefold() != "images")
    label_dirs = [Path(*parts[:index], "labels" + parts[index][len("images"):], *parts[index + 1:])
                  for index in candidates]
    for labels in label_dirs:
        if labels.is_dir():
            return labels
    raise ValueError(f"找不到与 test 图片配对的 YOLO 标签目录：{label_dirs[0]}")


def scan_test_split(config_path, cancel=None):
    config_path = Path(config_path).expanduser().resolve(strict=True)
    try:
        import yaml
    except ImportError:
        from ultralytics.utils import YAML

        config = YAML.load(config_path)
    else:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict) or not isinstance(config.get("test"), str) or not config["test"].strip():
        raise ValueError("请选择将 test 指向图片目录的 YOLO data.yaml。")
    names = class_names(config.get("names"))
    if config.get("nc", len(names)) != len(names):
        raise ValueError("data.yaml 中的 nc 与类别名称数量不一致。")
    root = config_path.parent / (config.get("path") or "")
    images = (root / config["test"]).resolve()
    if not images.is_dir():
        raise ValueError(f"找不到 test 图片目录：{images}")
    labels = resolve_test_label_directory(images)

    samples = []
    counts = Counter()
    seen = set()
    for image in sorted(images.rglob("*")):
        check_cancelled(cancel)
        if image.suffix.lower() not in IMAGE_SUFFIXES or not image.is_file():
            continue
        relative = image.relative_to(images)
        stem = relative.with_suffix("").as_posix().casefold()
        if stem in seen:
            raise ValueError(f"有多张图片共享同一个 YOLO 标签：{relative}")
        seen.add(stem)
        annotation = labels / relative.with_suffix(".txt")
        boxes = read_test_boxes(annotation, len(names))
        counts.update(box["label"] for box in boxes)
        samples.append((relative, annotation if annotation.is_file() else None, boxes))
    if not samples or not counts:
        raise ValueError("测试集需要有效图片和至少一个有效的 YOLO 标注框。")
    return {
        "config": config_path, "images": images, "names": names, "samples": samples,
        "total": len(samples), "ok": sum(not boxes for _, _, boxes in samples),
        "missing_labels": sum(annotation is None for _, annotation, _ in samples), "counts": dict(counts),
    }


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def snapshot_test_split(dataset, staging, cancel):
    def save(source, target):
        before = file_version(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(source, target)
        if file_version(source) != before:
            raise ValueError(f"读取时文件发生变化：{source}")
        return digest(target)

    images = staging / "images/test"
    labels = staging / "labels/test"
    samples, evaluation_images = [], []
    for relative, annotation, boxes in dataset["samples"]:
        check_cancelled(cancel)
        image = images / relative
        record = {"image": relative.as_posix(), "image_sha256": save(dataset["images"] / relative, image),
                  "ok": not boxes}
        if annotation is not None:
            target = labels / relative.with_suffix(".txt")
            record.update(label=target.relative_to(labels).as_posix(), label_sha256=save(annotation, target))
            if read_test_boxes(target, len(dataset["names"])) != boxes:
                raise ValueError(f"测试标签已发生变化：{annotation}")
        samples.append(record)
        evaluation_images.append((image, boxes))
    config = staging / "data.yaml"
    fields = {"path": staging.as_posix(), "train": "images/test", "val": "images/test", "test": "images/test",
              "names": dataset["names"]}
    config.write_text("".join(f"{key}: {json.dumps(value, ensure_ascii=False)}\n" for key, value in fields.items()),
                      encoding="utf-8")
    return config, samples, evaluation_images


def evaluate_fixed_threshold(model, images, root, settings, options, class_count, cancel):
    counts = [Counter() for _ in range(class_count)]
    false_alarms = []
    issues, issue_truth = [], {}
    total_ok = 0
    for offset in range(0, len(images), settings.batch):
        check_cancelled(cancel)
        batch = images[offset:offset + settings.batch]
        results = model.predict(source=[str(path) for path, _ in batch], batch=settings.batch, conf=settings.ok_conf,
                                save=False, verbose=False, **options)
        if len(results) != len(batch):
            raise ValueError("测试图预测结果数量与输入不一致。")
        for (path, truth), result in zip(batch, results):
            name = path.relative_to(root).as_posix()
            boxes = result.boxes
            predictions = [{"label": int(category), "xyxy": coordinates, "score": score}
                           for category, coordinates, score in zip(boxes.cls.tolist(), boxes.xyxyn.tolist(),
                                                                   boxes.conf.tolist())]
            if not truth:
                total_ok += 1
                if predictions:
                    false_alarms.append(name)
            matches = match_boxes(predictions, truth)
            matched_truth = set(matches.values())
            for index, box in enumerate(predictions):
                counts[box["label"]]["tp" if index in matches else "fp"] += 1
                if index not in matches:
                    issues.append({"image": name, "type": "fp", "box": index, "label": box["label"]})
                    issue_truth[name] = truth
            for index, box in enumerate(truth):
                if index not in matched_truth:
                    counts[box["label"]]["fn"] += 1
                    issues.append({"image": name, "type": "fn", "box": index, "label": box["label"]})
                    issue_truth[name] = truth
    check_cancelled(cancel)
    total = Counter()
    for count in counts:
        total.update(count)
    return {
        "detection": {"total": detection_metrics(total), "classes": [detection_metrics(count) for count in counts]},
        "false_alarms": false_alarms, "ok_false_alarm_count": len(false_alarms),
        "issues": issues, "issue_truth": issue_truth,
        "ok_false_alarm_rate": len(false_alarms) / total_ok if total_ok else None,
    }


def evaluate_checkpoint(factory, weight, config, dataset, images, settings, device, directory, cancel, update):
    if weight.suffix.lower() != ".pt" or not weight.is_file():
        raise ValueError("请选择存在的 .pt 检测权重。")
    before = file_version(weight)
    checksum = digest(weight)
    check_cancelled(cancel)
    model = factory(str(weight))
    check_cancelled(cancel)
    if file_version(weight) != before:
        raise ValueError("读取时权重文件发生变化。")
    if model.task != "detect" or class_names(model.names) != dataset["names"]:
        raise ValueError("权重必须是目标检测模型，类别名称及顺序需要与 data.yaml 一致。")

    seen = []
    model.add_callback("on_val_batch_end", lambda _: check_cancelled(cancel))
    model.add_callback("on_val_end", lambda validator: seen.append(validator.seen))
    options = {"imgsz": settings.imgsz, "iou": settings.iou, "device": device, "rect": False, "agnostic_nms": False,
               "max_det": 300}
    update("计算 YOLO 检测指标")
    metrics = model.val(data=str(config), split="test", batch=settings.batch, conf=MAP_CONF, workers=0,
                        plots=True, project=str(directory.parent), name=directory.name, exist_ok=False, **options)
    check_cancelled(cancel)
    counts = {index: int(count) for index, count in enumerate(metrics.nt_per_class) if count}
    if seen != [dataset["total"]] or counts != dataset["counts"]:
        raise ValueError("YOLO 实际评估的图片数或标注框数与预检不一致，请检查损坏图片或重复、无效的标注。")

    update("统计正确检出、误检、漏检及 OK 图误报")
    detection = evaluate_fixed_threshold(model, images, config.parent / "images/test", settings, options,
                                         len(dataset["names"]), cancel)

    keys = ("precision", "recall", "map50", "map")
    classes = {int(category): dict(zip(keys, map(float, metrics.box.class_result(position))))
               for position, category in enumerate(metrics.box.ap_class_index)}
    return {
        "weights_sha256": checksum, "metrics": dict(zip(keys, map(float, metrics.box.mean_results()))),
        "classes": classes, "inference_ms": float(metrics.speed["inference"]),
        "output": Path(metrics.save_dir).name, **detection,
    }


def run_yolo_tests(config_path, weights, settings, output, cancel=None, *, progress=lambda _: None):
    progress("预检测试图片和 YOLO 标签")
    dataset = scan_test_split(config_path, cancel)
    weights = [Path(path).expanduser().resolve() for path in weights]
    if not weights:
        raise ValueError("请选择至少一份 .pt 权重。")
    factory = yolo_factory()
    device = settings.device
    if device == "auto":
        import torch

        device = "0" if torch.cuda.is_available() else "cpu"
    output.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="test-", dir=output))
    report = {
        "created_at": timestamp(), "data": str(dataset["config"]), "images": str(dataset["images"]), "split": "test",
        "total": dataset["total"], "ok": dataset["ok"], "missing_labels": dataset["missing_labels"],
        "names": dataset["names"], "counts": dataset["counts"], "ultralytics": version("ultralytics"),
        "settings": {**asdict(settings), "device": device, "map_conf": MAP_CONF, "match_iou": MATCH_IOU,
                     "rect": False, "max_det": 300},
        "results": [], "status": "running",
    }
    with TemporaryDirectory(prefix=".test-data-", dir=directory) as temp:
        progress("保存本轮测试图片和标签快照")
        config, samples, images = snapshot_test_split(dataset, Path(temp), cancel)
        write_json(directory / "samples.json", samples)
        try:
            for index, weight in enumerate(weights, start=1):
                check_cancelled(cancel)

                def update(phase):
                    progress(f"{index} / {len(weights)} · {phase} · {weight}")

                result = {"weights": str(weight)}
                try:
                    update("加载权重")
                    result.update(evaluate_checkpoint(factory, weight, config, dataset, images, settings, device,
                                                      directory / f"model-{index:02d}", cancel, update))
                except CancelledError:
                    raise
                except Exception as error:
                    result["error"] = str(error) or type(error).__name__
                report["results"].append(result)
                write_json(directory / "comparison.json", report)
        except CancelledError:
            report["status"] = "cancelled"
        else:
            report["status"] = "completed"
        write_json(directory / "comparison.json", report)
    return directory
