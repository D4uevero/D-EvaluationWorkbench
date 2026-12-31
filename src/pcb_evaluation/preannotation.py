"""Generate batches of LabelMe annotations for manual review."""

from concurrent.futures import CancelledError
from contextlib import ExitStack
from dataclasses import asdict, dataclass
import math
from pathlib import Path

from PIL import Image

from .crop_geometry import CropGeometry
from .dataset_catalog import Dataset, scan_labelme
from .dataset_processing import result_directory
from .file_io import file_version, read_json, write_json
from .grid import IMAGE_SUFFIXES
from .paths import allocate_image_name
from .progress import data_worker_map
from .tasks import check_cancelled
from .training_export import copy_image, source_file
from .xanylabeling import annotation_document, rectangle_shape


@dataclass(frozen=True)
class PreannotationSettings:
    task: str = "detect"
    size: int = 640
    confidence: float = 0.25
    iou: float = 0.7
    batch: int = 4
    device: str = ""
    only_missing: bool = True
    tiled_inference: bool = False
    tile_rows: int = 2
    tile_columns: int = 3


def preannotation_images(dataset):
    """Recover a registered batch's image list from its output manifest."""
    root = Path(dataset.root)
    if dataset.kind != "labelme" or root.name != "data" or (dataset.images, dataset.annotations) != (".", "."):
        return None
    try:
        record = read_json(root.parent / "result_manifest.json")
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(record, dict) or record.get("workbench_result") != "preannotation":
        return None
    samples = record.get("samples")
    if not isinstance(samples, list) or not samples:
        return None
    images = [sample.get("image") if isinstance(sample, dict) else None for sample in samples]
    return frozenset(images) if all(isinstance(image, str) and image for image in images) else None


def result_shapes(result, size, task):
    width, height = size
    if tuple(result.orig_shape) != (height, width):
        raise ValueError("推理结果尺寸与原图不一致。")
    if result.boxes is None:
        return []
    masks = result.masks.xy if task == "segment" and result.masks is not None else ()
    shapes = []
    for index, (box, confidence, category) in enumerate(zip(
        result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()
    )):
        if not all(math.isfinite(value) for value in (*box, confidence, category)):
            raise ValueError("模型结果包含非有限坐标、置信度或类别。")
        name = str(result.names[int(category)]).strip()
        if not name:
            raise ValueError("模型结果包含空类别。")
        x1, x2 = sorted(min(width, max(0.0, x)) for x in (box[0], box[2]))
        y1, y2 = sorted(min(height, max(0.0, y)) for y in (box[1], box[3]))
        if x1 == x2 or y1 == y2:
            continue
        shape = rectangle_shape(name, (x1, y1, x2, y2))
        if index < len(masks):
            points = [[min(width, max(0.0, float(x))), min(height, max(0.0, float(y)))]
                      for x, y in masks[index] if math.isfinite(x) and math.isfinite(y)]
            if len({(round(x, 6), round(y, 6)) for x, y in points}) >= 3:
                shape.update(points=points, shape_type="polygon")
        shape["confidence"] = confidence
        shapes.append(shape)
    return shapes


def predict_tiled(path, predict, settings, cancel):
    shapes = []
    with Image.open(path) as opened:
        image = opened.convert("RGB")
    with image:
        windows = CropGeometry.grid_windows(*image.size, settings.tile_rows, settings.tile_columns)
        for start in range(0, len(windows), settings.batch):
            check_cancelled(cancel)
            batch = windows[start:start + settings.batch]
            with ExitStack() as cleanup:
                tiles = [cleanup.enter_context(image.crop((left, top, left + width, top + height)))
                         for _, _, left, top, width, height in batch]
                try:
                    results = predict(tiles)
                except CancelledError:
                    raise
                except Exception:
                    if len(tiles) == 1:
                        raise
                    results = []
                    for tile in tiles:
                        check_cancelled(cancel)
                        results.extend(predict([tile]))
                for result, (_, _, left, top, width, height) in zip(results, batch):
                    check_cancelled(cancel)
                    for shape in result_shapes(result, (width, height), settings.task):
                        shape["points"] = [[x + left, y + top] for x, y in shape["points"]]
                        shapes.append(shape)
        return image.size, shapes


def preannotate(dataset, weights, destination, settings, cancel=None, *, progress=None, phase=None, workers=1,
               model_factory=None):
    if (settings.task not in {"detect", "segment"} or not 1 <= settings.batch <= 32 or settings.size < 32
            or not 0 <= settings.confidence <= 1 or not 0 <= settings.iou <= 1):
        raise ValueError("预标注参数无效。")
    if settings.tiled_inference and not all(isinstance(count, int) and 1 <= count <= 100
                                            for count in (settings.tile_rows, settings.tile_columns)):
        raise ValueError("预标注分块的行数和列数须为 1 至 100 的整数。")
    weights = Path(weights).resolve(strict=True)
    if not weights.is_file():
        raise ValueError("请选择可读取的本地模型权重。")
    scan = scan_labelme(dataset, cancel, progress=progress, workers=workers)
    missing = {row["file"] for row in scan.issues if row["type"] == "missing_annotation"}
    selected = [sample for sample in scan.samples if not sample.ambiguous and
                (not settings.only_missing or sample.image in missing)]
    if not selected:
        raise ValueError("当前数据集没有符合条件的图片。")
    if phase is not None:
        phase("正在分块推理并生成 LabelMe 标注…" if settings.tiled_inference else "正在批量推理并生成 LabelMe 标注…")
    if model_factory is None:
        from ultralytics import YOLO

        model_factory = YOLO
    check_cancelled(cancel)
    model = model_factory(str(weights))
    if model.task != settings.task:
        raise ValueError(f"权重的任务类型为 {model.task}，所选类型为 {settings.task}。")

    def predict(sources):
        args = {"imgsz": settings.size, "conf": settings.confidence, "iou": settings.iou,
                "batch": len(sources), "verbose": False, "save": False}
        if settings.device.strip():
            args["device"] = settings.device.strip()
        outputs = model.predict(source=sources, **args)
        if len(outputs) != len(sources):
            raise RuntimeError(f"模型返回 {len(outputs)} 个结果，共输入 {len(sources)} 张图片。")
        return outputs

    used, records, issues = set(), [], []

    def snapshot(sample):
        path = source_file(scan.root, sample.image, IMAGE_SUFFIXES)
        return path, file_version(path)

    def whole_image_predictions(paths):
        try:
            return predict([str(path) for path in paths])
        except CancelledError:
            raise
        except Exception:
            predictions = []
            for path in paths:
                check_cancelled(cancel)
                try:
                    predictions.extend(predict([str(path)]))
                except CancelledError:
                    raise
                except Exception as error:
                    predictions.append(None)
                    issues.append(f"{path}：{error}")
            return predictions

    def plan(group, snapshots, predictions):
        for index, (sample, (source, version)) in enumerate(zip(group, snapshots)):
            check_cancelled(cancel)
            try:
                if settings.tiled_inference:
                    size, shapes = predict_tiled(source, predict, settings, cancel)
                else:
                    prediction = predictions[index]
                    if prediction is None:
                        yield None
                        continue
                    with Image.open(source) as image:
                        size = image.size
                    shapes = result_shapes(prediction, size, settings.task)
            except CancelledError:
                raise
            except Exception as error:
                issues.append(f"{sample.image}：{error}")
                yield None
                continue
            relative = allocate_image_name(Path(sample.image), used)
            yield sample, source, version, size, shapes, relative

    with (
        result_directory(destination, "模型预标注", scan.root) as (stage, final),
        data_worker_map(workers, cancel=cancel) as process,
    ):
        def publish(entry):
            if entry is None:
                return None
            sample, source, version, size, shapes, relative = entry
            check_cancelled(cancel)
            output = stage / "data" / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            copy_image(source, output)
            if file_version(source) != version:
                raise ValueError(f"推理期间原图已变化：{source}")
            document = annotation_document(output.name, size, shapes)
            origin = sample.origin or str(source)
            document.update(pcb_preannotation_pending=True, pcb_origin_image=origin)
            write_json(output.with_suffix(".json"), document)
            return {"image": relative.as_posix(), "origin_image": origin, "shapes": len(shapes)}

        if progress:
            progress(0, len(selected))
        for start in range(0, len(selected), settings.batch):
            check_cancelled(cancel)
            group = selected[start:start + settings.batch]
            snapshots = list(process(snapshot, group))
            paths = [path for path, _ in snapshots]
            predictions = None if settings.tiled_inference else whole_image_predictions(paths)
            for index, record in enumerate(process(publish, plan(group, snapshots, predictions)), 1):
                if record is not None:
                    records.append(record)
                if progress:
                    progress(start + index, len(selected))
        if not records:
            raise ValueError("没有生成预标注。\n" + "\n".join(issues[:8]))
        check_cancelled(cancel)
        write_json(stage / "result_manifest.json", {"workbench_result": "preannotation", "version": 1,
                                                  "weights": str(weights), "settings": asdict(settings),
                                                  "samples": records, "issues": issues})
    return final, [Dataset.from_paths(final / "data", final.name)], len(records), issues
