"""Route detection crops through the production-style fine classifiers."""

from collections import defaultdict
from hashlib import file_digest
from math import isfinite
from pathlib import Path


ROUTES = ("banmian", "guanchuan", "hanmian")
NORMAL = "__normal__"
OK_NAMES = {"ok", "normal", "good", "pass", "background", "none", "no_defect"}
STATUS_NAMES = {"defect": "缺陷", "normal": "正常", "manual": "转人工", "error": "分类失败", "unrouted": "未分类"}
CLASSIFICATION_OUTCOMES = {
    "correct": "分类正确",
    "wrong_class": "分类错误",
    "missed_defect": "分类漏检",
    "false_alarm": "分类误检",
}


def normalized(name):
    return str(name).strip().lower().replace("-", "_").replace(" ", "_")


def fine_label(name):
    return NORMAL if normalized(name) in OK_NAMES else str(name).strip()


def display_label(name):
    return "无缺陷" if name == NORMAL else (name or "—")


def classification_outcome(truth, predicted):
    if truth is None or predicted is None:
        return None
    if truth == predicted:
        return "correct"
    if predicted == NORMAL:
        return "missed_defect"
    if truth == NORMAL:
        return "false_alarm"
    return "wrong_class"


def validate_models(values, detection_confidence):
    if not isinstance(values, dict) or not values:
        raise ValueError("请配置至少一个分类模型。")
    models = {}
    for route, spec in values.items():
        if route not in ROUTES or not isinstance(spec, dict):
            raise ValueError(f"分类模型配置无效：{route}")
        raw_path = spec.get("weights")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError(f"请选择 {route} 的分类权重。")
        weights = Path(raw_path.strip().strip('"')).expanduser().resolve()
        if not weights.is_file() or weights.suffix.lower() != ".pt":
            raise ValueError(f"{route} 分类权重无效：{weights}")
        size = spec.get("imgsz", 512)
        if type(size) is not int or size < 32:
            raise ValueError(f"{route} 分类尺寸必须是至少 32 的整数。")
        specified = spec.get("confidence")
        confidence = detection_confidence if specified is None else specified
        if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
            raise ValueError(f"{route} 分类置信度必须在 0 到 1 之间。")
        models[route] = {"weights": str(weights), "imgsz": size, "confidence": float(confidence),
                         "inherit_confidence": specified is None}
    return models


class RegionClassifiers:
    def __init__(self, specs, load_model):
        self.specs = specs
        self.models = {}
        cache = {}
        for route, spec in specs.items():
            path = Path(spec["weights"])
            if path not in cache:
                before = path.stat()
                with path.open("rb") as stream:
                    checksum = file_digest(stream, "sha256").hexdigest()
                model = load_model(str(path))
                after = path.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise ValueError(f"加载时分类权重文件发生变化：{path}")
                if model.task != "classify":
                    raise ValueError(f"{route} 需要分类权重，当前模型任务为 {model.task}。")
                cache[path] = model, checksum
            model, checksum = cache[path]
            self.models[route] = model
            names = model.names
            spec["names"] = [str(name) for name in (names.values() if isinstance(names, dict) else names)]
            spec["weights_sha256"] = checksum

    def mark_input_error(self, shapes, reason):
        for shape in shapes:
            route = normalized(shape["label"])
            if route in self.models:
                shape["classification"] = {"route": route, "status": "error", "reason": reason}
            else:
                shape["classification"] = {"route": route, "status": "unrouted"}

    def annotate(self, rgb, shapes):
        import numpy as np

        width, height = rgb.size
        bgr = np.asarray(rgb)[:, :, ::-1]
        grouped = defaultdict(list)
        for shape in shapes:
            route = normalized(shape["label"])
            if route not in self.models:
                shape["classification"] = {"route": route, "status": "unrouted"}
                continue
            xs, ys = zip(*shape["points"])
            x1, x2 = (max(0, min(width, int(round(x)))) for x in (min(xs), max(xs)))
            y1, y2 = (max(0, min(height, int(round(y)))) for y in (min(ys), max(ys)))
            if x1 >= x2 or y1 >= y2:
                shape["classification"] = {"route": route, "status": "error", "reason": "分类裁块为空"}
                continue
            grouped[route].append((shape, (x1, y1, x2, y2)))
        for route, items in grouped.items():
            self.predict_route(route, bgr, items)

    def predict_route(self, route, bgr, items):
        import numpy as np

        model = self.models[route]
        spec = self.specs[route]
        # Limit each forward to keep cropped images and classifier tensors bounded.
        for offset in range(0, len(items), 32):
            batch = items[offset:offset + 32]
            crops = [np.ascontiguousarray(bgr[y1:y2, x1:x2]) for _, (x1, y1, x2, y2) in batch]
            try:
                results = list(model.predict(source=crops[0] if len(crops) == 1 else crops,
                                             imgsz=spec["imgsz"], verbose=False, save=False))
                if len(results) != len(batch):
                    raise ValueError("分类结果数与裁块数不一致。")
            except Exception as error:
                for shape, _ in batch:
                    shape["classification"] = {"route": route, "status": "error", "reason": str(error)}
                continue
            for (shape, _), result in zip(batch, results):
                try:
                    index = int(result.probs.top1)
                    score = float(result.probs.top1conf)
                    name = str((getattr(result, "names", None) or model.names)[index])
                    if not isfinite(score) or not 0 <= score <= 1 or not name.strip():
                        raise ValueError("分类置信度或类别无效。")
                    status = "manual" if score < spec["confidence"] else (
                        "normal" if normalized(name) in OK_NAMES else "defect"
                    )
                    shape["classification"] = {"route": route, "status": status, "label": name, "confidence": score}
                except (AttributeError, TypeError, KeyError, IndexError, ValueError) as error:
                    shape["classification"] = {"route": route, "status": "error", "reason": str(error)}
