"""Read saved IPC frame decisions and score completed production reviews."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path, PureWindowsPath

from .evaluation import metrics, number, timestamp
from .file_io import IMAGE_FORMATS, file_version, open_image, read_json, write_json
from .manual_review import ReviewStore, validate_review
from .progress import data_worker_map, measured
from .store import Runs, local_path


IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
FRAME_DECISIONS = {"OK", "NG", "ERROR", "INVALID", "SKIP"}


def original_image(source, sidecar, data):
    stem = sidecar.stem.removesuffix("_annotated")
    sibling = next((sidecar.with_name(stem + ext) for ext in IMAGE_SUFFIXES
                    if sidecar.with_name(stem + ext).is_file()), None)
    if sibling is not None:
        return sibling
    raw_path = data.get("image_path")
    if isinstance(raw_path, str) and raw_path.strip():
        stored = PureWindowsPath(raw_path)
        candidates = [sidecar.parent / stored.name, Path(raw_path)]
        if not stored.anchor:
            candidates.append(source / Path(*stored.parts))
        for candidate in candidates:
            path = candidate.resolve()
            if (path.is_relative_to(source) and path.suffix.lower() in IMAGE_SUFFIXES
                    and not path.stem.lower().endswith("_annotated") and path.is_file()):
                return path
    raise ValueError("找不到原图；请保留同名图片及其目录结构。")


def production_boxes(data, size):
    rows = data.get("decision_defect_list")
    if not isinstance(rows, list):
        raise ValueError("缺少有效的 decision_defect_list。")
    boxes = []
    for index, item in enumerate(rows, 1):
        if not isinstance(item, dict):
            raise ValueError(f"第 {index} 个缺陷的记录无效。")
        coordinates = item.get("bbox", item.get("bbox_xyxy"))
        if not isinstance(coordinates, list) or len(coordinates) != 4 or not all(map(number, coordinates)):
            raise ValueError(f"第 {index} 个缺陷的框坐标无效。")
        x1, y1, x2, y2 = coordinates
        if not (0 <= x1 < x2 <= size[0] and 0 <= y1 < y2 <= size[1]):
            raise ValueError(f"第 {index} 个缺陷的框超出原图范围或面积为零。")
        classes = (item.get(key) for key in ("classification_type", "class_name", "defect_type"))
        final_class = next((value.strip() for value in classes if isinstance(value, str)
                            and value.strip().casefold() not in {"", "unknown", "unclassified"}), "未分类")
        box = {"label": final_class, "xyxy": coordinates}
        score = item.get("classification_confidence", item.get("confidence"))
        if number(score) and 0 <= score <= 1:
            box["score"] = score
        boxes.append(box)
    return boxes


def import_frames(source, *, progress=None, workers=1):
    records = []
    anomalies = []
    seen_images = set()
    seen_frames = set()
    def inspect(sidecar):
        relative = sidecar.relative_to(source).as_posix()
        try:
            data = read_json(sidecar)
        except (OSError, ValueError) as error:
            if sidecar.stem.casefold().startswith("frame_"):
                issue = {"file": relative, "decision": "", "reason": f"无法读取逐帧 JSON：{error}"}
                return None, (), None, issue
            return None, (), None, None
        if not isinstance(data, dict) or "decision_result" not in data or "camera_id" not in data:
            return None, (), None, None
        decision = str(data.get("decision_result") or "").strip().upper()
        if decision not in FRAME_DECISIONS or str(data.get("decision_mode", "")).casefold() == "random_test":
            return None, (), None, None
        name, identity = None, ()
        try:
            if decision not in {"OK", "NG"} or data.get("decision_skip_frame") or data.get("manual_inspection_required"):
                raise ValueError(str(data.get("decision_error_code") or "生产未给出可评分的 OK/NG 结果。"))
            image = original_image(source, sidecar, data).resolve()
            name = image.relative_to(source).as_posix()
            identity = tuple(str(data.get(key) or "").strip() for key in ("session_id", "node_id", "camera_id"))
            identity += (str(data.get("frame_id") or data.get("image_id") or "").strip(),)
            version = file_version(image)
            with open_image(image, formats=IMAGE_FORMATS) as original:
                if original.getexif().get(274, 1) != 1:
                    raise ValueError("原图含 EXIF 旋转信息，无法可靠比对框坐标。")
                size = list(original.size)
            if file_version(image) != version:
                raise ValueError("导入期间原图发生变化。")
            boxes = production_boxes(data, size)
            record = {"image": name, "state": "ok", "version": version, "size": size,
                      "boxes": len(boxes), "production_boxes": boxes, "decision": decision,
                      "sidecar": relative, "route": str(data.get("decision_route") or "")}
            return name, identity, record, None
        except (OSError, ValueError, OverflowError) as error:
            return name, identity, None, {"file": relative, "decision": decision, "reason": str(error)}

    sidecars = sorted(source.rglob("*.json"))
    with data_worker_map(workers) as process:
        for name, identity, record, issue in measured(process(inspect, sidecars), progress, total=len(sidecars)):
            if name in seen_images or (all(identity) and identity in seen_frames):
                duplicate = issue if issue is not None else {"file": record["sidecar"], "decision": record["decision"]}
                anomalies.append({**duplicate, "reason": "此帧已导入，重复记录已跳过。"})
            elif issue is not None:
                anomalies.append(issue)
            elif record is not None:
                records.append(record)
                seen_images.add(name)
                if all(identity):
                    seen_frames.add(identity)
    return records, anomalies


class ProductionRuns(Runs):
    """Keep imported snapshots and review edits in the evaluation workspace."""

    @staticmethod
    def summarize(run, _active):
        if (run["status"] != "completed" or type(run.get("total")) is not int
                or not isinstance(run.get("anomalies"), list)):
            raise ValueError("生产导入记录无效。")
        if any(
            record.get("decision") not in ("OK", "NG")
            or not isinstance(record.get("production_boxes"), list)
            or any(not isinstance(box, dict) or not isinstance(box.get("label"), str)
                   for box in record["production_boxes"])
            for record in run["images"]
        ):
            raise ValueError("生产逐帧记录无效。")
        return {key: run[key] for key in ("id", "source", "created_at", "status", "total")}

    def import_directory(self, value, *, progress=None, workers=1):
        source = local_path(value, "生产会话目录")
        if not source.is_dir():
            raise ValueError(f"找不到生产会话目录：{source}")
        records, anomalies = import_frames(source, progress=progress, workers=workers)
        if not records and not anomalies:
            raise ValueError("未找到 pcb_0915 的生产逐帧 JSON。请选择含原图和同名 JSON 的会话目录。")
        snapshot = {"source": str(source), "images": records, "anomalies": anomalies}
        digest = sha256(json.dumps(snapshot, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
        run_id = digest[:12]
        with self.lock:
            path = self.directory(run_id) / "manifest.json"
            if not path.is_file():
                write_json(path, {**snapshot, "id": run_id, "total": len(records),
                                  "status": "completed", "created_at": timestamp()})
        return run_id


def calculate_production_report(store, run_id, *, progress=None, workers=1):
    run = store.manifest(run_id)
    reviews = ReviewStore(store.directory(run_id)).load()
    counts = defaultdict(Counter)
    totals = Counter()
    issues = []
    reviewed_truth = {}
    anomalies = list(run["anomalies"])
    def verify(record):
        name = record["image"]
        review = reviews.get(name, (0, {}))[1]
        if not review.get("confirmed"):
            return record, None, None
        try:
            if file_version(Path(run["source"]) / name) != record["version"]:
                raise ValueError("原图在导入后发生变化，请重新导入。")
            validate_review(record, record["production_boxes"], review, production=True)
        except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
            return record, None, {"file": record["sidecar"], "decision": record["decision"], "reason": str(error)}
        return record, review, None

    def verified_records():
        # Keep progress tied to the ordered reduction, including unreviewed records.
        with data_worker_map(workers) as process:
            yield from process(verify, run["images"])

    for record, review, error in measured(verified_records(), progress, total=len(run["images"])):
        if error is not None:
            anomalies.append(error)
            totals["invalid_reviews"] += 1
        if review is None:
            continue
        name = record["image"]
        predictions = record["production_boxes"]
        totals["reviewed"] += 1
        totals["reviewed_ok"] += record["decision"] == "OK"
        totals["reviewed_empty"] += not predictions
        truth = review.get("fine_truth", {})
        truth_boxes = list(review["missed"])
        first_issue = len(issues)
        for index, (box, verdict) in enumerate(zip(predictions, review["decisions"])):
            prediction = box["label"]
            totals[verdict] += 1
            if verdict == "wrong_class":
                actual = truth[str(index)]
                counts[prediction]["fp"] += 1
                counts[actual]["fn"] += 1
            else:
                actual = prediction if verdict == "tp" else ""
                counts[prediction][verdict] += 1
            if actual:
                truth_boxes.append({"label": actual, "xyxy": box["xyxy"]})
            if verdict != "tp":
                issues.append({"type": verdict, "image": name, "box": index, "decision": record["decision"],
                               "predicted": prediction, "actual": actual})
        for index, missed in enumerate(review["missed"], len(predictions)):
            totals["fn"] += 1
            counts[missed["label"]]["fn"] += 1
            issues.append({"type": "fn", "image": name, "box": index, "decision": record["decision"],
                           "predicted": "", "actual": missed["label"]})
        if len(issues) > first_issue:
            reviewed_truth[name] = {"version": record["version"], "truth": truth_boxes}

    detected = totals["tp"] + totals["wrong_class"]
    defects = detected + totals["fn"]
    return {
        "total": run["total"], "reviewed": totals["reviewed"],
        "pending": run["total"] - totals["reviewed"] - totals["invalid_reviews"],
        "reviewed_ok": totals["reviewed_ok"], "reviewed_empty": totals["reviewed_empty"],
        "detected": detected, "defects": defects, "classified_correctly": totals["tp"],
        "detection_recall": detected / defects if defects else None,
        "classification_accuracy": totals["tp"] / detected if detected else None,
        "classes": [{"label": name, **metrics(counts[name])} for name in sorted(counts)],
        "issues": issues, "anomalies": anomalies, "reviewed_truth": reviewed_truth,
    }
