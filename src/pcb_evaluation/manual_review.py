"""Persist per-image decisions, compute metrics, and export confirmed labels."""

from collections import Counter, defaultdict
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from uuid import uuid4

from .classification import NORMAL, fine_label
from .evaluation import CLASSES, metrics, number, read_prediction_boxes, timestamp
from .file_io import file_version, write_json
from .progress import measured
from .xanylabeling import annotation_document, rectangle_shape


MANUAL_MODE = "manual_review"
MANUAL_REPORT_VERSION = 2


class ReviewConflict(ValueError):
    pass


def signature(boxes):
    return sha256(json.dumps(boxes, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def new_review(boxes):
    return {
        "prediction_signature": signature(boxes), "decisions": [None] * len(boxes),
        "missed": [], "confirmed": False,
    }


class ReviewStore:
    def __init__(self, run_dir):
        self.path = run_dir / "manual-review.sqlite3"

    def load(self):
        if not self.path.is_file():
            return {}
        with closing(sqlite3.connect(self.path)) as connection:
            return {
                name: (revision, json.loads(payload))
                for name, revision, payload in connection.execute("SELECT image, revision, payload FROM reviews")
            }

    def copy_to(self, run_dir):
        if self.path.is_file():
            target = ReviewStore(run_dir)
            uri = self.path.resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as source, closing(sqlite3.connect(target.path)) as destination:
                source.backup(destination)

    def save(self, image, revision, review):
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS reviews (
                    image TEXT PRIMARY KEY, revision INTEGER NOT NULL, payload TEXT NOT NULL
                )
            """)
            result = connection.execute("""
                INSERT INTO reviews(image, revision, payload) VALUES (?, ?, ?)
                ON CONFLICT(image) DO UPDATE SET revision = excluded.revision, payload = excluded.payload
                WHERE reviews.revision = excluded.revision - 1
            """, (image, revision + 1, json.dumps(review, ensure_ascii=False, allow_nan=False)))
            if result.rowcount != 1:
                raise ReviewConflict("此图的复核记录已在另一个窗口更新，已重新读取。")
        return revision + 1


def validated_fine_truth(predictions, review):
    if review["prediction_signature"] != signature(predictions):
        raise ValueError("预测框已发生变化，请重新推理后复核。")
    fine_truth = review.get("fine_truth", {})
    indices = {str(index) for index in range(len(predictions))}
    if not isinstance(fine_truth, dict) or any(
        index not in indices or not isinstance(label, str) or not label.strip()
        for index, label in fine_truth.items()
    ):
        raise ValueError("细分类真值记录无效。")
    return fine_truth


def production_label(label):
    return isinstance(label, str) and fine_label(label) not in ("", NORMAL, "正常", "无缺陷", "未分类")


def validate_review(record, predictions, review, *, production=False):
    corrected = validated_fine_truth(predictions, review)
    decisions = review["decisions"]
    options = (None, "tp", "fp", "wrong_class") if production else (None, "tp", "fp")
    if len(decisions) != len(predictions) or any(decision not in options for decision in decisions):
        raise ValueError("模型框的人工判定记录无效。")
    if production:
        expected = {str(index) for index, verdict in enumerate(decisions) if verdict == "wrong_class"}
        if corrected.keys() != expected or any(
            not production_label(actual) or actual.casefold() == predictions[int(index)]["label"].casefold()
            for index, actual in corrected.items()
        ):
            raise ValueError("类别判错必须填写与生产类别不同的实际缺陷类别。")
    if review["confirmed"] and None in decisions:
        raise ValueError("尚有模型框未判定。")
    width, height = record["size"]
    for box in review["missed"]:
        coordinates = box["xyxy"]
        label_valid = production_label(box["label"]) if production else box["label"] in CLASSES
        if not label_valid or len(coordinates) != 4 or not all(map(number, coordinates)):
            raise ValueError("漏检框类别或坐标无效。")
        x1, y1, x2, y2 = coordinates
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("漏检框超出原图边界。")


def confirmed_reviews(runs, run_id):
    run = runs.manifest(run_id)
    if run["status"] != "completed":
        raise ValueError("请选择已经完成的推理记录。")
    run_dir = runs.directory(run_id)
    drafts = ReviewStore(run_dir).load()
    successful = [record for record in run["images"] if record["state"] == "ok"]
    confirmed = {record["image"]: drafts[record["image"]][1] for record in successful
                 if drafts.get(record["image"], (0, {}))[1].get("confirmed")}
    return run, run_dir, successful, confirmed


def confirmed_predictions(run_dir, source, record, review):
    name = record["image"]
    try:
        if file_version(Path(source) / name) != record["version"]:
            raise ValueError("原图已发生变化，请重新推理。")
        predictions = read_prediction_boxes(run_dir, record)
        validate_review(record, predictions, review)
    except (OSError, ValueError, KeyError, OverflowError) as error:
        raise ValueError(f"{name}：{error}") from error
    return predictions


def export_review_annotations(runs, run_id, *, progress=None):
    run, run_dir, successful, confirmed = confirmed_reviews(runs, run_id)
    if not confirmed:
        raise ValueError("请至少确认一张图片后再导出人工标注。")
    exports = run_dir / "reviewed-annotations"
    exports.mkdir(parents=True, exist_ok=True)
    stamp = timestamp()[:19].replace("T", "_").replace(":", "-")
    destination = exports / f"{stamp}_{uuid4().hex[:8]}"
    with TemporaryDirectory(dir=exports) as staging:
        labels = Path(staging) / "labels"
        for record in measured(successful, progress):
            name = record["image"]
            if name not in confirmed:
                continue
            image = Path(name)
            if image.anchor or ".." in image.parts:
                raise ValueError(f"推理记录中的相对路径无效：{name}")
            review = confirmed[name]
            predictions = confirmed_predictions(run_dir, run["source"], record, review)
            truth = [box for box, decision in zip(predictions, review["decisions"]) if decision == "tp"]
            truth.extend(review["missed"])
            shapes = [rectangle_shape(box["label"], box["xyxy"]) for box in truth]
            document = annotation_document(image.name, record["size"], shapes)
            write_json(labels / image.with_suffix(".json"), document)
        labels.rename(destination)
    return destination, len(confirmed)


def calculate_manual_report(runs, run_id, *, progress=None):
    run, run_dir, successful, confirmed = confirmed_reviews(runs, run_id)
    records = run["images"]
    if not successful:
        raise ValueError("本次推理没有可复核的图片。")
    unconfirmed = len(successful) - len(confirmed)
    if not confirmed:
        raise ValueError("请至少确认一张图片后再计算复核指标。")

    counts = defaultdict(Counter)
    details = []
    issues = []
    reviewed_empty = 0
    for record in measured(records, progress):
        name = record["image"]
        result = {"image": name, "problems": []}
        details.append(result)
        if record["state"] == "failed":
            result["problems"].append(["inference_failed", f'推理失败：{record["error"]}'])
            continue
        if name not in confirmed:
            result["problems"].append(["review_pending", "待确认复核"])
            continue

        review = confirmed[name]
        predictions = confirmed_predictions(run_dir, run["source"], record, review)
        reviewed_empty += record["boxes"] == 0

        image_index = len(details) - 1
        missed = review["missed"]
        for index, (box, decision) in enumerate(zip(predictions, review["decisions"])):
            counts[box["label"]][decision] += 1
            if decision == "fp":
                issues.append({"type": decision, "image_index": image_index, "box_index": index})
        for index, box in enumerate(missed):
            counts[box["label"]]["fn"] += 1
            issues.append({"type": "fn", "image_index": image_index, "box_index": index})
        result.update(predictions=predictions, truth=missed, decisions=review["decisions"],
                      size=record["size"], version=record["version"])

    class_names = [*CLASSES, *sorted(counts.keys() - set(CLASSES))]
    total = Counter()
    for count in counts.values():
        total.update(count)
    empty = sum(record["boxes"] == 0 for record in successful)
    report = {
        "id": uuid4().hex[:12], "run_id": run_id, "version": MANUAL_REPORT_VERSION, "mode": MANUAL_MODE,
        "created_at": timestamp(), "source": run["source"], "weights": run["weights"],
        "weights_sha256": run["weights_sha256"],
        "parameters": {**run["inference"], "grid": [1, 1] if "tile_dataset" in run else [2, 3]},
        "summary": {
            "images": len(records), "inferred": len(successful), "evaluated": len(confirmed),
            "with_predictions": len(successful) - empty, "empty_predictions": empty,
            "inference_failed": len(records) - len(successful),
            "review_pending": unconfirmed, "reviewed_empty_predictions": reviewed_empty,
        },
        "overall": metrics(total),
        "classes": [{"label": name, **metrics(counts[name])} for name in class_names],
        "images": details, "issues": issues,
    }
    write_json(run_dir / "reports" / f"{report['id']}.json", report)
    return report
