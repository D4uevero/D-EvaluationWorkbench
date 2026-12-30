"""Persist selected evaluation findings and turn confirmed selections into a data batch."""

from pathlib import Path

from PIL import Image

from .classification import NORMAL, display_label
from .dataset_catalog import Dataset
from .dataset_processing import result_directory
from .file_io import file_version, read_json, write_json
from .grid import IMAGE_SUFFIXES
from .paths import allocate_image_name
from .progress import data_worker_map, measured
from .tasks import check_cancelled
from .training_export import CLASS_IDS, copy_image, source_file
from .training_transforms import coarse_label, parse_rectangles
from .yolo_test import digest
from .xanylabeling import annotation_document, paired_image, rectangle_shape


FINDINGS = {"fp": "误检", "fn": "漏检", "false_alarm": "分类误检", "missed_defect": "分类漏检",
            "wrong_class": "错类"}


def detection_feedback(report, indices):
    result = []
    for index in indices:
        issue = report["issues"][index]
        image = report["images"][issue["image_index"]]
        truth = image.get("truth")
        if truth is not None and "decisions" in image:
            truth = [*truth, *(box for box, decision in zip(image["predictions"], image["decisions"])
                               if decision == "tp")]
        if image.get("annotation_missing") and "confirmed_ok" not in report.get("summary", {}):
            truth = None
        if report.get("tile_comparison") and truth is not None:
            truth = [{**box, "label": box.get("full_label", box["label"])} for box in truth]
        box = (image["predictions"] if issue["type"] == "fp" else image["truth"])[issue["box_index"]]
        result.append({"root": report["source"], "image": image["image"], "version": image.get("version"),
                       "report": report.get("id", report["run_id"]), "kind": issue["type"], "box": issue["box_index"],
                       "label": box["label"], "truth": truth, "annotations": report.get("annotations")})
        if "annotation" in image:
            result[-1]["annotation"] = image["annotation"]
    return result


def classification_feedback(report, selected, run):
    versions = {image["image"]: image.get("version") for image in run["images"]}
    entries = []
    for item in selected:
        truth = item["truth"]
        draft = None
        if truth and truth != NORMAL:
            full_label = truth if coarse_label(truth) in CLASS_IDS else f"{item['route']};{truth}"
            draft = rectangle_shape(full_label, item["xyxy"])
        entries.append({"root": report["source"], "image": item["image"], "version": versions.get(item["image"]),
                        "report": report["id"], "kind": item["top1_outcome"], "box": item["box_index"],
                        "label": f"{display_label(item['predicted'])} → {display_label(truth)}",
                        "truth": None, "draft_shape": draft})
    return entries


def production_feedback(report, selected, run):
    return [{"root": run["source"], "image": item["image"], "report": f"production-{run['id']}",
             "kind": item["type"], "box": item["box"],
             "label": f"{item['predicted'] or '—'} → {item['actual'] or '—'}",
             **report["reviewed_truth"][item["image"]]} for item in selected]


def test_split_feedback(report, result, directory, selected):
    snapshots = {row["image"]: row for row in read_json(directory / "samples.json")}
    classes = report["names"]
    return [{"root": report["images"], "image": item["image"], "sha256": snapshots[item["image"]]["image_sha256"],
             "report": f"{directory.name}/{result['weights']}", "kind": item["type"], "box": item["box"],
             "label": classes[item["label"]], "truth": [
                 {"label": classes[box["label"]], "xyxy": box["xyxy"]} for box in result["issue_truth"][item["image"]]
             ], "normalized": True} for item in selected]


def prepare_feedback_batch(records, destination, cancel=None, *, progress=None, workers=1):
    groups = {}
    for record in records:
        groups.setdefault((record["root"], record["image"]), []).append(record)
    used = set()
    output_records, errors = [], []
    with result_directory(destination, "评估补充数据", *(root for root, _ in groups)) as (stage, final):
        def inspect(entry):
            (root, relative), findings = entry
            check_cancelled(cancel)
            reserve_name = False
            try:
                root = Path(root).resolve()
                source = source_file(root, relative, IMAGE_SUFFIXES)
                version = file_version(source)
                if any(row.get("version") and row["version"] != version for row in findings):
                    # A newer finding can confirm the current image even if an older finding has gone stale.
                    findings = [row for row in findings if row.get("version") == version]
                    if not findings:
                        raise ValueError("评估后原图已变化，请重新评估。")
                if any(row.get("sha256") for row in findings):
                    actual_digest = digest(source)
                    findings = [row for row in findings if not row.get("sha256") or row["sha256"] == actual_digest]
                    if not findings:
                        raise ValueError("原图与本次测试集评估的快照不一致。")
                with Image.open(source) as image:
                    size = image.size
                current_truth = next((row for row in reversed(findings) if row.get("truth") is not None), None)
                reserve_name = True
                raw = None
                if current_truth is not None:
                    width, height = size
                    scale = (width, height, width, height) if current_truth.get("normalized") else (1, 1, 1, 1)
                    raw = annotation_document(source.name, size, [
                        rectangle_shape(box["label"], [value * axis for value, axis in zip(box["xyxy"], scale)])
                        for box in current_truth["truth"]
                    ])
                    annotation_root = current_truth.get("annotations")
                    if annotation_root:
                        annotation = Path(annotation_root).resolve() / (
                            current_truth.get("annotation") or Path(relative).with_suffix(".json")
                        )
                        if annotation.is_file():
                            try:
                                label_root = Path(annotation_root).resolve()
                                existing = read_json(source_file(label_root, annotation.relative_to(label_root), {".json"}))
                                if (isinstance(existing, dict) and paired_image(existing, [source.name]) and
                                        not existing.get("pcb_preannotation_pending")):
                                    parsed = parse_rectangles(existing, size)
                                    expected = [(box["label"], tuple(box["xyxy"])) for box in current_truth["truth"]]
                                    actual = [(box.label, (box.left, box.top, box.right, box.bottom)) for box in parsed]
                                    if sorted(actual) == sorted(expected):
                                        raw = existing
                            except (OSError, ValueError, RecursionError):
                                pass
                else:
                    # These findings identify individual boxes. An existing source label can
                    # be reviewed as a draft, with the same confirmation gate as model labels.
                    annotation = source.with_suffix(".json")
                    if annotation.is_file():
                        try:
                            existing = read_json(source_file(root, annotation.relative_to(root), {".json"}))
                            if isinstance(existing, dict) and paired_image(existing, [source.name]):
                                parse_rectangles(existing, size)
                                raw = {**existing, "pcb_preannotation_pending": True}
                        except (OSError, ValueError, RecursionError):
                            pass
                    if raw is None:
                        drafts = {row["box"]: row["draft_shape"] for row in findings if row.get("draft_shape")}
                        raw = annotation_document(source.name, size, list(drafts.values()))
                        raw["pcb_preannotation_pending"] = True
                if any(coarse_label(shape["label"]) not in CLASS_IDS for shape in raw["shapes"]):
                    raw["pcb_preannotation_pending"] = True
            except (OSError, ValueError, TypeError, Image.DecompressionBombError) as error:
                return relative, reserve_name, None, f"{relative}：{error}"
            return relative, reserve_name, (source, version, raw, findings), None

        def destinations(inspected):
            for relative, reserve_name, item, error in inspected:
                name = allocate_image_name(Path(relative), used) if reserve_name else None
                yield name, item, error

        def publish(entry):
            name, item, error = entry
            if error is not None:
                return None, error
            check_cancelled(cancel)
            source, version, raw, findings = item
            output = stage / "data" / name
            output.parent.mkdir(parents=True, exist_ok=True)
            copy_image(source, output)
            if file_version(source) != version:
                raise ValueError(f"准备补充数据时原图已发生变化：{source}")
            write_json(output.with_suffix(".json"), {**raw, "imagePath": output.name, "imageData": None,
                                                     "pcb_origin_image": str(source),
                                                     "pcb_feedback": list(dict.fromkeys(
                                                         f"{FINDINGS[row['kind']]} {row['label']}" for row in findings
                                                     ))})
            return {"image": name.as_posix(), "origin_image": str(source), "findings": findings,
                    "needs_review": bool(raw.get("pcb_preannotation_pending"))}, None

        with data_worker_map(workers, cancel=cancel) as process:
            results = process(publish, destinations(process(inspect, groups.items())))
            for record, error in measured(results, progress, total=len(groups)):
                if error is not None:
                    errors.append(error)
                else:
                    output_records.append(record)
        if not output_records:
            raise ValueError("没有可加入补充批次的图片。\n" + "\n".join(errors[:10]))
        check_cancelled(cancel)
        write_json(stage / "result_manifest.json", {"workbench_result": "feedback", "version": 1,
                                                  "samples": output_records, "issues": errors})
    return Dataset.from_paths(final / "data", final.name), output_records, errors


class FeedbackQueue:
    def __init__(self, path):
        self.path = path

    def load(self):
        return read_json(self.path)["items"] if self.path.is_file() else []

    def add(self, records):
        def key(row):
            return row["root"], row["image"], row["report"], row["kind"], row["box"]

        records = list(records)
        prior = {key(row): row for row in self.load()}
        count = len(prior)
        prior.update((key(row), row) for row in records)
        write_json(self.path, {"version": 1, "items": list(prior.values())})
        return len(prior) - count
