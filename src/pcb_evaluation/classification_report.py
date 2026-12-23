"""Summarize classifier outputs and optional human fine-category truth."""

from collections import Counter
from pathlib import Path
from uuid import uuid4

from .classification import CLASSIFICATION_OUTCOMES, classification_outcome, fine_label
from .evaluation import metrics, read_prediction_data, timestamp
from .file_io import file_version, write_json
from .manual_review import ReviewStore, validated_fine_truth
from .progress import measured


def count_outcomes(scored):
    counts = Counter(classification_outcome(item["truth"], item["predicted"]) for item in scored)
    return {outcome: counts[outcome] for outcome in CLASSIFICATION_OUTCOMES}


def summarize(items, configured_labels):
    predictions = Counter(item["predicted"] for item in items if item["predicted"] is not None)
    reviewed = [item for item in items if item["truth"] is not None]
    scored = [item for item in reviewed if item["predicted"] is not None]
    automatic = [item for item in items if item["status"] in ("normal", "defect")]
    automatic_scored = [item for item in scored if item["status"] in ("normal", "defect")]
    top1_outcomes = count_outcomes(scored)
    automatic_outcomes = count_outcomes(automatic_scored)
    confusion = Counter((item["truth"], item["predicted"]) for item in scored)
    true_totals = Counter(item["truth"] for item in scored)
    scored_predictions = Counter(item["predicted"] for item in scored)
    labels = sorted(set(configured_labels).union(predictions, (item["truth"] for item in reviewed)))
    rows = []
    for label in labels:
        tp = confusion[label, label]
        row = metrics({"tp": tp, "fp": scored_predictions[label] - tp, "fn": true_totals[label] - tp})
        rows.append({"label": label, "predicted": predictions[label], "truth": true_totals[label], **row})
    return {
        "total": len(items), "reviewed": len(reviewed), "scored": len(scored),
        "automatic": len(automatic), "automatic_scored": len(automatic_scored),
        "manual": sum(item["status"] == "manual" for item in items),
        "errors": sum(item["status"] == "error" for item in items),
        "top1_outcomes": top1_outcomes, "automatic_outcomes": automatic_outcomes,
        "top1_accuracy": top1_outcomes["correct"] / len(scored) if scored else None,
        "automatic_accuracy": automatic_outcomes["correct"] / len(automatic_scored) if automatic_scored else None,
        "automatic_coverage": len(automatic) / len(items) if items else None,
        "classes": rows,
        "confusion": [{"truth": truth, "predicted": predicted, "count": count}
                      for (truth, predicted), count in sorted(confusion.items())],
    }


def calculate_classification_report(store, run_id, *, progress=None):
    run = store.manifest(run_id)
    models = run.get("classification_models")
    if run["status"] != "completed" or not models:
        raise ValueError("请选择已完成的检测后分类记录。")
    directory = store.directory(run_id)
    drafts = ReviewStore(directory).load()
    candidates = []
    for record in measured(run["images"], progress):
        if record["state"] != "ok" or not record["boxes"]:
            continue
        name = record["image"]
        try:
            boxes, classifications = read_prediction_data(directory, record)
            review = drafts.get(name, (0, {}))[1]
            truth = review.get("fine_truth", {})
            if truth:
                truth = validated_fine_truth(boxes, review)
                if file_version(Path(run["source"]) / name) != record["version"]:
                    raise ValueError("原图已发生变化，请重新推理。")
        except (OSError, ValueError, KeyError, OverflowError) as error:
            raise ValueError(f"{name}：{error}") from error
        for index, result in enumerate(classifications):
            if not result or result["status"] == "unrouted":
                continue
            actual = truth.get(str(index))
            predicted = fine_label(result["label"]) if result.get("label") else None
            candidates.append({
                "image": name, "box_index": index, "xyxy": boxes[index]["xyxy"],
                **result, "truth": actual, "predicted": predicted,
                "top1_outcome": classification_outcome(actual, predicted),
            })
    if not candidates:
        raise ValueError("这次推理没有进入分类阶段的检测框。")
    labels = {route: [fine_label(name) for name in spec["names"]] for route, spec in models.items()}
    report = {
        "id": uuid4().hex[:12], "run_id": run_id, "created_at": timestamp(), "mode": "classification",
        "detection_run_id": run.get("detection_run_id", run_id),
        "source_run_id": run.get("source_run_id"),
        "source": run["source"], "detector_weights": run["weights"], "detector_sha256": run["weights_sha256"],
        "detection_parameters": run["inference"], "classification_models": models,
        "overall": summarize(candidates, {name for names in labels.values() for name in names}),
        "routes": {
            route: summarize([item for item in candidates if item["route"] == route], names)
            for route, names in labels.items()
        },
        "reviewed_boxes": [item for item in candidates if item["truth"] is not None],
    }
    write_json(directory / "classification-reports" / f"{report['id']}.json", report)
    return report
