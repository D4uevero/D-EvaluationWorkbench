from pathlib import Path

from PIL import Image
import pytest

from pcb_evaluation.evaluation import write_json
from pcb_evaluation.manual_review import ReviewStore, new_review, validate_review
from pcb_evaluation.production import ProductionRuns, calculate_production_report


def write_frame(source, state, name, boxes=(), *, original=True, **overrides):
    sidecar = source / state.lower() / "camera_01" / f"{name}.json"
    write_json(sidecar, {
        "camera_id": 1, "node_id": "ipc-1", "session_id": "session-001", "frame_id": name,
        "image_path": f"Z:/other-machine/{name}.jpg", "decision_result": state,
        "decision_defect_list": list(boxes), **overrides,
    })
    if original:
        Image.new("RGB", (100, 80)).save(sidecar.with_suffix(".jpg"))
    return sidecar


def test_production_report_separates_wrong_class_from_missing_defects(tmp_path):
    source = tmp_path / "session-001"
    write_frame(source, "NG", "frame_1", [
        {"defect_type": "guanchuan", "classification_type": "short", "bbox": [5, 5, 25, 25]},
        {"defect_type": "hanmian", "bbox": [28, 28, 40, 40]},
        {"defect_type": "banmian", "bbox": [45, 45, 65, 65]},
    ])
    write_frame(source, "OK", "frame_2")
    write_frame(source, "OK", "frame_3")
    write_frame(source, "NG", "frame_4")
    write_frame(source, "ERROR", "frame_5", decision_error_code="ERR_CAPTURE")
    missing = write_frame(source, "OK", "frame_6", original=False)
    Image.new("RGB", (100, 80)).save(missing.with_name("frame_6_annotated.jpg"))
    write_frame(source, "NG", "frame_7", decision_mode="random_test")
    write_json(source / "annotation.json", {"shapes": []})

    store = ProductionRuns(tmp_path / "production-runs")
    imported = []
    run_id = store.import_directory(str(source), progress=lambda done, total: imported.append((done, total)))
    assert imported == [(done, 8) for done in range(9)]
    run = store.manifest(run_id)
    reviews = ReviewStore(store.directory(run_id))
    assert run["total"] == 4
    assert not (source / "manual-review.sqlite3").exists()

    for item in run["images"]:
        frame = Path(item["image"]).stem
        if frame == "frame_4":
            continue
        review = new_review(item["production_boxes"])
        if frame == "frame_1":
            assert item["production_boxes"][0]["label"] == "short"
            review.update(decisions=["wrong_class", "tp", "fp"], fine_truth={"0": "open"})
        if frame == "frame_2":
            review["missed"] = [{"label": "open", "xyxy": [7, 7, 19, 19]}]
        review["confirmed"] = True
        validate_review(item, item["production_boxes"], review, production=True)
        reviews.save(item["image"], 0, review)

    assert store.import_directory(str(source)) == run_id
    scored = []
    report = calculate_production_report(store, run_id, progress=lambda done, total: scored.append((done, total)))
    assert scored == [(done, 4) for done in range(5)]
    assert report["detection_recall"] == pytest.approx(2 / 3)
    assert report["classification_accuracy"] == 0.5
    assert report["reviewed"] == 3
    assert report["reviewed_ok"] == 2
    assert report["reviewed_empty"] == 2
    assert report["pending"] == 1
    assert [row["type"] for row in report["issues"]] == ["wrong_class", "fp", "fn"]
    for issue in report["issues"]:
        truth = report["reviewed_truth"][issue["image"]]["truth"]
        if issue["type"] in {"wrong_class", "fn"}:
            assert issue["actual"] in {box["label"] for box in truth}
    assert {row["reason"] for row in report["anomalies"]} == {
        "ERR_CAPTURE", "找不到原图；请保留同名图片及其目录结构。",
    }
    counts = {row["label"]: (row["tp"], row["fp"], row["fn"]) for row in report["classes"]}
    assert counts == {"short": (0, 1, 0), "open": (0, 0, 2), "hanmian": (1, 0, 0), "banmian": (0, 1, 0)}
