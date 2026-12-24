from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from pcb_evaluation.evaluation import (
    INFERENCE, file_version, inference_settings, match_boxes, read_boxes, read_json, read_prediction_boxes,
    write_json,
)
from pcb_evaluation.manual_review import ReviewConflict, ReviewStore, calculate_manual_report, export_review_annotations, new_review
from pcb_evaluation.preview import review_image
from pcb_evaluation.store import Runs


def box(label="banmian", xyxy=(0, 0, 10, 10), score=0.9):
    return {"label": label, "xyxy": list(xyxy), "score": score}


def annotation(image, boxes):
    return {
        "imagePath": image.name, "imageWidth": 20, "imageHeight": 20,
        "shapes": [
            {"label": b["label"], "shape_type": "rectangle", "points": [b["xyxy"][:2], b["xyxy"][2:]]}
            for b in boxes
        ],
    }


class EvaluationTests(unittest.TestCase):
    def test_inference_settings_use_defaults_and_validate_overrides(self):
        self.assertEqual(inference_settings({}), INFERENCE)
        overrides = {"imgsz": 960, "conf": 0.317, "iou": 0.625}
        self.assertEqual(inference_settings(overrides), {**INFERENCE, **overrides})
        self.assertEqual(inference_settings({"conf": 0, "iou": 1}), {**INFERENCE, "conf": 0, "iou": 1})
        for invalid in (None, {"imgsz": 0}, {"imgsz": 640.5}, {"conf": 1.1},
                        {"conf": True}, {"iou": -0.1}, {"iou": float("nan")}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                inference_settings(invalid)

    def test_matching_keeps_two_valid_pairs_and_accepts_exact_threshold(self):
        truth = [box(), box(xyxy=(4, 0, 14, 10))]
        predicted = [box(xyxy=(1, 0, 11, 10)), box(score=0.8)]
        self.assertEqual(match_boxes(predicted, truth), {0: 1, 1: 0})
        self.assertEqual(match_boxes([box(xyxy=(0, 0, 5, 10))], truth), {0: 0})

    def test_compares_annotations_and_predictions_when_either_side_has_no_boxes(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source, human = root / "source", root / "human"
            human.mkdir()
            runs = Runs(root / "runs")
            run_id = "0123456789ab"
            run_dir = runs.directory(run_id)
            run = {
                "id": run_id, "status": "completed", "source": str(source),
                "weights": "test.pt", "weights_sha256": "test",
                "images": [], "inference": INFERENCE.copy(),
            }

            def add_image(name, predictions, truth):
                image = Path(name)
                path = source / image
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (20, 20)).save(path)
                record = {"image": name, "size": [20, 20], "version": file_version(path)}
                if predictions is None:
                    record.update(state="failed", error="图片无法读取")
                else:
                    record.update(state="ok", boxes=len(predictions))
                    if predictions:
                        write_json(run_dir / "predictions" / image.with_suffix(".json"), annotation(image, predictions))
                if truth is not None:
                    write_json(human / image.with_suffix(".json"), annotation(image, truth))
                run["images"].append(record)

            add_image("批次A/01.png", [box(), box(), box("hanmian")], [box(), box("guanchuan")])
            add_image("批次B/01.png", [], [box("guanchuan")])
            add_image("批次A/02.png", [box()], [])
            add_image("批次A/03.png", [box()], [])
            add_image("批次B/02.png", [], [])
            add_image("批次B/03.png", [box()], None)
            add_image("批次B/04.png", None, [box()])
            add_image("批次B/05.png", [box()], [])
            write_json(human / "批次B/05.json", {"shapes": None})
            add_image("批次B/06.png", [], None)
            add_image("批次B/07.png", [box()], [box()])
            (run_dir / "predictions/批次B/07.json").unlink()

            write_json(run_dir / "manifest.json", run)
            legacy_id = "123456789abc"
            legacy = {"id": legacy_id, "version": 2, "run_id": run_id, "annotations": str(human)}
            write_json(run_dir / "reports" / f"{legacy_id}.json", legacy)
            write_json(run_dir / "latest-report.json", {"id": legacy_id})
            self.assertEqual(runs.report(run_id, "latest"), legacy)
            self.assertIsNone(runs.latest_detection_report(run_id))

            progress = []
            report = runs.calculate(run_id, {"annotations": str(human)},
                                    progress=lambda done, total: progress.append((done, total)))
            self.assertEqual(runs.report(run_id, "latest")["id"], report["id"])
            self.assertEqual(runs.latest_detection_report(run_id)["id"], report["id"])
            self.assertEqual(runs.report(run_id, legacy_id), legacy)
            self.assertEqual(progress, [(done, 10) for done in range(11)])
            self.assertEqual(report["summary"], {
                "images": 10, "inferred": 9, "empty_predictions": 3, "with_predictions": 6, "evaluated": 7,
                "evaluated_empty_predictions": 3, "evaluated_missing_annotations": 2,
                "pending": 0, "inference_failed": 1, "annotation_invalid": 1, "prediction_invalid": 1,
                "confirmed_ok": 5, "ok_with_predictions": 3,
            })
            self.assertEqual([report["overall"][key] for key in ("tp", "fp", "fn")], [1, 5, 2])
            self.assertAlmostEqual(report["overall"]["f1"], 2 / 9)
            self.assertEqual(
                [(entry["label"], entry["tp"], entry["fp"], entry["fn"]) for entry in report["classes"]],
                [("banmian", 1, 4, 0), ("guanchuan", 0, 0, 2), ("hanmian", 0, 1, 0)],
            )
            self.assertEqual(Counter(item["type"] for item in report["issues"]), {"fp": 5, "fn": 2})
            report_images = {entry["image"]: entry for entry in report["images"]}
            self.assertEqual(report_images["批次B/01.png"]["predictions"], [])
            self.assertEqual(report_images["批次B/02.png"]["truth"], [])
            self.assertTrue(report_images["批次B/03.png"]["annotation_missing"])
            self.assertTrue(report_images["批次B/06.png"]["annotation_missing"])
            self.assertEqual(report_images["批次B/06.png"]["truth"], [])
            self.assertEqual(report_images["批次B/07.png"]["problems"][0][0], "prediction_invalid")
            self.assertFalse((run_dir / "predictions/批次B/01.json").exists())
            for image, issue_type in (("批次B/01.png", "fn"), ("批次B/03.png", "fp")):
                index = next(index for index, item in enumerate(report["issues"])
                             if report["images"][item["image_index"]]["image"] == image and item["type"] == issue_type)
                self.assertTrue(review_image(report, index, "detail").startswith(b"\x89PNG"))


class ManualReviewTests(unittest.TestCase):
    def test_saved_review_counts_a_miss_on_an_image_without_predictions(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "images"
            source.mkdir()
            runs = Runs(root / "runs")
            run_id = "0123456789ab"
            run_dir = runs.directory(run_id)
            records = []
            for name, count in (("批次/a.png", 2), ("b.png", 0), ("c.png", 0)):
                original = source / name
                original.parent.mkdir(parents=True, exist_ok=True)
                original.touch()
                records.append({"image": name, "state": "ok", "size": [20, 20],
                                "version": file_version(original), "boxes": count})
            write_json(run_dir / "manifest.json", {
                "id": run_id, "status": "completed", "source": str(source), "images": records,
                "inference": INFERENCE, "weights": "test.pt", "weights_sha256": "test",
            })
            write_json(run_dir / "predictions/批次/a.json", annotation(Path("a.png"), [box(), box("hanmian")]))
            review_store = ReviewStore(run_dir)
            with self.assertRaisesRegex(ValueError, "至少确认一张"):
                export_review_annotations(runs, run_id)
            with self.assertRaisesRegex(ValueError, "至少确认一张"):
                calculate_manual_report(runs, run_id)
            reviewed = new_review(read_prediction_boxes(run_dir, records[0]))
            reviewed.update(decisions=["tp", "fp"], confirmed=True)
            self.assertEqual(review_store.save("批次/a.png", 0, reviewed), 1)
            with self.assertRaises(ReviewConflict):
                review_store.save("批次/a.png", 0, new_review([]))
            empty = new_review([])
            empty["missed"] = [box("guanchuan")]
            review_store.save("b.png", 0, empty)
            interim = calculate_manual_report(runs, run_id)
            self.assertEqual(interim["summary"]["evaluated"], 1)
            self.assertEqual(interim["summary"]["review_pending"], 2)
            self.assertEqual(interim["summary"]["reviewed_empty_predictions"], 0)
            self.assertEqual(interim["overall"]["fn"], 0)
            self.assertEqual(interim["images"][1]["problems"], [["review_pending", "待确认复核"]])
            partial, count = export_review_annotations(runs, run_id)
            self.assertEqual(count, 1)
            self.assertTrue((partial / "批次/a.json").exists())
            self.assertFalse((partial / "b.json").exists())

            empty["confirmed"] = True
            ReviewStore(run_dir).save("b.png", 1, empty)
            normal = new_review([])
            normal["confirmed"] = True
            review_store.save("c.png", 0, normal)

            labels, count = export_review_annotations(runs, run_id)
            self.assertEqual(count, 3)
            prediction_review = read_boxes(labels / "批次/a.json", Path("a.png"), (20, 20))
            self.assertEqual(prediction_review, [{"label": "banmian", "xyxy": [0, 0, 10, 10]}])
            missed_review = read_boxes(labels / "b.json", Path("b.png"), (20, 20))
            self.assertEqual(missed_review, [{"label": "guanchuan", "xyxy": [0, 0, 10, 10]}])
            self.assertEqual(read_json(labels / "c.json")["shapes"], [])
            self.assertFalse((partial / "c.json").exists())

            progress = []
            report = calculate_manual_report(runs, run_id, progress=lambda done, total: progress.append((done, total)))
            self.assertEqual(progress, [(done, 3) for done in range(4)])
            self.assertEqual(report["summary"]["evaluated"], 3)
            self.assertEqual(report["summary"]["empty_predictions"], 2)
            self.assertEqual(report["summary"]["review_pending"], 0)
            self.assertEqual(report["summary"]["reviewed_empty_predictions"], 2)
            self.assertEqual(report["overall"], {
                "tp": 1, "fp": 1, "fn": 1, "precision": 0.5, "recall": 0.5, "f1": 0.5,
            })
            self.assertEqual([item["type"] for item in report["issues"]], ["fp", "fn"])
            self.assertFalse((run_dir / "predictions/b.json").exists())
            self.assertIsNone(runs.report(run_id, "latest"))
            self.assertEqual(runs.latest_detection_report(run_id), report)


if __name__ == "__main__":
    unittest.main()
