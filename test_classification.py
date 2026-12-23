from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pcb_evaluation.classification import NORMAL, RegionClassifiers, validate_models
from pcb_evaluation.classification_report import calculate_classification_report, summarize
from pcb_evaluation.evaluation import file_version, read_prediction_data, write_json
from pcb_evaluation.manual_review import ReviewStore, new_review
from pcb_evaluation.store import Runs


class ClassificationTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("PIL") and find_spec("numpy"), "需要 Pillow 和 NumPy 运行裁框测试")
    def test_detection_crops_route_to_the_correct_classifier(self):
        from PIL import Image

        with TemporaryDirectory() as folder:
            paths = {route: Path(folder) / f"{route}.pt" for route in ("banmian", "guanchuan")}
            for weight in paths.values():
                weight.touch()
            settings = validate_models({
                "banmian": {"weights": str(paths["banmian"])},
                "guanchuan": {"weights": str(paths["guanchuan"]), "imgsz": 256, "confidence": 0.7},
            }, 0.25)
            self.assertEqual(settings["banmian"]["confidence"], 0.25)
            self.assertTrue(settings["banmian"]["inherit_confidence"])
            calls = {}

            def model_for(path):
                route = Path(path).stem
                name, score = ("OK", 0.25) if route == "banmian" else ("guashang", 0.6)

                def predict(source, **options):
                    calls[route] = (source, options)
                    return [SimpleNamespace(probs=SimpleNamespace(top1=0, top1conf=score), names={0: name})]

                return SimpleNamespace(task="classify", names={0: name}, predict=predict)

            image = Image.new("RGB", (8, 6), (30, 20, 10))
            shapes = [
                {"label": "banmian", "points": [[-2, 1], [4, 4]], "score": 0.9},
                {"label": "hanmian", "points": [[1, 1], [2, 2]], "score": 0.8},
                {"label": "guanchuan", "points": [[2, 3], [6, 8]], "score": 0.7},
            ]
            RegionClassifiers(settings, model_for).annotate(image, shapes)
            self.assertEqual([shape["classification"]["status"] for shape in shapes],
                             ["normal", "unrouted", "manual"])
            self.assertEqual([shape["label"] for shape in shapes], ["banmian", "hanmian", "guanchuan"])
            self.assertEqual([shape["score"] for shape in shapes], [0.9, 0.8, 0.7])
            crop, options = calls["banmian"]
            self.assertEqual(crop.shape, (3, 4, 3))
            self.assertTrue(crop.flags.c_contiguous)
            self.assertEqual(tuple(crop[0, 0]), (10, 20, 30))
            self.assertEqual(options["imgsz"], 512)
            self.assertEqual(calls["guanchuan"][1]["imgsz"], 256)

    @unittest.skipUnless(find_spec("PIL") and find_spec("numpy"), "需要 Pillow 和 NumPy 运行裁框测试")
    def test_saved_detections_only_load_classifiers_and_copy_reviews(self):
        from PIL import Image

        with TemporaryDirectory() as folder:
            root = Path(folder)
            store = Runs(root / "runs")
            parent_id = "012345abcdef"
            parent = store.directory(parent_id)
            image = root / "images" / "batch" / "one.png"
            image.parent.mkdir(parents=True)
            Image.new("RGB", (8, 6)).save(image)
            size = [8, 6]
            boxed = {"image": "batch/one.png", "state": "ok", "boxes": 1,
                     "size": size, "version": file_version(image)}
            empty = {**boxed, "image": "batch/empty.png", "boxes": 0}
            manifest = parent / "manifest.json"
            write_json(manifest, {
                "id": parent_id, "status": "completed", "created_at": "2026-12-11",
                "source": str(root / "images"), "weights": str(root / "removed-detector.pt"),
                "weights_sha256": "original-digest", "images": [boxed, empty],
            })
            prediction = parent / "predictions" / "batch" / "one.json"
            write_json(prediction, {
                "imagePath": image.name, "imageWidth": 8, "imageHeight": 6,
                "shapes": [{"label": "banmian", "points": [[1, 1], [5, 4]],
                            "shape_type": "rectangle", "score": 0.9}],
            })
            original_manifest, original_prediction = manifest.read_bytes(), prediction.read_bytes()
            boxes, _ = read_prediction_data(parent, boxed)
            review = new_review(boxes)
            review.update(fine_truth={"0": "guashang"}, missed=[{"label": "hanmian", "xyxy": [6, 0, 8, 2]}])
            ReviewStore(parent).save(boxed["image"], 0, review)

            weights = root / "banmian.pt"
            weights.touch()
            names = {0: "guashang"}

            def predict(source, **_options):
                self.assertEqual(source.shape, (3, 4, 3))
                return [SimpleNamespace(probs=SimpleNamespace(top1=0, top1conf=0.8), names=names)]

            with patch("pcb_evaluation.evaluation.yolo_factory") as factory:
                factory.return_value.return_value = SimpleNamespace(task="classify", names=names, predict=predict)
                run_id = store.start_classification(parent_id, {"banmian": {"weights": str(weights)}})["id"]
                deadline = monotonic() + 10
                while store.status(run_id)["status"] == "running" and monotonic() < deadline:
                    sleep(0.01)
                factory.return_value.assert_called_once_with(str(weights.resolve()))

            derived = store.manifest(run_id)
            self.assertEqual(derived["status"], "completed", derived.get("error"))
            self.assertEqual((derived["source_run_id"], derived["detection_run_id"]), (parent_id, parent_id))
            self.assertEqual(derived["weights_sha256"], "original-digest")
            self.assertEqual(derived["images"][0]["classification_counts"], {"defect": 1})
            self.assertEqual(derived["images"][1], empty)
            derived_dir = store.directory(run_id)
            new_boxes, classes = read_prediction_data(derived_dir, derived["images"][0])
            self.assertEqual(new_boxes, boxes)
            self.assertEqual(classes[0]["label"], "guashang")
            self.assertFalse((derived_dir / "predictions" / "batch" / "empty.json").exists())
            self.assertEqual(ReviewStore(derived_dir).load(), {boxed["image"]: (1, review)})
            self.assertEqual(ReviewStore(parent).load(), {boxed["image"]: (1, review)})
            self.assertEqual((manifest.read_bytes(), prediction.read_bytes()), (original_manifest, original_prediction))
            report = calculate_classification_report(store, run_id)
            self.assertEqual(report["overall"]["total"], 1)
            self.assertEqual(report["overall"]["top1_outcomes"]["correct"], 1)
            self.assertEqual(report["overall"]["top1_outcomes"]["missed_defect"], 0)
            self.assertEqual(report["reviewed_boxes"][0]["top1_outcome"], "correct")

    def test_top1_and_automatic_metrics_have_distinct_bases(self):
        items = [
            {"predicted": "guashang", "truth": "guashang", "status": "manual"},
            {"predicted": "yiwu", "truth": NORMAL, "status": "defect"},
            {"predicted": "yiwu", "truth": None, "status": "defect"},
            {"predicted": None, "truth": "guashang", "status": "error"},
        ]
        scores = summarize(items, ["guashang", "yiwu"])
        self.assertEqual(scores["top1_accuracy"], 0.5)
        self.assertEqual(scores["automatic_accuracy"], 0)
        self.assertEqual(scores["automatic_coverage"], 0.5)
        self.assertEqual((scores["reviewed"], scores["scored"], scores["manual"], scores["errors"]), (3, 2, 1, 1))
        self.assertEqual(scores["confusion"], [
            {"truth": NORMAL, "predicted": "yiwu", "count": 1},
            {"truth": "guashang", "predicted": "guashang", "count": 1},
        ])

    def test_classification_outcomes_distinguish_fine_label_errors_from_defect_decisions(self):
        scores = summarize([
            {"predicted": "guashang", "truth": "guashang", "status": "defect"},
            {"predicted": NORMAL, "truth": NORMAL, "status": "normal"},
            {"predicted": "yiwu", "truth": "guashang", "status": "defect"},
            {"predicted": NORMAL, "truth": "yiwu", "status": "normal"},
            {"predicted": "yiwu", "truth": NORMAL, "status": "manual"},
            {"predicted": "yiwu", "truth": None, "status": "defect"},
            {"predicted": None, "truth": "guashang", "status": "error"},
        ], ["guashang", "yiwu", NORMAL])
        self.assertEqual(scores["top1_outcomes"],
                         {"correct": 2, "wrong_class": 1, "missed_defect": 1, "false_alarm": 1})
        self.assertEqual(scores["automatic_outcomes"],
                         {"correct": 2, "wrong_class": 1, "missed_defect": 1, "false_alarm": 0})
        self.assertEqual(scores["scored"], 5)
        self.assertEqual(scores["automatic_scored"], 4)
