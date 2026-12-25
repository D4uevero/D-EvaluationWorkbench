import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from pcb_evaluation.file_io import read_json, write_json
from pcb_evaluation.yolo_test import YoloTestSettings, run_yolo_tests, scan_test_split


class YoloTestEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.images = self.root / "images/test"
        self.labels = self.root / "labels/test"
        self.images.mkdir(parents=True)
        self.labels.mkdir(parents=True)
        for name in ("defect", "ok-empty", "ok-missing"):
            (self.images / f"{name}.jpg").write_bytes(b"test fixture")
        (self.labels / "defect.txt").write_text("0 0.5 0.5 0.3 0.2\n", encoding="utf-8")
        (self.labels / "ok-empty.txt").touch()
        self.config = self.root / "data.yaml"
        self.config.write_text("test: images/test\nnames: [banmian, guanchuan]\n", encoding="utf-8")

    def test_checkpoint_comparison_has_shared_snapshot_and_ok_image_error_rate(self):
        weights = [self.root / f"model-{index}.pt" for index in range(2)]
        for weight in weights:
            weight.touch()
        calls = []

        class Model:
            task = "detect"
            names = {0: "banmian", 1: "guanchuan"}

            def __init__(model, weight):
                model.weight = Path(weight)
                model.callbacks = {}

            def add_callback(model, event, callback):
                model.callbacks[event] = callback

            def val(model, **options):
                calls.append(options)
                model.callbacks["on_val_end"](SimpleNamespace(seen=3))
                box = SimpleNamespace(ap_class_index=[0], class_result=lambda _: (0.6, 0.7, 0.8, 0.9),
                                      mean_results=lambda: (0.6, 0.7, 0.8, 0.9))
                return SimpleNamespace(nt_per_class=[1, 0], box=box, speed={"inference": 2.1},
                                       save_dir=Path(options["project"]) / options["name"])

            def predict(model, source, **options):
                self.assertEqual(options["conf"], 0.55)
                self.assertEqual([Path(path).name for path in source], ["defect.jpg", "ok-empty.jpg", "ok-missing.jpg"])
                categories = [[0, 0, 1], [0, 1], []] if model.weight == weights[0] else [[], [], []]

                def boxes(items):
                    return SimpleNamespace(cls=SimpleNamespace(tolist=lambda: items),
                                           xyxyn=SimpleNamespace(tolist=lambda: [(0.35, 0.4, 0.65, 0.6)] * len(items)),
                                           conf=SimpleNamespace(tolist=lambda: [0.9] * len(items)))

                return [SimpleNamespace(boxes=boxes(items)) for items in categories]

        with patch("pcb_evaluation.yolo_test.yolo_factory", return_value=Model), patch(
                "pcb_evaluation.yolo_test.version", return_value="test"):
            output = run_yolo_tests(self.config, weights, YoloTestSettings(ok_conf=0.55, device="cpu"),
                                    self.root / "results")
        report = read_json(output / "comparison.json")
        self.assertEqual((report["total"], report["ok"], report["missing_labels"]), (3, 2, 1))
        self.assertEqual({call["data"] for call in calls}, {calls[0]["data"]})
        self.assertTrue(all(call["split"] == "test" and call["conf"] == 0.001 for call in calls))
        first, second = report["results"]
        self.assertEqual(first["false_alarms"], ["ok-empty.jpg"])
        self.assertEqual(first["ok_false_alarm_rate"], 0.5)
        self.assertEqual(second["ok_false_alarm_rate"], 0.0)
        self.assertEqual(first["classes"]["0"]["recall"], 0.7)
        self.assertEqual([item["type"] for item in first["issues"]], ["fp", "fp", "fp", "fp"])
        self.assertEqual([item["type"] for item in second["issues"]], ["fn"])
        self.assertEqual(second["issue_truth"]["defect.jpg"][0]["label"], 0)
        self.assertEqual(report["settings"]["match_iou"], 0.5)
        self.assertEqual(first["detection"]["total"], {
            "tp": 1, "fp": 4, "fn": 0, "precision": 0.2, "recall": 1.0, "f1": 1 / 3,
        })
        self.assertEqual(first["detection"]["classes"][1]["fp"], 2)
        self.assertEqual(second["detection"]["total"]["fn"], 1)
        self.assertEqual(second["detection"]["total"]["recall"], 0.0)
        self.assertEqual(len(read_json(output / "samples.json")), 3)
        self.assertFalse(Path(calls[0]["data"]).exists())

    def test_invalid_annotation_is_reported_instead_of_becoming_an_ok_sample(self):
        (self.labels / "ok-empty.txt").write_text("2 0.5 0.5 0.3 0.2", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "ok-empty.txt"):
            scan_test_split(self.config)

    def test_augmented_dataset_uses_the_label_directory_with_the_matching_suffix(self):
        images = self.images.parent.rename(self.root / "images_1216_增强4") / "test"
        labels = self.labels.parent.rename(self.root / "labels_1216_增强4") / "test"
        self.config.write_text("test: images_1216_增强4/test\nnames: [banmian, guanchuan]\n", encoding="utf-8")

        dataset = scan_test_split(self.config)
        self.assertEqual(dataset["images"], images)
        self.assertEqual((dataset["total"], dataset["ok"], dataset["missing_labels"]), (3, 2, 1))
        self.assertEqual(dataset["samples"][0][1], labels / "defect.txt")

        labels.parent.rename(self.root / "labels_1216_增强5")
        with self.assertRaisesRegex(ValueError, "标签目录.*labels_1216_增强4"):
            scan_test_split(self.config)


def test_export_menu_saves_current_record_or_all_history(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication, QFileDialog

    from pcb_evaluation.yolo_test_dialog import YoloTestDialog

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    history = tmp_path / "history"
    destination = tmp_path / "评估结果.csv"
    monkeypatch.setattr(QFileDialog, "exec", lambda _: True)
    monkeypatch.setattr(QFileDialog, "selectedFiles", lambda _: [str(destination)])

    report = {
        "created_at": "2026-12-23T11:35:19", "data": "测试集/data.yaml", "images": "测试集/images/test",
        "total": 2, "ok": 1, "missing_labels": 1, "names": ["板面"], "counts": {"0": 1},
        "status": "completed", "settings": {"imgsz": 640, "batch": 8, "iou": 0.7, "ok_conf": 0.25, "device": "cpu"},
    }
    native = {"precision": 0.8, "recall": 0.9, "map50": 0.95, "map": 0.7}
    legacy = {"weights": "legacy.pt", "metrics": native, "classes": {"0": native}, "inference_ms": 2.5,
              "ok_false_alarm_count": 0, "ok_false_alarm_rate": 0.0}
    detection = {"tp": 1, "fp": 0, "fn": 0, "precision": 1.0, "recall": 1.0, "f1": 1.0}
    recent = {**legacy, "weights": "recent.pt", "detection": {"total": detection, "classes": [detection]}}
    write_json(history / "older" / "comparison.json", {**report, "results": [legacy]})
    write_json(history / "recent" / "comparison.json", {
        **report, "results": [recent, {"weights": "failed.pt", "error": "无法打开权重"}],
    })

    dialog = YoloTestDialog(None, history)
    try:
        dialog.history.setCurrentIndex(dialog.history.findData(str(history / "recent")))
        current_action, all_action = dialog.export_button.menu().actions()
        current_action.trigger()
        assert destination.read_bytes().startswith(b"\xef\xbb\xbf")
        with destination.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert [row["权重路径"] for row in rows] == ["recent.pt", "recent.pt", "failed.pt"]
        assert rows[0]["正确检出"] == "1"
        assert rows[0]["OK 图误报率"] == "0.000000%"
        assert (rows[1]["类别"], rows[1]["mAP50"]) == ("板面", "95.000000%")
        assert (rows[2]["错误信息"], rows[2]["正确检出"]) == ("无法打开权重", "")

        all_action.trigger()
        with destination.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 5
        legacy_row = next(row for row in rows if row["权重路径"] == "legacy.pt" and row["统计范围"] == "总体")
        assert (legacy_row["检测 F1"], legacy_row["mAP50"], legacy_row["测试集 YAML"]) == (
            "", "95.000000%", "测试集/data.yaml",
        )
    finally:
        dialog.close()
        app.processEvents()
