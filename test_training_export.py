from concurrent.futures import CancelledError
from collections import Counter
import csv
from importlib.util import find_spec
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from PIL import Image

from pcb_evaluation.augmented_split import AugmentedSplit, DEFECT_COVERAGE, PLAN_FILE, SAMPLE_MANIFEST, read_split_reports
from pcb_evaluation.evaluation import read_json, write_json
from pcb_evaluation.training_export import (
    YoloExportCancelled, YoloExportError, YoloExportPlan, YoloExportSettings, export_augmented_split,
    export_counts, export_planned_split, export_yolo, load_augmented_plan, plan_augmented_split, save_augmented_plan,
)
from pcb_evaluation.training_split import SplitEntry, load_manifest, save_manifest
from pcb_evaluation.training_transforms import Augmentation


def sample(root, name, split, label="banmian;yanghua", *, points=((1, 2), (4, 6))):
    image = root / name
    image.parent.mkdir(parents=True, exist_ok=True)
    with Image.new("RGB", (10, 8), (15, 25, 35)) as pixels:
        pixels.putpixel((1, 2), (200, 30, 30))
        pixels.save(image)
    annotation = image.with_suffix(".json")
    shapes = [] if label is None else [{"shape_type": "rectangle", "label": label, "points": points}]
    write_json(annotation, {"imagePath": image.name, "imageWidth": 10, "imageHeight": 8, "shapes": shapes})
    return SplitEntry(name, annotation.relative_to(root).as_posix(), () if label is None else (label,), split)


class YoloExportTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("PySide6"), "需要 PySide6 验证桌面导出流程")
    def test_desktop_exports_current_selection_after_filtering_and_sorting(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

        from pcb_evaluation.training_export_dialog import TrainingExportDialog
        from pcb_evaluation.training_split_page import TrainingSplitPage

        app = QApplication.instance() or QApplication([])
        panel = QWidget()
        page = TrainingSplitPage(QVBoxLayout(panel))
        try:
            with TemporaryDirectory() as temp:
                root = Path(temp)
                source = root / "source"
                first = sample(source, "a.png", "train")
                second = sample(source, "b.png", "train", "hanmian;maoci")
                old_csv = root / "input.csv"
                save_manifest(old_csv, source, (first, second))
                page.display(*load_manifest(old_csv), path=old_csv)

                page.images.selectRow(0)
                page.images.sortByColumn(0, Qt.SortOrder.DescendingOrder)
                self.assertEqual(page.images.selectionModel().selectedRows()[0].data(), "a.png")
                page.search.setText("MAOCI")
                self.assertTrue(page.image_search_timer.isActive())
                self.assertEqual(page.images.model().rowCount(), 2)
                page.image_search_timer.timeout.emit()
                self.assertEqual(page.images.model().rowCount(), 1)
                self.assertEqual(page.images.model().index(0, 0).data(), "b.png")
                page.images.selectRow(0)
                page.move_selected("val")
                self.assertTrue(page.dirty)

                def run_export(dialog):
                    self.assertIsNone(dialog.manifest)
                    dialog.augmentation.enabled_checkbox.setChecked(False)
                    dialog.destination.input.setText(str(root))
                    dialog.start_export()
                    try:
                        dialog.pending.result(timeout=10)
                        dialog.poll()
                    finally:
                        dialog.shutdown()

                with patch.object(TrainingExportDialog, "exec", run_export):
                    page.open_export()
                self.assertFalse(page.dirty)
                self.assertEqual(page.path.name, "split_manifest.csv")
                self.assertTrue((page.path.parent / "images/val/b.png").is_file())
                self.assertEqual({entry.image: entry.split for entry in load_manifest(page.path)[1]},
                                 {"a.png": "train", "b.png": "val"})
                self.assertEqual({entry.split for entry in load_manifest(old_csv)[1]}, {"train"})
        finally:
            page.close()
            panel.close()
            app.processEvents()

    def test_augmented_pool_export_reports_actual_split_lineage_and_label_coverage(self):
        def csv_rows(directory, name):
            with (directory / name).open(encoding="utf-8-sig", newline="") as stream:
                return list(csv.DictReader(stream))

        with TemporaryDirectory() as temp:
            parent = Path(temp)
            source = parent / "source"
            board = sample(source, "day_a/board.png", "train")
            sample(source, "day_a/board_a1.png", "train", "hanmian;maoci")
            sample(source, "day_b/board.png", "train", None)
            annotation = source / board.annotation
            doc = read_json(annotation)
            for label in ("banmian;yanghua", "banmian;yiwu", "guanchuan;juyou"):
                doc["shapes"].append({**doc["shapes"][0], "label": label, "points": [[2, 2], [4, 5]]})
            write_json(annotation, doc)
            augmentation = Augmentation((("horizontal_flip", None),), outputs_per_image=4)
            options = AugmentedSplit((1, 1, 1), seed=1)
            planned = plan_augmented_split(source, augmentation, options, workers=2)
            self.assertEqual(set(parent.iterdir()), {source})
            destination = parent / "chosen"
            destination.mkdir()
            saved = save_augmented_plan(destination, planned)
            self.assertEqual(saved, destination / PLAN_FILE)
            self.assertEqual({path.name for path in destination.iterdir()}, {PLAN_FILE, SAMPLE_MANIFEST, DEFECT_COVERAGE})
            loaded = load_augmented_plan(saved)
            self.assertEqual(loaded.samples, planned.samples)
            result = export_planned_split(loaded, parent, workers=3)
            for name in (SAMPLE_MANIFEST, DEFECT_COVERAGE):
                self.assertEqual((saved.parent / name).read_bytes(), (result / name).read_bytes())
            self.assertEqual(len(read_split_reports(saved.parent / DEFECT_COVERAGE).sample_rows), 15)
            self.assertEqual(load_augmented_plan(result / PLAN_FILE).samples, planned.samples)
            repeated = export_augmented_split(source, parent, augmentation, options)
            changed = export_augmented_split(source, parent, augmentation, AugmentedSplit((1, 1, 1), seed=42))
            rows = csv_rows(result, SAMPLE_MANIFEST)
            self.assertEqual(rows, csv_rows(repeated, SAMPLE_MANIFEST))
            self.assertNotEqual(rows, csv_rows(changed, SAMPLE_MANIFEST))
            self.assertEqual(Counter(row["split"] for row in rows), {"train": 5, "val": 5, "test": 5})
            self.assertEqual(len({row["image"] for row in rows}), 15)
            self.assertEqual(len({row["label"] for row in rows}), 15)
            for row in rows:
                self.assertTrue((result / row["image"]).is_file())
                self.assertEqual(len((result / row["label"]).read_text().splitlines()), int(row["boxes"]))
                self.assertTrue(Path(row["source_annotation"]).is_file())
            related = [row for row in rows if Path(row["source_image"]) == source / board.image]
            original, = [row for row in related if row["sample_type"] == "original"]
            self.assertEqual(original["split"], "train")
            self.assertEqual({row["source_splits"] for row in related}, {"train|val|test"})
            self.assertEqual(json.loads(original["full_label_counts"]),
                             {"banmian;yanghua": 2, "banmian;yiwu": 1, "guanchuan;juyou": 1})
            augmented_val, = [row for row in related if row["split"] == "val"]
            self.assertEqual((result / augmented_val["label"]).read_text().splitlines()[0],
                             "0 0.75000000 0.50000000 0.30000000 0.50000000")

            stats = {(row["label_level"], row["label"]): row for row in csv_rows(result, DEFECT_COVERAGE)}
            total = stats["total", ""]
            self.assertEqual((total["total_images"], total["total_unique_source_images"]), ("15", "3"))
            coarse = stats["coarse", "banmian"]
            self.assertEqual((coarse["total_images"], coarse["total_boxes"]), ("5", "15"))
            subtype = stats["fine", "banmian;yanghua"]
            self.assertEqual((subtype["total_boxes"], subtype["test_boxes"], subtype["test_unique_source_images"]),
                             ("10", "6", "1"))
            for pair in ("train_val", "train_test", "val_test"):
                self.assertEqual(subtype[f"{pair}_shared_sources"], "1")
                self.assertEqual(total[f"{pair}_shared_sources"], "3")
            background = stats["background", ""]
            self.assertEqual((background["total_images"], background["total_boxes"]), ("5", "0"))
            self.assertEqual((result / DEFECT_COVERAGE).read_bytes(), (repeated / DEFECT_COVERAGE).read_bytes())
            metadata = read_json(result / "result_manifest.json")
            self.assertEqual(metadata["augmented_split"], {"ratios": [1, 1, 1], "seed": 1})

            doc["shapes"].pop()
            write_json(annotation, doc)
            before_retry = set(parent.iterdir())
            with self.assertRaisesRegex(YoloExportError, "重新生成划分清单"):
                export_planned_split(loaded, parent)
            self.assertEqual(set(parent.iterdir()), before_retry)

    def test_confirmed_plan_overwrite_restores_files_if_replacement_fails(self):
        with TemporaryDirectory() as temp:
            parent = Path(temp)
            source = parent / "source"
            sample(source, "board.png", "train")
            augmentation = Augmentation(outputs_per_image=2)
            first = plan_augmented_split(source, augmentation, AugmentedSplit(seed=1))
            second = plan_augmented_split(source, augmentation, AugmentedSplit(seed=2))
            saved = save_augmented_plan(parent, first)
            original = {name: (parent / name).read_bytes() for name in (PLAN_FILE, SAMPLE_MANIFEST, DEFECT_COVERAGE)}
            with self.assertRaises(FileExistsError):
                save_augmented_plan(parent, second)

            replace_file = Path.replace

            def replace_with_locked_report(path, target):
                if target == parent / DEFECT_COVERAGE:
                    raise PermissionError("report is open")
                return replace_file(path, target)

            with patch.object(Path, "replace", replace_with_locked_report):
                with self.assertRaises(PermissionError):
                    save_augmented_plan(parent, second, overwrite=True)
            self.assertEqual({name: (parent / name).read_bytes() for name in original}, original)
            self.assertEqual({path.name for path in parent.iterdir()}, {"source", *original})
            self.assertEqual(save_augmented_plan(parent, second, overwrite=True), saved)
            self.assertEqual(load_augmented_plan(saved).split.seed, 2)

    def test_augmented_split_handles_small_pools_optional_test_and_cancelled_reports(self):
        with TemporaryDirectory() as temp:
            parent = Path(temp)
            source = parent / "source"
            sample(source, "board.png", "train")
            with self.assertRaisesRegex(ValueError, "至少需要 3 张"):
                export_augmented_split(source, parent, Augmentation(), AugmentedSplit())
            self.assertEqual(list(parent.iterdir()), [source])
            split = AugmentedSplit((80, 20, 0), seed=4)
            result = export_augmented_split(source, parent, Augmentation(), split)
            self.assertEqual([len(list((result / "images" / name).iterdir())) for name in ("train", "val", "test")],
                             [1, 1, 0])
            self.assertNotIn("test:", (result / "data.yaml").read_text())

            cancel = Event()

            def stop(phase):
                if phase == "写入划分清单和缺陷覆盖汇总":
                    cancel.set()

            with self.assertRaises(YoloExportCancelled):
                export_augmented_split(source, parent, Augmentation(), split, cancel, on_phase=stop)
            self.assertEqual(set(parent.iterdir()), {source, result})

    def test_default_uses_csv_and_exports_originals_and_only_train_augmentation(self):
        with TemporaryDirectory() as temp:
            parent = Path(temp)
            source = parent / "原图"
            entries = (
                sample(source, "batch/board.png", "train"),
                sample(source, "empty.png", "val", None),
                sample(source, "test.png", "test", "hanmian;cahua"),
                SplitEntry("absent.png", "absent.json", (), "exclude"),
            )
            csv_path = parent / "splits.csv"
            save_manifest(csv_path, source, entries)
            plan = YoloExportPlan.from_csv(csv_path)
            result = export_yolo(plan, parent)
            self.assertEqual((result / "images/train/batch/board.png").read_bytes(),
                             (source / "batch/board.png").read_bytes())
            self.assertEqual((result / "labels/train/batch/board.txt").read_text().split(),
                             ["0", "0.25000000", "0.50000000", "0.30000000", "0.50000000"])
            self.assertEqual((result / "labels/train/batch/board_a1.txt").read_text().split(),
                             ["0", "0.75000000", "0.50000000", "0.30000000", "0.50000000"])
            self.assertEqual((result / "labels/val/empty.txt").read_text(), "")
            self.assertEqual((result / "labels/test/test.txt").read_text().split()[0], "2")
            self.assertEqual(len(list((result / "images").rglob("*.png"))), 4)
            self.assertFalse((result / "intermediate").exists())
            yaml = (result / "data.yaml").read_text(encoding="utf-8")
            self.assertIn('val: images/val', yaml)
            self.assertIn('  1: guanchuan', yaml)
            self.assertEqual(load_manifest(result / "split_manifest.csv"), (source, list(entries)))
            metadata = read_json(result / "result_manifest.json")
            self.assertEqual(metadata["counts"], export_counts(plan, YoloExportSettings()))
            augmented = next(item for item in metadata["samples"] if item["operations"])
            self.assertEqual(augmented["source_image"], "batch/board.png")
            self.assertEqual(augmented["full_labels"], ["banmian;yanghua"])

    def test_reexport_augments_only_original_val_and_copies_previous_train_and_test(self):
        with TemporaryDirectory() as temp:
            parent = Path(temp)
            source = parent / "source"
            train = sample(source, "batch/train.png", "train")
            val = sample(source, "batch/val.png", "val")
            test = sample(source, "test.png", "test", None)
            entries = (train, val, test)
            csv_path = parent / "splits.csv"
            save_manifest(csv_path, source, entries)
            plan = YoloExportPlan.from_csv(csv_path)
            previous = export_yolo(plan, parent, YoloExportSettings(augment_splits=("train", "val")))
            previous_manifest = read_json(previous / "result_manifest.json")

            def contents(folder):
                return {path.relative_to(folder): path.read_bytes() for path in folder.rglob("*") if path.is_file()}

            saved = contents(previous)
            for entry in (train, test):
                (source / entry.image).unlink()
                (source / entry.annotation).unlink()

            options = YoloExportSettings(Augmentation((("rotate_90", None),)), save_augmentation=True)
            result = export_yolo(plan, parent, options, previous_export=previous, workers=2)
            self.assertNotEqual(result, previous)
            self.assertEqual(contents(previous), saved)
            for kind in ("images", "labels"):
                for split in ("train", "test"):
                    self.assertEqual(contents(result / kind / split), contents(previous / kind / split))
            self.assertEqual(set(contents(result / "images/val")), {Path(val.image), Path("batch/val_a1.png")})
            with Image.open(result / "images/val/batch/val_a1.png") as rotated:
                self.assertEqual(rotated.size, (8, 10))
            self.assertEqual((result / "labels/val/batch/val_a1.txt").read_text().split(),
                             ["0", "0.50000000", "0.75000000", "0.50000000", "0.30000000"])
            self.assertEqual(load_manifest(result / "split_manifest.csv"), (source, list(entries)))
            manifest = read_json(result / "result_manifest.json")
            self.assertEqual(manifest["counts"], {"train": {"originals": 1, "augmented": 1},
                                                  "val": {"originals": 1, "augmented": 1},
                                                  "test": {"originals": 1, "augmented": 0}})
            self.assertEqual(manifest["settings"]["augment_splits"], ["val"])
            self.assertEqual(manifest["reused_export"]["directory"], str(previous))
            self.assertEqual(manifest["reused_export"]["settings"], previous_manifest["settings"])
            self.assertEqual([row for row in manifest["samples"] if row["split"] != "val"],
                             [row for row in previous_manifest["samples"] if row["split"] != "val"])
            self.assertEqual(set(contents(result / "intermediate/01_augmentation")),
                             {Path("result_manifest.json"), *(Path("val/batch") / name for name in
                               ("val.png", "val.json", "val_a1.png", "val_a1.json"))})

    def test_reexport_rejects_changed_assignments_and_missing_reused_files(self):
        with TemporaryDirectory() as temp:
            parent = Path(temp)
            source = parent / "source"
            train = sample(source, "train.png", "train")
            val = sample(source, "val.png", "val")
            plan = YoloExportPlan(source, (train, val))
            previous = export_yolo(plan, parent)
            swapped = YoloExportPlan(source, (SplitEntry(train.image, train.annotation, train.labels, "val"),
                                              SplitEntry(val.image, val.annotation, val.labels, "train")))
            with self.assertRaisesRegex(YoloExportError, "图片归属与当前划分清单不一致"):
                export_yolo(swapped, parent, previous_export=previous)
            (previous / "labels/train/train_a1.txt").unlink()
            with self.assertRaisesRegex(YoloExportError, "复制已有训练集和测试集.*train_a1"):
                export_yolo(plan, parent, previous_export=previous)
            self.assertEqual(set(parent.iterdir()), {source, previous})

    def test_swapping_steps_preserves_images_and_boxes_and_avoids_suffix_collision(self):
        with TemporaryDirectory() as temp:
            parent = Path(temp)
            source = parent / "source"
            entries = (sample(source, "board.png", "train", "guanchuan;juyou"),
                       sample(source, "board_a1.png", "train", None))
            plan = YoloExportPlan(source, entries)
            config = Augmentation((("rotate_90", None),), seed=5)
            first = export_yolo(plan, parent, YoloExportSettings(config))
            second = export_yolo(plan, parent, YoloExportSettings(config, labels_first=True))
            self.assertNotEqual(first, second)
            for kind in ("images", "labels"):
                paths = [file.relative_to(first) for file in (first / kind).rglob("*") if file.is_file()]
                self.assertEqual(len(paths), 4)
                for path in paths:
                    self.assertEqual((first / path).read_bytes(), (second / path).read_bytes())
            # Rotation exchanges width and height, so the box is normalized against the new dimensions.
            with Image.open(first / "images/train/board_a1_2.png") as rotated:
                self.assertEqual(rotated.size, (8, 10))
            rotated_label = (first / "labels/train/board_a1_2.txt").read_text().split()
            self.assertEqual(rotated_label, ["1", "0.50000000", "0.75000000", "0.50000000", "0.30000000"])

    def test_stage_snapshots_follow_step_order_and_preserve_the_image_pairs(self):
        with TemporaryDirectory() as temp:
            parent = Path(temp)
            source = parent / "source"
            entries = (sample(source, "board.png", "train"), sample(source, "empty.png", "val", None))
            plan = YoloExportPlan(source, entries)
            options = YoloExportSettings(save_augmentation=True, save_labels=True)
            first = export_yolo(plan, parent, options, workers=4)
            serial = export_yolo(plan, parent, options, workers=1)

            def contents(folder):
                return {file.relative_to(folder): file.read_bytes() for file in folder.rglob("*") if file.is_file()}

            self.assertEqual(contents(first), contents(serial))
            raw = read_json(first / "intermediate/01_augmentation/train/board_a1.json")
            self.assertEqual(raw["imagePath"], "board_a1.png")
            self.assertEqual(raw["shapes"][0]["label"], "banmian;yanghua")
            self.assertEqual(raw["shapes"][0]["points"], [[6.0, 2.0], [9.0, 2.0], [9.0, 6.0], [6.0, 6.0]])
            coarse = read_json(first / "intermediate/02_labels/train/board_a1.json")
            self.assertEqual(coarse["shapes"][0]["label"], "banmian")
            self.assertEqual((first / "intermediate/01_augmentation/train/board_a1.png").read_bytes(),
                             (first / "images/train/board_a1.png").read_bytes())
            self.assertEqual(read_json(first / "intermediate/02_labels/val/empty.json")["shapes"], [])

            second = export_yolo(plan, parent, YoloExportSettings(labels_first=True, save_labels=True))
            snapshot = second / "intermediate/01_labels"
            self.assertEqual(read_json(snapshot / "train/board.json")["shapes"][0]["label"], "banmian")
            self.assertFalse((snapshot / "train/board_a1.json").exists())
            self.assertEqual(len(list((second / "intermediate").iterdir())), 1)
            self.assertEqual((first / "labels/train/board_a1.txt").read_bytes(),
                             (second / "labels/train/board_a1.txt").read_bytes())

    def test_keeps_completed_snapshots_when_a_later_step_fails_or_is_cancelled(self):
        with TemporaryDirectory() as temp:
            parent = Path(temp)
            source = parent / "source"
            entry = sample(source, "unknown.png", "train", "other;defect")
            plan = YoloExportPlan(source, (entry,))
            options = YoloExportSettings(save_labels=True)
            with self.assertRaisesRegex(YoloExportError, "写入 YOLO.*unknown.png") as failure:
                export_yolo(plan, parent, options)
            result = failure.exception.intermediate_output
            self.assertTrue((result / "intermediate/02_labels/train/unknown.json").is_file())
            self.assertFalse((result / "images").exists())
            self.assertFalse((result / "data.yaml").exists())
            self.assertEqual(read_json(result / "export_status.json")["stopped_at"], "写入 YOLO")

            cancel = Event()

            def cancel_yolo(phase):
                if phase == "写入 YOLO":
                    cancel.set()

            with self.assertRaises(YoloExportCancelled) as stopped:
                export_yolo(plan, parent, options, cancel, on_phase=cancel_yolo)
            snapshot = stopped.exception.intermediate_output / "intermediate/02_labels/train/unknown.png"
            self.assertTrue(snapshot.is_file())

    def test_invalid_annotations_and_cancellation_leave_no_partial_dataset(self):
        with TemporaryDirectory() as temp:
            parent = Path(temp)
            source = parent / "source"
            good = sample(source, "good.png", "train")
            bad = sample(source, "bad.png", "val", points=((-1, 0), (5, 5)))
            plan = YoloExportPlan(source, (good, bad))
            with self.assertRaisesRegex(ValueError, "bad.png"):
                export_yolo(plan, parent)
            self.assertEqual(list(parent.iterdir()), [source])

            cancel = Event()

            def stop_after_first(done, _total):
                if done:
                    cancel.set()

            with self.assertRaises(CancelledError):
                export_yolo(plan, parent, cancel=cancel, progress=stop_after_first)
            self.assertEqual(list(parent.iterdir()), [source])

    def test_cancelling_parallel_yolo_writes_keeps_only_completed_snapshots(self):
        with TemporaryDirectory() as temp:
            parent = Path(temp)
            source = parent / "source"
            entries = tuple(sample(source, f"board{index}.png", "train") for index in range(8))
            plan = YoloExportPlan(source, entries)
            cancel = Event()
            phase = None

            def set_phase(value):
                nonlocal phase
                phase = value

            def stop_during_write(done, _total):
                if phase == "写入 YOLO" and done:
                    cancel.set()

            with self.assertRaises(YoloExportCancelled) as stopped:
                export_yolo(plan, parent, YoloExportSettings(save_augmentation=True), cancel,
                            progress=stop_during_write, on_phase=set_phase, workers=4)
            output = stopped.exception.intermediate_output
            self.assertEqual(set(parent.iterdir()), {source, output})
            self.assertFalse((output / "images").exists())
            self.assertEqual(len(list((output / "intermediate/01_augmentation/train").glob("*.json"))), 16)
