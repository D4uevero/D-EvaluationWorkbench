from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from pcb_evaluation.augmented_split import AugmentedSplit
from pcb_evaluation.dataset_catalog import Dataset, DatasetCatalog, scan_labelme
from pcb_evaluation.dataset_processing import cleanup_candidates, preprocess_dataset, recycle_candidates
from pcb_evaluation.detection_formats import export_detection_format
from pcb_evaluation.evaluation_feedback import FeedbackQueue, detection_feedback, prepare_feedback_batch
from pcb_evaluation.file_io import file_version, read_json, write_json
from pcb_evaluation.incremental_split import plan_incremental_split, save_incremental_manifests
from pcb_evaluation.training_export import (
    YoloExportPlan, YoloExportSettings, export_planned_split, export_yolo, plan_augmented_split,
)
from pcb_evaluation.training_split import generate_manifest, load_manifest, random_split, save_manifest, scan_split_entries
from pcb_evaluation.training_transforms import Augmentation
from pcb_evaluation.xanylabeling import annotation_document, rectangle_shape


def labeled_image(root, name, color, shapes):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (40, 30), color).save(path)
    write_json(path.with_suffix(".json"), annotation_document(path.name, (40, 30), shapes))
    return path


def membership(output):
    return {(row["split"], row["image"]) for row in read_json(output / "result_manifest.json")["samples"]}


class WorkbenchIntegrationTests(unittest.TestCase):
    def test_registered_crops_keep_the_existing_split_and_export_membership(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, destination = root / "input", root / "output"
            for index in range(4):
                labeled_image(source, f"sample{index}.png", (index, 40, 20),
                              [rectangle_shape("banmian;bansun", (8, 3, 29, 15))])
            catalog = DatasetCatalog(root / "datasets.json")
            dataset = Dataset.from_paths(source)
            catalog.add(dataset)
            self.assertEqual(list(DatasetCatalog(catalog.path).entries.values()), [dataset])

            _, (crops,), count, issues = preprocess_dataset(dataset, destination, "grid", rows=1, columns=3)
            self.assertEqual((count, issues), (12, []))
            crop_root, entries, issues = generate_manifest(crops, random_seed=21)
            self.assertFalse(issues)
            self.assertTrue(all(entry.origin and Path(entry.origin).parent == source for entry in entries))
            self.assertEqual([item.split for item in entries],
                             [item.split for item in random_split([replace(row, origin=None) for row in entries], 21)])
            csv = root / "baseline.csv"
            save_manifest(csv, crop_root, entries)
            self.assertEqual(load_manifest(csv), (crop_root, entries))

            yolo = export_yolo(YoloExportPlan.from_csv(csv), destination, YoloExportSettings(augmentation=None))
            coco = export_detection_format(crop_root, entries, destination, "COCO")
            voc = export_detection_format(crop_root, entries, destination, "VOC")
            self.assertEqual(membership(yolo), membership(coco))
            self.assertEqual(membership(yolo), membership(voc))
            mapping = read_json(coco / "result_manifest.json")["categories"]
            self.assertEqual([(row["id"], row["yolo_id"]) for row in mapping], [(1, 0), (2, 1), (3, 2)])

            plan = plan_augmented_split(crops, Augmentation(), AugmentedSplit(), workers=1)
            augmented_yolo = export_planned_split(plan, destination)
            augmented_coco = export_detection_format(plan.source, plan.entries, destination, "COCO",
                                                      augmented_plan=plan)
            self.assertEqual(membership(augmented_coco), membership(augmented_yolo))

    def test_separate_roots_and_image_path_fallback_keep_polygons_browsable(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = labeled_image(root, "images/page/board.png", "blue", [])
            image.with_suffix(".json").unlink()
            polygon = {"label": "segment", "shape_type": "polygon", "points": [[2, 3], [30, 1], [11, 21]]}
            annotation = root / "labels" / "moved.json"
            write_json(annotation, annotation_document("page/board.png", (40, 30), [polygon]))
            dataset = Dataset.from_paths(root, images="images", annotations="labels")
            scan = scan_labelme(dataset)
            self.assertEqual(scan.samples[0].annotation, "labels/moved.json")
            self.assertEqual(scan.samples[0].shapes, [polygon])
            _, entries, issues = scan_split_entries(dataset)
            self.assertEqual(entries, [])
            self.assertEqual([row["type"] for row in issues], ["non_rectangle"])

            extra = labeled_image(root, "images/new.png", "white", [])
            extra.with_suffix(".json").unlink()
            candidates, _ = cleanup_candidates(dataset, "missing", 100)
            self.assertEqual([row.image for row in candidates], ["images/new.png"])
            write_json(root / "labels" / "new.json", annotation_document(extra.name, (40, 30), []))
            with patch("pcb_evaluation.dataset_processing.recycle_file") as recycle:
                count, failures = recycle_candidates(dataset, candidates)
            self.assertEqual(count, 0)
            self.assertTrue(failures)
            recycle.assert_not_called()

    def test_evaluation_feedback_feeds_the_existing_incremental_manifest(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline_image = labeled_image(root / "old", "old.png", "black", [])
            source, entries, _ = generate_manifest(baseline_image.parent)
            baseline = root / "baseline.csv"
            save_manifest(baseline, source, entries)
            box = {"label": "hanmian", "xyxy": [3, 4, 15, 18]}
            image = labeled_image(root / "test", "new.png", "blue", [rectangle_shape(box["label"], box["xyxy"])])
            report = {"id": "report", "run_id": "run", "source": str(image.parent), "annotations": str(image.parent),
                      "images": [{"image": image.name, "version": file_version(image), "truth": [box]}],
                      "issues": [{"type": "fn", "image_index": 0, "box_index": 0}]}
            queue = FeedbackQueue(root / "findings.json")
            self.assertEqual(queue.add(detection_feedback(report, [0])), 1)
            self.assertEqual(queue.add(detection_feedback(report, [0])), 0)
            output = root / "output"
            dataset, samples, failures = prepare_feedback_batch(queue.load(), output)
            self.assertFalse(samples[0]["needs_review"])
            self.assertFalse(failures)
            plan = plan_incremental_split(baseline, dataset)
            added, merged = save_incremental_manifests(plan, {row.image: row.split for row in plan.suggested}, output)
            self.assertEqual(Path(load_manifest(added)[1][0].origin), image.resolve())
            self.assertEqual(len(load_manifest(merged)[1]), 2)
