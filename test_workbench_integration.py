from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from pcb_evaluation.augmented_split import AugmentedSplit
from pcb_evaluation.dataset_catalog import Dataset, DatasetCatalog, scan_labelme
from pcb_evaluation.dataset_processing import (
    AnnotationBatchCollision, LabelOutput, cleanup_candidates, export_annotation_batches, preprocess_dataset,
    recycle_candidates,
)
from pcb_evaluation.detection_formats import export_classification, export_detection_format, prepare_direct_yolo
from pcb_evaluation.evaluation_feedback import FeedbackQueue, detection_feedback, prepare_feedback_batch
from pcb_evaluation.file_io import file_version, read_json, write_json
from pcb_evaluation.incremental_split import plan_incremental_split, save_incremental_manifests
from pcb_evaluation.ok_samples import scan_ok_samples
from pcb_evaluation.preannotation import PreannotationSettings, preannotate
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
    def test_direct_yolo_splits_source_groups_and_requires_enough_groups(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, destination = root / "source", root / "output"
            for index in range(2):
                labeled_image(source, f"board-{index}.png", "blue", [])
            _, datasets, _, _ = preprocess_dataset(
                Dataset.from_paths(source), destination, "augment", augmentation=Augmentation(),
            )
            plan, issues = prepare_direct_yolo(datasets[0], (99, 1, 0), 42)
            self.assertEqual(issues, [])
            self.assertEqual({entry.split for entry in plan.entries}, {"train", "val"})
            for origin in {entry.origin for entry in plan.entries}:
                related = [entry for entry in plan.entries if entry.origin == origin]
                self.assertEqual(len(related), 2)
                self.assertEqual(len({entry.split for entry in related}), 1)
            with self.assertRaisesRegex(ValueError, "至少需要 3 组"):
                prepare_direct_yolo(datasets[0], (80, 10, 10), 42)

    def test_preannotation_maps_tiled_boxes_and_masks_back_to_the_original(self):
        from types import SimpleNamespace

        import numpy as np

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, destination = root / "images", root / "output"
            source.mkdir()
            image_path = source / "board.png"
            Image.new("RGB", (41, 31), "blue").save(image_path)
            weights = root / "model.pt"
            weights.touch()
            dataset = Dataset.from_paths(source)

            for task, tiled in (("detect", False), ("detect", True), ("segment", True)):
                with self.subTest(task=task, tiled=tiled):
                    batches = []

                    def predict(*, source, batch, **_settings):
                        self.assertEqual(batch, len(source))
                        batches.append(batch)
                        if not tiled:
                            self.assertEqual(source, [str(image_path)])
                        if task == "segment" and batch > 1:
                            raise RuntimeError("simulate a backend that only accepts one crop")
                        results = []
                        for item in source:
                            width, height = item.size if tiled else (41, 31)
                            boxes = SimpleNamespace(xyxy=np.array([[1, 2, 6, 7]]), conf=np.array([0.8]), cls=np.array([0]))
                            masks = SimpleNamespace(xy=[np.array([[1, 2], [6, 2], [4, 7]])]) if task == "segment" else None
                            results.append(SimpleNamespace(orig_shape=(height, width), boxes=boxes, masks=masks,
                                                           names={0: "banmian"}))
                        return results

                    settings = PreannotationSettings(task=task, batch=4, tiled_inference=tiled)
                    output, _, count, issues = preannotate(
                        dataset, weights, destination, settings,
                        model_factory=lambda _weights: SimpleNamespace(task=task, predict=predict),
                    )
                    self.assertEqual((count, issues), (1, []))
                    self.assertEqual((output / "data" / "board.png").read_bytes(), image_path.read_bytes())
                    self.assertFalse(image_path.with_suffix(".json").exists())
                    document = read_json(output / "data" / "board.json")
                    self.assertEqual((document["imageWidth"], document["imageHeight"]), (41, 31))
                    self.assertTrue(document["pcb_preannotation_pending"])
                    self.assertEqual(len(document["shapes"]), 6 if tiled else 1)
                    last = document["shapes"][-1]
                    if task == "segment":
                        self.assertEqual(last["shape_type"], "polygon")
                        self.assertEqual(last["points"], [[28, 17], [33, 17], [31, 22]])
                        self.assertEqual(batches, [4, 1, 1, 1, 1, 2, 1, 1])
                    elif tiled:
                        self.assertEqual(last["points"], [[28, 17], [33, 17], [33, 22], [28, 22]])
                        self.assertEqual(batches, [4, 2])
                    else:
                        self.assertEqual(last["points"], [[1, 2], [6, 2], [6, 7], [1, 7]])
                        self.assertEqual(batches, [1])
                    manifest = read_json(output / "result_manifest.json")
                    self.assertEqual(manifest["settings"]["tiled_inference"], tiled)

    def test_labelme_augmentation_transforms_polygon_and_rectangle_together(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, destination = root / "source", root / "export"
            polygon = {"label": "segment", "shape_type": "polygon", "points": [[2, 3], [30, 1], [11, 21]],
                       "group_id": 7, "flags": {"keep": True}}
            rectangle = rectangle_shape("banmian", (3, 4, 13, 15))
            path = labeled_image(source, "board.png", "blue", [polygon, rectangle])
            result, _, count, issues = preprocess_dataset(
                Dataset.from_paths(source), destination, "augment", augmentation=Augmentation((("rotate_90", None),)),
            )
            self.assertEqual((count, issues), (2, []))
            self.assertEqual(read_json(path.with_suffix(".json"))["shapes"], [polygon, rectangle])
            original = read_json(result / "data" / "board.json")
            self.assertEqual(original["shapes"], [polygon, rectangle])
            augmented = read_json(result / "data" / "board_a1.json")
            self.assertEqual((augmented["imageWidth"], augmented["imageHeight"]), (30, 40))
            self.assertEqual(augmented["shapes"], [
                {**polygon, "points": [[3, 38], [1, 10], [21, 29]]},
                rectangle_shape("banmian", (4, 27, 15, 37)),
            ])

    def test_classification_split_keeps_each_boards_crops_and_augmented_images_together(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, destination = root / "boards", root / "export"
            destination.mkdir()
            shapes = [rectangle_shape("scratch", (1, 1, 13, 14)), rectangle_shape("copper", (14, 2, 30, 16))]
            for index in range(3):
                labeled_image(source, f"board-{index}.png", "blue", shapes)
            _, datasets, _, _ = preprocess_dataset(Dataset.from_paths(source), destination, "roi")
            result = export_classification(datasets[0], destination, ratios=(1, 1, 1), augmentation=Augmentation(),
                                           augment_splits=("val",))
            samples = read_json(result / "result_manifest.json")["samples"]
            self.assertEqual(len(samples), 8)
            self.assertEqual({item["split"] for item in samples if item["operations"]}, {"val"})
            self.assertEqual({item["split"] for item in samples}, {"train", "val", "test"})
            for index in range(3):
                board = [item for item in samples if Path(item["origin_image"]).stem == f"board-{index}"]
                self.assertEqual(len({item["split"] for item in board}), 1)
                for item in board:
                    path = Path(item["image"])
                    self.assertEqual(path.parts[:2], (item["split"], item["category"]))
                    self.assertTrue((result / path).is_file())

    def test_annotation_batches_route_empty_and_missing_to_ok_screening(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            images, labels = source / "images", source / "labels"
            positive = labeled_image(images, "line/positive.png", "blue",
                                     [rectangle_shape("banmian;bansun", (8, 3, 29, 15))])
            empty = labeled_image(images, "line/empty.png", "white", [])
            missing = labeled_image(images, "line/missing.png", "white", [])
            broken = labeled_image(images, "line/broken.png", "white", [])
            missing.with_suffix(".json").unlink()
            broken.with_suffix(".json").unlink()

            label_dir = labels / "line"
            label_dir.mkdir(parents=True)
            positive_label = positive.with_suffix(".json").rename(label_dir / "positive.json")
            positive_document = read_json(positive_label)
            original = str(root / "archived" / "original.png")
            write_json(positive_label, {**positive_document, "pcb_origin_image": original})
            empty_label = labels / "other-name.json"
            document = read_json(empty.with_suffix(".json"))
            empty.with_suffix(".json").unlink()
            write_json(empty_label, {**document, "imagePath": "line/empty.png", "custom": {"keep": True}})
            (label_dir / "broken.json").write_text("{", encoding="utf-8")
            dataset = Dataset.from_paths(source, images="images", annotations="labels")

            result = export_annotation_batches(dataset, root / "output")
            self.assertEqual((result.annotated_count, result.ok_count), (1, 2))
            self.assertEqual([issue["type"] for issue in result.issues], ["unreadable_json"])
            annotated, ok = Path(result.annotated.root), Path(result.ok_candidates.root)
            self.assertEqual(read_json(annotated / "line/positive.json"), positive_document)
            self.assertEqual(read_json(positive_label)["pcb_origin_image"], original)
            self.assertEqual(scan_labelme(result.annotated).samples[0].origin, original)
            self.assertEqual((ok / "line/missing.png").read_bytes(), missing.read_bytes())
            self.assertFalse((ok / "line/missing.json").exists())
            self.assertFalse((ok / "line/broken.png").exists())
            self.assertEqual(read_json(ok / "line/empty.json"), {**document, "custom": {"keep": True}})
            self.assertEqual(read_json(empty_label)["imagePath"], "line/empty.png")
            self.assertEqual([(item.image.path.as_posix(), len(item.labels)) for item in scan_ok_samples(ok, ok).samples],
                             [("line/empty.png", 1), ("line/missing.png", 0)])

            flat = export_annotation_batches(dataset, root / "output", flatten=True, include_annotated=False)
            self.assertIsNone(flat.annotated)
            self.assertEqual({path.name for path in Path(flat.ok_candidates.root).iterdir()},
                             {"empty.png", "empty.json", "missing.png"})

    def test_annotation_batches_resolve_flat_stem_collisions_only_when_requested(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, destination = root / "source", root / "output"
            first = labeled_image(source, "first/board.png", "white", [])
            reserved = labeled_image(source, "first/board_2.png", "white", [])
            second = labeled_image(source, "second/BOARD.jpg", "white", [])
            second_label = second.with_suffix(".json")
            write_json(second_label, {"shapes": [], "custom": {"keep": True}})
            original_label = second_label.read_bytes()
            missing = labeled_image(source, "third/board.png", "white", [])
            missing.with_suffix(".json").unlink()
            dataset = Dataset.from_paths(source)

            with self.assertRaises(AnnotationBatchCollision) as conflict:
                export_annotation_batches(dataset, destination, flatten=True)
            self.assertEqual({row[0] for row in conflict.exception.rows}, {str(first), str(second), str(missing)})
            self.assertFalse(destination.exists())
            preserved = export_annotation_batches(dataset, destination)
            self.assertEqual(preserved.ok_count, 4)
            self.assertTrue((Path(preserved.ok_candidates.root) / "second/BOARD.jpg").is_file())
            self.assertFalse(preserved.renamed)

            flat = export_annotation_batches(dataset, destination, flatten=True, rename_conflicts=True)
            ok = Path(flat.ok_candidates.root)
            self.assertEqual(flat.renamed, {str(second): "待筛选 OK/BOARD_3.jpg", str(missing): "待筛选 OK/board_4.png"})
            self.assertEqual((ok / reserved.name).read_bytes(), reserved.read_bytes())
            self.assertEqual((ok / "BOARD_3.jpg").read_bytes(), second.read_bytes())
            self.assertEqual(read_json(ok / "BOARD_3.json"), {"shapes": [], "custom": {"keep": True},
                                                            "imagePath": "BOARD_3.jpg"})
            self.assertFalse((ok / "board_4.json").exists())
            self.assertEqual(second_label.read_bytes(), original_label)
            self.assertEqual(len(scan_ok_samples(ok, ok).samples), 4)

    def test_registered_crops_keep_the_existing_split_and_export_membership(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, destination = root / "input", root / "output"
            for index in range(4):
                image = labeled_image(source, f"sample{index}.png", (index, 40, 20),
                                      [rectangle_shape("banmian;bansun", (8, 3, 29, 15))])
                if index == 0:
                    label = image.with_suffix(".json")
                    write_json(label, {**read_json(label), "pcb_origin_image": str(image)})
            catalog = DatasetCatalog(root / "datasets.json")
            dataset = Dataset.from_paths(source)
            catalog.add(dataset)
            self.assertEqual(list(DatasetCatalog(catalog.path).entries.values()), [dataset])

            _, (crops,), count, issues = preprocess_dataset(dataset, destination, "grid", rows=1, columns=3)
            self.assertEqual((count, issues), (12, []))
            crop_root, entries, issues = generate_manifest(crops, random_seed=21)
            self.assertFalse(issues)
            self.assertTrue(all(entry.origin and Path(entry.origin).parent == source for entry in entries))
            for entry in entries:
                raw = read_json(crop_root / entry.annotation)
                self.assertNotIn("pcb_origin_image", raw)
                self.assertNotIn("imageData", raw)
                self.assertEqual(raw["imagePath"], Path(entry.image).name)
                with Image.open(crop_root / entry.image) as image:
                    self.assertEqual((raw["imageWidth"], raw["imageHeight"]), image.size)

            batches = export_annotation_batches(crops, destination)
            batch_scan = scan_labelme(batches.annotated)
            self.assertEqual({sample.origin for sample in batch_scan.samples}, {entry.origin for entry in entries})
            for sample in batch_scan.samples:
                raw = read_json(batch_scan.root / sample.annotation)
                self.assertNotIn("pcb_origin_image", raw)
                self.assertNotIn("imageData", raw)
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

    def test_label_split_and_augmentation_keep_provenance_in_batch_manifests(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            origin = str(root / "original" / "board.png")
            shape = rectangle_shape("banmian;yiwu", (8, 3, 29, 15))
            shape["attributes"] = {"surface": True}
            image = labeled_image(source, "line/board.png", "blue", [shape])
            raw = {**read_json(image.with_suffix(".json")), "pcb_origin_image": origin,
                   "pcb_preannotation_pending": False}
            write_json(image.with_suffix(".json"), raw)
            dataset = Dataset.from_paths(source)
            operations = (
                ("labels", {"outputs": (LabelOutput("before", "before", "before"),
                                        LabelOutput("after", "after", "after"))}),
                ("augment", {"augmentation": Augmentation(operations=(("rotate_90", None),))}),
            )
            for operation, settings in operations:
                with self.subTest(operation=operation):
                    final, outputs, count, issues = preprocess_dataset(dataset, root / "results", operation, **settings)
                    self.assertEqual((count, issues), (2, []))
                    records = read_json(final / "result_manifest.json")["samples"]
                    self.assertEqual({record["origin_image"] for record in records}, {origin})
                    if operation == "augment":
                        self.assertEqual([record["operations"] for record in records], [[], [["rotate_90", None]]])
                    else:
                        self.assertEqual({record["category"] for record in records}, {"banmian", "yiwu"})
                    for output in outputs:
                        data_root, entries, issues = generate_manifest(output)
                        self.assertTrue(entries)
                        self.assertFalse(issues)
                        for entry in entries:
                            self.assertEqual(entry.origin, origin)
                            label = read_json(data_root / entry.annotation)
                            self.assertNotIn("pcb_origin_image", label)
                            self.assertNotIn("imageData", label)
                            self.assertEqual(label["imagePath"], Path(entry.image).name)
                            self.assertIs(label["pcb_preannotation_pending"], False)
                            self.assertEqual(label["shapes"][0]["attributes"], shape["attributes"])
                            self.assertEqual(label["shapes"][0]["label"], entry.labels[0])
                            with Image.open(data_root / entry.image) as copied:
                                self.assertEqual((label["imageWidth"], label["imageHeight"]), copied.size)

    def test_preprocessing_outputs_are_identical_at_different_thread_counts(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            for index, label in enumerate(("a/b", "a?b", "a:b", "a_b", "a_b_2")):
                labeled_image(source, f"{index:02}.png", "blue", [rectangle_shape(label, (8, 3, 29, 15))])
            dataset = Dataset.from_paths(source)
            operations = (("roi", {}), ("augment", {"augmentation": Augmentation()}))
            for operation, options in operations:
                reference = None
                for workers in (1, 4, 8):
                    with self.subTest(operation=operation, workers=workers):
                        output, _, _, _ = preprocess_dataset(dataset, root / "output", operation,
                                                             workers=workers, **options)
                        files = {path.relative_to(output): path.read_bytes() for path in output.rglob("*")
                                 if path.is_file()}
                        if reference is None:
                            reference = files
                        self.assertEqual(files, reference)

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

    def test_blank_check_uses_texture_inside_each_pcb_outline(self):
        with TemporaryDirectory() as temporary:
            source = Path(temporary)
            empty = Image.new("RGB", (260, 180), (232, 232, 232))
            empty.save(source / "background.png")

            low_texture = empty.copy()
            draw = ImageDraw.Draw(low_texture)
            draw.polygon(((16, 18), (215, 18), (16, 158)), fill=(145, 30, 38))
            # The striped background is inside the bounding rectangle but outside the board.
            for x in range(115, 211, 8):
                draw.line((x, 105, x, 151), fill="black", width=2)
            for y in range(105, 152, 8):
                draw.line((115, y, 210, y), fill="black", width=2)
            low_texture.save(source / "red-flat.png")

            textured = empty.copy()
            draw = ImageDraw.Draw(textured)
            draw.rectangle((12, 20, 135, 165), fill=(35, 70, 160))
            draw.rectangle((165, 32, 244, 133), fill=(35, 70, 160))
            for x in range(170, 241, 8):
                draw.line((x, 38, x, 128), fill=(75, 115, 230), width=2)
            for y in range(38, 129, 8):
                draw.line((170, y, 240, y), fill=(75, 115, 230), width=2)
            textured.save(source / "blue-two-regions.png")
            (source / "broken.png").write_bytes(b"not an image")

            with patch("pcb_evaluation.dataset_processing.recycle_file") as recycle:
                candidates, issues = cleanup_candidates(Dataset.from_paths(source), "blank", 100)

            self.assertEqual({row.image: row.reason for row in candidates}, {
                "background.png": "待复核：未定位到 PCB 区域",
                "red-flat.png": "待复核：PCB 区域纹理偏低，最大边缘连通域面积 0",
            })
            self.assertEqual(issues, ["broken.png：图片解码失败"])
            recycle.assert_not_called()

    def test_blank_check_reports_fast_images_and_cancels_without_dispatching_more(self):
        from pcb_evaluation.pcb_blank_detector import BlankImageAnalysis

        with TemporaryDirectory() as temporary:
            source = Path(temporary)
            for name in ("a.png", "b.png", "c.png"):
                (source / name).touch()
            cancel = Event()
            slow_started = Event()
            release_slow = Event()
            reported = Event()
            phases = []
            visited = []

            def analyze(path, _area):
                visited.append(path.name)
                if path.name == "a.png":
                    slow_started.set()
                    if not release_slow.wait(5):
                        raise AssertionError("The slow image was never released.")
                elif not slow_started.wait(5):
                    raise AssertionError("The first image did not start.")
                return BlankImageAnalysis(False, "no_pcb_region", None, 0)

            def progress(completed, _total):
                if phases and completed == 1:
                    cancel.set()
                    reported.set()

            detector = "pcb_evaluation.pcb_blank_detector.PcbBlankDetector.analyze"
            with patch(detector, side_effect=analyze), ThreadPoolExecutor(1) as executor:
                future = executor.submit(cleanup_candidates, Dataset.from_paths(source), "blank", 100,
                                         cancel, workers=2, phase=phases.append, progress=progress)
                try:
                    self.assertTrue(reported.wait(4))
                    self.assertFalse(future.done())
                finally:
                    release_slow.set()
                with self.assertRaises(CancelledError):
                    future.result(timeout=5)
            self.assertCountEqual(visited, ["a.png", "b.png"])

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
