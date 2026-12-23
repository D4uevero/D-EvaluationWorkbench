from dataclasses import replace
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from pcb_evaluation.evaluation import read_json, write_json
from pcb_evaluation.incremental_split import adjust_rare_labels, plan_incremental_split, save_incremental_manifests
from pcb_evaluation.training_export import YoloExportPlan, YoloExportSettings, export_yolo
from pcb_evaluation.training_split import SplitEntry, initial_split, load_manifest, save_manifest


LABEL = "hanmian;kongsun"


def sample(root, name, color, split="train", label=LABEL):
    image = root / f"{name}.png"
    image.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (10, 10), (color, 0, 0)).save(image)
    annotation = image.with_suffix(".json")
    write_json(annotation, {"imagePath": image.name, "imageWidth": 10, "imageHeight": 10, "shapes": [{
        "shape_type": "rectangle", "label": label, "points": [[1, 1], [5, 5]],
    }]})
    return SplitEntry(image.relative_to(root).as_posix(), annotation.relative_to(root).as_posix(), (label,), split)


class IncrementalSplitTests(unittest.TestCase):
    def test_merges_unchanged_baseline_and_exports_only_new_images(self):
        with TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            root = workspace / "data"
            baseline = [sample(root, "old/PCB01_cam1", 10), sample(root, "old/PCB02_cam1", 20)]
            manifest = workspace / "old.csv"
            save_manifest(manifest, root, baseline)
            original_manifest = manifest.read_bytes()
            first = sample(root, "batch/PCB01_cam2", 11)
            second = sample(root, "batch/PCB03_cam1", 30)
            duplicate = sample(root, "batch/PCB05_cam1", 50)
            copyfile(root / baseline[0].image, root / duplicate.image)

            plan = plan_incremental_split(manifest, root / "batch", workers=2)
            splits = {entry.image: entry.split for entry in plan.suggested}
            self.assertEqual(plan.initial, (first, second))
            self.assertEqual(splits, {first.image: "val", second.image: "train"})
            self.assertIn(LABEL, plan.reasons[first.image])
            self.assertEqual(plan.issues[0]["type"], "existing_image")
            before, after = plan.counts(splits)
            self.assertEqual(before[LABEL], {"train": 2})
            self.assertEqual(after[LABEL], {"train": 3, "val": 1})
            splits[first.image] = "test"

            new_csv, merged_csv = save_incremental_manifests(plan, splits, workspace)
            _, added = load_manifest(new_csv)
            _, merged = load_manifest(merged_csv)
            self.assertEqual(merged, baseline + added)
            self.assertEqual({entry.split for entry in added if entry.image == first.image}, {"test"})
            self.assertEqual(manifest.read_bytes(), original_manifest)
            self.assertNotEqual(save_incremental_manifests(plan, splits, workspace)[0], new_csv)

            result = export_yolo(YoloExportPlan.from_csv(new_csv), workspace, YoloExportSettings(augmentation=None))
            exported = {path.relative_to(result / "images").as_posix() for path in (result / "images").rglob("*.png")}
            self.assertEqual(exported, {f"{entry.split}/{entry.image}" for entry in added})
            self.assertFalse((result / "images" / "train" / baseline[0].image).exists())

    def test_common_labels_keep_the_selected_initial_split(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline = [sample(root, "old/image", 30)]
            manifest = root / "old.csv"
            save_manifest(manifest, root, baseline)
            added = [sample(root, f"batch/{index:02d}", index) for index in range(20)]
            for seed in (None, 0):
                plan = plan_incremental_split(manifest, root / "batch", random_seed=seed)
                self.assertEqual(plan.initial, tuple(initial_split(added, seed)))
                self.assertEqual(plan.suggested, plan.initial)
                self.assertEqual(plan.reasons, {})

    def test_adjusts_missing_train_and_test_coverage_without_losing_other_labels(self):
        missing = "banmian;cahua"
        baseline = [SplitEntry("old.jpg", "old.json", (LABEL,)),
                    SplitEntry("old_val.jpg", "old_val.json", (LABEL,), "val")]
        initial = [SplitEntry("a.jpg", "a.json", (LABEL, missing), "val"),
                   SplitEntry("b.jpg", "b.json", (LABEL,))]
        adjusted, reasons = adjust_rare_labels(baseline, initial)
        self.assertEqual([entry.split for entry in adjusted], ["train", "test"])
        self.assertIn(missing, reasons["a.jpg"])
        self.assertIn(LABEL, reasons["b.jpg"])

    def test_scanning_the_root_skips_baseline_images_and_trains_new_labels(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            old = sample(root, "old/PCB01_cam1", 10)
            manifest = root / "old.csv"
            save_manifest(manifest, root, [old])
            new = sample(root, "batch/PCB02_cam1", 20, label="banmian;cahua")
            plan = plan_incremental_split(manifest, root)
            self.assertEqual(plan.issues, ({"type": "existing_image", "file": old.image,
                                            "detail": str(root.resolve() / old.image)},))
            self.assertEqual(plan.assigned_entries({new.image: "train"}), [new])
            self.assertEqual(plan.suggested, (new,))

    def test_external_batch_keeps_its_source_in_both_manifests_and_yolo(self):
        with TemporaryDirectory() as temporary:
            workspace = Path(temporary).resolve()
            old_root = workspace / "old"
            first_batch = workspace / "new"
            second_batch = workspace / "next"
            original = sample(old_root, "image", 10)
            val = sample(old_root, "val", 15, "val")
            manifest = workspace / "old.csv"
            save_manifest(manifest, old_root, [original, val])
            old_bytes = manifest.read_bytes()
            new = sample(first_batch, "image", 20)

            plan = plan_incremental_split(manifest, first_batch)
            new_csv, merged_csv = save_incremental_manifests(plan, {new.image: "train"}, workspace)
            self.assertEqual(manifest.read_bytes(), old_bytes)
            self.assertEqual(load_manifest(new_csv), (first_batch, [new]))
            self.assertEqual(load_manifest(merged_csv), (old_root, [original, val, replace(new, source=first_batch)]))

            settings = YoloExportSettings(augmentation=None)
            only_new = export_yolo(YoloExportPlan.from_csv(new_csv), workspace, settings)
            self.assertEqual((only_new / "images/train/image.png").read_bytes(), (first_batch / new.image).read_bytes())

            merged_plan = YoloExportPlan.from_csv(merged_csv)
            result = export_yolo(merged_plan, workspace, settings)
            self.assertEqual((result / "images/train/image.png").read_bytes(), (old_root / original.image).read_bytes())
            self.assertEqual((result / "images/train/image_2.png").read_bytes(), (first_batch / new.image).read_bytes())
            records = read_json(result / "result_manifest.json")["samples"]
            self.assertEqual({(item["source_root"], item["source_image"]) for item in records},
                             {(str(old_root), original.image), (str(old_root), val.image), (str(first_batch), new.image)})
            reused = export_yolo(merged_plan, workspace, previous_export=result)
            self.assertEqual((reused / "images/train/image_2.png").read_bytes(), (first_batch / new.image).read_bytes())

            next_picture = sample(second_batch, "image", 30)
            duplicate = sample(second_batch, "copy", 40)
            copyfile(first_batch / new.image, second_batch / duplicate.image)
            next_plan = plan_incremental_split(merged_csv, second_batch)
            self.assertEqual([item.image for item in next_plan.suggested], [next_picture.image])
            self.assertEqual(next_plan.issues[0]["detail"], str(first_batch / new.image))
