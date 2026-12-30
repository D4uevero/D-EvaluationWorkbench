from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Lock, get_ident
import unittest
from unittest.mock import patch

from PIL import Image

from pcb_evaluation.evaluation import read_json
from pcb_evaluation.ok_samples import export_split_directory, inspect_images, process_samples, scan_ok_samples, split_counts
from pcb_evaluation.training_transforms import Augmentation


class OkSampleTests(unittest.TestCase):
    def setUp(self):
        workspace = self.enterContext(TemporaryDirectory())
        self.images = Path(workspace) / "images"
        self.labels = Path(workspace) / "labels"
        self.output = Path(workspace) / "output"
        for directory in (self.images, self.labels, self.output):
            directory.mkdir()

    def image(self, name):
        file = self.images / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"image data")
        return file

    def label(self, name, content):
        file = self.labels / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(content, encoding="utf-8-sig")
        return file

    def test_matches_relative_paths_and_excludes_unreliable_pairs(self):
        for name in ("train/a.JPG", "val/a.JPG", "train/b.png", "train/b.jpg", "train/c.png", "train/d.png",
                     "val/e.png", "val/f.png", "val/g.png", "test/h.png"):
            self.image(name)
        self.label("train/A.TXT", "\n ")
        self.label("val/a.txt", "0 0.5 0.5 0.1 0.1")
        self.label("train/b.txt", "")
        self.label("train/c.json", "{")
        self.label("train/d.json", '{"imagePath":"another.png","shapes":[]}')
        self.label("val/e.json", '{"imagePath":"e.png","shapes":[]}')
        self.label("val/f.txt", "")
        self.label("val/f.json", '{"shapes":[{"label":"defect"}]}')
        (self.labels / "val/g.txt").mkdir()

        report = scan_ok_samples(self.images, self.labels)
        self.assertEqual(report.total, 10)
        self.assertEqual(report.excluded, 5)
        self.assertEqual({sample.image.path.as_posix(): [item.path.as_posix() for item in sample.labels]
                          for sample in report.samples}, {
                              "train/a.JPG": ["train/A.TXT"], "val/e.png": ["val/e.json"], "test/h.png": [],
                          })

    def test_exports_valid_samples_and_omits_newly_labeled_images(self):
        self.image("train/a.png")
        self.image("val/a.png")
        empty = self.label("val/a.txt", "")
        report = scan_ok_samples(self.images, self.labels)
        self.label("train/a.txt", "0 0.5 0.5 0.1 0.1")

        copied = []
        result = process_samples(report, report.samples, destination=self.output,
                                 copying=lambda done, total: copied.append((done, total)))
        self.assertEqual(copied, [(0, 1), (1, 1)])
        self.assertEqual(result.completed, {Path("val/a.png")})
        self.assertEqual(result.skipped, 1)
        self.assertEqual((result.output / "images/val/a.png").read_bytes(), b"image data")
        self.assertEqual((result.output / "labels/val/a.txt").read_bytes(), empty.read_bytes())
        self.assertFalse((result.output / "images/train/a.png").exists())
        self.assertTrue((self.images / "val/a.png").exists())

    def test_split_counts_round_and_distribute_every_sample(self):
        self.assertEqual(split_counts(10, (80, 10, 10)), (8, 1, 1))
        self.assertEqual(split_counts(10, (8, 1, 1)), (8, 1, 1))
        self.assertEqual(split_counts(17, (2, 1, 0)), (11, 6, 0))
        self.assertEqual(split_counts(5, (80, 10, 10)), (4, 1, 0))
        with self.assertRaises(ValueError):
            split_counts(10, (0, 0, 0))

    def test_split_export_copies_each_valid_image_and_its_sidecars_to_one_split(self):
        relatives = [f"batch-{index:02}/same.png" for index in range(11)]
        for index, relative in enumerate(relatives):
            self.image(relative)
            if index % 2 == 0:
                self.label(str(Path(relative).with_suffix(".txt")), "")
            if index % 3 == 0:
                self.label(str(Path(relative).with_suffix(".json")), '{"imagePath":"same.png","shapes":[]}')
        report = scan_ok_samples(self.images, self.labels)
        self.label("batch-10/same.txt", "0 0.5 0.5 0.1 0.1")

        result = process_samples(report, report.samples, destination=self.output, split_ratios=(8, 1, 1))
        self.assertEqual(result.splits, {"train": 8, "val": 1, "test": 1})
        self.assertEqual(result.skipped, 1)
        self.assertFalse(result.errors)
        exported = set()
        for split, count in result.splits.items():
            parent = result.output / "images" / split
            files = list(parent.rglob("*.png"))
            self.assertEqual(len(files), count)
            for file in files:
                relative = file.relative_to(parent)
                self.assertNotIn(relative, exported)
                exported.add(relative)
                for suffix in (".txt", ".json"):
                    label = relative.with_suffix(suffix)
                    original = self.labels / label
                    copied = result.output / "labels" / split / label
                    self.assertEqual(copied.exists(), original.exists())
                    if original.exists():
                        self.assertEqual(copied.read_bytes(), original.read_bytes())
        self.assertEqual(exported, {Path(relative) for relative in relatives[:-1]})
        self.assertTrue(all((self.images / relative).exists() for relative in relatives))

    def test_standalone_split_exports_selected_folder_with_optional_labels(self):
        for index in range(10):
            self.image(f"batch/{index}.png")
        self.label("batch/0.txt", "0 0.5 0.5 0.1 0.1")
        self.label("batch/1.txt", "")

        without_labels = export_split_directory(self.images, None, self.output, (8, 1, 1))
        self.assertEqual(without_labels.splits, {"train": 8, "val": 1, "test": 1})
        self.assertEqual(len(list((without_labels.output / "images").rglob("*.png"))), 10)
        self.assertFalse(list((without_labels.output / "labels").rglob("*.txt")))

        with_labels = export_split_directory(self.images, self.labels, self.output, (1, 1, 0))
        self.assertEqual(with_labels.splits, {"train": 5, "val": 4, "test": 0})
        self.assertNotEqual(with_labels.output, without_labels.output)
        self.assertFalse(list((with_labels.output / "images").rglob("0.png")))
        label, = (with_labels.output / "labels").rglob("1.txt")
        relative = label.relative_to(with_labels.output / "labels")
        self.assertEqual(relative.parts[1:], ("batch", "1.txt"))
        self.assertTrue((with_labels.output / "images" / relative.with_suffix(".png")).is_file())

    def test_split_augmentation_stays_with_its_original_and_keeps_empty_labels(self):
        for index in range(4):
            file = self.image(f"batch/{index}.png")
            with Image.new("RGB", (8, 5)) as image:
                image.putpixel((1, 2), (255, 0, 0))
                image.save(file)
        self.label("batch/1.txt", "")
        self.label("batch/1.json", '{"imagePath":"1.png","shapes":[],"imageWidth":8,"imageHeight":5}')
        self.image("batch/defect.png")
        self.label("batch/defect.txt", "0 0.5 0.5 0.1 0.1")

        config = Augmentation((("rotate_90", None),), outputs_per_image=2)
        result = export_split_directory(self.images, self.labels, self.output, (1, 2, 1),
                                        augmentation=config, augment_splits=("val",), workers=4)
        self.assertEqual(result.splits, {"train": 1, "val": 2, "test": 1})
        self.assertEqual(result.augmented, {"train": 0, "val": 4, "test": 0})
        self.assertFalse(result.errors)
        copies = sorted((result.output / "images/val/batch").glob("*_a*.png"))
        self.assertEqual([file.name for file in copies], ["1_a1.png", "1_a2.png", "3_a1.png", "3_a2.png"])
        self.assertFalse(list((result.output / "images").rglob("defect.png")))
        for file in copies:
            with Image.open(file) as rotated:
                self.assertEqual(rotated.size, (5, 8))
                self.assertEqual(rotated.getpixel((2, 6)), (255, 0, 0))
        labels = result.output / "labels/val/batch"
        augmented_label = read_json(labels / "1_a1.json")
        self.assertEqual(augmented_label["imagePath"], "1_a1.png")
        self.assertEqual((augmented_label["imageWidth"], augmented_label["imageHeight"]), (5, 8))
        self.assertEqual(augmented_label["shapes"], [])
        self.assertEqual((labels / "1_a1.txt").read_bytes(), (self.labels / "batch/1.txt").read_bytes())
        self.assertFalse(list(labels.glob("3_a*")))

    def test_split_augmentation_names_do_not_overwrite_originals(self):
        for name, color in (("board.png", "red"), ("board_a1.png", "blue")):
            with Image.new("RGB", (2, 2), color) as image:
                image.save(self.images / name)
        result = export_split_directory(self.images, None, self.output, (1, 0, 0), augmentation=Augmentation(), workers=4)
        train = result.output / "images/train"
        self.assertEqual((train / "board_a1.png").read_bytes(), (self.images / "board_a1.png").read_bytes())
        with Image.open(train / "board_a1_2.png") as enhanced:
            self.assertEqual(enhanced.getpixel((0, 0)), (255, 0, 0))
        self.assertEqual(result.augmented["train"], 2)

    def test_parallel_scan_preserves_results_and_reports_progress(self):
        for index in range(72):
            self.image(f"train/{index:03}.png")
            if index % 3 == 0:
                self.label(f"train/{index:03}.txt", "0 0.5 0.5 0.1 0.1")
        expected = scan_ok_samples(self.images, self.labels)
        workers = set()
        worker_lock = Lock()
        start_together = Barrier(4, timeout=5)
        updates = []

        def inspect(*args):
            worker = get_ident()
            with worker_lock:
                first_batch = worker not in workers
                workers.add(worker)
            if first_batch:
                start_together.wait()
            return inspect_images(*args)

        with patch("pcb_evaluation.ok_samples.inspect_images", side_effect=inspect):
            result = scan_ok_samples(self.images, self.labels, workers=4,
                                     progress=lambda checked, total: updates.append((checked, total)))

        self.assertEqual(result, expected)
        self.assertEqual(len(workers), 4)
        self.assertEqual(updates[0], (0, None))
        self.assertIn((72, None), updates)
        checked = [count for count, total in updates if total == 72]
        self.assertEqual(checked[0], 0)
        self.assertEqual(checked[-1], 72)
        self.assertEqual(checked, sorted(set(checked)))

    def test_recycles_only_selected_unchanged_images_and_their_empty_labels(self):
        selected = self.image("train/a.png")
        unselected = self.image("train/b.png")
        changed = self.image("train/c.png")
        empty = self.label("train/a.txt", "")
        other_label = self.label("train/b.txt", "")
        report = scan_ok_samples(self.images, self.labels)
        selection = [sample for sample in report.samples if sample.image.path.name != unselected.name]
        changed_label = self.label("train/c.txt", "0 0.5 0.5 0.1 0.1")

        def mock_recycle(path):
            path.rename(self.output / path.name)

        with patch("pcb_evaluation.ok_samples.recycle_file", side_effect=mock_recycle) as recycle:
            result = process_samples(report, selection)

        self.assertEqual([call.args[0] for call in recycle.call_args_list], [selected, empty])
        self.assertEqual(result.completed, {Path("train/a.png")})
        self.assertEqual(result.skipped, 1)
        self.assertEqual(result.scan.total, 2)
        self.assertTrue(unselected.exists() and other_label.exists() and changed.exists() and changed_label.exists())
