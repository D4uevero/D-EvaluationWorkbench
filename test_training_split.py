import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pcb_evaluation.evaluation import write_json
from pcb_evaluation.training_split import (
    EXCLUDED, SplitEntry, coverage, generate_manifest, load_manifest, save_manifest, save_train_only_report,
    stratify, train_only_labels,
)


class TrainingSplitTests(unittest.TestCase):
    def test_balances_holdouts_and_keeps_every_image_with_a_rare_label_in_train(self):
        entries = [
            SplitEntry(f"{index}.jpg", f"{index}.json", ("banmian;yanghua",) if index >= 3
                       else ("banmian;yanghua", "hanmian;guashang"))
            for index in range(40)
        ]
        result = stratify(entries)
        self.assertEqual(result, stratify(reversed(entries)))
        self.assertEqual({item.image for item in result}, {item.image for item in entries})
        totals, labels = coverage(result)
        self.assertEqual(totals, {"train": 32, "val": 4, "test": 4})
        self.assertEqual(labels["hanmian;guashang"], {"train": 3})

    def test_train_coverage_takes_priority_when_holdouts_cannot_be_filled(self):
        entries = [SplitEntry(f"{index}.jpg", f"{index}.json", (f"banmian;rare{index}",))
                   for index in range(20)]
        self.assertTrue(all(entry.split == "train" for entry in stratify(entries)))

    def test_random_manifest_meets_quotas_and_repeats_with_same_seed(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for index in range(20):
                (root / f"{index}.jpg").touch()
                write_json(root / f"{index}.json", {"shapes": [
                    {"shape_type": "rectangle", "label": f"banmian;rare{index}"},
                ]})

            source, entries, issues = generate_manifest(root, random_seed=0)
            totals, labels = coverage(entries)
            self.assertEqual(totals, {"train": 16, "val": 2, "test": 2})
            self.assertEqual(len({entry.image for entry in entries}), 20)
            self.assertEqual(sum(not counts["train"] for counts in labels.values()), 4)
            self.assertEqual(generate_manifest(root, random_seed=0, workers=4), (source, entries, issues))
            self.assertNotEqual(generate_manifest(root, random_seed=1)[1], entries)

    def test_random_manifest_meets_quotas_and_repeats_with_same_seed(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for index in range(20):
                (root / f"{index}.jpg").touch()
                write_json(root / f"{index}.json", {"shapes": [
                    {"shape_type": "rectangle", "label": f"banmian;rare{index}"},
                ]})

            source, entries, issues = generate_manifest(root, random_seed=0)
            totals, labels = coverage(entries)
            self.assertEqual(totals, {"train": 16, "val": 2, "test": 2})
            self.assertEqual(len({entry.image for entry in entries}), 20)
            self.assertEqual(sum(not counts["train"] for counts in labels.values()), 4)
            self.assertEqual(generate_manifest(root, random_seed=0, workers=4), (source, entries, issues))
            self.assertNotEqual(generate_manifest(root, random_seed=1)[1], entries)

    def test_train_only_report_uses_complete_labels_and_ignores_excluded_images_for_filtering(self):
        labels = [
            ("train", ("banmian;yanghua", "guanchuan;juyou", "hanmian;val", "hanmian;test", "hanmian")),
            ("train", ("banmian;yanghua",)),
            ("val", ("hanmian;val", "banmian;holdout")),
            ("test", ("hanmian;test",)),
            (EXCLUDED, ("guanchuan;juyou", "guanchuan;excluded")),
        ]
        entries = [SplitEntry(f"{i}.jpg", f"{i}.json", names, split) for i, (split, names) in enumerate(labels)]
        _, counts = coverage(entries)
        rows = train_only_labels(counts)
        self.assertEqual([(label, counts["train"]) for label, counts in rows],
                         [("guanchuan;juyou", 1), ("banmian;yanghua", 2)])
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "补采清单.csv"
            save_train_only_report(path, rows)
            with path.open(encoding="utf-8-sig", newline="") as stream:
                exported = list(csv.DictReader(stream))
        self.assertEqual(exported[0], {"完整标签": "guanchuan;juyou", "训练集原图数": "1", "验证集原图数": "0",
                                       "测试集原图数": "0", "排除原图数": "1"})
        self.assertEqual(exported[1]["训练集原图数"], "2")

    def test_scan_skips_invalid_labels_and_csv_preserves_manual_assignments(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            shapes = {
                "good": [{"shape_type": "rectangle", "label": "banmian;氧化"}] * 2,
                "empty": [],
                "bad": [{"shape_type": "rectangle", "label": ""}],
            }
            for name, items in shapes.items():
                (root / f"{name}.jpg").touch()
                write_json(root / f"{name}.json", {"shapes": items})
            (root / "missing.jpg").touch()

            source, entries, issues = generate_manifest(root)
            self.assertEqual(source, root.resolve())
            self.assertEqual(entries, [SplitEntry("empty.jpg", "empty.json", ()),
                                       SplitEntry("good.jpg", "good.json", ("banmian;氧化",))])
            self.assertEqual({issue["type"] for issue in issues}, {"missing_label", "missing_annotation"})
            self.assertEqual(generate_manifest(root, workers=4), (source, entries, issues))
            edited = [SplitEntry("empty.jpg", "empty.json", (), EXCLUDED),
                      SplitEntry("good.jpg", "good.json", ("banmian;氧化",), "test")]
            manifest = root / "清单.csv"
            save_manifest(manifest, source, edited)
            self.assertEqual(load_manifest(manifest), (source, edited))
            self.assertEqual(generate_manifest(root)[1], entries)
