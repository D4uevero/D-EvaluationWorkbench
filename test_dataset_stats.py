from collections import Counter
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree
from zipfile import ZipFile

from pcb_evaluation.dataset_stats import scan_dataset
from pcb_evaluation.dataset_xlsx import SHEET_NS, write_dataset_xlsx
from pcb_evaluation.evaluation import write_json


def rectangle(label):
    return {"shape_type": "rectangle", "label": label}


class DatasetStatsTests(unittest.TestCase):
    def test_groups_fine_labels_and_counts_each_image_once_per_group(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for batch, labels in (
                ("A", ["banmian;yiwu", "banmian;yiwu", "banmian;cahua", "hanmian;cahua"]),
                ("B", ["banmian;yiwu", "hanmian", "hanmian;shuiyin;bianse"]),
            ):
                image = root / batch / "frame.jpg"
                image.parent.mkdir()
                image.touch()
                write_json(image.with_suffix(".json"), {
                    "imagePath": image.name, "shapes": [rectangle(label) for label in labels],
                })

            progress = []
            report = scan_dataset(root, progress=lambda done, total: progress.append((done, total)))
            self.assertEqual(progress[0], (0, 4))
            self.assertIn((2, 4), progress)
            self.assertEqual(progress[-1], (4, 4))
            self.assertEqual(report["summary"], {
                "images": 2, "annotation_files": 2, "paired_images": 2, "empty_annotations": 0,
                "boxes": 7, "label_count": 5, "coarse_count": 2,
            })
            self.assertEqual(report["classes"], [
                {"coarse": "banmian", "boxes": 4, "images": 2},
                {"coarse": "hanmian", "boxes": 3, "images": 2},
            ])
            self.assertEqual(report["labels"][0], {
                "label": "banmian;yiwu", "coarse": "banmian", "fine": "yiwu", "boxes": 3, "images": 2,
            })
            labels = {row["label"]: row for row in report["labels"]}
            self.assertEqual(labels["hanmian;shuiyin;bianse"]["fine"], "shuiyin;bianse")
            self.assertIsNone(labels["hanmian"]["fine"])
            self.assertEqual(report["fine_classes"], [
                {"fine": "yiwu", "boxes": 3, "images": 2},
                {"fine": "cahua", "boxes": 2, "images": 1},
                {"fine": "shuiyin;bianse", "boxes": 1, "images": 1},
            ])
            self.assertFalse(report["issues"])

    def test_only_counts_paired_boxes_and_skips_its_own_saved_report(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("paired.jpg", "paired.png", "corrupt.jpg", "empty.jpg", "mismatch.jpg"):
                (root / name).touch()
            (root / "corrupt.json").write_text("{", encoding="utf-8")
            write_json(root / "paired.json", {
                "imagePath": "batch\\paired.png",
                "shapes": [rectangle("banmian;yiwu"), rectangle(""), {"shape_type": "polygon", "label": "noise"}],
            })
            write_json(root / "empty.json", {"shapes": []})
            write_json(root / "orphan.json", {"shapes": [rectangle("hanmian;yiwu")]})
            write_json(root / "mismatch.json", {"imagePath": "other.jpg", "shapes": [rectangle("noise")]})

            report = scan_dataset(root)
            self.assertEqual(report["summary"]["paired_images"], 2)
            self.assertEqual(report["summary"]["boxes"], 1)
            self.assertEqual(Counter(issue["type"] for issue in report["issues"]), {
                "missing_annotation": 1, "missing_image": 1, "empty_annotation": 1,
                "unreadable_json": 1, "image_path_mismatch": 1, "missing_label": 1, "non_rectangle": 1,
            })
            write_json(root / "report.json", report)
            self.assertEqual(scan_dataset(root), report)

    def test_excel_uses_numeric_counts_and_writes_labels_as_literal_text(self):
        report = {
            "classes": [{"coarse": "banmian", "boxes": 3, "images": 2}],
            "labels": [{"coarse": "banmian", "fine": "=A1&<缺陷>", "label": "banmian;=A1&<缺陷>",
                        "boxes": 3, "images": 2}],
            "fine_classes": [{"fine": "=A1&<缺陷>", "boxes": 3, "images": 2}],
        }
        ns = {"x": SHEET_NS}
        with TemporaryDirectory() as temp:
            output = Path(temp) / "counts.xlsx"
            write_dataset_xlsx(output, report)
            with ZipFile(output) as workbook:
                index = ElementTree.fromstring(workbook.read("xl/workbook.xml"))
                coarse = ElementTree.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
                fine = ElementTree.fromstring(workbook.read("xl/worksheets/sheet2.xml"))
                fine_summary = ElementTree.fromstring(workbook.read("xl/worksheets/sheet3.xml"))

        self.assertEqual([sheet.get("name") for sheet in index.findall("x:sheets/x:sheet", ns)],
                         ["粗类汇总", "小类明细", "小类汇总"])
        self.assertEqual(coarse.find("x:autoFilter", ns).get("ref"), "A1:C2")
        self.assertEqual(fine.find("x:autoFilter", ns).get("ref"), "A1:E2")
        self.assertEqual(fine_summary.find("x:autoFilter", ns).get("ref"), "A1:C2")
        self.assertEqual(fine_summary.find(".//x:c[@r='C2']/x:v", ns).text, "2")
        cells = {cell.get("r"): cell for cell in fine.findall("x:sheetData/x:row/x:c", ns)}
        self.assertEqual(cells["B2"].find("x:is/x:t", ns).text, "=A1&<缺陷>")
        self.assertIsNone(cells["B2"].find("x:f", ns))
        self.assertEqual([(cells[cell].get("t"), cells[cell].find("x:v", ns).text) for cell in ("D2", "E2")],
                         [("n", "3"), ("n", "2")])

    def test_count_columns_sort_as_numbers_after_filtering(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

        from pcb_evaluation.dataset_stats_page import DatasetStatsPage

        app = QApplication.instance() or QApplication([])
        widget = QWidget()
        page = DatasetStatsPage(QVBoxLayout(widget))
        try:
            page.display_report({
                "classes": [{"coarse": "banmian", "boxes": 29, "images": 5}],
                "labels": [
                    {"coarse": "banmian", "fine": "yiwu", "label": "banmian;yiwu", "boxes": 20, "images": 4},
                    {"coarse": "banmian", "fine": "cahua", "label": "banmian;cahua", "boxes": 9, "images": 2},
                ],
                "fine_classes": [{"fine": "yiwu", "boxes": 20, "images": 4},
                                 {"fine": "cahua", "boxes": 12, "images": 3},
                                 {"fine": "cahuashangxi", "boxes": 2, "images": 1}],
                "issues": [],
            })
            page.select_class(0, 0)
            self.assertEqual(page.class_filter.currentData(), "banmian")
            self.assertEqual([page.labels.item(row, 3).text() for row in range(2)], ["20", "9"])
            self.assertEqual(page.fine_classes.rowCount(), 3)
            page.fine_search.setText("CAHUA")
            self.assertEqual(page.fine_classes.rowCount(), 2)
            self.assertEqual([page.fine_classes.item(row, 1).text() for row in range(2)], ["12", "2"])
            page.fine_exact.setChecked(True)
            self.assertEqual(page.fine_classes.rowCount(), 1)
            self.assertEqual([page.fine_classes.item(0, column).text() for column in range(3)], ["cahua", "12", "3"])
            page.fine_search.setText("missing")
            self.assertEqual(page.fine_classes.rowCount(), 0)
            self.assertEqual(page.fine_matches.text(), "未找到匹配的小类")
            page.fine_search.clear()
            self.assertEqual(page.fine_classes.rowCount(), 3)
        finally:
            page.close()
            widget.close()
            app.processEvents()
