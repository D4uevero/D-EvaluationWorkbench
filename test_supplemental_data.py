from concurrent.futures import CancelledError
from contextlib import closing
from importlib.util import find_spec
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from PIL import Image

from pcb_evaluation.evaluation import read_json, write_json
from pcb_evaluation.supplemental_data import ANNOTATED, DRAFT_FLAG, OK, PENDING, SupplementalBatch, legacy_file_path, scan_source
from pcb_evaluation.supplemental_export import export_supplemental, supplemental_plans
from pcb_evaluation.training_export import YoloExportPlan, YoloExportSettings, export_yolo
from pcb_evaluation.training_transforms import Rectangle
from pcb_evaluation.xanylabeling import annotation_document, rectangle_shape


class SupplementalDataTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows short-name aliases")
    def test_short_source_path_reuses_batch_and_crops_original(self):
        import ctypes

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "long input directory"
            source.mkdir()
            image = source / "board.png"
            Image.new("RGB", (30, 20)).save(image)
            buffer = ctypes.create_unicode_buffer(32768)
            length = ctypes.windll.kernel32.GetShortPathNameW(str(source), buffer, len(buffer))
            if not length or Path(buffer.value) == source:
                self.skipTest("No alternate short path available")
            alias = Path(buffer.value)
            batch = SupplementalBatch(root / "work", alias)
            batch.add((Path(image.name),))
            self.assertEqual(batch.crop_pending(), (1, ()))
            self.assertEqual(SupplementalBatch(root / "work", source).root, batch.root)

    def test_flat_storage_reserves_original_and_crop_names_for_duplicate_basenames(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / "source", root / "output"
            for folder, color in (("alpha", "red"), ("beta", "green")):
                path = source / folder / "board.png"
                path.parent.mkdir(parents=True)
                with Image.new("RGB", (31, 21), color) as image:
                    image.save(path)
            batch, images, *_ = scan_source(source, root / "work")
            self.assertEqual(batch.add(images, destination=output), 2)
            self.assertEqual({path.name for path in output.iterdir()}, {"board.png", "board_2.png"})
            self.assertEqual(batch.crop_pending(workers=4), (2, ()))
            crops = output / "裁片"
            self.assertEqual(len(tuple(output.glob("*.png"))), 2)
            self.assertEqual(len(tuple(crops.glob("*.png"))), 12)
            self.assertTrue((crops / "board_r1c1.png").is_file())
            self.assertTrue((crops / "board_2_r1c1.png").is_file())
            self.assertFalse(any(path.is_dir() for path in crops.iterdir()))

    def test_bulk_selection_reuses_name_scan_and_commits_completed_boards_on_cancel(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / "source", root / "output"
            boards = tuple(Path(folder) / "board.png" for folder in ("first", "failed", "second", "last"))
            shape = rectangle_shape("hanmian", (1, 2, 4, 6))
            for board in boards:
                photo = source / board
                photo.parent.mkdir(parents=True)
                with Image.new("RGB", (31, 21)) as image:
                    image.save(photo)
                write_json(photo.with_suffix(".json"), annotation_document(photo.name, (31, 21), [shape]))
            crops = output / "裁片"
            crops.mkdir(parents=True)
            (crops / "board_r1c1.json").touch()
            batch = SupplementalBatch(root / "work", source)
            cancel = Event()
            sync = batch.copy_selected_annotation

            def sync_annotation(original, target):
                if original.parent.name == "failed":
                    raise OSError("标注写入失败")
                sync(original, target)

            def progress(done, total):
                if done == 3:
                    cancel.set()

            with patch.object(batch, "reserved_grid_stems", wraps=batch.reserved_grid_stems) as scan, \
                    patch.object(batch, "copy_selected_annotation", side_effect=sync_annotation):
                result = batch.add_boards(boards, destination=output, cancel=cancel, progress=progress, keep_partial=True)
            scan.assert_called_once()
            self.assertTrue(result.cancelled)
            self.assertEqual(result.count, 2)
            self.assertEqual(result.saved, {boards[0]: output / "board_2.png", boards[2]: output / "board_3.png"})
            self.assertEqual(len(result.failures), 1)
            self.assertIn("标注写入失败", result.failures[0])
            self.assertEqual(batch.crop_queue(), {board: PENDING for board in result.saved})
            self.assertEqual(set(output.glob("*.png")), set(result.saved.values()))
            for board, photo in result.saved.items():
                self.assertEqual(photo.read_bytes(), (source / board).read_bytes())
                annotation = read_json(photo.with_suffix(".json"))
                self.assertEqual(annotation["imagePath"], photo.name)
                self.assertEqual(annotation["shapes"], [shape])

            retried = batch.add_boards((boards[1], boards[3]), kind=OK, destination=output, keep_partial=True)
            self.assertEqual(retried.count, 2)
            self.assertFalse(retried.failures)
            self.assertTrue(all(not photo.with_suffix(".json").exists() for photo in retried.saved.values()))

    @unittest.skipUnless(find_spec("PySide6"), "需要 PySide6 运行原图选样界面测试")
    def test_selection_buttons_update_only_saved_rows_without_waiting_for_progress_timer(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QItemSelectionModel, QSettings, Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

        from pcb_evaluation.supplemental_data_page import SupplementalDataPage

        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            for index in range(4):
                with Image.new("RGB", (31, 21)) as image:
                    image.save(source / f"board{index}.png")
            widget = QWidget()
            settings = QSettings(str(root / "preferences.ini"), QSettings.Format.IniFormat)
            with patch("pcb_evaluation.supplemental_data_page.QSettings", return_value=settings):
                page = SupplementalDataPage(QVBoxLayout(widget), root / "work")
            page.source_loaded(scan_source(source, page.storage))
            page.timer.setInterval(60_000)
            table = page.board_list
            rows_flag = QItemSelectionModel.SelectionFlag.Rows
            widget.show()
            widget.activateWindow()

            def focus(control):
                control.setFocus()
                app.processEvents()

            def finish_save():
                page.pending.result(timeout=5)
                for _ in range(100):
                    if page.pending is None:
                        return
                    QTest.qWait(10)
                self.fail("保存完成后未及时更新原图列表")

            try:
                focus(page.board_search)
                QTest.keyClicks(page.board_search, "eq")
                self.assertEqual(page.board_search.text(), "eq")
                self.assertIsNone(page.pending)
                page.board_search.clear()
                untouched = table.item(3, 1)

                page.tabs.setCurrentIndex(1)
                focus(page.tile_list)
                QTest.keyClick(page.tile_list, Qt.Key.Key_Q)
                self.assertIsNone(page.pending)
                page.tabs.setCurrentIndex(0)
                with patch.object(page, "show_boards") as rebuild, patch.object(page, "preview_board") as preview:
                    table.setCurrentCell(0, 0, QItemSelectionModel.SelectionFlag.ClearAndSelect | rows_flag)
                    table.selectionModel().select(table.model().index(1, 0),
                                                  QItemSelectionModel.SelectionFlag.Select | rows_flag)
                    selected = set(page.selected_boards())
                    focus(table)
                    QTest.keyClick(table.viewport(), Qt.Key.Key_E)
                    finish_save()
                    self.assertEqual(set(page.selected_boards()), selected)
                    self.assertEqual(table.currentRow(), 0)
                    self.assertEqual(table.item(0, 1).text(), "待标注")
                    self.assertEqual(table.item(1, 1).text(), "待标注")
                    self.assertTrue(Path(table.item(1, 2).text()).is_file())

                    table.setCurrentCell(2, 0, QItemSelectionModel.SelectionFlag.ClearAndSelect | rows_flag)
                    preview.reset_mock()
                    focus(page.board_preview)
                    QTest.keyClick(page.board_preview, Qt.Key.Key_Q)
                    finish_save()
                    self.assertEqual(table.item(2, 1).text(), "OK 样本")
                    self.assertTrue(Path(table.item(2, 2).text()).is_file())
                    self.assertIs(table.item(3, 1), untouched)
                    self.assertEqual(untouched.text(), "")
                    self.assertEqual(page.queued, page.batch.crop_queue())
                    self.assertIn("待标注 2 · OK 1", page.summary.text())
                    rebuild.assert_not_called()
                    preview.assert_not_called()
            finally:
                page.close()
                widget.close()
                app.processEvents()

    def test_existing_grouped_crops_move_to_crop_root_with_their_json(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / "source", root / "output"
            source.mkdir()
            board = Path("board.png")
            with Image.new("RGB", (30, 20)) as image:
                image.save(source / board)
            batch, *_ = scan_source(source, root / "work")
            batch.add((board,), destination=output)
            crops = output / "裁片"
            group = crops / "legacy-group"
            group.mkdir(parents=True)
            with batch.write_batch() as connection:
                connection.execute("UPDATE board_locations SET crops = ?", (str(group),))
            tiles = batch.board_tiles(board, group)
            for tile in tiles:
                with Image.new("RGB", (10, 10)) as image:
                    image.save(tile.source)
            batch.save(tiles[0], batch.read(tiles[0]), (Rectangle("banmian", 1, 2, 4, 6),))

            self.assertEqual(batch.flatten_saved_crops(crops), (1, 7))
            self.assertFalse(group.exists())
            self.assertEqual(len(tuple(crops.glob("*.png"))), 6)
            self.assertEqual(batch.crop_queue(), {})
            self.assertEqual(batch.tiles()[0].source, crops / "board_r1c1.png")
            self.assertEqual(batch.tiles()[0].status, ANNOTATED)

    def test_selected_originals_and_crops_are_saved_in_each_group_directory(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            selected = {PENDING: Path("board.jpg"), OK: Path("background.jpg")}
            for name in selected.values():
                with Image.new("RGB", (301, 201)) as image:
                    image.save(source / name)
            old_annotation = annotation_document(selected[OK].name, (301, 201), [
                rectangle_shape("hanmian", (1, 2, 4, 6))])
            write_json((source / selected[OK]).with_suffix(".json"), old_annotation)
            batch, *_ = scan_source(source, root / "work")
            folders = {PENDING: root / "defects", OK: root / "normal"}
            for kind, name in selected.items():
                self.assertEqual(batch.add((name,), kind=kind, destination=folders[kind]), 1)
                self.assertEqual((folders[kind] / name).read_bytes(), (source / name).read_bytes())
                self.assertEqual(list(folders[kind].iterdir()), [folders[kind] / name])
                self.assertEqual(batch.crop_pending(kind=kind), (1, ()))
            self.assertFalse((folders[OK] / selected[OK]).with_suffix(".json").exists())

            tiles = batch.tiles()
            defect = next(tile for tile in tiles if tile.board == selected[PENDING])
            self.assertEqual(defect.source.name, "board_r1c1.jpg")
            self.assertEqual(defect.source.parent, (folders[PENDING] / "裁片").resolve())
            batch.save(defect, batch.read(defect), (Rectangle("hanmian;焊点", 1, 2, 8, 14),))
            sidecar = defect.source.with_suffix(".json")
            self.assertEqual(read_json(sidecar)["shapes"][0]["label"], "hanmian;焊点")
            self.assertTrue(all(tile.status == OK for tile in tiles if tile.board == selected[OK]))
            loaded, failures = batch.import_directory(folders[PENDING] / "裁片")
            self.assertEqual(failures, ())
            self.assertIn(defect.image, loaded)
            self.assertEqual(len(batch.tiles()), 12)

            standalone = SupplementalBatch(root / "work", None)
            standalone.import_directory(folders[PENDING] / "裁片")
            self.assertEqual([tile.source for tile in standalone.tiles() if tile.status == ANNOTATED], [defect.source])

    def test_reloading_legacy_batch_restores_nonempty_annotations_to_original_folder(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "originals"
            source.mkdir()
            originals = tuple(source / f"board{index}.png" for index in range(2))
            for path in originals:
                with Image.new("RGB", (31, 21)) as image:
                    image.save(path)
            batch = SupplementalBatch(root / "work", None)
            batch.import_directory(source)
            defect, background = batch.tiles()
            shape = rectangle_shape("banmian", (1, 2, 4, 6))
            write_json(batch.crop_root / defect.annotation, annotation_document(defect.image.name, (31, 21), [shape]))
            write_json(batch.crop_root / background.annotation, annotation_document(background.image.name, (31, 21), []))
            with batch.write_batch() as connection:
                connection.execute("DROP TABLE direct_image_sources")

            self.assertEqual(batch.tiles()[0].status, ANNOTATED)
            batch.import_directory(source)
            self.assertEqual(read_json(originals[0].with_suffix(".json"))["shapes"], [shape])
            self.assertFalse(originals[1].with_suffix(".json").exists())

    def test_existing_source_json_is_editable_and_empty_images_keep_no_sidecar(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "originals"
            source.mkdir()
            image_path = source / "board.png"
            with Image.new("RGB", (31, 21)) as image:
                image.save(image_path)
            sidecar = image_path.with_suffix(".json")
            write_json(sidecar, annotation_document(image_path.name, (31, 21), [
                rectangle_shape("hanmian;已有标签", (1, 2, 4, 6))]))

            batch = SupplementalBatch(root / "work", None)
            batch.import_directory(source)
            tile = batch.tiles()[0]
            annotation = batch.read(tile)
            self.assertEqual(annotation.boxes[0].label, "hanmian;已有标签")
            edited = batch.save(tile, annotation, (Rectangle("banmian;划痕", 1, 2, 8, 12),))
            self.assertEqual(read_json(sidecar)["shapes"][0]["label"], "banmian;划痕")
            cleared = batch.save(tile, edited, ())
            self.assertEqual(cleared.status, PENDING)
            self.assertFalse(sidecar.exists())
            self.assertEqual(batch.export_plan(include_ok=True).entries, ())

            batch.save(tile, cleared, (), OK)
            self.assertFalse(sidecar.exists())
            batch = SupplementalBatch(root / "work", None)
            self.assertEqual(batch.tiles()[0].status, OK)
            result = export_yolo(batch.export_plan(include_ok=True), root, YoloExportSettings())
            labels = tuple((result / "labels" / "train").glob("*.txt"))
            self.assertEqual(len(labels), 2)
            self.assertTrue(all(not path.read_bytes() for path in labels))
            replay = YoloExportPlan.from_csv(result / "split_manifest.csv")
            self.assertEqual(len(replay.entries), 1)
            self.assertFalse(sidecar.exists())

    def test_loading_a_new_folder_replaces_the_active_images_but_preserves_saved_annotations(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            first, second = root / "first" / "tile.png", root / "second" / "tile.png"
            originals = root / "originals"
            for path in (first, second, originals / "board.png"):
                path.parent.mkdir()
                with Image.new("RGB", (31, 21)) as image:
                    image.save(path)
            workspace = root / "workspace"
            batch = SupplementalBatch(workspace, originals)
            batch.add((Path("board.png"),), kind=OK)
            self.assertEqual(batch.crop_pending(kind=OK), (1, ()))
            (old_image,), failures = batch.import_directory(first.parent)
            self.assertEqual(failures, ())
            old_tile = next(tile for tile in batch.tiles() if tile.image == old_image)
            saved_box = Rectangle("hanmian", 1, 2, 4, 6)
            batch.save(old_tile, batch.read(old_tile), (saved_box,), ANNOTATED)

            cancel = Event()

            def cancel_after_copy(done, total):
                if done == total:
                    cancel.set()

            with self.assertRaises(CancelledError):
                batch.import_directory(second.parent, cancel, progress=cancel_after_copy)
            self.assertEqual([entry.source / entry.image for entry in batch.export_plan().entries], [first.resolve()])

            (new_image,), failures = batch.import_directory(second.parent)
            self.assertEqual(failures, ())
            batch = SupplementalBatch(workspace, originals)
            self.assertEqual([tile.image for tile in batch.tiles() if tile.board is None], [new_image])
            self.assertEqual(len(batch.export_plan(include_ok=True).entries), 6)
            self.assertEqual(batch.import_directory(first.parent), ((old_image,), ()))
            self.assertEqual(batch.read(old_tile).boxes, (saved_box,))

            with Image.new("RGB", (41, 27)) as image:
                image.save(first)
            (revised_image,), failures = batch.import_directory(first.parent)
            self.assertEqual(failures, ())
            self.assertNotEqual(revised_image, old_image)
            revised_tile = next(tile for tile in batch.tiles() if tile.board is None)
            self.assertEqual(batch.read(revised_tile).size, (41, 27))
            self.assertEqual(revised_tile.status, PENDING)
            self.assertEqual(batch.read(old_tile).boxes, (saved_box,))

    def test_removing_direct_images_excludes_them_until_reloaded(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            first, second = root / "first.png", root / "second.png"
            for path in (first, second):
                with Image.new("RGB", (31, 21)) as image:
                    image.save(path)
            workspace = root / "workspace"
            batch = SupplementalBatch(workspace, None)
            (first_image, second_image), failures = batch.import_directory(root)
            self.assertEqual(failures, ())
            tiles = {tile.image: tile for tile in batch.tiles()}
            self.assertEqual(set(tiles), {first_image, second_image})
            for tile in tiles.values():
                batch.save(tile, batch.read(tile), (Rectangle("hanmian", 1, 2, 4, 6),), ANNOTATED)
            with self.assertRaisesRegex(ValueError, "从文件夹加载"):
                batch.remove_direct_images((first_image, Path("boards/hash/r1c1.png")))
            self.assertEqual(len(batch.tiles()), 2)

            batch.remove_direct_images((first_image,))
            batch = SupplementalBatch(workspace, None)
            self.assertEqual([tile.image for tile in batch.tiles()], [second_image])
            self.assertEqual([entry.image for entry in batch.export_plan().entries], [second.name])
            self.assertTrue(first.is_file())

            self.assertEqual(batch.import_directory(root), ((first_image, second_image), ()))
            self.assertEqual({tile.image: tile.status for tile in batch.tiles()},
                             {first_image: ANNOTATED, second_image: ANNOTATED})

    def test_direct_folder_loads_nested_images_without_importing_its_workspace(self):
        with TemporaryDirectory() as temporary:
            source = Path(temporary)
            storage = source / "workspace"
            for path, size in ((source / "sample.png", (20, 15)),
                               (source / "nested" / "second" / "sample.png", (30, 25)),
                               (storage / "internal.png", (10, 10))):
                path.parent.mkdir(parents=True, exist_ok=True)
                with Image.new("RGB", size) as image:
                    image.save(path)
            (source / "nested" / "notes.txt").write_text("notes", encoding="utf-8")

            batch = SupplementalBatch(storage, None)
            imported, failures = batch.import_directory(source)
            self.assertEqual(failures, ())
            self.assertEqual(len(set(imported)), 2)
            self.assertEqual(batch.crop_queue(), {})
            self.assertEqual({batch.read(tile).size for tile in batch.tiles()}, {(20, 15), (30, 25)})
            self.assertEqual(batch.import_directory(source), (imported, ()))
            self.assertEqual(len(batch.tiles()), 2)

    @unittest.skipUnless(find_spec("PySide6"), "需要 PySide6 运行标注快捷键测试")
    def test_annotation_shortcuts_edit_and_save_without_changing_images(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QPointF, QSettings, Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

        from pcb_evaluation.supplemental_data_page import LABELS_KEY, SupplementalDataPage

        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            files = tuple(root / f"tile{index}.png" for index in range(3))
            for path in files:
                with Image.new("RGB", (301, 201)) as image:
                    image.save(path)
            batch = SupplementalBatch(root / "work", None)
            batch.import_directory(root)
            existing = batch.tiles()[2]
            batch.save(existing, batch.read(existing), (Rectangle("hanmian;已存标签", 1, 2, 4, 6),), ANNOTATED)
            widget = QWidget()
            widget.resize(1000, 700)
            settings = QSettings(str(root / "preferences.ini"), QSettings.Format.IniFormat)
            with patch("pcb_evaluation.supplemental_data_page.QSettings", return_value=settings):
                page = SupplementalDataPage(QVBoxLayout(widget), root / "work")
            page.batch = batch
            page.reload_selection({}, batch.tiles())
            page.tabs.setCurrentIndex(1)
            widget.show()
            widget.activateWindow()

            def press(control, key, modifiers=Qt.KeyboardModifier.NoModifier):
                control.setFocus()
                app.processEvents()
                QTest.keyClick(control, key, modifiers)
                app.processEvents()

            ctrl = Qt.KeyboardModifier.ControlModifier
            ctrl_shift = ctrl | Qt.KeyboardModifier.ShiftModifier
            try:
                picker = page.label_picker
                self.assertGreaterEqual(picker.name.findText("hanmian;已存标签"), 0)
                picker.major.setCurrentIndex(picker.major.findData("guanchuan"))
                picker.name.setEditText("孔边划痕")
                press(page.tile_list, Qt.Key.Key_R)
                self.assertTrue(page.tile_preview.drawing)
                press(page.tile_preview, Qt.Key.Key_J, ctrl)
                self.assertFalse(page.tile_preview.drawing)
                press(page.tile_list, Qt.Key.Key_R, ctrl)
                self.assertTrue(page.tile_preview.drawing)
                with patch.object(page, "choose_label", return_value=None) as choose:
                    page.receive_box((10, 20, 30, 40))
                choose.assert_called_once_with("孔边划痕", title="命名新矩形框")
                self.assertFalse(page.annotation.boxes)
                self.assertFalse(batch.annotation_path(page.current).exists())

                press(page.tile_list, Qt.Key.Key_R, ctrl)
                with patch.object(page, "choose_label", return_value=picker.value()):
                    page.receive_box((10, 20, 30, 40))
                self.assertEqual(page.annotation.boxes[0].label, "guanchuan;孔边划痕")
                self.assertEqual(page.annotation.status, ANNOTATED)
                self.assertEqual(batch.annotation_path(page.current), files[0].resolve().with_suffix(".json"))
                document = read_json(batch.annotation_path(page.current))
                self.assertEqual(document["shapes"][0]["label"], "guanchuan;孔边划痕")
                self.assertNotIn(DRAFT_FLAG, document["flags"])
                self.assertIn(page.current.image.name, [entry.image for entry in batch.export_plan().entries])

                def drag(start, end):
                    view = page.tile_preview
                    first, last = (view.mapFromScene(QPointF(*point)) for point in (start, end))
                    mouse = Qt.MouseButton.LeftButton
                    QTest.mousePress(view.viewport(), mouse, pos=first)
                    QTest.mouseMove(view.viewport(), last)
                    QTest.mouseRelease(view.viewport(), mouse, pos=last)
                    app.processEvents()

                drag((20, 30), (50, 55))
                moved = page.annotation.boxes[0]
                self.assertAlmostEqual(moved.left, 40, delta=2)
                self.assertAlmostEqual(moved.top, 45, delta=2)
                self.assertAlmostEqual(moved.right - moved.left, 20, places=3)
                drag((moved.right, moved.bottom), (moved.right + 24, moved.bottom + 14))
                resized = page.annotation.boxes[0]
                self.assertAlmostEqual(resized.left, moved.left)
                self.assertAlmostEqual(resized.right - moved.right, 24, delta=2)
                self.assertEqual(read_json(batch.annotation_path(page.current))["shapes"][0]["points"][2],
                                 [resized.right, resized.bottom])
                press(page.tile_list, Qt.Key.Key_Z, ctrl)
                self.assertEqual(page.annotation.boxes[0], moved)
                press(page.box_list, Qt.Key.Key_Delete)
                self.assertEqual(page.annotation.status, PENDING)
                self.assertNotIn(page.current.image.name, [entry.image for entry in batch.export_plan().entries])
                self.assertFalse(batch.annotation_path(page.current).exists())
                press(page.tile_list, Qt.Key.Key_Z, ctrl)
                self.assertEqual(page.annotation.status, ANNOTATED)
                with patch.object(page, "choose_label", return_value="hanmian"):
                    press(page.box_list, Qt.Key.Key_E, ctrl)
                self.assertEqual(page.annotation.boxes[0].label, "hanmian")
                press(page.box_list, Qt.Key.Key_D, ctrl)
                self.assertEqual(len(page.annotation.boxes), 2)
                press(page.box_list, Qt.Key.Key_Delete)
                self.assertEqual(len(page.annotation.boxes), 1)
                press(page.tile_list, Qt.Key.Key_Z, ctrl)
                self.assertEqual(len(page.annotation.boxes), 2)
                press(page.box_list, Qt.Key.Key_C, ctrl)
                press(page.tile_preview, Qt.Key.Key_V, ctrl)
                self.assertEqual(len(page.annotation.boxes), 3)
                picker.name.setCurrentIndex(picker.name.findText("guanchuan;孔边划痕"))
                page.rename_button.click()
                self.assertEqual(page.annotation.boxes[-1].label, "guanchuan;孔边划痕")
                self.assertIn("guanchuan;孔边划痕", settings.value(LABELS_KEY, [], type=list))
                press(page.tile_preview, Qt.Key.Key_S, ctrl)
                self.assertEqual(page.annotation.status, ANNOTATED)
                self.assertEqual(page.tile_list.currentRow(), 0)

                press(page.tile_list, Qt.Key.Key_D, ctrl_shift)
                self.assertEqual(page.tile_list.currentRow(), 1)
                untouched = page.current
                self.assertEqual(page.tile_list.item(1, 1).text(), "未处理")
                press(page.tile_list, Qt.Key.Key_S, ctrl)
                self.assertEqual(page.annotation.status, PENDING)
                self.assertFalse(batch.annotation_path(untouched).exists())
                self.assertNotIn(untouched.image.name,
                                 [entry.image for entry in batch.export_plan(include_ok=True).entries])
                press(page.tile_list, Qt.Key.Key_A)
                self.assertEqual(page.tile_list.currentRow(), 0)
                press(page.tile_preview, Qt.Key.Key_0, ctrl)
                self.assertAlmostEqual(page.tile_preview.transform().m11(), 1)
                press(page.tile_preview, Qt.Key.Key_Equal, ctrl)
                self.assertGreater(page.tile_preview.transform().m11(), 1)
                press(page.tile_preview, Qt.Key.Key_F, ctrl)
                self.assertTrue(page.tile_preview.at_fit)
            finally:
                page.close()
                widget.close()

    @unittest.skipUnless(os.name == "nt", "需要 Windows 长路径文件系统行为")
    def test_recovers_long_legacy_crop_paths_and_preserves_labels(self):
        workspace = Path.cwd()
        extended_workspace = legacy_file_path(workspace)
        with TemporaryDirectory(dir=extended_workspace) as temporary:
            root = workspace / Path(temporary).relative_to(extended_workspace)
            board = Path("deep" * 28) / "camera_01" / f"{'frame' * 13}.jpg"
            batch = SupplementalBatch(root / "work", root / "source")
            batch.add((board,))
            legacy = batch.legacy_board_directory(board)
            legacy_file_path(legacy).mkdir(parents=True)
            old_tiles = batch.board_tiles(board, legacy)
            for tile in old_tiles:
                with Image.new("RGB", (31, 21)) as image:
                    image.save(legacy_file_path(batch.crop_root / tile.image))
            old_label_path = legacy_file_path(batch.crop_root / old_tiles[0].annotation)
            shape = rectangle_shape("banmian;cahua", (1, 2, 4, 6))
            document = annotation_document(old_tiles[0].image.name, (31, 21), [shape])
            write_json(old_label_path, document)
            self.assertGreaterEqual(len(str(batch.crop_root / old_tiles[0].image)), 260)
            self.assertEqual(batch.crop_queue(), {})

            tiles = batch.tiles()
            self.assertEqual([tile.status for tile in tiles], [ANNOTATED] + [PENDING] * 5)
            self.assertLess(len(str(batch.crop_root / tiles[0].image)), 260)
            saved = read_json(batch.crop_root / tiles[0].annotation)
            self.assertEqual(saved["imagePath"], tiles[0].image.name)
            self.assertEqual(saved["shapes"], [shape])
            self.assertEqual(read_json(old_label_path), document)
            self.assertEqual(batch.export_plan().entries[0].image, tiles[0].image.as_posix())

    def test_ok_crop_queue_is_independent_and_exports_empty_labels(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "originals"
            source.mkdir()
            defect, normal = Path("defect.png"), Path("normal.png")
            for board in (defect, normal):
                Image.new("RGB", (31, 21)).save(source / board)
            batch = SupplementalBatch(root / "work", source)
            batch.root.mkdir(parents=True)
            with closing(sqlite3.connect(batch.database)) as connection, connection:
                connection.execute("CREATE TABLE boards (image TEXT PRIMARY KEY)")
                connection.execute("INSERT INTO boards VALUES (?)", (defect.as_posix(),))

            self.assertEqual(batch.crop_queue(), {defect: PENDING})
            self.assertEqual(batch.add((normal,)), 1)
            self.assertEqual(batch.add((normal,), kind=OK), 1)
            self.assertEqual(batch.crop_queue(), {defect: PENDING, normal: OK})
            self.assertEqual(batch.crop_pending(kind=OK), (1, ()))
            self.assertEqual(batch.crop_queue(), {defect: PENDING})
            self.assertEqual(batch.add((normal,)), 0)
            self.assertEqual([(tile.board, tile.status) for tile in batch.tiles()], [(normal, OK)] * 6)
            self.assertTrue(all(not batch.annotation_path(tile).exists() for tile in batch.tiles()))
            self.assertEqual(batch.crop_pending(), (1, ()))
            self.assertEqual([(tile.board, tile.status) for tile in batch.tiles() if tile.board == defect],
                             [(defect, PENDING)] * 6)
            self.assertEqual(batch.export_plan().entries, ())
            plan = batch.export_plan(include_ok=True)
            result = export_yolo(plan, root, YoloExportSettings(augmentation=None))
            labels = list((result / "labels" / "train").rglob("*.txt"))
            self.assertEqual(len(labels), 6)
            self.assertTrue(all(path.read_bytes() == b"" for path in labels))

    def test_direct_images_keep_dimensions_and_annotations_without_a_crop_queue(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = root / "first" / "tile.jpg"
            second = root / "second" / "tile.jpg"
            for path, size in ((first, (23, 13)), (second, (17, 11))):
                path.parent.mkdir()
                Image.new("RGB", size).save(path)
            batch = SupplementalBatch(root / "work", None)
            loaded, failures = batch.import_directory(root)
            self.assertEqual(failures, ())
            self.assertEqual(len(set(loaded)), 2)
            self.assertEqual(batch.crop_queue(), {})
            tiles = {tile.image: tile for tile in batch.tiles()}
            defect, normal = (tiles[path] for path in loaded)
            self.assertIsNone(defect.board)
            self.assertEqual(batch.read(defect).size, (23, 13))
            self.assertEqual(batch.read(normal).size, (17, 11))
            batch.save(defect, batch.read(defect), (Rectangle("hanmian", 1, 2, 4, 6),), ANNOTATED)
            batch.save(normal, batch.read(normal), (), OK)

            batch = SupplementalBatch(root / "work", None)
            self.assertEqual(batch.import_directory(root), (loaded, ()))
            self.assertEqual(batch.read(defect).status, ANNOTATED)
            self.assertEqual(batch.read(normal).status, OK)
            plan = batch.export_plan(include_ok=True)
            result = export_yolo(plan, root, YoloExportSettings(augmentation=None))
            records = {Path(item["source_root"]) / item["source_image"]: item
                       for item in read_json(result / "result_manifest.json")["samples"]}
            self.assertEqual((result / records[first.resolve()]["image"]).read_bytes(), first.read_bytes())
            self.assertEqual((result / records[second.resolve()]["label"]).read_bytes(), b"")
            self.assertEqual({Path(item["image"]).name for item in records.values()}, {"tile.jpg", "tile_2.jpg"})
            self.assertTrue(all(Path(item["image"]).parent == Path("images", "train") for item in records.values()))

    def test_separate_supplemental_outputs_apply_ratios_and_write_yolo_for_both_groups(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "boards"
            source.mkdir()
            for index in range(2):
                with Image.new("RGB", (301, 201)) as image:
                    image.save(source / f"board{index}.png")
            batch, boards, *_ = scan_source(source, root / "work")
            batch.add(boards)
            batch.crop_pending()
            for tile in batch.tiles():
                position = tile.image.stem.rsplit("_", 1)[-1]
                if position in ("r1c1", "r1c2"):
                    batch.save(tile, batch.read(tile), (Rectangle("banmian;划痕", 1, 2, 8, 14),))
                elif position == "r2c1":
                    batch.save(tile, batch.read(tile), (), OK)
            samples = batch.export_samples()
            plans = supplemental_plans(batch.crop_root, samples, (ANNOTATED, OK), (1, 1, 0))
            assignments = {entry.image: entry.split for plan in plans.values() for entry in plan.entries}
            for group in {sample.group for sample in samples}:
                self.assertEqual(len({assignments[sample.entry.image] for sample in samples if sample.group == group}), 1)
            self.assertEqual(sorted(entry.split for entry in plans[ANNOTATED].entries), ["train", "train", "val", "val"])
            self.assertEqual(sorted(entry.split for entry in plans[OK].entries), ["train", "val"])

            destinations = {ANNOTATED: root / "defects", OK: root / "normal"}
            for destination in destinations.values():
                destination.mkdir()
            results = export_supplemental(plans, destinations, YoloExportSettings())
            self.assertEqual([result.error for result in results], ["", ""])
            defects, normal = (result.output for result in results)
            self.assertEqual((defects.parent, normal.parent), (destinations[ANNOTATED], destinations[OK]))
            for dataset, count, empty in ((defects, 6, False), (normal, 3, True)):
                labels = tuple((dataset / "labels").rglob("*.txt"))
                self.assertEqual(len(labels), count)
                self.assertTrue(all((not path.read_bytes()) == empty for path in labels))
                self.assertTrue((dataset / "data.yaml").is_file())
                manifest = read_json(dataset / "result_manifest.json")
                self.assertEqual(manifest["steps"], ["labels", "augmentation", "yolo"])
                for sample in manifest["samples"]:
                    image, label = Path(sample["image"]), Path(sample["label"])
                    self.assertEqual(image.parent, Path("images", sample["split"]))
                    self.assertEqual(label.parent, Path("labels", sample["split"]))
                    self.assertEqual(image.stem, label.stem)

    def test_crop_then_confirm_defects_and_ok_before_exporting_augmented_pairs(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "originals"
            source.mkdir()
            Image.new("RGB", (31, 21), "red").save(source / "board.png")
            Image.new("RGB", (31, 21), "green").save(source / "other.png")
            batch, images, queued, tiles = scan_source(source, root / "work")
            self.assertEqual((len(images), queued, tiles), (2, {}, ()))
            self.assertEqual(batch.add((Path("board.png"),)), 1)
            self.assertEqual(batch.add((Path("board.png"),)), 0)
            self.assertEqual(batch.crop_pending(), (1, ()))
            self.assertEqual(len(batch.tiles()), 6)
            defect, normal, draft, external_empty, *_ = batch.tiles()
            xany = annotation_document(external_empty.image.name, (10, 11), [])
            write_json(batch.crop_root / external_empty.annotation, xany)
            self.assertEqual(batch.read(external_empty).status, PENDING)

            box = Rectangle("banmian;cahua", 1, 2, 4, 6)
            earlier = batch.read(defect)
            batch.save(defect, earlier, (box,), ANNOTATED)
            with self.assertRaisesRegex(ValueError, "标注文件已更新"):
                batch.save(defect, earlier, (), OK)
            batch.save(normal, batch.read(normal), (), OK)
            legacy = annotation_document(draft.image.name, batch.read(draft).size,
                                         [rectangle_shape(box.label, (box.left, box.top, box.right, box.bottom))])
            legacy["flags"][DRAFT_FLAG] = True
            write_json(batch.crop_root / draft.annotation, legacy)
            batch, _, queued, saved = scan_source(source, root / "work")
            self.assertEqual(queued, {})
            self.assertEqual([tile.status for tile in saved[:4]], [ANNOTATED, OK, ANNOTATED, PENDING])
            document = read_json(batch.crop_root / defect.annotation)
            self.assertEqual((document["version"], document["imageWidth"], document["imageHeight"]), ("3.3.10", 10, 10))
            self.assertEqual(document["shapes"], [rectangle_shape("banmian;cahua", (1, 2, 4, 6))])
            self.assertEqual([entry.image for entry in batch.export_plan().entries],
                             [defect.image.as_posix(), draft.image.as_posix()])

            plan = batch.export_plan(include_ok=True)
            self.assertEqual([entry.image for entry in plan.entries],
                             [defect.image.as_posix(), normal.image.as_posix(), draft.image.as_posix()])
            result = export_yolo(plan, root)
            labels = result / "labels" / "train"
            defect_txt = (labels / defect.image.name).with_suffix(".txt")
            normal_txt = (labels / normal.image.name).with_suffix(".txt")
            self.assertEqual(defect_txt.read_text().split(), ["0", "0.25000000", "0.40000000", "0.30000000", "0.40000000"])
            self.assertEqual(defect_txt.with_stem(f"{defect_txt.stem}_a1").read_text().split()[1], "0.75000000")
            self.assertEqual(normal_txt.read_bytes(), b"")
            self.assertEqual(normal_txt.with_stem(f"{normal_txt.stem}_a1").read_bytes(), b"")
            self.assertEqual(len(list((result / "images" / "train").rglob("*.png"))), 6)

    def test_cancel_keeps_completed_boards_and_retry_preserves_their_annotations(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for filename in ("a.png", "b.jpg"):
                Image.new("RGB", (31, 21)).save(root / filename)
            batch, images, *_ = scan_source(root, root / "work")
            batch.add(images)
            cancel = Event()

            def after_first_board(done, total):
                if done == 1:
                    cancel.set()

            with self.assertRaises(CancelledError):
                batch.crop_pending(cancel, progress=after_first_board)
            self.assertEqual(batch.crop_queue(), {Path("b.jpg"): PENDING})
            self.assertEqual(len(batch.tiles()), 6)
            first = batch.tiles()[0]
            batch.save(first, batch.read(first), (), OK)
            self.assertEqual(batch.crop_pending(), (1, ()))
            self.assertEqual(len(batch.tiles()), 12)
            self.assertEqual(batch.read(first).status, OK)
            self.assertEqual(scan_source(root, root / "work")[1], images)
