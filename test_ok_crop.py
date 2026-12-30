from concurrent.futures import CancelledError
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest

from PIL import Image

from pcb_evaluation.evaluation import write_json
from pcb_evaluation.ok_crop import crop_ok_directory


class OkCropTests(unittest.TestCase):
    def test_exports_six_image_only_tiles_and_skips_annotated_boards(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            batch = source / "batch"
            batch.mkdir(parents=True)
            with Image.new("RGB", (11, 7)) as board:
                board.putdata([(x, y, 16) for y in range(7) for x in range(11)])
                for name in ("board.png", "empty.png", "defect.png"):
                    board.save(batch / name)
            write_json(batch / "empty.json", {"imagePath": "empty.png", "shapes": []})
            write_json(batch / "defect.json", {"imagePath": "defect.png", "shapes": [{"label": "banmian;cahua"}]})

            result = crop_ok_directory(source, root)

            self.assertEqual((result.scanned, result.eligible, result.tiles), (3, 2, 12))
            self.assertEqual(result.errors, ())
            self.assertEqual(len(list(result.output.rglob("*.png"))), 12)
            self.assertFalse(list(result.output.rglob("*.json")))
            self.assertFalse(list(result.output.rglob("defect*")))
            with Image.open(result.output / "board_r1c1.png") as first:
                self.assertEqual(first.size, (3, 3))
                self.assertEqual(first.getpixel((0, 0)), (0, 0, 16))
            with Image.open(result.output / "board_r2c3.png") as last:
                self.assertEqual(last.size, (4, 4))
                self.assertEqual(last.getpixel((0, 0)), (7, 3, 16))
                self.assertEqual(last.getpixel((3, 3)), (10, 6, 16))

    def test_flattens_same_named_boards_and_numbers_their_six_tiles_together(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            for folder, color in (("batch_a", "red"), ("batch_b", "green")):
                directory = source / folder
                directory.mkdir(parents=True)
                with Image.new("RGB", (12, 8), color) as board:
                    board.save(directory / "board.png")

            result = crop_ok_directory(source, root, workers=4)

            self.assertEqual(result.tiles, 12)
            self.assertEqual(result.errors, ())
            names = {f"{stem}_r{row}c{column}.png" for stem in ("board", "board_2")
                     for row in range(1, 3) for column in range(1, 4)}
            self.assertEqual({path.name for path in result.output.iterdir()}, names)
            with Image.open(result.output / "board_r1c1.png") as first:
                self.assertEqual(first.getpixel((0, 0)), (255, 0, 0))
            with Image.open(result.output / "board_2_r1c1.png") as second:
                self.assertEqual(second.getpixel((0, 0)), (0, 128, 0))

    def test_reports_corrupt_input_and_discards_unpublished_output_on_cancel(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            (source / "bad.png").write_bytes(b"invalid PNG")
            with Image.new("RGB", (9, 6)) as board:
                board.save(source / "good.png")
            result = crop_ok_directory(source, root)
            self.assertEqual(result.tiles, 6)
            self.assertTrue(result.errors[0].startswith("bad.png"))

            cancel = Event()

            def stop_after_first_board(done, _total):
                if done:
                    cancel.set()

            with self.assertRaises(CancelledError):
                crop_ok_directory(source, root, cancel, cropping=stop_after_first_board)
            self.assertEqual({path for path in root.iterdir()}, {source, result.output})
