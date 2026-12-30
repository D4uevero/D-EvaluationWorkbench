"""Turn confirmed OK boards into six background images per board."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from .grid import grid_bounds
from .ok_samples import export_directory, scan_ok_samples, selected_directory, verify_sample
from .tasks import check_cancelled
from .paths import available_grid_name, grid_group_stems, grid_tile_name
from .progress import data_worker_map, measured
from .training_transforms import save_processed_image


@dataclass(frozen=True)
class OkCropResult:
    output: Path | None
    scanned: int
    eligible: int
    tiles: int
    errors: tuple[str, ...]


def crop_ok_directory(images, destination, cancel=None, *, workers=1, scanning=None, cropping=None):
    images = selected_directory(images)
    parent = export_directory(destination, images, images)
    # Collection produces image-only folders. When present, same-folder sidecars must be empty.
    scan = scan_ok_samples(images, images, cancel, workers=workers, progress=scanning)
    if scan.images != images or scan.labels != images:
        raise ValueError("OK 图片目录发生变化，请重新选择目录。")
    check_cancelled(cancel)
    if not scan.samples:
        return OkCropResult(None, scan.total, 0, 0, ())

    errors = []
    used = set()
    tiles = 0
    with TemporaryDirectory(prefix=".pcb-ok-crop-", dir=parent) as temporary:
        staging = Path(temporary)
        output = staging / "crops"
        output.mkdir()

        def crop_board(entry):
            index, sample = entry
            check_cancelled(cancel)
            relative = sample.image.path
            folder = staging / str(index)
            written = []
            try:
                verify_sample(scan, sample)
                folder.mkdir()
                with Image.open(images / relative) as image:
                    image.load()
                    for index, box in enumerate(grid_bounds(*image.size)):
                        check_cancelled(cancel)
                        row, column = divmod(index, 3)
                        target = folder / grid_tile_name(Path(relative.name), row + 1, column + 1)
                        written.append(target)
                        with image.crop(box) as cropped:
                            save_processed_image(cropped, target)
                verify_sample(scan, sample)
            except (OSError, ValueError, RuntimeError, Image.DecompressionBombError) as error:
                return relative, folder, written, str(error)
            return relative, folder, written, None

        with data_worker_map(workers, cancel=cancel) as process:
            results = process(crop_board, enumerate(scan.samples))
            for relative, folder, written, error in measured(results, cropping, total=len(scan.samples)):
                published = []
                if error is None:
                    base_name = available_grid_name(Path(relative.name), used)
                    try:
                        for index, path in enumerate(written):
                            row, column = divmod(index, 3)
                            target = output / grid_tile_name(base_name, row + 1, column + 1)
                            path.rename(target)
                            published.append(target)
                    except OSError as failure:
                        for target in published:
                            target.unlink(missing_ok=True)
                        error = str(failure)
                    else:
                        used.update(grid_group_stems(base_name))
                        tiles += len(published)
                if error is not None:
                    errors.append(f"{relative.as_posix()}：{error}")
                    for path in written:
                        path.unlink(missing_ok=True)
                if folder.exists():
                    folder.rmdir()
        check_cancelled(cancel)
        final = output.rename(parent / f"OK裁片-{staging.name.removeprefix('.pcb-ok-crop-')}") if tiles else None
    return OkCropResult(final, scan.total, len(scan.samples), tiles, tuple(errors))
