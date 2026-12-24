"""Integrate Dataset Manager with the PCB workbench's dataset catalog."""

from pathlib import Path
from typing import Callable

from .dataset_catalog import Dataset


def create_project_manager(open_dataset: Callable[[Dataset], None]):
    from dataset_manager.main import create_window

    def handoff(source):
        open_dataset(_workbench_dataset(source))

    return create_window(open_in_workbench=handoff)


def _workbench_dataset(source):
    if source.data_format.casefold() != "labelme":
        raise ValueError("PCB 工作台的数据集登记需要 LabelMe 格式。")
    root = Path(source.root_path).expanduser().resolve()
    dataset = Dataset.from_paths(root, source.name, source.image_directory, source.annotation_directory)
    dataset.directories()
    return dataset
