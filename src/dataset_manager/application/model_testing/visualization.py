from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol


class VisualizationRenderer(Protocol):
    def target(self, image_path: str, dataset_root: Path, output_root: Path) -> Path: ...

    def render(
        self, image_path: str, prediction: dict[str, Any], target: Path
    ) -> None: ...
