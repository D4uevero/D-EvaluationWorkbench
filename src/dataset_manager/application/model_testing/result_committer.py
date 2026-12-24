from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

from dataset_manager.application.model_testing.visualization import VisualizationRenderer
from dataset_manager.application.ports.json_writer import JsonWriter


class ModelResultCommitter:
    """Commits annotations and visualizations as one rollback-capable unit."""

    def __init__(
        self, json_writer: JsonWriter, visualization_renderer: VisualizationRenderer
    ) -> None:
        self._json_writer = json_writer
        self._visualization_renderer = visualization_renderer

    def commit(
        self,
        pending: list[tuple[Path, dict[str, Any]]],
        visualizations: list[tuple[Path, str, dict[str, Any]]],
    ) -> None:
        committed: list[tuple[Path, bytes | None]] = []
        try:
            for path, document in pending:
                original = path.read_bytes() if path.exists() else None
                self._json_writer.write(path, document)
                committed.append((path, original))
            for path, image_path, prediction in visualizations:
                original = path.read_bytes() if path.exists() else None
                self._visualization_renderer.render(image_path, prediction, path)
                committed.append((path, original))
        except Exception:
            for path, original in reversed(committed):
                if original is None:
                    path.unlink(missing_ok=True)
                else:
                    self._restore_bytes(path, original)
            raise

    @staticmethod
    def _restore_bytes(path: Path, content: bytes) -> None:
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=path.parent, prefix=f".{path.name}.",
                suffix=".rollback", delete=False,
            ) as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
                temporary = Path(stream.name)
            os.replace(temporary, path)
            temporary = None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
