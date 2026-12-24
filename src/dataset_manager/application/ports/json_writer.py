from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol


class JsonWriter(Protocol):
    def write(self, path: Path, data: dict[str, Any]) -> None: ...
