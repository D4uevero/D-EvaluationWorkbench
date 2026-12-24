from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from dataset_manager.application.preprocessing.models import (
    ProcessingConfig,
    ProcessingProgress,
    ProcessingResult,
    ProcessingScope,
    ScopePreview,
)


class PreprocessingUseCase(Protocol):
    """Stable boundary consumed by UI and background workers."""

    def preview(
        self,
        project_id: str,
        dataset_id: str,
        scope: ProcessingScope,
        source_root: str | None = None,
    ) -> ScopePreview: ...

    def execute(
        self,
        config: ProcessingConfig,
        progress: Callable[[ProcessingProgress], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> ProcessingResult: ...
