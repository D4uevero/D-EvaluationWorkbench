from __future__ import annotations

from PySide6.QtCore import QObject

from dataset_manager.application.preprocessing.models import (
    ProcessingConfig,
    OperationType,
    ProcessingScope,
    ScopePreview,
)
from dataset_manager.application.preprocessing.operation_catalog import (
    OperationSpec,
    operation_spec,
)
from dataset_manager.application.preprocessing.use_case import PreprocessingUseCase
from dataset_manager.ui.workers.preprocessing_worker import PreprocessingWorker


class PreprocessingController:
    """Adapts the preprocessing use case to Qt page lifecycle operations."""

    def __init__(self, use_case: PreprocessingUseCase) -> None:
        self._use_case = use_case

    def preview(
        self,
        project_id: str,
        dataset_id: str,
        scope: ProcessingScope,
        source_root: str | None = None,
    ) -> ScopePreview:
        return self._use_case.preview(project_id, dataset_id, scope, source_root)

    def create_worker(
        self, config: ProcessingConfig, parent: QObject | None = None
    ) -> PreprocessingWorker:
        return PreprocessingWorker(self._use_case, config, parent)

    @staticmethod
    def operation_spec(operation: OperationType) -> OperationSpec:
        return operation_spec(operation)
