from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from dataset_manager.application.dto.scan_result import ScanResult


class ScanCacheManager(ABC):
    @abstractmethod
    def commit(self, result: ScanResult) -> Path: ...

    @abstractmethod
    def delete(self, dataset_id: str, scan_id: str) -> None: ...

