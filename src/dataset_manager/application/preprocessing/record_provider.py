from __future__ import annotations

import os
import threading
from pathlib import Path

from dataset_manager.application.ports.dataset_scanner import DatasetScanner
from dataset_manager.application.ports.project_repository import ProjectRepository
from dataset_manager.application.ports.scan_cache_reader import ScanCacheReader
from dataset_manager.application.preprocessing.models import ProcessingRecord
from dataset_manager.application.preprocessing.processing_scope import records_from_cache
from dataset_manager.domain.models.project import Dataset


class ProcessingRecordProvider:
    """Resolves cached or temporary-scan records for a selected source directory."""

    def __init__(
        self,
        repository: ProjectRepository,
        cache_reader: ScanCacheReader,
        source_scanner: DatasetScanner | None,
    ) -> None:
        self._repository = repository
        self._cache = cache_reader
        self._source_scanner = source_scanner
        self._lock = threading.RLock()
        self._dataset_cache_key: tuple[str, str] | None = None
        self._dataset_cache: tuple[ProcessingRecord, ...] = ()
        self._external_cache_key: tuple[str, int, str] | None = None
        self._external_cache_records: tuple[ProcessingRecord, ...] = ()
        self._external_cache_categories: tuple[str, ...] = ()

    def context(self, project_id: str, dataset_id: str):
        project = self._repository.get(project_id)
        dataset = project.find_dataset(dataset_id)
        if not dataset.active_scan_id:
            raise ValueError("数据集尚未完成完整扫描，请先刷新数据集")
        return project, dataset, self._cached_dataset_records(dataset)

    def source_records(
        self, project, dataset, dataset_records, source_root: Path
    ) -> tuple[list[ProcessingRecord], list[str]]:
        selected = source_root.resolve()
        dataset_root = Path(dataset.root_path).expanduser().resolve()
        if selected == dataset_root or selected.is_relative_to(dataset_root):
            return (
                self._records_under_root(dataset_records, source_root, dataset.root_path),
                list(dataset.scan_summary.categories),
            )
        for candidate in project.datasets:
            if (
                candidate.active_scan_id
                and Path(candidate.root_path).expanduser().resolve() == selected
            ):
                return (
                    self._cached_dataset_records(candidate),
                    list(candidate.scan_summary.categories),
                )
        if self._source_scanner is None:
            raise ValueError("所选外部目录需要临时扫描，但当前未配置目录扫描器")
        key = (
            os.path.normcase(str(selected)),
            selected.stat().st_mtime_ns,
            dataset.task_type.value,
        )
        with self._lock:
            if self._external_cache_key != key:
                temporary_dataset = Dataset.create(
                    selected.name, str(selected), str(selected), str(selected),
                    dataset.task_type,
                )
                scan_result = self._source_scanner.scan(temporary_dataset)
                self._external_cache_records = tuple(
                    records_from_cache(scan_result.to_dict())
                )
                self._external_cache_categories = tuple(scan_result.categories)
                self._external_cache_key = key
            return (
                list(self._external_cache_records),
                list(self._external_cache_categories),
            )

    @staticmethod
    def validate_source_root(source_root: str | None, dataset_root: str) -> Path:
        dataset_path = Path(dataset_root).expanduser().absolute()
        selected_path = (
            Path(source_root).expanduser().absolute()
            if source_root is not None and source_root.strip()
            else dataset_path
        )
        selected = selected_path.resolve()
        if not selected.is_dir():
            raise ValueError(f"处理根目录不存在或不是文件夹：{selected_path}")
        return selected_path

    def _cached_dataset_records(self, dataset) -> list[ProcessingRecord]:
        key = (dataset.id, dataset.active_scan_id)
        with self._lock:
            if self._dataset_cache_key != key:
                cache = self._cache.read(dataset.id, dataset.active_scan_id)
                self._dataset_cache = tuple(records_from_cache(cache))
                self._dataset_cache_key = key
            return list(self._dataset_cache)

    @staticmethod
    def _records_under_root(
        records: list[ProcessingRecord], source_root: Path, dataset_root: str
    ) -> list[ProcessingRecord]:
        resolved_root = source_root.resolve()
        if resolved_root == Path(dataset_root).expanduser().resolve():
            return list(records)
        normalized_root = os.path.normcase(os.path.normpath(str(resolved_root)))
        prefix = normalized_root.rstrip("\\/") + os.sep
        return [
            record for record in records
            if os.path.normcase(
                os.path.normpath(os.path.abspath(os.path.expanduser(record.image_path)))
            ).startswith(prefix)
        ]
