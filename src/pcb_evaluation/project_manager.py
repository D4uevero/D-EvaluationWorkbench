"""Access project registrations from the PCB workbench."""

from pathlib import Path

from .dataset_catalog import Dataset


class ProjectDirectory:
    def __init__(self):
        from dataset_manager.infrastructure.paths import AppPaths

        self.paths = AppPaths.discover()

    def _repository(self):
        from dataset_manager.infrastructure.storage.project_repository import JsonProjectRepository

        return JsonProjectRepository(self.paths.projects)

    def list(self):
        return self._repository().list() if self.paths.projects.exists() else []

    def create(self, name):
        from dataset_manager.application.services.project_service import ProjectService

        return ProjectService(self._repository()).create_project(name)

    def add_dataset(self, project_id, dataset):
        from dataset_manager.domain.models.project import Dataset as ProjectDataset
        from dataset_manager.domain.models.project import TaskType, utc_now_iso

        root, images, annotations = dataset.directories()
        repository = self._repository()
        project = repository.get(project_id)
        for existing in project.datasets:
            try:
                registered = self.workbench_dataset(existing)
            except (OSError, ValueError):
                continue
            if registered.key == dataset.key:
                return existing
        member = ProjectDataset.create(dataset.name, str(root), str(images), str(annotations), TaskType.OBJECT_DETECTION)
        project.datasets.append(member)
        project.updated_at = utc_now_iso()
        repository.save(project)
        return member

    def remove_dataset(self, project_id, dataset_id):
        from dataset_manager.application.services.dataset_service import DatasetService
        from dataset_manager.infrastructure.scanning.scan_cache import ScanCacheStore

        service = DatasetService(self._repository(), ScanCacheStore(self.paths.cache))
        return service.delete_dataset_management_info(project_id, dataset_id)

    @staticmethod
    def workbench_dataset(source):
        if source.data_format.casefold() != "labelme":
            raise ValueError("PCB 工作台的数据集登记需要 LabelMe 格式。")
        root = Path(source.root_path).expanduser().resolve()
        return Dataset.from_paths(root, source.name, source.image_directory, source.annotation_directory)
