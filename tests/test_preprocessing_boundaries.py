from __future__ import annotations

import unittest

from dataset_manager.application.preprocessing.models import (
    OperationType,
    ProcessingScope,
    ScopePreview,
)
from dataset_manager.application.preprocessing.operation_catalog import OutputMode
from dataset_manager.ui.controllers.preprocessing_controller import PreprocessingController


class _UseCase:
    def __init__(self) -> None:
        self.preview_args = None

    def preview(self, project_id, dataset_id, scope, source_root=None):
        self.preview_args = (project_id, dataset_id, scope, source_root)
        return ScopePreview(1, 1, 0, 0, 1, 0, 0, 0)

    def execute(self, config, progress=None, is_cancelled=None):
        raise AssertionError("not used")


class PreprocessingBoundaryTests(unittest.TestCase):
    def test_controller_depends_on_use_case_contract(self) -> None:
        use_case = _UseCase()
        controller = PreprocessingController(use_case)

        preview = controller.preview(
            "project", "dataset", ProcessingScope.ALL_IMAGES, "source"
        )

        self.assertEqual(preview.total_images, 1)
        self.assertEqual(
            use_case.preview_args,
            ("project", "dataset", ProcessingScope.ALL_IMAGES, "source"),
        )

    def test_operation_policy_is_shared_without_service_reference(self) -> None:
        controller = PreprocessingController(_UseCase())

        rename = controller.operation_spec(OperationType.LABEL_RENAME)
        split = controller.operation_spec(OperationType.DATASET_SPLIT)
        crop = controller.operation_spec(OperationType.CROP)

        self.assertIs(rename.output_mode, OutputMode.IN_PLACE)
        self.assertIs(rename.fixed_scope, ProcessingScope.VALID_ANNOTATIONS)
        self.assertIs(split.fixed_scope, ProcessingScope.ALL_IMAGES)
        self.assertIs(crop.output_mode, OutputMode.REQUIRED)
        self.assertIsNone(crop.fixed_scope)


if __name__ == "__main__":
    unittest.main()
