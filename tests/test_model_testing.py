from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from dataset_manager.application.model_testing.models import ModelTestConfig, ModelType
from dataset_manager.application.model_testing.prediction_executor import PredictionExecutor
from dataset_manager.application.model_testing.review import load_review, review_totals
from dataset_manager.application.model_testing.service import ModelTestService as _ModelTestService
from dataset_manager.domain.models.project import Dataset, Project, TaskType
from dataset_manager.infrastructure.storage.project_repository import JsonProjectRepository
from dataset_manager.infrastructure.model_testing.ultralytics_runner import UltralyticsRunner
from dataset_manager.infrastructure.model_testing.visualization_renderer import (
    PillowVisualizationRenderer,
)
from dataset_manager.infrastructure.storage.json_store import AtomicJsonStore


def ModelTestService(repository, cache, runner):
    return _ModelTestService(
        repository, cache, runner, AtomicJsonStore(), PillowVisualizationRenderer()
    )


class _Cache:
    def __init__(self, records: list[dict[str, object]]) -> None:
        self.records = records

    def read(self, dataset_id: str, scan_id: str) -> dict[str, object]:
        return {"records": self.records}


class _Runner:
    def __init__(self, *, segmentation: bool = False) -> None:
        self.loaded = False
        self.predict_calls = 0
        self.segmentation = segmentation

    def load(self, config: ModelTestConfig) -> dict[str, object]:
        self.loaded = True
        return {"backend": "fake", "task": "detect", "classes": {"0": "defect"}}

    def predict(self, image_path: str, config: ModelTestConfig) -> dict[str, object]:
        self.predict_calls += 1
        result: dict[str, object] = {
            "original_shape": [24, 32],
            "detections": [{
                "class_id": 0,
                "class_name": "defect",
                "confidence": 0.9,
                "box_xyxy": [1, 2, 10, 12],
            }],
            "speed_ms": {"inference": 1.5},
        }
        if self.segmentation:
            result["segments"] = [[[1, 2], [10, 2], [10, 12], [1, 12]]]
        return result


class ModelTestServiceTests(unittest.TestCase):
    def _context(
        self, root: Path, image_names: tuple[str, ...] = ("sample.jpg",)
    ) -> tuple[JsonProjectRepository, Project, Dataset, Path, list[dict[str, object]]]:
        records: list[dict[str, object]] = []
        for name in image_names:
            image = root / name
            image.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 24), "white").save(image)
            records.append({"image_path": str(image), "annotation_path": None})
        model = root / "model.pt"
        model.write_bytes(b"test-model")
        project = Project.create("P")
        dataset = Dataset.create(
            "D", str(root), str(root), str(root), TaskType.OBJECT_DETECTION
        )
        dataset.active_scan_id = "a" * 32
        project.datasets.append(dataset)
        repository = JsonProjectRepository(root / "Projects")
        repository.save(project)
        return repository, project, dataset, model, records

    @staticmethod
    def _config(
        project: Project,
        dataset: Dataset,
        model: Path,
        model_type: ModelType = ModelType.YOLO_DETECTION,
        overwrite: bool = False,
        generate_visualizations: bool = False,
        visualization_output: Path | None = None,
        batch_size: int = 1,
    ) -> ModelTestConfig:
        return ModelTestConfig(
            project.id, dataset.id, str(model), model_type, 640, 640,
            0.25, 0.7, 300, "cpu", overwrite, generate_visualizations,
            str(visualization_output) if visualization_output else "", batch_size,
        )

    def test_generates_labelme_json_beside_image_without_modifying_image(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository, project, dataset, model, records = self._context(root)
            image = root / "sample.jpg"
            before = image.read_bytes()
            runner = _Runner()
            progress = []

            result = ModelTestService(repository, _Cache(records), runner).execute(
                self._config(project, dataset, model), progress.append
            )

            annotation = json.loads((root / "sample.json").read_text(encoding="utf-8"))
            self.assertTrue(runner.loaded)
            self.assertEqual((result.succeeded, result.failed), (1, 0))
            self.assertEqual(result.generated_annotations, 1)
            self.assertEqual(annotation["imagePath"], "sample.jpg")
            self.assertEqual((annotation["imageWidth"], annotation["imageHeight"]), (32, 24))
            self.assertEqual(annotation["shapes"][0]["label"], "defect")
            self.assertEqual(annotation["shapes"][0]["shape_type"], "rectangle")
            self.assertEqual(annotation["shapes"][0]["points"], [[1.0, 2.0], [10.0, 12.0]])
            self.assertEqual(progress[0].processed, 1)
            self.assertEqual(image.read_bytes(), before)

    def test_can_skip_json_when_prediction_has_no_valid_targets(self) -> None:
        class EmptyRunner(_Runner):
            def predict(self, image_path: str, config: ModelTestConfig) -> dict[str, object]:
                self.predict_calls += 1
                return {"original_shape": [24, 32], "detections": []}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository, project, dataset, model, records = self._context(root)
            config = replace(
                self._config(project, dataset, model),
                skip_empty_annotations=True,
            )

            result = ModelTestService(repository, _Cache(records), EmptyRunner()).execute(config)

            self.assertFalse((root / "sample.json").exists())
            self.assertEqual(result.generated_annotations, 0)
            self.assertEqual(result.skipped_empty_annotations, 1)
            self.assertEqual((result.succeeded, result.failed), (1, 0))

    def test_empty_prediction_still_generates_json_by_default(self) -> None:
        class EmptyRunner(_Runner):
            def predict(self, image_path: str, config: ModelTestConfig) -> dict[str, object]:
                return {"original_shape": [24, 32], "detections": []}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository, project, dataset, model, records = self._context(root)

            result = ModelTestService(repository, _Cache(records), EmptyRunner()).execute(
                self._config(project, dataset, model)
            )

            annotation = json.loads((root / "sample.json").read_text(encoding="utf-8"))
            self.assertEqual(annotation["shapes"], [])
            self.assertEqual(result.generated_annotations, 1)
            self.assertEqual(result.skipped_empty_annotations, 0)

    def test_existing_json_is_skipped_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository, project, dataset, model, records = self._context(root)
            annotation = root / "sample.json"
            annotation.write_text('{"sentinel": true}', encoding="utf-8")
            runner = _Runner()

            result = ModelTestService(repository, _Cache(records), runner).execute(
                self._config(project, dataset, model)
            )

            self.assertEqual(runner.predict_calls, 0)
            self.assertFalse(runner.loaded)
            self.assertEqual(result.skipped_existing, 1)
            self.assertEqual(result.generated_annotations, 0)
            self.assertEqual(json.loads(annotation.read_text(encoding="utf-8")), {"sentinel": True})

    def test_overwrite_replaces_existing_labelme_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository, project, dataset, model, records = self._context(root)
            annotation = root / "sample.json"
            annotation.write_text('{"sentinel": true}', encoding="utf-8")

            result = ModelTestService(repository, _Cache(records), _Runner()).execute(
                self._config(project, dataset, model, overwrite=True)
            )

            document = json.loads(annotation.read_text(encoding="utf-8"))
            self.assertNotIn("sentinel", document)
            self.assertEqual(document["shapes"][0]["label"], "defect")
            self.assertEqual(result.generated_annotations, 1)

    def test_segmentation_generates_labelme_polygon(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository, project, dataset, model, records = self._context(root)

            ModelTestService(repository, _Cache(records), _Runner(segmentation=True)).execute(
                self._config(project, dataset, model, ModelType.YOLO_SEGMENTATION)
            )

            document = json.loads((root / "sample.json").read_text(encoding="utf-8"))
            self.assertEqual(document["shapes"][0]["shape_type"], "polygon")
            self.assertEqual(len(document["shapes"][0]["points"]), 4)

    def test_tiled_inference_resizes_in_memory_and_maps_boxes_to_original(self) -> None:
        class TiledRunner(_Runner):
            def __init__(self) -> None:
                super().__init__()
                self.batch_sizes: list[int] = []
                self.source_sizes: list[tuple[int, int]] = []

            def predict_batch(
                self, sources: list[object], config: ModelTestConfig
            ) -> list[dict[str, object]]:
                self.batch_sizes.append(len(sources))
                self.source_sizes.extend(source.size for source in sources)
                return [
                    {
                        "original_shape": [config.image_height, config.image_width],
                        "detections": [{
                            "class_id": 0,
                            "class_name": "defect",
                            "confidence": 0.8,
                            "box_xyxy": [4, 4, 20, 16],
                        }],
                    }
                    for _ in sources
                ]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository, project, dataset, model, records = self._context(root)
            Image.new("RGB", (101, 61), "white").save(root / "sample.jpg")
            runner = TiledRunner()
            config = replace(
                self._config(project, dataset, model, batch_size=2),
                image_width=40,
                image_height=32,
                tiled_inference=True,
                tile_rows=2,
                tile_columns=2,
            )

            result = ModelTestService(repository, _Cache(records), runner).execute(config)

            document = json.loads((root / "sample.json").read_text(encoding="utf-8"))
            self.assertEqual(runner.batch_sizes, [2, 2])
            self.assertEqual(runner.source_sizes, [(40, 32)] * 4)
            self.assertEqual((document["imageWidth"], document["imageHeight"]), (101, 61))
            self.assertEqual(len(document["shapes"]), 4)
            expected = [
                [[5.0, 3.75], [25.0, 15.0]],
                [[55.1, 3.75], [75.5, 15.0]],
                [[5.0, 33.875], [25.0, 45.5]],
                [[55.1, 33.875], [75.5, 45.5]],
            ]
            for shape, points in zip(document["shapes"], expected):
                for actual_point, expected_point in zip(shape["points"], points):
                    self.assertAlmostEqual(actual_point[0], expected_point[0])
                    self.assertAlmostEqual(actual_point[1], expected_point[1])
            self.assertEqual(result.generated_annotations, 1)
            self.assertFalse(any("_r" in path.name for path in root.iterdir()))

    def test_tiled_segmentation_maps_polygon_points_to_original(self) -> None:
        class TiledSegmentationRunner(_Runner):
            def predict_batch(
                self, sources: list[object], config: ModelTestConfig
            ) -> list[dict[str, object]]:
                return [{
                    "original_shape": [32, 40],
                    "detections": [{
                        "class_name": "defect",
                        "confidence": 0.9,
                        "box_xyxy": [4, 4, 20, 16],
                    }],
                    "segments": [[[4, 4], [20, 4], [20, 16], [4, 16]]],
                } for _ in sources]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository, project, dataset, model, records = self._context(root)
            Image.new("RGB", (100, 60), "white").save(root / "sample.jpg")
            config = replace(
                self._config(
                    project, dataset, model, ModelType.YOLO_SEGMENTATION
                ),
                image_width=40,
                image_height=32,
                tiled_inference=True,
                tile_rows=1,
                tile_columns=2,
            )

            ModelTestService(
                repository, _Cache(records), TiledSegmentationRunner()
            ).execute(config)

            document = json.loads((root / "sample.json").read_text(encoding="utf-8"))
            self.assertEqual(document["shapes"][1]["shape_type"], "polygon")
            self.assertEqual(
                document["shapes"][1]["points"],
                [[55.0, 7.5], [75.0, 7.5], [75.0, 30.0], [55.0, 30.0]],
            )

    def test_tiled_mapping_clamps_out_of_bounds_coordinates_to_tile(self) -> None:
        config = ModelTestConfig(
            "project", "dataset", "model.pt", ModelType.YOLO_SEGMENTATION,
            40, 32, 0.25, 0.7, 300, "cpu",
            tiled_inference=True, tile_rows=1, tile_columns=2,
        )
        prediction = {
            "detections": [{
                "class_name": "defect",
                "confidence": 0.9,
                "box_xyxy": [-8, -4, 48, 40],
            }],
            "segments": [[[-8, -4], [48, -4], [48, 40], [-8, 40]]],
        }

        merged = PredictionExecutor._merge_tile_predictions(
            [prediction, prediction],
            [(0, 0, 50, 60), (50, 0, 100, 60)],
            100,
            60,
            config,
        )

        self.assertEqual(
            [item["box_xyxy"] for item in merged["detections"]],
            [[0.0, 0.0, 50.0, 60.0], [50.0, 0.0, 100.0, 60.0]],
        )
        self.assertEqual(
            merged["segments"],
            [
                [[0.0, 0.0], [50.0, 0.0], [50.0, 60.0], [0.0, 60.0]],
                [[50.0, 0.0], [100.0, 0.0], [100.0, 60.0], [50.0, 60.0]],
            ],
        )

    def test_generates_half_size_box_only_visualization_outside_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            root = workspace / "dataset"
            root.mkdir()
            repository, project, dataset, model, records = self._context(
                root, ("nested/sample.png",)
            )
            output = workspace / "dataset_model_results"

            result = ModelTestService(repository, _Cache(records), _Runner()).execute(
                self._config(
                    project, dataset, model,
                    generate_visualizations=True,
                    visualization_output=output,
                )
            )

            rendered_path = output / "nested" / "sample.png"
            self.assertTrue(rendered_path.is_file())
            with Image.open(rendered_path) as rendered:
                self.assertEqual(rendered.size, (16, 12))
                rgb = rendered.convert("RGB")
                flatten = getattr(rgb, "get_flattened_data", rgb.getdata)
                pixels = list(flatten())
            self.assertTrue(any(r > 240 and g > 240 and b < 30 for r, g, b in pixels))
            self.assertEqual(result.generated_visualizations, 1)
            self.assertEqual(result.visualization_output, str(output.resolve()))
            self.assertEqual(Path(result.review_path).name, ".model_test_review.json")
            items = load_review(Path(result.review_path))
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["predictions"], 1)
            self.assertEqual(Path(items[0]["visualization_path"]), rendered_path.resolve())
            self.assertFalse(items[0]["reviewed"])

    def test_manual_review_counts_only_reviewed_images_and_persists(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            root = workspace / "dataset"
            root.mkdir()
            repository, project, dataset, model, records = self._context(
                root, ("one.jpg", "two.jpg")
            )
            service = ModelTestService(repository, _Cache(records), _Runner())
            result = service.execute(
                self._config(
                    project, dataset, model, generate_visualizations=True,
                    visualization_output=workspace / "results",
                )
            )
            items = load_review(Path(result.review_path))
            items[0].update(reviewed=True, false_positives=1, false_negatives=2)
            items[1].update(reviewed=False, false_positives=0, false_negatives=10)
            service.save_review(Path(result.review_path), items)
            totals = review_totals(load_review(Path(result.review_path)))
            self.assertEqual((totals.reviewed, totals.total), (1, 2))
            self.assertEqual((totals.true_positives, totals.false_positives, totals.false_negatives), (0, 1, 2))
            self.assertEqual(totals.precision, 0)
            self.assertEqual(totals.recall, 0)
            items[1].update(reviewed=True, false_negatives=0)
            totals = review_totals(items)
            self.assertEqual(totals.precision, 0.5)
            self.assertEqual(totals.recall, 1 / 3)

    def test_compares_predictions_with_separate_manual_annotations(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            root = workspace / "dataset"
            root.mkdir()
            truth = workspace / "truth"
            truth.mkdir()
            repository, project, dataset, model, records = self._context(
                root, ("one.jpg", "two.jpg", "three.jpg")
            )
            for name, shapes in (
                ("one", [{"label": "defect", "shape_type": "rectangle", "points": [[1, 2], [10, 12]]}]),
                ("two", [{"label": "other", "shape_type": "rectangle", "points": [[1, 2], [10, 12]]}]),
            ):
                (truth / f"{name}.json").write_text(
                    json.dumps({"imagePath": f"{name}.jpg", "shapes": shapes}), encoding="utf-8"
                )
            config = replace(self._config(project, dataset, model), truth_directory=str(truth))

            result = ModelTestService(repository, _Cache(records), _Runner()).execute(config)

            self.assertEqual(result.evaluated_images, 2)
            self.assertEqual((result.evaluation_tp, result.evaluation_fp, result.evaluation_fn), (1, 1, 1))
            self.assertEqual(result.evaluation_skipped, 1)
            self.assertEqual(result.generated_annotations, 3)

    def test_visualization_still_runs_when_existing_json_is_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            root = workspace / "dataset"
            root.mkdir()
            repository, project, dataset, model, records = self._context(root)
            annotation = root / "sample.json"
            annotation.write_text('{"sentinel": true}', encoding="utf-8")
            output = workspace / "results"
            runner = _Runner()

            result = ModelTestService(repository, _Cache(records), runner).execute(
                self._config(
                    project, dataset, model,
                    generate_visualizations=True,
                    visualization_output=output,
                )
            )

            self.assertEqual(runner.predict_calls, 1)
            self.assertEqual(result.skipped_existing, 1)
            self.assertEqual(result.generated_annotations, 0)
            self.assertEqual(result.generated_visualizations, 1)
            self.assertTrue((output / "sample.jpg").is_file())
            self.assertEqual(load_review(Path(result.review_path))[0]["predictions"], 1)
            self.assertEqual(json.loads(annotation.read_text(encoding="utf-8")), {"sentinel": True})

    def test_visualization_output_cannot_be_inside_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository, project, dataset, model, records = self._context(root)
            with self.assertRaisesRegex(ValueError, "数据集根目录之外"):
                ModelTestService(repository, _Cache(records), _Runner()).execute(
                    self._config(
                        project, dataset, model,
                        generate_visualizations=True,
                        visualization_output=root / "results",
                    )
                )

    def test_uses_configured_batch_size_for_multiple_images(self) -> None:
        class BatchRunner(_Runner):
            def __init__(self) -> None:
                super().__init__()
                self.batch_calls: list[int] = []

            def predict_batch(
                self, image_paths: list[str], config: ModelTestConfig
            ) -> list[dict[str, object]]:
                self.batch_calls.append(len(image_paths))
                return [super(BatchRunner, self).predict(path, config) for path in image_paths]

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository, project, dataset, model, records = self._context(
                root, tuple(f"image_{index}.jpg" for index in range(5))
            )
            runner = BatchRunner()

            result = ModelTestService(repository, _Cache(records), runner).execute(
                self._config(project, dataset, model, batch_size=2)
            )

            self.assertEqual(runner.batch_calls, [2, 2, 1])
            self.assertEqual(result.succeeded, 5)
            self.assertEqual(result.generated_annotations, 5)

    def test_failed_batch_falls_back_to_individual_images(self) -> None:
        class BatchFailingRunner(_Runner):
            def __init__(self) -> None:
                super().__init__()
                self.batch_attempts = 0

            def predict_batch(
                self, image_paths: list[str], config: ModelTestConfig
            ) -> list[dict[str, object]]:
                self.batch_attempts += 1
                raise RuntimeError("CUDA out of memory")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository, project, dataset, model, records = self._context(
                root, ("one.jpg", "two.jpg", "three.jpg")
            )
            runner = BatchFailingRunner()

            result = ModelTestService(repository, _Cache(records), runner).execute(
                self._config(project, dataset, model, batch_size=3)
            )

            self.assertEqual(runner.batch_attempts, 1)
            self.assertEqual(runner.predict_calls, 3)
            self.assertEqual(result.succeeded, 3)

    def test_cancellation_discards_all_pending_annotations(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository, project, dataset, model, records = self._context(
                root, ("one.jpg", "two.jpg")
            )
            runner = _Runner()

            result = ModelTestService(repository, _Cache(records), runner).execute(
                self._config(project, dataset, model),
                is_cancelled=lambda: runner.predict_calls >= 1,
            )

            self.assertTrue(result.cancelled)
            self.assertEqual(result.generated_annotations, 0)
            self.assertFalse((root / "one.json").exists())
            self.assertFalse((root / "two.json").exists())

    def test_cancellation_discards_pending_visualizations(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            root = workspace / "dataset"
            root.mkdir()
            repository, project, dataset, model, records = self._context(
                root, ("one.jpg", "two.jpg")
            )
            output = workspace / "results"
            runner = _Runner()

            result = ModelTestService(repository, _Cache(records), runner).execute(
                self._config(
                    project, dataset, model,
                    generate_visualizations=True,
                    visualization_output=output,
                ),
                is_cancelled=lambda: runner.predict_calls >= 1,
            )

            self.assertTrue(result.cancelled)
            self.assertFalse(output.exists())

    def test_clamps_model_coordinates_to_image_bounds(self) -> None:
        class OutOfBoundsRunner(_Runner):
            def predict(self, image_path: str, config: ModelTestConfig) -> dict[str, object]:
                return {
                    "original_shape": [24, 32],
                    "detections": [{
                        "class_name": "defect", "confidence": 1.4,
                        "box_xyxy": [-10, -20, 100, 80],
                    }],
                    "segments": [[[0, 0], [float("nan"), 2], [3, 3]]],
                }

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository, project, dataset, model, records = self._context(root)
            ModelTestService(repository, _Cache(records), OutOfBoundsRunner()).execute(
                self._config(project, dataset, model, ModelType.YOLO_SEGMENTATION)
            )
            document = json.loads((root / "sample.json").read_text(encoding="utf-8"))
            shape = document["shapes"][0]
            self.assertEqual(shape["shape_type"], "rectangle")
            self.assertEqual(shape["points"], [[0.0, 0.0], [32, 24]])
            self.assertEqual(shape["confidence"], 1.0)

    def test_all_prediction_failures_raise_clear_error_and_write_nothing(self) -> None:
        class FailingRunner(_Runner):
            def predict(self, image_path: str, config: ModelTestConfig) -> dict[str, object]:
                self.predict_calls += 1
                raise RuntimeError("backend unavailable")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository, project, dataset, model, records = self._context(
                root, ("one.jpg", "two.jpg")
            )
            with self.assertRaisesRegex(RuntimeError, "所有待处理图片均推理失败"):
                ModelTestService(repository, _Cache(records), FailingRunner()).execute(
                    self._config(project, dataset, model)
                )
            self.assertFalse((root / "one.json").exists())
            self.assertFalse((root / "two.json").exists())

    def test_partial_prediction_failure_is_reported_and_success_is_committed(self) -> None:
        class PartiallyFailingRunner(_Runner):
            def predict(self, image_path: str, config: ModelTestConfig) -> dict[str, object]:
                if Path(image_path).name == "one.jpg":
                    raise OSError("broken image")
                return super().predict(image_path, config)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repository, project, dataset, model, records = self._context(
                root, ("one.jpg", "two.jpg")
            )
            result = ModelTestService(
                repository, _Cache(records), PartiallyFailingRunner()
            ).execute(self._config(project, dataset, model))
            self.assertEqual((result.succeeded, result.failed), (1, 1))
            self.assertIn("one.jpg: OSError: broken image", result.failure_messages)
            self.assertFalse((root / "one.json").exists())
            self.assertTrue((root / "two.json").exists())


class UltralyticsRunnerTests(unittest.TestCase):
    def test_predict_batch_passes_multiple_sources_and_batch_size(self) -> None:
        class FakeModel:
            def __init__(self) -> None:
                self.arguments: dict[str, object] = {}

            def predict(self, **arguments):
                self.arguments = arguments
                return [
                    types.SimpleNamespace(
                        orig_shape=(24, 32), speed={}, boxes=None, masks=None,
                    )
                    for _ in arguments["source"]
                ]

        runner = UltralyticsRunner()
        model = FakeModel()
        runner._model = model
        config = ModelTestConfig(
            "project", "dataset", "model.pt", ModelType.YOLO_DETECTION,
            640, 640, 0.25, 0.7, 300, "cpu", batch_size=4,
        )

        results = runner.predict_batch(["one.jpg", "two.jpg"], config)

        self.assertEqual(model.arguments["source"], ["one.jpg", "two.jpg"])
        self.assertEqual(model.arguments["batch"], 2)
        self.assertEqual(len(results), 2)

    def test_device_normalization_rejects_cuda_in_cpu_only_environment(self) -> None:
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=lambda: False,
                device_count=lambda: 0,
            )
        )
        with patch.dict(sys.modules, {"torch": fake_torch}):
            with self.assertRaisesRegex(ValueError, "不支持 CUDA"):
                UltralyticsRunner._normalize_device("cuda:0")
        self.assertIsNone(UltralyticsRunner._normalize_device("auto"))
        self.assertEqual(UltralyticsRunner._normalize_device("cpu"), "cpu")

    def test_exported_backend_dependency_is_checked_before_inference(self) -> None:
        with patch(
            "dataset_manager.infrastructure.model_testing.ultralytics_runner."
            "importlib.util.find_spec",
            return_value=None,
        ):
            with self.assertRaisesRegex(RuntimeError, "onnxruntime"):
                UltralyticsRunner._validate_backend("model.onnx")
            with self.assertRaisesRegex(RuntimeError, "tensorrt"):
                UltralyticsRunner._validate_backend("model.engine")
        UltralyticsRunner._validate_backend("model.pt")


if __name__ == "__main__":
    unittest.main()
