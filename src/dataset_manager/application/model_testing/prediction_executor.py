from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PIL import Image, ImageOps

from dataset_manager.application.model_testing.models import ModelTestConfig, ModelType
from dataset_manager.application.model_testing.runner import ModelRunner


class PredictionExecutor:
    """Runs batch or tiled inference and normalizes results for the use case."""

    def __init__(self, runner: ModelRunner) -> None:
        self._runner = runner

    def load(self, config: ModelTestConfig) -> None:
        self._runner.load(config)

    def predict_many(
        self,
        image_paths: list[str],
        config: ModelTestConfig,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> list[dict[str, Any] | Exception]:
        if config.tiled_inference:
            outcomes: list[dict[str, Any] | Exception] = []
            for image_path in image_paths:
                try:
                    outcomes.append(self._predict_tiled(image_path, config, is_cancelled))
                except Exception as error:
                    outcomes.append(error)
            return outcomes

        batch_predict = getattr(self._runner, "predict_batch", None)
        if callable(batch_predict):
            try:
                results = batch_predict(image_paths, config)
                if not isinstance(results, list) or len(results) != len(image_paths):
                    raise RuntimeError(
                        f"批量推理返回数量异常：输入 {len(image_paths)} 张，"
                        f"返回 {len(results) if isinstance(results, list) else '非列表'}"
                    )
                return results
            except Exception as batch_error:
                if len(image_paths) == 1:
                    return [batch_error]

        outcomes = []
        for image_path in image_paths:
            try:
                outcomes.append(self._runner.predict(image_path, config))
            except Exception as error:
                outcomes.append(error)
        return outcomes

    def _predict_tiled(
        self,
        image_path: str,
        config: ModelTestConfig,
        is_cancelled: Callable[[], bool] | None,
    ) -> dict[str, Any]:
        batch_predict = getattr(self._runner, "predict_batch", None)
        if not callable(batch_predict):
            raise RuntimeError("当前推理后端不支持内存分块批量推理")
        with Image.open(image_path) as opened:
            source = ImageOps.exif_transpose(opened).convert("RGB")
        width, height = source.size
        windows = self._grid_windows(width, height, config.tile_rows, config.tile_columns)
        try:
            tile_results: list[dict[str, Any]] = []
            for start in range(0, len(windows), config.batch_size):
                if is_cancelled is not None and is_cancelled():
                    raise InterruptedError("模型测试已取消")
                batch_windows = windows[start:start + config.batch_size]
                tiles: list[Image.Image] = []
                try:
                    for left, top, right, bottom in batch_windows:
                        crop = source.crop((left, top, right, bottom))
                        try:
                            tiles.append(crop.resize(
                                (config.image_width, config.image_height),
                                Image.Resampling.LANCZOS,
                            ))
                        finally:
                            crop.close()
                    try:
                        results = batch_predict(tiles, config)
                        if not isinstance(results, list) or len(results) != len(tiles):
                            raise RuntimeError(
                                f"分块批量推理返回数量异常：输入 {len(tiles)} 张，"
                                f"返回 {len(results) if isinstance(results, list) else '非列表'}"
                            )
                    except Exception:
                        if len(tiles) == 1:
                            raise
                        results = []
                        for tile in tiles:
                            if is_cancelled is not None and is_cancelled():
                                raise InterruptedError("模型测试已取消")
                            single = batch_predict([tile], config)
                            if not isinstance(single, list) or len(single) != 1:
                                raise RuntimeError("单个分块推理返回数量异常")
                            results.append(single[0])
                    tile_results.extend(results)
                finally:
                    for tile in tiles:
                        tile.close()
        finally:
            source.close()

        return self._merge_tile_predictions(tile_results, windows, width, height, config)

    @staticmethod
    def _grid_windows(
        width: int, height: int, rows: int, columns: int
    ) -> list[tuple[int, int, int, int]]:
        if columns > width or rows > height:
            raise ValueError(
                f"裁剪网格 {rows}×{columns} 超过图片像素尺寸 {height}×{width}"
            )
        x_edges = [column * width // columns for column in range(columns + 1)]
        y_edges = [row * height // rows for row in range(rows + 1)]
        return [
            (x_edges[column], y_edges[row], x_edges[column + 1], y_edges[row + 1])
            for row in range(rows)
            for column in range(columns)
        ]

    @staticmethod
    def _merge_tile_predictions(
        tile_results: list[dict[str, Any]],
        windows: list[tuple[int, int, int, int]],
        width: int,
        height: int,
        config: ModelTestConfig,
    ) -> dict[str, Any]:
        if len(tile_results) != len(windows):
            raise RuntimeError("分块推理结果数量与裁剪区域数量不一致")
        detections: list[dict[str, Any]] = []
        segments: list[list[list[float]]] = []
        speed_ms: dict[str, float] = {}
        for prediction, (left, top, right, bottom) in zip(tile_results, windows):
            if not isinstance(prediction, dict):
                raise ValueError("分块模型结果必须是对象")
            crop_width = right - left
            crop_height = bottom - top
            scale_x = crop_width / config.image_width
            scale_y = crop_height / config.image_height
            raw_detections = prediction.get("detections", [])
            if not isinstance(raw_detections, list):
                raise ValueError("分块模型检测结果 detections 格式无效")
            raw_segments = prediction.get("segments", [])
            if not isinstance(raw_segments, list):
                raw_segments = []
            for index, raw_detection in enumerate(raw_detections):
                if not isinstance(raw_detection, dict):
                    raise ValueError("分块模型检测结果必须是对象")
                box = raw_detection.get("box_xyxy")
                if not isinstance(box, (list, tuple)) or len(box) != 4:
                    raise ValueError("分块模型检测结果缺少 box_xyxy")
                tile_box = [
                    min(max(float(box[0]), 0.0), float(config.image_width)),
                    min(max(float(box[1]), 0.0), float(config.image_height)),
                    min(max(float(box[2]), 0.0), float(config.image_width)),
                    min(max(float(box[3]), 0.0), float(config.image_height)),
                ]
                mapped = dict(raw_detection)
                mapped["box_xyxy"] = [
                    left + tile_box[0] * scale_x,
                    top + tile_box[1] * scale_y,
                    left + tile_box[2] * scale_x,
                    top + tile_box[3] * scale_y,
                ]
                detections.append(mapped)
                raw_polygon = raw_segments[index] if index < len(raw_segments) else []
                if isinstance(raw_polygon, (list, tuple)):
                    segments.append([
                        [
                            left + min(
                                max(float(point[0]), 0.0),
                                float(config.image_width),
                            ) * scale_x,
                            top + min(
                                max(float(point[1]), 0.0),
                                float(config.image_height),
                            ) * scale_y,
                        ]
                        for point in raw_polygon
                        if isinstance(point, (list, tuple)) and len(point) >= 2
                    ])
                else:
                    segments.append([])
            raw_speed = prediction.get("speed_ms", {})
            if isinstance(raw_speed, dict):
                for key, value in raw_speed.items():
                    try:
                        speed_ms[str(key)] = speed_ms.get(str(key), 0.0) + float(value)
                    except (TypeError, ValueError):
                        continue
        payload: dict[str, Any] = {
            "original_shape": [height, width],
            "detections": detections,
            "speed_ms": speed_ms,
        }
        if config.model_type is ModelType.YOLO_SEGMENTATION:
            payload["segments"] = segments
        return payload
