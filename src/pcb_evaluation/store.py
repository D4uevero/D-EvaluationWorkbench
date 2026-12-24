"""Persist desktop inference runs and evaluation reports."""

from collections import Counter
from concurrent.futures import CancelledError
from dataclasses import asdict
from pathlib import Path
import re
from threading import Event, Lock
from uuid import uuid4

from .classification import validate_models
from .dataset_catalog import Dataset
from .evaluation import (
    INFERENCE, REPORT_VERSION, classify_saved_detections, evaluate, inference_settings, inspect_human_annotations,
    run_inference, tile_inputs, timestamp,
)
from .file_io import read_json, write_json
from .manual_review import MANUAL_MODE, MANUAL_REPORT_VERSION, ReviewStore
from .tasks import TaskExecutor, TaskRegistry, check_cancelled


ID_PATTERN = re.compile(r"[0-9a-f]{12}")


def local_path(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"请选择{label}。")
    return Path(value.strip().strip('"')).expanduser().resolve()


class Runs:
    def __init__(self, root, grid_script=None, *, tasks=None):
        self.root = root
        self.grid_script = grid_script.resolve() if grid_script else None
        self.lock = Lock()
        self.active = None
        self.tasks = tasks if tasks is not None else TaskRegistry()
        self.cancel = Event()
        self.executor = TaskExecutor("推理或补分类", self.tasks, cancel=self.cancel.set, thread_name_prefix="inference")

    def directory(self, run_id):
        if not ID_PATTERN.fullmatch(run_id):
            raise FileNotFoundError("没有找到该推理记录。")
        return self.root / run_id

    def manifest(self, run_id):
        path = self.directory(run_id) / "manifest.json"
        if not path.is_file():
            raise FileNotFoundError("没有找到该推理记录。")
        return read_json(path)

    def set_display_name(self, run_id, name):
        self._update_record(run_id, display_name=name.strip())

    def set_archived(self, run_id, archived):
        self._update_record(run_id, archived=archived)

    def _update_record(self, run_id, **changes):
        with self.lock:
            run = self.manifest(run_id)
            self.validate_listing_record(run, run_id)
            if run["status"] != "completed":
                raise ValueError("请选择已完成的推理记录。")
            run.update(changes)
            write_json(self.directory(run_id) / "manifest.json", run)

    @staticmethod
    def summarize(run, active):
        summary = {key: run[key] for key in ("id", "source", "weights", "created_at", "status")}
        summary["display_name"] = run.get("display_name", "")
        summary["archived"] = run.get("archived", False)
        if not isinstance(run["weights"], str):
            raise ValueError("权重路径无效。")
        inference_settings(run.get("inference", {}))
        summary["inference"] = INFERENCE | run.get("inference", {})
        if run.get("classification_models"):
            models = run["classification_models"]
            if not isinstance(models, dict) or any(
                not isinstance(spec, dict) or not isinstance(spec.get("weights"), str)
                or type(spec.get("imgsz")) is not int
                or (not spec.get("inherit_confidence") and type(spec.get("confidence")) not in (int, float))
                for spec in models.values()
            ):
                raise ValueError("分类模型配置无效。")
            summary["classification_models"] = {route: spec.copy() for route, spec in models.items()}
        if "source_run_id" in run:
            summary["source_run_id"] = run["source_run_id"]
        if "tile_dataset" in run:
            summary["tile_comparison"] = True
        if "error" in run:
            summary["error"] = run["error"]
        if run["status"] == "running":
            if active and active["id"] == run["id"]:
                summary.update(active)
            else:
                summary.update(status="interrupted", error="本次推理未完成，请重新运行。")
        elif run["status"] == "completed":
            counts = Counter(record["state"] for record in run["images"])
            summary.update(
                total=len(run["images"]), succeeded=counts["ok"], failed=counts["failed"],
                empty=sum(record.get("boxes") == 0 for record in run["images"]),
                failures=[{"image": record["image"], "error": record["error"]}
                          for record in run["images"] if record["state"] == "failed"],
            )
        return summary

    def list(self, *, skipped=None):
        runs = []
        with self.lock:
            for path in sorted(self.root.glob("*/manifest.json")):
                try:
                    run = read_json(path)
                    self.validate_listing_record(run, path.parent.name)
                    runs.append(self.summarize(run, self.active))
                except (OSError, ValueError, KeyError, RecursionError) as error:
                    if skipped is not None:
                        skipped.append((path, str(error)))
        return sorted(runs, key=lambda run: run["created_at"], reverse=True)

    @staticmethod
    def validate_listing_record(run, run_id):
        if (not isinstance(run, dict) or run.get("id") != run_id or not ID_PATTERN.fullmatch(run_id)
                or not isinstance(run.get("created_at"), str) or not isinstance(run.get("source"), str)
                or run.get("status") not in ("running", "completed", "failed", "interrupted")
                or not isinstance(run.get("error", ""), str)
                or not isinstance(run.get("display_name", ""), str)
                or not isinstance(run.get("archived", False), bool)):
            raise ValueError("运行记录的编号、来源、时间或状态无效。")
        if run["status"] != "completed":
            return
        images = run.get("images")
        if not isinstance(images, list) or any(
            not isinstance(record, dict) or not isinstance(record.get("image"), str)
            or record.get("state") not in ("ok", "failed")
            or (record["state"] == "ok" and (
                type(record.get("boxes")) is not int or record["boxes"] < 0
                or not isinstance(record.get("size"), list) or len(record["size"]) != 2
                or not isinstance(record.get("version"), list) or len(record["version"]) != 2
            ))
            or (record["state"] == "failed" and not isinstance(record.get("error"), str))
            for record in images
        ):
            raise ValueError("图片清单无效。")

    def status(self, run_id):
        with self.lock:
            return self.summarize(self.manifest(run_id), self.active)

    def start(self, data):
        source = local_path(data.get("source"), "原图目录")
        if not source.is_dir():
            raise ValueError(f"找不到图片目录：{source}")
        weights = self.detection_weights(data.get("weights"))
        settings = inference_settings(data.get("inference", {}))
        models = (validate_models(data["classification_models"], settings["conf"])
                  if data.get("classification_models") is not None else None)
        values = {"source": str(source), "weights": str(weights), "inference": settings}
        if models:
            values["classification_models"] = models
        return self.launch(values)

    @staticmethod
    def detection_weights(value):
        weights = local_path(value, "模型权重")
        if not weights.is_file() or weights.suffix.lower() != ".pt":
            raise ValueError("请选择存在的 .pt 权重文件。")
        return weights

    @staticmethod
    def tile_source(dataset):
        if dataset.kind != "labelme":
            raise ValueError("请选择 LabelMe 人工标注数据集。")
        _root, images, annotations = dataset.directories()
        return {"source": str(images), "annotations": str(annotations), "tile_dataset": asdict(dataset)}

    def start_tile_comparison(self, dataset, weights, settings):
        return self.launch({
            **self.tile_source(dataset),
            "weights": str(self.detection_weights(weights)), "inference": inference_settings(settings),
        })

    def preview_tile_comparison(self, dataset, *, cancel=None, progress=None):
        run = self.tile_source(dataset)
        images, pairs = tile_inputs(run, cancel)
        source = Path(run["source"])
        records = [{"image": image.relative_to(source).as_posix(), **pairs[image]} for image in images]
        return inspect_human_annotations(records, Path(run["annotations"]), mapped=True, cancel=cancel, progress=progress)

    def start_classification(self, run_id, settings):
        parent = self.manifest(run_id)
        if parent["status"] != "completed":
            raise ValueError("请选择已完成的检测记录。")
        if not any(record["state"] == "ok" and record.get("boxes") for record in parent["images"]):
            raise ValueError("这条检测记录没有可用于分类的检测框。")
        inference = parent.get("inference", INFERENCE).copy()
        values = {
            "source": parent["source"], "weights": parent["weights"],
            "weights_sha256": parent.get("weights_sha256", ""),
            "inference": inference, "classification_models": validate_models(settings, inference["conf"]),
            "source_run_id": run_id, "detection_run_id": parent.get("detection_run_id", run_id),
        }
        if "tile_dataset" in parent:
            values.update({key: parent[key] for key in ("tile_dataset", "annotations", "label_level")})
        return self.launch(values)

    def launch(self, values):
        with self.lock:
            if self.active:
                raise ValueError("已有推理正在运行。")
            run = {
                "id": uuid4().hex[:12], "created_at": timestamp(), "status": "running",
                **values,
            }
            directory = self.directory(run["id"])
            self.cancel.clear()
            write_json(directory / "manifest.json", run)
            self.active = {"id": run["id"], "completed": 0, "total": 0, "current": ""}
            try:
                self.executor.submit(self.run, directory, run)
            except RuntimeError as error:
                self.active = None
                run.update(status="failed", error="无法启动推理任务。", finished_at=timestamp())
                write_json(directory / "manifest.json", run)
                raise ValueError(run["error"]) from error
            return self.summarize(run, self.active)

    def close(self):
        self.cancel.set()
        self.executor.shutdown(wait=False)

    def run(self, directory, run):
        def progress(completed, total, current):
            with self.lock:
                self.active.update(completed=completed, total=total, current=current)

        try:
            check_cancelled(self.cancel)
            if "source_run_id" in run:
                parent_id = run["source_run_id"]
                parent_dir = self.directory(parent_id)
                classify_saved_detections(directory, run, parent_dir, self.manifest(parent_id)["images"], progress,
                                          cancel=self.cancel)
                ReviewStore(parent_dir).copy_to(directory)
                run.update(status="completed", finished_at=timestamp())
            else:
                run_inference(directory, run, self.grid_script, progress, cancel=self.cancel)
                if "tile_dataset" in run:
                    self.write_comparison_report(
                        directory, run, Path(run["annotations"]), cancel=self.cancel,
                        progress=lambda done, total: progress(done, total, "正在比对人工标注"),
                    )
        except CancelledError:
            run.update(status="interrupted", error="推理或补分类已取消，请重新运行。", finished_at=timestamp())
        except Exception as exc:
            run.update(status="failed", error=str(exc) or type(exc).__name__, finished_at=timestamp())
        finally:
            with self.lock:
                try:
                    write_json(directory / "manifest.json", run)
                finally:
                    self.active = None

    def comparison_inputs(self, run_id, data, *, cancel=None):
        run = self.manifest(run_id)
        if run["status"] != "completed":
            raise ValueError("请选择已完成的推理记录。")
        annotations = local_path(data.get("annotations"), "人工标注目录")
        if not annotations.is_dir():
            raise ValueError(f"找不到人工标注目录：{annotations}")
        tiles = "tile_dataset" in run
        if tiles and annotations != Path(run["annotations"]):
            raise ValueError("裁片推理记录须使用本次运行绑定的人工标注目录。")
        if annotations == self.directory(run_id) / "predictions":
            raise ValueError("请选择人工独立标注的目录。")
        verified = tiles
        dataset = data.get("dataset")
        if dataset is None and tiles:
            dataset = Dataset(**run["tile_dataset"])
        if dataset is not None:
            _root, images, dataset_annotations = dataset.directories()
            if images != Path(run["source"]).resolve() or annotations != dataset_annotations:
                raise ValueError("所选数据集的图片目录或标注目录与本次比对不一致，请核对推理来源。")
            verified = True
            _, pairs = tile_inputs(self.tile_source(dataset), cancel)
            records = []
            for record in run["images"]:
                current = {key: value for key, value in record.items() if key not in ("annotation", "annotation_error")}
                current.update(pairs.get(images / record["image"], {
                    "annotation_error": "推理图片已不在所选数据集的扫描清单中。",
                }))
                records.append(current)
            run["images"] = records
            run["mapped_annotations"] = True
        return run, annotations, verified

    def preview_comparison(self, run_id, data, *, cancel=None, progress=None):
        run, annotations, verified = self.comparison_inputs(run_id, data, cancel=cancel)
        counts = inspect_human_annotations(run["images"], annotations,
                                           mapped="tile_dataset" in run or run.get("mapped_annotations", False),
                                           cancel=cancel, progress=progress)
        return counts, verified or bool(counts["labelled"] + counts["empty"])

    def calculate(self, run_id, data, *, progress=None):
        run, annotations, verified = self.comparison_inputs(run_id, data)
        return self.write_comparison_report(self.directory(run_id), run, annotations, progress=progress,
                                            require_paired=not verified)

    @staticmethod
    def write_comparison_report(directory, run, annotations, *, progress=None, cancel=None, require_paired=False):
        report = evaluate(directory, run, annotations, progress=progress, cancel=cancel, require_paired=require_paired)
        check_cancelled(cancel)
        report_id = uuid4().hex[:12]
        report["id"] = report_id
        write_json(directory / "reports" / f"{report_id}.json", report)
        write_json(directory / "latest-report.json", {"id": report_id})
        return report

    def report(self, run_id, report_id):
        directory = self.directory(run_id)
        if report_id == "latest":
            latest = directory / "latest-report.json"
            if not latest.is_file():
                return None
            report_id = read_json(latest)["id"]
        if not ID_PATTERN.fullmatch(report_id):
            raise FileNotFoundError("没有找到评估报告。")
        path = directory / "reports" / f"{report_id}.json"
        if not path.is_file():
            raise FileNotFoundError("没有找到评估报告。")
        return read_json(path)

    def latest_detection_report(self, run_id):
        candidates = []
        for path in (self.directory(run_id) / "reports").glob("*.json"):
            if not ID_PATTERN.fullmatch(path.stem):
                continue
            try:
                candidates.append((path.stat().st_mtime_ns, path))
            except OSError:
                continue
        for _, path in sorted(candidates, reverse=True):
            try:
                report = read_json(path)
            except (OSError, ValueError, RecursionError):
                continue
            if not isinstance(report, dict) or report.get("run_id") != run_id:
                continue
            version = MANUAL_REPORT_VERSION if report.get("mode") == MANUAL_MODE else REPORT_VERSION
            if report.get("version") == version:
                return report
        return None
