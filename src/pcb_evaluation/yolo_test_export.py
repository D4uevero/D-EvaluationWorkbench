"""Export saved YOLO test evaluations as one filterable CSV table."""

from .file_io import read_json, write_csv


REPORT_COLUMNS = (
    ("created_at", "评估时间"), ("status", "评估状态"), ("data", "测试集 YAML"),
    ("images", "测试图目录"), ("total", "测试图数"), ("ok", "OK 图数"),
    ("missing_labels", "无标签文件图数"), ("ultralytics", "Ultralytics 版本"),
)
SETTING_COLUMNS = (
    ("imgsz", "输入尺寸"), ("batch", "批大小"), ("device", "设备"), ("iou", "NMS IoU"),
    ("ok_conf", "评估置信度"), ("match_iou", "匹配 IoU"), ("map_conf", "原生指标置信度"),
)
DETECTION_COUNTS = (("tp", "正确检出"), ("fp", "误检"), ("fn", "漏检"))
DETECTION_RATES = (("precision", "检测查准率"), ("recall", "检测检出率"), ("f1", "检测 F1"))
NATIVE_RATES = (("precision", "YOLO Precision"), ("recall", "YOLO Recall"),
                ("map50", "mAP50"), ("map", "mAP50-95"))
CSV_HEADER = (
    "评估记录", *(title for _, title in REPORT_COLUMNS + SETTING_COLUMNS),
    "权重路径", "权重 SHA256", "权重评估状态", "错误信息", "统计范围", "类别", "标注框数",
    *(title for _, title in DETECTION_COUNTS + DETECTION_RATES + NATIVE_RATES),
    "OK 图误报数", "OK 图误报率", "推理耗时（ms/图）",
)


def _percent(value):
    return None if value is None else f"{value:.6%}"


def _metrics(detection, native):
    return (
        *(detection.get(key) for key, _ in DETECTION_COUNTS),
        *(_percent(detection.get(key)) for key, _ in DETECTION_RATES),
        *(_percent(native.get(key)) for key, _ in NATIVE_RATES),
    )


def _evaluation_rows(directory):
    report = read_json(directory / "comparison.json")
    settings = report.get("settings", {})
    counts = report.get("counts", {})
    shared = (directory.name, *(report.get(key) for key, _ in REPORT_COLUMNS),
              *(settings.get(key) for key, _ in SETTING_COLUMNS))
    for result in report["results"] or [{}]:
        error = result.get("error")
        status = "未评估" if not result else "失败" if error is not None else "成功"
        weight = (*shared, result.get("weights"), result.get("weights_sha256"), status, error)
        detection = result.get("detection", {})
        yield (*weight, "总体", None, sum(counts.values()) if counts else None,
               *_metrics(detection.get("total", {}), result.get("metrics", {})),
               result.get("ok_false_alarm_count"), _percent(result.get("ok_false_alarm_rate")),
               result.get("inference_ms"))
        if status != "成功":
            continue
        detection_classes = dict(enumerate(detection.get("classes", ())))
        native_classes = result.get("classes", {})
        for index, name in enumerate(report["names"]):
            category = str(index)
            yield (*weight, "分类", name, counts.get(category, 0) if counts else None,
                   *_metrics(detection_classes.get(index, {}), native_classes.get(category, {})),
                   None, None, None)


def _spreadsheet_cell(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def export_yolo_test_csv(path, directories):
    rows = (tuple(_spreadsheet_cell(value) for value in row)
            for directory in directories for row in _evaluation_rows(directory))
    write_csv(path, CSV_HEADER, rows)
