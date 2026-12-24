from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from dataset_manager.infrastructure.storage.json_store import AtomicJsonStore


REVIEW_FILENAME = ".model_test_review.json"


@dataclass(frozen=True, slots=True)
class ReviewTotals:
    reviewed: int
    total: int
    predictions: int
    true_positives: int
    false_positives: int
    false_negatives: int

    @property
    def precision(self) -> float | None:
        denominator = self.true_positives + self.false_positives
        return self.true_positives / denominator if denominator else None

    @property
    def recall(self) -> float | None:
        denominator = self.true_positives + self.false_negatives
        return self.true_positives / denominator if denominator else None


def review_totals(items: list[dict]) -> ReviewTotals:
    reviewed = [item for item in items if item.get("reviewed") is True]
    predictions = sum(int(item["predictions"]) for item in reviewed)
    false_positives = sum(int(item["false_positives"]) for item in reviewed)
    false_negatives = sum(int(item["false_negatives"]) for item in reviewed)
    if any(int(item["false_positives"]) > int(item["predictions"]) for item in reviewed):
        raise ValueError("误检数不能超过该图的预测目标数")
    return ReviewTotals(
        len(reviewed), len(items), predictions, predictions - false_positives,
        false_positives, false_negatives,
    )


def save_review(path: Path, items: list[dict]) -> None:
    AtomicJsonStore().write(path, {"version": 1, "images": items})


def load_review(path: Path) -> list[dict]:
    import json

    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("version") != 1 or not isinstance(document.get("images"), list):
        raise ValueError("评判记录格式无效")
    items = document["images"]
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("image_path"), str):
            raise ValueError("评判记录格式无效")
        if not isinstance(item.get("visualization_path"), str):
            raise ValueError("评判记录格式无效")
        for key in ("predictions", "false_positives", "false_negatives"):
            if type(item.get(key)) is not int or item[key] < 0:
                raise ValueError("评判记录格式无效")
        if item["false_positives"] > item["predictions"]:
            raise ValueError("误检数不能超过该图的预测目标数")
        if type(item.get("reviewed")) is not bool:
            raise ValueError("评判记录格式无效")
    return items
