from __future__ import annotations

from pathlib import Path

from dataset_manager.application.model_testing.evaluation import compare_documents


def document(*boxes):
    return {
        "shapes": [
            {"label": label, "shape_type": "rectangle", "points": [[x1, y1], [x2, y2]]}
            for label, x1, y1, x2, y2 in boxes
        ]
    }


def test_one_to_one_matching_prevents_duplicate_true_positives():
    truth = document(("defect", 0, 0, 10, 10))
    prediction = document(("defect", 0, 0, 10, 10), ("defect", 0, 0, 10, 10))
    assert compare_documents(prediction, truth, Path("image.jpg")) == (1, 1, 0)


def test_wrong_class_and_empty_predictions_are_counted():
    truth = document(("scratch", 0, 0, 10, 10))
    prediction = document(("hole", 0, 0, 10, 10))
    assert compare_documents(prediction, truth, Path("image.jpg")) == (0, 1, 1)
    assert compare_documents(document(), truth, Path("image.jpg")) == (0, 0, 1)


def test_match_iou_threshold_is_applied():
    truth = document(("defect", 0, 0, 10, 10))
    prediction = document(("defect", 5, 0, 15, 10))
    assert compare_documents(prediction, truth, Path("image.jpg"), 0.5) == (0, 1, 1)
    assert compare_documents(prediction, truth, Path("image.jpg"), 0.3) == (1, 0, 0)
