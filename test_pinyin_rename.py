from pathlib import Path

from pcb_evaluation.dataset_catalog import Dataset, scan_labelme
from pcb_evaluation.file_io import read_json, write_json
from pcb_evaluation.pinyin_rename import apply_pinyin_rename, prepare_pinyin_rename


def test_pinyin_preview_and_apply_keep_the_labelme_pair_together(tmp_path):
    root = tmp_path / "dataset"
    images = root / "images"
    labels = root / "labels"
    images.mkdir(parents=True)
    image = images / "孔环1.jpg"
    unpaired = images / "线距2.jpg"
    duplicate_image = images / "重复标注.jpg"
    for path in (image, unpaired, duplicate_image, images / "kong_huan1.jpg"):
        path.write_bytes(b"image")
    annotation = labels / "原标注.json"
    document = {"imagePath": "../images/孔环1.jpg", "shapes": [{"label": "缺陷"}], "imageData": None}
    write_json(annotation, document)
    duplicates = [labels / "甲.json", labels / "乙.json"]
    for path in duplicates:
        write_json(path, {"imagePath": "../images/重复标注.jpg", "shapes": []})
    write_json(labels / "unmatched.json", {"imagePath": "../images/kong_huan1_2.jpg", "shapes": []})
    dataset = Dataset.from_paths(root, images="images", annotations="labels")

    preview = prepare_pinyin_rename(dataset, "images/孔环1.jpg")
    only, = preview.rows(False, {})
    assert only.image == images / "kong_huan1_3.jpg"
    assert only.annotation == labels / "kong_huan1_3.json"
    assert only.image_path == "../images/kong_huan1_3.jpg"
    edited, = preview.rows(False, {image: "ring_1"})
    assert edited.image == images / "ring_1.jpg"
    assert edited.annotation == labels / "ring_1.json"
    assert image.exists() and read_json(annotation) == document
    assert not only.image.exists() and not only.annotation.exists()

    results, log, log_error = apply_pinyin_rename(dataset, preview.rows(True, {}), tmp_path / "logs")
    assert not log_error
    by_image = {row.source.image: row for row in results}
    assert by_image[image] == only
    assert only.image.read_bytes() == b"image"
    assert read_json(only.annotation) == {**document, "imagePath": "../images/kong_huan1_3.jpg"}
    assert not image.exists() and not annotation.exists()
    assert by_image[unpaired].image == images / "xian_ju2.jpg"
    assert by_image[unpaired].annotation is None
    assert "重复标注" in by_image[duplicate_image].reason
    assert all(path.exists() and str(path) in by_image[duplicate_image].reason for path in duplicates)
    assert duplicate_image.exists()
    renamed = next(sample for sample in scan_labelme(dataset).samples if sample.image == "images/kong_huan1_3.jpg")
    assert renamed.annotation == "labels/kong_huan1_3.json" and not renamed.ambiguous
    assert [item["status"] for item in read_json(log)["items"]].count("renamed") == 2


def test_pinyin_apply_skips_changes_after_preview_and_rolls_back_on_failure(tmp_path, monkeypatch):
    dataset = Dataset.from_paths(tmp_path)
    stems = ("图片", "缺陷", "标注")
    for stem in stems:
        (tmp_path / f"{stem}.jpg").write_bytes(b"original")
        write_json(tmp_path / f"{stem}.json", {"imagePath": f"{stem}.jpg", "shapes": []})
    preview = prepare_pinyin_rename(dataset, None)
    rows = {row.source.image.stem: row for row in preview.rows(True, {})}
    occupied = rows["图片"].image
    occupied.write_bytes(b"existing")
    write_json(tmp_path / "late.json", {"imagePath": "缺陷.jpg", "shapes": []})
    original_unlink = Path.unlink

    def fail_for_old_annotation(path, *args, **kwargs):
        if path == rows["标注"].source.annotation:
            raise PermissionError("标注文件被占用")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_for_old_annotation)
    results, _, _ = apply_pinyin_rename(dataset, list(rows.values()), None)
    reasons = {row.source.image.stem: row.reason for row in results}
    assert "目标名称" in reasons["图片"]
    assert "重复标注" in reasons["缺陷"] and "late.json" in reasons["缺陷"]
    assert "标注文件被占用" in reasons["标注"]
    assert occupied.read_bytes() == b"existing"
    for stem in stems:
        original = rows[stem].source
        assert original.image.read_bytes() == b"original"
        assert read_json(original.annotation)["imagePath"] == original.image.name
        assert not rows[stem].annotation.exists()
    assert not rows["标注"].image.exists()
