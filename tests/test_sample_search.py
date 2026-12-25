from pathlib import Path

import pytest

from pcb_evaluation import dataset_catalog, sample_search
from pcb_evaluation.file_io import read_json, write_json
from pcb_evaluation.sample_search import LABELME, YOLO, SearchRequest, export_samples, find_samples, recycle_samples


def create_pair(root, split, name):
    image = root / "images" / split / (name + ".png")
    label = root / "labels" / split / (name + ".txt")
    for path in (image, label):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
    return image, label


def test_yolo_search_pairs_each_split_and_exports_only_the_selection(tmp_path):
    root = tmp_path / "yolo"
    image, label = create_pair(root, "train", "lot-a/board")
    create_pair(root, "test", "lot-b/board")
    config = root / "data.yaml"
    config.write_text("train: images/train\ntest: images/test\nnames: [defect]\n", encoding="utf-8")

    result = find_samples(SearchRequest(str(config), "BOARD\nimages/train/lot-a/board.png\nmissing"))
    assert result.source.mode == YOLO
    assert result.missing == ("missing",)
    assert {match.split: match.annotation.path for match in result.matches} == {
        "train": label.relative_to(root),
        "test": Path("labels/test/lot-b/board.txt"),
    }
    selected = [match for match in result.matches if match.split == "train"]
    exported = export_samples(result, selected, tmp_path)
    assert exported.completed == 1
    assert (exported.output / image.relative_to(root)).is_file()
    assert (exported.output / label.relative_to(root)).is_file()
    assert not (exported.output / "images/test").exists()
    assert sample_search.load_yolo_config(exported.output / "data.yaml") == {
        "train": "images/train", "names": ["defect"],
    }


def test_enhancements_use_provenance_and_flag_filename_guesses(tmp_path):
    root = tmp_path / "yolo"
    original, _ = create_pair(root, "train", "lot/board")
    variant, _ = create_pair(root, "train", "renamed/derived")
    guessed, _ = create_pair(root, "train", "lot/board_a2")
    unrelated, _ = create_pair(root, "train", "lot/board_a3")
    write_json(root / "result_manifest.json", {"samples": [
        {"image": image.relative_to(root).as_posix(), "source_image": source, "operations": operations}
        for image, source, operations in (
            (original, "lot/board.png", []),
            (variant, "lot/board.png", ["flip"]),
            (unrelated, "different.png", ["flip"]),
        )
    ]})
    exact = find_samples(SearchRequest(str(root), "board"))
    assert [item.path for item in exact.matches] == [original.relative_to(root)]
    related = find_samples(SearchRequest(str(root), "board", include_augmented=True))
    assert {item.path: item.relation for item in related.matches} == {
        original.relative_to(root): "",
        variant.relative_to(root): "同源增强",
        guessed.relative_to(root): "疑似增强",
    }


def test_labelme_exports_copies_and_revalidates_before_recycling(tmp_path, monkeypatch):
    root = tmp_path / "labelme"
    folder = root / "lot"
    folder.mkdir(parents=True)
    image = folder / "board.png"
    image.write_bytes(b"image")
    annotation = folder / "board.json"
    write_json(annotation, {"imagePath": str(image), "shapes": []})
    (folder / "invalid.png").write_bytes(b"image")
    write_json(folder / "invalid.json", {"imagePath": "missing.png", "shapes": []})
    result = find_samples(SearchRequest(str(root), "board.json\ninvalid.png"))
    assert result.source.mode == LABELME
    valid, invalid = result.matches
    assert valid.annotation.path == Path("lot/board.json")
    assert invalid.issue

    exported = export_samples(result, result.matches, tmp_path)
    assert exported.completed == 1
    assert len(exported.issues) == 1
    assert read_json(exported.output / "lot" / "board.json")["imagePath"] == image.name
    assert read_json(annotation)["imagePath"] == str(image)

    moved = []
    monkeypatch.setattr(sample_search, "recycle_file", moved.append)
    write_json(annotation, {"imagePath": image.name, "shapes": []})
    stale = recycle_samples(result, (valid,))
    assert stale.completed == 0
    assert len(stale.issues) == 1
    assert not moved

    fresh = find_samples(result.request)
    recycled = recycle_samples(fresh, fresh.matches)
    assert recycled.completed == 1
    assert len(recycled.issues) == 1
    assert moved == [image, annotation]


def test_yolo_config_rejects_overlapping_split_directories(tmp_path):
    create_pair(tmp_path, "train", "lot/board")
    config = tmp_path / "data.yaml"
    config.write_text("train: images/train\nval: images/train/lot\n", encoding="utf-8")
    with pytest.raises(ValueError, match="独立"):
        find_samples(SearchRequest(str(config), "board"))


def test_manual_mode_and_yaml_dataset_path(tmp_path):
    root = tmp_path / "yolo"
    image, _ = create_pair(root, "train", "board")
    write_json(image.with_suffix(".json"), {"imagePath": image.name, "shapes": []})
    labelme = find_samples(SearchRequest(str(root), "board", mode=LABELME))
    assert labelme.source.mode == LABELME
    assert labelme.matches[0].annotation.path == Path("images/train/board.json")

    config = tmp_path / "config.yaml"
    config.write_text("path: yolo\ntrain: images/train\nnames: [defect]\n", encoding="utf-8")
    yolo = find_samples(SearchRequest(str(config), "board", mode=YOLO))
    assert yolo.source.root == root
    assert yolo.matches[0].annotation.path == Path("labels/train/board.txt")


def test_search_reads_matching_sidecar_only_but_rechecks_duplicate_before_recycling(tmp_path, monkeypatch):
    (tmp_path / "board.png").touch()
    (tmp_path / "unrelated.png").touch()
    write_json(tmp_path / "board.json", {"imagePath": "board.png", "shapes": []})
    write_json(tmp_path / "duplicate.json", {"imagePath": "board.png", "shapes": []})
    write_json(tmp_path / "unrelated.json", {"imagePath": "unrelated.png", "shapes": []})
    read = []
    read_json_original = dataset_catalog.read_json
    scan_labelme_original = sample_search.scan_labelme

    def track(path):
        if path.is_file():
            read.append(path.name)
        return read_json_original(path)

    def check_members(*args, members, **kwargs):
        if members is not None:
            assert [path.name for path in members.images] == ["board.png"]
        return scan_labelme_original(*args, members=members, **kwargs)

    monkeypatch.setattr(dataset_catalog, "read_json", track)
    monkeypatch.setattr(sample_search, "scan_labelme", check_members)
    result = find_samples(SearchRequest(str(tmp_path), "board.png"))
    assert read == ["board.json"]
    assert result.matches[0].annotation.path == Path("board.json")

    moved = []
    monkeypatch.setattr(sample_search, "recycle_file", moved.append)
    recycled = recycle_samples(result, result.matches)
    assert not moved
    assert len(recycled.issues) == 1


def test_search_preserves_imagepath_fallback_for_differently_named_label(tmp_path):
    (tmp_path / "board.png").touch()
    write_json(tmp_path / "inspection.json", {"imagePath": "board.png", "shapes": []})
    for query in ("board.png", "inspection.json"):
        result = find_samples(SearchRequest(str(tmp_path), query))
        assert result.matches[0].image.path == Path("board.png")
        assert result.matches[0].annotation.path == Path("inspection.json")


def test_batch_search_accepts_pasted_paths_and_recovers_a_joined_drop(tmp_path):
    for name in ("board 1", "板 2", "board_3", "board_4"):
        (tmp_path / f"{name}.png").touch()
        write_json(tmp_path / f"{name}.json", {"shapes": []})
    text = (
        '"D:\\external set\\board 1.png"\n'
        'board_3file:///D:/other/%E6%9D%BF%202.png\n'
        '"FILE:///D:/other/board_4.png"\n'
        'bad:name\n'
        'missing\n'
        'BOARD_3\n'
    )
    result = find_samples(SearchRequest(str(tmp_path), text))
    assert {item.path.name for item in result.matches} == {
        "board 1.png", "板 2.png", "board_3.png", "board_4.png",
    }
    assert result.missing == ("missing",)
    assert result.rejected == ("bad:name",)


def test_labelme_related_search_only_reads_named_and_manifest_linked_sidecars(tmp_path, monkeypatch):
    for name in ("board", "derived", "board_a1", "other"):
        (tmp_path / f"{name}.png").touch()
        write_json(tmp_path / f"{name}.json", {"imagePath": f"{name}.png", "shapes": []})
    # An older manifest does not include the filename of this renamed annotation.
    (tmp_path / "board.json").rename(tmp_path / "inspection.json")
    write_json(tmp_path / "result_manifest.json", {"samples": [
        {"image": "board.png", "source_image": "board.png", "operations": []},
        {"image": "derived.png", "source_image": "board.png", "operations": ["flip"]},
    ]})

    opened = set()
    read_json_original = dataset_catalog.read_json

    def track(path):
        opened.add(path.name)
        return read_json_original(path)

    monkeypatch.setattr(dataset_catalog, "read_json", track)
    result = find_samples(SearchRequest(str(tmp_path), "inspection.json", include_augmented=True))
    assert {item.path.name: item.relation for item in result.matches} == {
        "board.png": "",
        "derived.png": "同源增强",
    }
    assert opened == {"inspection.json", "derived.json"}
