from threading import Event

from PIL import Image
import pytest

from pcb_evaluation.file_io import file_version, read_json, write_json
from pcb_evaluation.store import Runs


@pytest.fixture
def qt_app(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    settings = QSettings(str(tmp_path / "preferences.ini"), QSettings.Format.IniFormat)
    from pcb_evaluation import (
        manual_confirmation_page, ok_crop_page, ok_samples_page, ok_split_page,
        supplemental_data_page, training_split_page, workbench_widgets,
    )
    for page in (manual_confirmation_page, ok_crop_page, ok_samples_page, ok_split_page,
                 supplemental_data_page, training_split_page, workbench_widgets):
        monkeypatch.setattr(page, "QSettings", lambda *_: settings)
    return QApplication.instance() or QApplication([])


def wait_for_candidate_preview(review, qt_app):
    from time import monotonic, sleep

    deadline = monotonic() + 5
    while review.pending_preview is not None and monotonic() < deadline:
        qt_app.processEvents()
        sleep(0.01)
    assert review.pending_preview is None


def test_ok_distribution_summarizes_yolo_directories_and_configured_virtual_sources(tmp_path, qt_app):
    from pcb_evaluation.desktop import EvaluationWindow

    dataset = tmp_path / "dataset"
    for relative in ("train/board_r1c2.jpg", "train/board_r1c2_a2_2.jpg", "train/defect.jpg", "val/board.jpg",
                     "virtual/train/ok_a1.jpg", "virtual/train/defect.jpg"):
        image = dataset / "images" / relative
        image.parent.mkdir(parents=True, exist_ok=True)
        image.touch()
    for relative, content in (("train/board_r1c2_a2_2.txt", " \n"), ("train/defect.txt", "0 0.5 0.5 0.1 0.1\n"),
                              ("train/board_r1c2.json", '{"shapes":[{"label":"ignored"}]}'),
                              ("virtual/train/defect.txt", "0 0.5 0.5 0.1 0.1\n")):
        annotation = dataset / "labels" / relative
        annotation.parent.mkdir(parents=True, exist_ok=True)
        annotation.write_text(content, encoding="utf-8-sig")
    config = dataset / "data.yaml"
    config.write_text("train: [images/train, images/virtual/train]\nval: images/val\n", encoding="utf-8")

    window = EvaluationWindow(Runs(tmp_path / "runs"))
    try:
        page = window.ok_distribution_page
        window.navigation.button(window.supplemental_index).click()
        tab = window.ok_tabs.indexOf(page.summary.parentWidget())
        assert window.ok_tabs.tabText(tab) == "OK 分布"
        window.ok_tabs.setCurrentIndex(tab)

        def run_stats(source):
            page.source.input.setText(str(source))
            page.start_button.click()
            page.job.pending.result(timeout=10)
            page.job.poll()
            return [[page.summary.item(row, col).text() for col in range(page.summary.columnCount())]
                    for row in range(page.summary.rowCount())]

        assert run_stats(dataset) == [
            ["训练集", "3", "2", "66.67%", "1", "1", "1", "1", "0"],
            ["验证集", "1", "1", "100.00%", "1", "0", "1", "0", "0"],
            ["合计", "4", "3", "75.00%", "2", "1", "2", "1", "0"],
        ]
        assert run_stats(config) == [
            ["训练集", "5", "3", "60.00%", "1", "2", "2", "1", "0"],
            ["验证集", "1", "1", "100.00%", "1", "0", "1", "0", "0"],
            ["合计", "6", "4", "66.67%", "2", "2", "3", "1", "0"],
        ]
    finally:
        window.close()


def test_auxiliary_sample_search_exports_and_confirms_recycling(tmp_path, qt_app, monkeypatch):
    from PySide6.QtWidgets import QFileDialog, QMessageBox

    from pcb_evaluation import sample_search
    from pcb_evaluation.desktop import EvaluationWindow

    source = tmp_path / "labelme"
    source.mkdir()
    image = source / "board.png"
    annotation = source / "board.json"
    Image.new("RGB", (12, 8)).save(image)
    write_json(annotation, {"imagePath": image.name, "shapes": []})
    recycled = tmp_path / "recycled"
    recycled.mkdir()
    monkeypatch.setattr(sample_search, "recycle_file", lambda path: path.rename(recycled / path.name))
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: str(tmp_path))
    answers = iter((QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes))
    monkeypatch.setattr(QMessageBox, "exec", lambda dialog: next(answers))

    def wait_for_task(page):
        while page.job.pending is not None:
            page.job.pending.result(timeout=5)
            page.job.poll()

    window = EvaluationWindow(Runs(tmp_path / "runs"))
    try:
        window.navigation.button(window.auxiliary_index).click()
        assert window.stack.currentIndex() == window.auxiliary_index
        assert window.auxiliary_tabs.tabText(0) == "样本查找"
        page = window.sample_search_page
        assert not page.augment.isChecked()
        page.source.input.setText(str(source))
        page.names.setPlainText("board.png\nnot-found")
        page.search_button.click()
        wait_for_task(page)
        assert page.results.rowCount() == 1
        assert "图片与 JSON 同目录" in page.job.status.text()
        if page.preview_future is not None:
            page.preview_future.result(timeout=5)
            page.finish_preview()
        assert not page.preview.image.isNull()
        assert '"imagePath": "board.png"' in page.annotation_text.toPlainText()

        page.select_all.click()
        page.export_button.click()
        wait_for_task(page)
        output, = tmp_path.glob("样本查找-*")
        assert (output / image.name).exists()
        assert (output / annotation.name).exists()
        page.recycle_button.click()
        assert image.exists() and annotation.exists()
        page.recycle_button.click()
        wait_for_task(page)
        assert (recycled / image.name).exists()
        assert (recycled / annotation.name).exists()
        assert page.results.rowCount() == 0
    finally:
        window.close()


def test_auxiliary_sample_preview_switches_yolo_annotation_with_image(tmp_path, qt_app):
    from PySide6.QtCore import Qt

    from pcb_evaluation.desktop import EvaluationWindow

    images = tmp_path / "images" / "train"
    labels = tmp_path / "labels" / "train"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    for file, text in (("a", "0 0.5 0.5 0.4 0.2"), ("b", "1 0.2 0.2 0.1 0.1")):
        Image.new("RGB", (10, 8)).save(images / f"{file}.png")
        (labels / f"{file}.txt").write_text(text, encoding="utf-8")

    window = EvaluationWindow(Runs(tmp_path / "runs"))
    try:
        page = window.sample_search_page
        window.navigation.button(window.auxiliary_index).click()
        page.source.input.setText(str(tmp_path))
        page.names.setPlainText("a\nb")
        page.search_button.click()
        page.job.pending.result(timeout=5)
        page.job.poll()
        if page.preview_future is not None:
            page.preview_future.result(timeout=5)
            page.finish_preview()
        assert page.annotation_text.toPlainText() == "0 0.5 0.5 0.4 0.2"
        assert not page.selection()
        page.results.item(0, 0).setCheckState(Qt.CheckState.Checked)
        assert page.select_all.checkState() == Qt.CheckState.PartiallyChecked
        page.results.setCurrentCell(1, 2)
        if page.preview_future is not None:
            page.preview_future.result(timeout=5)
            page.finish_preview()
        assert page.annotation_text.toPlainText() == "1 0.2 0.2 0.1 0.1"
        assert not page.preview.image.isNull()
        assert [sample.path.name for sample in page.selection()] == ["a.png"]
        page.select_all.click()
        assert page.select_all.checkState() == Qt.CheckState.Checked
        assert [sample.path.name for sample in page.selection()] == ["a.png", "b.png"]
        page.select_all.click()
        assert page.select_all.checkState() == Qt.CheckState.Unchecked
        assert not page.selection()
    finally:
        window.close()


def test_auxiliary_sample_drop_appends_multiple_names_and_queries(tmp_path, qt_app):
    from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl
    from PySide6.QtGui import QDragEnterEvent, QDropEvent
    from PySide6.QtWidgets import QApplication

    from pcb_evaluation.desktop import EvaluationWindow

    source = tmp_path / "labelme"
    source.mkdir()
    for name in ("board 1", "板 2", "board_3"):
        Image.new("RGB", (12, 8)).save(source / f"{name}.png")
        write_json(source / f"{name}.json", {"shapes": []})
    elsewhere = tmp_path / "drag-source"
    elsewhere.mkdir()
    for name in ("板 2.png", "board_3.png", "ignore.pdf"):
        (elsewhere / name).touch()

    window = EvaluationWindow(Runs(tmp_path / "runs"))
    try:
        window.navigation.button(window.auxiliary_index).click()
        page = window.sample_search_page
        page.source.input.setText(str(source))
        page.names.setPlainText("board 1.png")
        cursor = page.names.textCursor()
        cursor.setPosition(3)
        page.names.setTextCursor(cursor)
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(elsewhere / name))
                      for name in ("板 2.png", "board_3.png", "板 2.png", "ignore.pdf")])
        actions = Qt.DropAction.CopyAction | Qt.DropAction.MoveAction
        point = QPoint(16, 8)
        enter = QDragEnterEvent(point, actions, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(page.names.viewport(), enter)
        assert enter.isAccepted()
        drop = QDropEvent(QPointF(point), actions, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(page.names.viewport(), drop)
        assert drop.isAccepted()
        assert drop.dropAction() == Qt.DropAction.CopyAction
        assert page.names.toPlainText().splitlines() == ["board 1.png", "板 2.png", "board_3.png"]
        assert page.job.pending is not None
        page.job.pending.result(timeout=5)
        page.job.poll()
        assert page.results.rowCount() == 3
        assert all((elsewhere / name).is_file() for name in ("板 2.png", "board_3.png"))
        if page.preview_future is not None:
            page.preview_future.result(timeout=5)
            page.finish_preview()
        page.names.clear()
        page.names.insertFromMimeData(mime)
        assert page.names.toPlainText().splitlines() == ["板 2.png", "board_3.png"]
        assert page.job.pending is None
    finally:
        window.close()


def test_auxiliary_sample_search_removes_query_lines_and_clears_results(tmp_path, qt_app):
    from PySide6.QtGui import QTextCursor

    from pcb_evaluation.desktop import EvaluationWindow

    source = tmp_path / "labelme"
    source.mkdir()
    names = ("a.png", "b.png", "c.png", "d.png")
    for name in names:
        Image.new("RGB", (5, 5)).save(source / name)

    def finish_search(page):
        page.job.pending.result(timeout=5)
        page.job.poll()
        if page.preview_future is not None:
            page.preview_future.result(timeout=5)
            page.finish_preview()

    window = EvaluationWindow(Runs(tmp_path / "runs"))
    try:
        window.navigation.button(window.auxiliary_index).click()
        page = window.sample_search_page
        page.source.input.setText(str(source))
        page.names.setPlainText("\n".join(names))
        page.search_button.click()
        finish_search(page)
        assert len(page.result.matches) == 4

        cursor = page.names.textCursor()
        cursor.setPosition(len("a.png\n"))
        cursor.setPosition(len("a.png\nb.png\nc.png\n"), QTextCursor.MoveMode.KeepAnchor)
        page.names.setTextCursor(cursor)
        page.remove_names_button.click()
        finish_search(page)
        assert page.names.toPlainText() == "a.png\nd.png"
        assert [sample.path.name for sample in page.result.matches] == ["a.png", "d.png"]

        page.names.moveCursor(QTextCursor.MoveOperation.End)
        page.remove_names_button.click()
        finish_search(page)
        assert page.names.toPlainText() == "a.png"
        assert page.results.rowCount() == 1
        page.select_all.click()
        assert page.selection()

        page.clear_names_button.click()
        assert page.names.toPlainText() == ""
        assert page.result is None
        assert page.results.rowCount() == 0
        assert not page.selection()
        assert page.source.input.text() == str(source)
        assert all((source / name).is_file() for name in names)
    finally:
        window.close()


def test_auxiliary_sample_cursor_and_remove_work_during_search(tmp_path, qt_app, monkeypatch):
    from concurrent.futures import CancelledError

    from PySide6.QtCore import Qt
    from PySide6.QtGui import QTextCursor
    from PySide6.QtTest import QTest

    from pcb_evaluation import sample_search_page
    from pcb_evaluation.desktop import EvaluationWindow

    names = ("a.png", "b.png", "c.png")
    for name in names:
        Image.new("RGB", (5, 5)).save(tmp_path / name)
    initial = "\n".join(names)
    release = Event()
    original_find = sample_search_page.find_samples

    def slow_first_search(request, cancel=None, *, progress=None, workers):
        if request.names == initial:
            assert release.wait(5)
        return original_find(request, cancel, progress=progress, workers=workers)

    monkeypatch.setattr(sample_search_page, "find_samples", slow_first_search)
    window = EvaluationWindow(Runs(tmp_path / "runs"))
    page = window.sample_search_page
    try:
        window.navigation.button(window.auxiliary_index).click()
        window.show()
        qt_app.processEvents()
        page.source.input.setText(str(tmp_path))
        page.names.setPlainText(initial)
        page.names.moveCursor(QTextCursor.MoveOperation.End)
        page.search_button.click()
        assert page.job.pending is not None
        assert page.names.isEnabled()

        first = QTextCursor(page.names.document().firstBlock())
        QTest.mouseClick(page.names.viewport(), Qt.MouseButton.LeftButton, pos=page.names.cursorRect(first).center())
        assert page.names.textCursor().blockNumber() == 0
        QTest.keyClick(page.names, Qt.Key.Key_Down)
        assert page.names.textCursor().blockNumber() == 1
        assert not page.job.cancel.is_set()
        QTest.mouseClick(page.remove_names_button, Qt.MouseButton.LeftButton)
        assert page.names.toPlainText() == "a.png\nc.png"
        assert page.job.cancel.is_set()
        release.set()

        while page.job.pending is not None:
            try:
                page.job.pending.result(timeout=5)
            except CancelledError:
                pass
            page.job.poll()
        assert [sample.path.name for sample in page.result.matches] == ["a.png", "c.png"]
        assert page.names.hasFocus()
        if page.preview_future is not None:
            page.preview_future.result(timeout=5)
            page.finish_preview()
    finally:
        release.set()
        window.close()


def test_catalog_manually_selects_a_registered_project_dataset(tmp_path, qt_app, monkeypatch):
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QMessageBox, QPushButton

    from dataset_manager.domain.models.project import Dataset, Project, TaskType
    from dataset_manager.infrastructure.storage.project_repository import JsonProjectRepository
    from pcb_evaluation.desktop import EvaluationWindow

    runtime = tmp_path / "runtime"
    monkeypatch.setenv("DATASET_MANAGER_HOME", str(runtime))
    folder = tmp_path / "data"
    (folder / "images").mkdir(parents=True)
    (folder / "labels").mkdir()
    Image.new("RGB", (20, 10)).save(folder / "images" / "board.png")
    write_json(folder / "labels" / "board.json", {"shapes": []})
    project = Project.create("项目甲")
    project.datasets.append(Dataset.create("相机 A", str(folder), "images", "labels", TaskType.OBJECT_DETECTION))
    JsonProjectRepository(runtime / "Projects").save(project)

    window = EvaluationWindow(Runs(runtime / "runs"))
    try:
        page = window.catalog_page
        buttons = {item.text() for item in page.panel.findChildren(QPushButton)}
        assert "导入数据" in buttons and "从项目导入…" not in buttons
        tree = window.project_page.tree
        project_item = tree.topLevelItem(0)
        tree.setCurrentItem(project_item.child(0))
        assert page.picker.currentData() is None
        window.management_tabs.setCurrentIndex(window.catalog_tab)
        assert page.picker.count() == 1
        page.picker.setCurrentIndex(0)
        page.picker.activated.emit(0)
        for _ in range(100):
            if page.job.pending is None:
                break
            QTest.qWait(20)
        assert page.job.pending is None
        assert page.current.image == "images/board.png"
        assert page.current.annotation == "labels/board.json"
        page.category.setCurrentIndex(page.category.findText("异常项图片"))
        assert page.current.image == "images/board.png"

        Image.new("RGB", (20, 10)).save(folder / "images" / "new.png")
        write_json(folder / "labels" / "new.json", {"shapes": []})
        window.management_tabs.setCurrentIndex(window.projects_tab)
        projects = window.project_page
        assert projects.tree.currentItem().text(0) == "相机 A"
        projects.refresh_button.click()
        projects.job.pending.result(timeout=15)
        projects.job.poll()
        assert "2 张图片" in projects.detail_context.text()
        assert len(page.scan.samples) == 2

        buttons = QMessageBox.StandardButton
        monkeypatch.setattr(QMessageBox, "question", lambda *_args: buttons.No)
        projects.remove_button.click()
        assert projects.tree.currentItem().text(0) == "相机 A"
        monkeypatch.setattr(QMessageBox, "question", lambda *_args: buttons.Yes)
        projects.remove_button.click()
        assert not JsonProjectRepository(runtime / "Projects").get(project.id).datasets
        assert page.picker.count() == 0 and page.scan is None
        assert projects.tree.currentItem().text(0) == project.name
        assert (folder / "images" / "board.png").is_file()
        assert (folder / "labels" / "board.json").is_file()
    finally:
        window.close()


def test_project_selection_preserves_explicit_page_choices_and_ignores_legacy_default(tmp_path, qt_app, monkeypatch):
    from dataclasses import asdict

    from dataset_manager.domain.models.project import Dataset as ProjectDataset
    from dataset_manager.domain.models.project import Project, TaskType
    from dataset_manager.infrastructure.storage.project_repository import JsonProjectRepository
    from pcb_evaluation.dataset_catalog import Dataset
    from pcb_evaluation.desktop import EvaluationWindow

    runtime = tmp_path / "runtime"
    monkeypatch.setenv("DATASET_MANAGER_HOME", str(runtime))
    first, second, local = [Dataset.from_paths(tmp_path / name, images="images", annotations="labels")
                            for name in ("first", "second", "local")]
    for dataset in (first, second, local):
        (tmp_path / dataset.name / "images").mkdir(parents=True)
        (tmp_path / dataset.name / "labels").mkdir()
    project = Project.create("PCB 项目")
    for dataset in (first, second):
        project.datasets.append(ProjectDataset.create(dataset.name, dataset.root, dataset.images, dataset.annotations,
                                                      TaskType.OBJECT_DETECTION))
    JsonProjectRepository(runtime / "Projects").save(project)
    write_json(runtime / "datasets.json", {"version": 1, "datasets": [asdict(first)], "default_dataset": list(first.key)})

    window = EvaluationWindow(Runs(runtime / "runs"))
    try:
        window.catalog.add(local)
        assert window.management_tabs.currentIndex() == window.projects_tab == 0
        assert [window.management_tabs.tabText(index) for index in range(3)] == ["项目与数据集", "图片与标注", "模型预标注"]
        tree = window.project_page.tree
        project_item = tree.topLevelItem(0)
        assert project_item.text(0) == project.name

        tree.setCurrentItem(project_item.child(0))
        assert window.project_page.detail_name.text() == first.name
        paths = window.project_page.detail_paths.toPlainText().splitlines()
        assert str(tmp_path / "first" / "images") in paths
        assert str(tmp_path / "first" / "labels") in paths
        shared = (window.catalog_page.picker, window.preannotation_page.dataset, window.preprocessing_page.dataset,
                  window.dataset_stats_page.dataset_picker, window.training_split_page.dataset_picker,
                  window.inference_datasets, window.annotation_datasets, window.tile_datasets, window.ok_dataset_picker)
        assert all(picker.selected_dataset() is None and picker.count() == 3 for picker in shared)
        assert not window.source.input.text()
        assert not window.ok_samples_page.labels.input.text()
        assert window.format_export_page.classification.selected_dataset() is None

        window.training_split_page.dataset_picker.select(first)
        window.preprocessing_page.dataset.select(local)
        tree.setCurrentItem(project_item.child(1))
        assert window.preprocessing_page.dataset.selected_dataset() == local
        assert window.training_split_page.dataset_picker.selected_dataset() == first
        picker = window.catalog_page.picker
        assert first in [picker.itemData(index) for index in range(picker.count())]
    finally:
        window.close()

    reopened = EvaluationWindow(Runs(runtime / "runs"))
    try:
        assert reopened.project_page.tree.currentItem().text(0) == project.name
        assert reopened.training_split_page.dataset_picker.count() == 3
        assert reopened.training_split_page.dataset_picker.selected_dataset() is None
    finally:
        reopened.close()


def test_project_page_registers_a_dataset_without_duplicating_either_catalog(tmp_path, qt_app, monkeypatch):
    from PySide6.QtWidgets import QInputDialog

    from dataset_manager.infrastructure.storage.project_repository import JsonProjectRepository
    from pcb_evaluation.dataset_catalog import Dataset
    from pcb_evaluation.desktop import EvaluationWindow

    runtime = tmp_path / "runtime"
    monkeypatch.setenv("DATASET_MANAGER_HOME", str(runtime))
    monkeypatch.setattr(QInputDialog, "getText", lambda *_: ("新项目", True))
    root = tmp_path / "boards"
    root.mkdir()
    dataset = Dataset.from_paths(root)

    window = EvaluationWindow(Runs(runtime / "runs"))
    try:
        window.management_tabs.setCurrentIndex(window.projects_tab)
        page = window.project_page
        page.create_project()
        monkeypatch.setattr(page, "choose_member", lambda: dataset)
        page.add_button.click()
        page.add_button.click()
        assert list(window.catalog.entries.values()) == [dataset]
        assert not window.catalog.catalog.entries
        assert window.preprocessing_page.dataset.selected_dataset() is None
        projects = JsonProjectRepository(runtime / "Projects").list()
        assert len(projects) == 1
        assert projects[0].name == "新项目"
        assert [member.root_path for member in projects[0].datasets] == [str(root)]
    finally:
        window.close()


def test_switching_sources_clears_old_statistics_and_keeps_the_split_manifest(tmp_path, qt_app, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from pcb_evaluation.dataset_catalog import Dataset
    from pcb_evaluation.dataset_stats import scan_dataset
    from pcb_evaluation.desktop import EvaluationWindow
    from pcb_evaluation.training_split import generate_manifest

    first, second = [Dataset.from_paths(tmp_path / name) for name in ("first", "second")]
    root = tmp_path / "first"
    root.mkdir()
    Image.new("RGB", (16, 16)).save(root / "board.png")
    write_json(root / "board.json", {"shapes": []})
    window = EvaluationWindow(Runs(tmp_path / "runs"))
    split = window.training_split_page
    try:
        window.catalog.add(first, second)
        stats = window.dataset_stats_page
        stats.dataset_picker.select(first)
        stats.display_report(scan_dataset(first), source=first)
        assert stats.excel_button.isEnabled()
        stats.dataset_picker.select(second)
        assert stats.report is None
        assert not stats.excel_button.isEnabled() and "待扫描" in stats.status.text()

        split.dataset_picker.select(first)
        split.display(*generate_manifest(first), scan_source=first)
        split.dirty = True
        split.dataset_picker.select(second)
        assert split.dirty and split.export_plan().source == root
        assert "当前清单来源" in split.manifest_source.text() and str(root) in split.manifest_source.text()
        assert "与当前清单不同" in split.manifest_source.text()

        export = window.format_export_page
        export.select_yolo()
        assert str(root) in export.plan_source.text()
        prompts = []

        def decline(_parent, _title, message, *_buttons):
            prompts.append(message)
            return QMessageBox.StandardButton.No

        monkeypatch.setattr(QMessageBox, "question", decline)
        export.start()
        assert prompts and str(root) in prompts[0]
        assert export.job.pending is None
    finally:
        split.dirty = False
        window.close()


def test_startup_skips_bad_manifests_and_loads_both_review_pages(tmp_path, qt_app):
    from pcb_evaluation.desktop import EvaluationWindow

    store = Runs(tmp_path / "runs")
    run_id = "000000000001"
    production_id = "000000000002"
    source = tmp_path / "images"
    source.mkdir()
    image = source / "a.png"
    Image.new("RGB", (8, 8)).save(image)
    record = {"image": image.name, "state": "ok", "boxes": 0, "size": [8, 8], "version": file_version(image)}
    run = {"id": run_id, "source": str(source), "created_at": "2026-12-01", "status": "completed",
           "weights": "detector.pt", "images": [record]}
    write_json(store.directory(run_id) / "manifest.json", run)
    corrupt = store.directory("000000000003") / "manifest.json"
    corrupt.parent.mkdir()
    corrupt.write_text("{", encoding="utf-8")
    wrong_shape = store.directory("000000000004") / "manifest.json"
    write_json(wrong_shape, {**run, "id": wrong_shape.parent.name, "images": None})
    production = tmp_path / "production-runs"
    write_json(production / production_id / "manifest.json", {
        "id": production_id, "source": str(source), "created_at": run["created_at"], "status": "completed",
        "total": 1, "anomalies": [], "images": [{**record, "decision": "OK", "production_boxes": []}],
    })
    corrupt_production = production / "000000000005" / "manifest.json"
    write_json(corrupt_production, [])

    window = EvaluationWindow(store)
    try:
        assert window.run_selector.currentData() == run_id
        assert window.inference_page.run["id"] == run_id
        assert window.inference_page.weights_path.text().endswith("detector.pt")
        assert window.production_page.review.run["id"] == production_id
        assert window.production_page.review.manual.isChecked()
        assert str(corrupt) in window.run_warnings.text()
        assert str(wrong_shape) in window.run_warnings.text()
        assert str(corrupt_production) in window.production_page.run_warnings.text()
        assert corrupt.read_text(encoding="utf-8") == "{"
    finally:
        window.close()


def test_inference_record_display_name_archive_and_restore(tmp_path, qt_app, monkeypatch):
    from PySide6.QtWidgets import QInputDialog

    from pcb_evaluation.desktop import EvaluationWindow
    from pcb_evaluation.evaluation import INFERENCE
    from pcb_evaluation.xanylabeling import annotation_document, rectangle_shape

    root = tmp_path / "runs"
    store = Runs(root)
    older, newest = "000000000001", "000000000002"
    image = tmp_path / "board.png"
    size = (20, 20)
    Image.new("RGB", size).save(image)
    prediction = annotation_document(image.name, size, [rectangle_shape("banmian", (1, 1, 10, 10))])
    for day, run_id in enumerate((older, newest), 1):
        directory = store.directory(run_id)
        write_json(directory / "manifest.json", {
            "id": run_id, "source": str(tmp_path), "created_at": f"2026-12-0{day}", "status": "completed",
            "weights": "detector.pt", "weights_sha256": "test", "inference": INFERENCE, "images": [
                {"image": image.name, "state": "ok", "boxes": 1, "size": list(size), "version": file_version(image)},
            ],
        })
        write_json(directory / "predictions" / "board.json", prediction)
    annotations = tmp_path / "annotations"
    write_json(annotations / "board.json", prediction)
    report = store.calculate(newest, {"annotations": str(annotations)})

    window = EvaluationWindow(store)
    try:
        page = window.inference_page
        assert page.runs.currentData() == newest
        assert not page.show_archived.isChecked()
        monkeypatch.setattr(QInputDialog, "getText", lambda *args, **kwargs: ("  有标注 · 基线  ", True))
        page.edit_name.click()
        assert store.manifest(newest)["display_name"] == "有标注 · 基线"
        for selector in (page.runs, window.run_selector, window.saved_run_selector):
            assert selector.currentData() == newest
            assert selector.currentText().startswith("有标注 · 基线")
        assert window.report["id"] == report["id"]

        page.archive.click()
        assert store.manifest(newest)["archived"]
        for selector in (page.runs, window.run_selector, window.saved_run_selector):
            assert selector.currentData() == older
            assert selector.findData(newest) == -1
        page.archive.click()
        assert page.runs.count() == 0
        assert not page.edit_name.isEnabled()
        assert not page.archive.isEnabled()
    finally:
        window.close()

    window = EvaluationWindow(Runs(root))
    try:
        page = window.inference_page
        assert not page.show_archived.isChecked()
        assert page.runs.count() == 0
        page.show_archived.click()
        assert page.runs.currentData() == newest
        assert page.runs.currentText().startswith("已归档  ·  有标注 · 基线")
        assert page.archive.text() == "恢复记录"
        assert window.run_selector.count() == 0
        assert window.saved_run_selector.count() == 0
        window.open_inference_defects()
        assert window.report["id"] == report["id"]

        page.archive.click()
        assert window.store.manifest(newest)["archived"] is False
        page.show_archived.click()
        for selector in (page.runs, window.run_selector, window.saved_run_selector):
            assert selector.count() == 1
            assert selector.currentData() == newest
        assert read_json(window.store.directory(newest) / "predictions" / "board.json") == prediction

        def clear_name(*args, text):
            assert text == "有标注 · 基线"
            return "  ", True

        monkeypatch.setattr(QInputDialog, "getText", clear_name)
        page.edit_name.click()
        assert window.store.manifest(newest)["display_name"] == ""
        assert page.runs.currentText().startswith("2026-12-02")
    finally:
        window.close()


def test_detection_report_keeps_category_filter_and_feedback_in_sync(tmp_path, qt_app):
    from PySide6.QtCore import QItemSelectionModel
    from PySide6.QtWidgets import QPushButton
    from pcb_evaluation.desktop import EvaluationWindow
    from pcb_evaluation.evaluation import INFERENCE
    from pcb_evaluation.xanylabeling import annotation_document, rectangle_shape

    store = Runs(tmp_path / "runs")
    run_id = "000000000001"
    run_dir = store.directory(run_id)
    image = tmp_path / "board.png"
    size = (20, 20)
    Image.new("RGB", size).save(image)
    record = {"image": image.name, "state": "ok", "boxes": 1, "size": list(size), "version": file_version(image)}
    write_json(run_dir / "manifest.json", {
        "id": run_id, "source": str(tmp_path), "created_at": "2026-12-01", "status": "completed",
        "weights": "detector.pt", "weights_sha256": "test", "inference": INFERENCE, "images": [record],
    })
    annotations = tmp_path / "annotations"
    for folder, category in ((run_dir / "predictions", "banmian"), (annotations, "hanmian")):
        write_json(folder / "board.json", annotation_document(
            image.name, size, [rectangle_shape(category, (1, 1, 10, 10))],
        ))
    report = store.calculate(run_id, {"annotations": str(annotations)})

    window = EvaluationWindow(store)
    try:
        window.open_inference_defects()
        pages = window.detection_report
        assert window.evaluation_tabs.currentIndex() == window.defect_review_index
        assert pages.report["id"] == report["id"]
        assert pages.issue_table.rowCount() == 2

        pages.class_selector.setCurrentIndex(pages.class_selector.findData("hanmian"))
        assert pages.scores.item(0, 0).text() == "hanmian"
        assert pages.scores.rowCount() == pages.issue_table.rowCount() == 1
        pages.issue_kind.setCurrentIndex(pages.issue_kind.findData("fp"))
        assert pages.issue_table.rowCount() == 0
        assert pages.scores.item(0, 0).text() == "hanmian"
        pages.issue_kind.setCurrentIndex(pages.issue_kind.findData("fn"))
        selection = QItemSelectionModel.SelectionFlag
        pages.issue_table.setCurrentCell(0, 0, selection.ClearAndSelect | selection.Rows)
        assert not pages.preview.image.isNull()
        review_tab = window.evaluation_tabs.currentWidget()
        add_feedback = next(item for item in review_tab.findChildren(QPushButton)
                            if item.text() == "所选条目加入补充清单")
        add_feedback.click()
        findings = window.feedback_queue.load()
        assert [(row["image"], row["kind"], row["label"]) for row in findings] == [(image.name, "fn", "hanmian")]
    finally:
        window.close()


def test_catalog_category_popup_scrolls_and_filters_missing_annotations(tmp_path, qt_app):
    from importlib.resources import files

    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QPushButton

    from pcb_evaluation.dataset_catalog import Dataset, scan_labelme
    from pcb_evaluation.desktop import EvaluationWindow
    from pcb_evaluation.xanylabeling import annotation_document, rectangle_shape

    source = tmp_path / "dataset"
    source.mkdir()
    for name in ("annotated.png", "missing.png"):
        Image.new("RGB", (80, 64)).save(source / name)
    write_json(source / "annotated.json", annotation_document("annotated.png", (80, 64), [
        rectangle_shape(f"banmian;label_{index:02d}", (3, 4, 18, 24)) for index in range(25)
    ]))
    dataset = Dataset.from_paths(source)
    window = EvaluationWindow(Runs(tmp_path / "runs"))
    window.setStyleSheet(files("pcb_evaluation").joinpath("theme.qss").read_text(encoding="utf-8"))
    try:
        window.show()
        window.activateWindow()
        page = window.catalog_page
        page.controller.add(dataset)
        page.picker.select(dataset)
        page.scanned(scan_labelme(dataset))
        assert all(item.text() != "打开评估记录目录" for item in window.findChildren(QPushButton))

        category = page.category
        category.showPopup()
        QTest.qWait(30)
        view = category.view()
        scrollbar = view.verticalScrollBar()
        assert scrollbar.isVisible() and scrollbar.maximum() > 0
        scrollbar.setSliderPosition(scrollbar.maximum())
        last = view.model().index(category.count() - 1, 0)
        QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=view.visualRect(last).center())
        assert category.currentText() == "banmian;label_24"
        assert page.counter.text() == "1 / 1"

        category.setCurrentIndex(category.findText("异常项图片"))
        assert page.current.image == "missing.png"
        assert page.counter.text() == "1 / 1"
    finally:
        window.close()


def test_catalog_shows_all_json_files_in_duplicate_pairing_details(tmp_path, qt_app, monkeypatch):
    from pcb_evaluation.dataset_catalog import Dataset, scan_labelme
    from pcb_evaluation.desktop import EvaluationWindow
    from pcb_evaluation.xanylabeling import rectangle_shape

    source = tmp_path / "dataset"
    for relative in ("missing.png", "images/board.png", "separate/board.png"):
        image = source / relative
        image.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (80, 64)).save(image)
    original = source / "images/board.json"
    duplicate = source / "relabels/board.json"
    renamed = source / "relabels/renamed.json"
    unrelated = source / "separate/board.json"
    write_json(original, {"shapes": [rectangle_shape("original", (3, 4, 18, 24))]})
    write_json(duplicate, {"imagePath": "../images/board.png", "shapes": []})
    write_json(renamed, {"imagePath": "../images/board.png", "shapes": []})
    write_json(unrelated, {"imagePath": "board.png", "shapes": []})

    dataset = Dataset.from_paths(source)
    window = EvaluationWindow(Runs(tmp_path / "runs"))
    try:
        page = window.catalog_page
        page.controller.add(dataset)
        page.picker.select(dataset)
        page.scanned(scan_labelme(dataset, workers=2))
        page.category.setCurrentIndex(page.category.findText("异常项图片"))
        page.search.setText("images/board.png")
        assert page.current.image == "images/board.png"
        assert page.issues.rowCount() == 2
        page.canvas._set_selection((0,))
        assert not page.rename.isEnabled()

        monkeypatch.setattr(page.issue_dialog, "exec", lambda: None)
        page.issue_button.click()
        assert page.issues.currentRow() == 1
        for details in (page.details.toPlainText(), page.issue_details.toPlainText()):
            assert "同一张图片匹配到 3 份标注 JSON" in details
            assert f"{original}（用于预览）" in details
            assert str(duplicate) in details and str(renamed) in details
            assert str(unrelated) not in details
            assert "imagePath：../images/board.png · 按 imagePath 路径配对" in details
            assert "imagePath：未填写 · 按相对目录和文件名配对" in details

        page.issues.setCurrentCell(0, 0)
        assert "缺少标注 JSON" in page.issue_details.toPlainText()
        assert str(source / "missing.json") in page.issue_details.toPlainText()
    finally:
        window.close()


def test_catalog_pinyin_rename_previews_before_applying_current_image(tmp_path, qt_app, monkeypatch):
    from time import monotonic, sleep

    from PySide6.QtWidgets import QDialog, QMessageBox

    from pcb_evaluation import catalog_page
    from pcb_evaluation.dataset_catalog import Dataset, scan_labelme
    from pcb_evaluation.desktop import EvaluationWindow
    from pcb_evaluation.xanylabeling import annotation_document, rectangle_shape

    source = tmp_path / "dataset"
    source.mkdir()
    image = source / "线距_2.jpg"
    other = source / "孔环.jpg"
    for path in (image, other):
        Image.new("RGB", (80, 64)).save(path)
    annotation = image.with_suffix(".json")
    target = source / "xian_ju_2.jpg"
    write_json(annotation, annotation_document(image.name, (80, 64), [rectangle_shape("线距", (3, 4, 18, 24))]))
    dataset = Dataset.from_paths(source)
    choices = iter((QDialog.DialogCode.Rejected, QDialog.DialogCode.Accepted))
    previews = []
    results = []

    def show_dialog(dialog):
        previews.append((dialog.rows[0].image, dialog.files.rowCount(), image.exists(), target.exists(),
                         dialog.details.toPlainText()))
        dialog.scope.setCurrentIndex(dialog.scope.findData(True))
        previews.append(dialog.files.rowCount())
        dialog.scope.setCurrentIndex(dialog.scope.findData(False))
        return next(choices)

    monkeypatch.setattr(catalog_page.PinyinRenameDialog, "exec", show_dialog)
    monkeypatch.setattr(catalog_page, "show_pinyin_result", lambda _parent, *result: results.append(result))
    monkeypatch.setattr(QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Yes)
    window = EvaluationWindow(Runs(tmp_path / "runs"))
    try:
        page = window.catalog_page
        page.controller.add(dataset)
        page.picker.select(dataset)
        page.scanned(scan_labelme(dataset))
        page.search.setText("线距")
        for confirmed in (False, True):
            page.pinyin_rename.click()
            deadline = monotonic() + 15
            while page.job.pending is not None and monotonic() < deadline:
                qt_app.processEvents()
                sleep(0.02)
            assert page.job.pending is None, page.job.status.text()
            assert target.exists() == confirmed
            assert image.exists() != confirmed
        for target_path, count, old_exists, new_exists, details in previews[::2]:
            assert target_path == target and count == 1
            assert old_exists and not new_exists
            assert "新 imagePath：xian_ju_2.jpg" in details
        assert previews[1::2] == [2, 2]
        assert len(results) == 1 and results[0][1].exists()
        assert other.exists() and page.current.image == target.name
        assert read_json(target.with_suffix(".json"))["imagePath"] == target.name
        assert not annotation.exists()
    finally:
        window.close()


def test_preprocessing_operation_buttons_show_only_the_selected_parameters(tmp_path, qt_app, monkeypatch):
    from pcb_evaluation.dataset_catalog import Dataset
    from pcb_evaluation.dataset_processing import cleanup_candidates, preprocess_dataset
    from pcb_evaluation.desktop import EvaluationWindow

    window = EvaluationWindow(Runs(tmp_path / "runs"))
    try:
        window.show()
        window.open_group(window.preprocessing_index)
        page = window.preprocessing_page
        dataset = Dataset.from_paths(tmp_path / "dataset")
        window.catalog.add(dataset)
        page.select(dataset)
        operations = ("grid", "roi", "labels", "augment", "rename", "inspect", "annotation_batches", "yolo")
        assert page.current_operation() == "grid" and len(page.operation.buttons()) == len(operations)
        for index, operation in enumerate(operations):
            option = page.operation.button(index)
            assert option.isVisible()
            option.click()
            option.click()
            assert page.operation.checkedButton() is option
            assert sum(item.isChecked() for item in page.operation.buttons()) == 1
            assert [name for name, panel in page.option_pages.items() if panel.isVisible()] == [operation]
            assert page.destination.isVisible() == (operation not in {"rename", "inspect"})
            qt_app.processEvents()
            results = page.candidate_review if operation == "inspect" else page.details
            assert page.start_button.geometry().bottom() < results.geometry().top()
            assert page.start_button.geometry().right() == results.geometry().right()

        page.operation.button(operations.index("inspect")).click()
        assert not page.minimum_area.isVisible()
        page.check_mode.setCurrentIndex(page.check_mode.findData("blank"))
        assert page.minimum_area.isVisible()
        calls = []

        def record_task(_title, worker, _finished, *args, **options):
            calls.append((worker, args, options.get("workers")))

        monkeypatch.setattr(page.job, "start", record_task)
        assert page.workers.value() == 4
        page.workers.setValue(8)
        page.start_button.click()
        assert calls[-1] == (cleanup_candidates, (dataset, "blank", 100), 8)
        page.operation.button(1).click()
        page.start_button.click()
        assert calls[-1] == (preprocess_dataset, (dataset, page.destination.input.text(), "roi"), 8)
    finally:
        window.close()


def test_missing_json_check_uses_candidate_review_and_recycles_selected_images(tmp_path, qt_app, monkeypatch):
    from time import monotonic, sleep

    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QMessageBox
    from pcb_evaluation import dataset_processing
    from pcb_evaluation.dataset_catalog import Dataset
    from pcb_evaluation.desktop import EvaluationWindow

    source = tmp_path / "source"
    source.mkdir()
    Image.new("RGB", (100, 65), "red").save(source / "first.png")
    Image.new("RGB", (100, 65), "blue").save(source / "second.png")
    Image.new("RGB", (100, 65), "white").save(source / "paired.png")
    write_json(source / "paired.json", {"imagePath": "paired.png", "shapes": []})
    recycled, prompts = [], []
    monkeypatch.setattr(dataset_processing, "recycle_file", lambda path: recycled.append(path.name))

    def confirm(_parent, _title, message):
        prompts.append(message)
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", confirm)

    def finish(job):
        deadline = monotonic() + 10
        while job.pending is not None and monotonic() < deadline:
            qt_app.processEvents()
            sleep(0.01)
        assert job.pending is None, job.status.text()

    window = EvaluationWindow(Runs(tmp_path / "runs"))
    try:
        window.show()
        window.open_group(window.preprocessing_index)
        page = window.preprocessing_page
        dataset = Dataset.from_paths(source)
        window.catalog.add(dataset)
        page.select(dataset)
        page.operation.button(5).click()
        review = page.candidate_review
        assert review.isVisible() and not page.details.isVisible()
        assert review.model.rowCount() == 0 and not review.recycle_current.isEnabled()
        page.start_button.click()
        finish(page.job)
        wait_for_candidate_preview(review, qt_app)
        assert [item.image for item in review.candidates] == ["first.png", "second.png"]
        assert "缺少配对 JSON" in review.file_info.text()
        assert review.preview.image.toImage().pixelColor(0, 0).name() == "#ff0000"
        assert review.show_outline.isHidden() and not review.recycle_checked.isEnabled()

        review.select_all.click()
        assert review.selected_candidates() == review.candidates
        review.model.setData(review.model.index(1, 0), Qt.CheckState.Unchecked, Qt.ItemDataRole.CheckStateRole)
        QTest.keyClick(review.results, Qt.Key.Key_D)
        wait_for_candidate_preview(review, qt_app)
        assert review.current_candidate().image == "second.png"
        assert review.preview.image.toImage().pixelColor(0, 0).name() == "#0000ff"
        assert [item.image for item in review.selected_candidates()] == ["first.png"]
        review.recycle_current.click()
        finish(page.job)
        assert recycled == ["second.png"]
        assert "second.png" in prompts[-1] and "JSON" not in prompts[-1]
        assert review.current_candidate().image == "first.png"
        assert review.selected_candidates() == review.candidates
        review.recycle_checked.click()
        finish(page.job)
        assert recycled == ["second.png", "first.png"] and review.model.rowCount() == 0

        page.check_mode.setCurrentIndex(page.check_mode.findData("blank"))
        assert review.isVisible() and review.dataset is None and review.preview.image.isNull()
    finally:
        window.close()


def test_blank_review_previews_and_recycles_current_or_checked_candidates(tmp_path, qt_app, monkeypatch):
    from time import monotonic, sleep

    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QMessageBox
    from pcb_evaluation import dataset_processing, processing_pages
    from pcb_evaluation.dataset_catalog import Dataset
    from pcb_evaluation.desktop import EvaluationWindow

    source = tmp_path / "source"
    source.mkdir()
    paths = [source / f"{name}.png" for name in ("first", "second", "third")]
    for path in paths:
        Image.new("RGB", (100, 65), "white").save(path)
    annotation = paths[0].with_suffix(".json")
    write_json(annotation, {"imagePath": paths[0].name, "shapes": []})
    candidates = [dataset_processing.CleanupCandidate(
        paths[0].name, annotation.name, "待复核：PCB 区域纹理偏低",
        (file_version(paths[0]), file_version(annotation)), (100, 65),
        (((10, 10), (90, 10), (10, 50)),),
    )] + [dataset_processing.CleanupCandidate(
        path.name, None, "待复核：未定位到 PCB 区域", (file_version(path), None),
    ) for path in paths[1:]]
    monkeypatch.setattr(processing_pages, "cleanup_candidates", lambda *args, **kwargs: (candidates, ["检查错误"]))
    recycled = []
    monkeypatch.setattr(dataset_processing, "recycle_file", lambda path: recycled.append(path.name))
    answer = QMessageBox.StandardButton.No
    prompts = []

    def confirm(_parent, _title, message):
        prompts.append(message)
        return answer

    monkeypatch.setattr(QMessageBox, "question", confirm)

    def finish(job):
        deadline = monotonic() + 10
        while job.pending is not None and monotonic() < deadline:
            qt_app.processEvents()
            sleep(0.01)
        assert job.pending is None, job.status.text()

    window = EvaluationWindow(Runs(tmp_path / "runs"))
    try:
        window.show()
        window.open_group(window.preprocessing_index)
        page = window.preprocessing_page
        dataset = Dataset.from_paths(source)
        window.catalog.add(dataset)
        page.select(dataset)
        page.operation.button(5).click()
        page.check_mode.setCurrentIndex(page.check_mode.findData("blank"))
        page.start_button.click()
        finish(page.job)
        review = page.candidate_review
        wait_for_candidate_preview(review, qt_app)
        assert review.isVisible() and not page.details.isVisible()
        assert review.current_candidate() == candidates[0]
        assert review.show_outline.isVisible()
        assert not review.preview.image.isNull() and len(review.preview.overlays) == 1
        assert review.results.hasFocus()
        review.show_outline.click()
        assert not review.preview.overlays
        review.results.setCurrentIndex(review.model.index(1, 1))
        wait_for_candidate_preview(review, qt_app)
        assert review.show_outline.isHidden() and not review.preview.image.isNull()
        review.results.setCurrentIndex(review.model.index(0, 1))
        wait_for_candidate_preview(review, qt_app)
        assert review.show_outline.isVisible() and not review.preview.overlays
        assert review.model.rowCount() == 4
        assert not review.recycle_checked.isEnabled()
        review.select_all.click()
        assert review.selected_candidates() == tuple(candidates)
        review.select_all.click()
        assert review.selected_candidates() == ()
        review.model.setData(review.model.index(2, 0), Qt.CheckState.Checked, Qt.ItemDataRole.CheckStateRole)
        assert review.select_all.checkState() == Qt.CheckState.PartiallyChecked
        review.results.setFocus()
        QTest.keyClick(review.results, Qt.Key.Key_A)
        assert review.current_candidate() == candidates[0]
        QTest.keyClick(review.results, Qt.Key.Key_D)
        assert review.current_candidate() == candidates[1]
        assert candidates[1].image in review.file_info.text()
        review.preview.setFocus()
        QTest.keyClick(review.preview, Qt.Key.Key_D)
        QTest.keyClick(review.preview, Qt.Key.Key_D)
        assert review.current_candidate() == candidates[2]
        assert review.selected_candidates() == (candidates[2],)
        QTest.keyClick(review.preview, Qt.Key.Key_A)
        QTest.keyClick(review.preview, Qt.Key.Key_A)
        assert review.current_candidate() == candidates[0]
        wait_for_candidate_preview(review, qt_app)

        review.recycle_current.click()
        assert page.job.pending is None and recycled == []
        assert "first.png" in prompts[-1]
        answer = QMessageBox.StandardButton.Yes
        review.recycle_current.click()
        finish(page.job)
        assert recycled == ["first.png", "first.json"]
        assert review.current_candidate() == candidates[1]
        assert review.selected_candidates() == (candidates[2],)

        Image.new("RGB", (125, 100), "black").save(paths[1])
        review.select_all.click()
        review.recycle_checked.click()
        finish(page.job)
        assert recycled == ["first.png", "first.json", "third.png"]
        assert review.current_candidate() == candidates[1]
        assert review.selected_candidates() == (candidates[1],)
        assert not review.recycle_current.isEnabled()
        assert review.model.rowCount() == 3
        assert "文件已变化" in review.model.index(2, 2).data()
    finally:
        window.close()


def test_annotation_batches_retry_flat_collision_and_handoff_ok_batch(tmp_path, qt_app, monkeypatch):
    from time import monotonic, sleep

    from PySide6.QtWidgets import QMessageBox
    from pcb_evaluation.dataset_catalog import Dataset
    from pcb_evaluation.desktop import EvaluationWindow
    from pcb_evaluation.processing_pages import PREPROCESS_OPERATIONS

    monkeypatch.setattr(QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Yes)
    source = tmp_path / "source"
    first, second = source / "first/board.png", source / "second/board.png"
    for image in (first, second):
        image.parent.mkdir(parents=True)
        Image.new("RGB", (8, 8)).save(image)
    write_json(first.with_suffix(".json"), {"imagePath": first.name, "shapes": []})
    dataset = Dataset.from_paths(source)
    destination = tmp_path / "output"

    def finish_task(task):
        deadline = monotonic() + 15
        while task.pending is not None and monotonic() < deadline:
            qt_app.processEvents()
            sleep(0.02)
        assert task.pending is None

    window = EvaluationWindow(Runs(tmp_path / "runtime" / "runs"))
    try:
        window.show()
        window.open_group(window.preprocessing_index)
        page = window.preprocessing_page
        window.catalog.add(dataset)
        page.select(dataset)
        index = next(index for index, (_, operation, _) in enumerate(PREPROCESS_OPERATIONS)
                     if operation == "annotation_batches")
        page.operation.button(index).click()
        page.destination.input.setText(str(destination))
        assert page.batch_layout.currentData() is False
        page.batch_layout.setCurrentIndex(page.batch_layout.findData(True))
        page.start_button.click()
        finish_task(page.job)
        assert "文件名冲突" in page.job.status.text()
        assert {page.details.item(row, 0).text() for row in range(page.details.rowCount())} == {str(first), str(second)}
        assert not destination.exists()

        assert page.retry_batch_button.isVisible()
        page.retry_batch_button.click()
        finish_task(page.job)
        assert not page.retry_batch_button.isVisible()
        assert page.details.item(0, 0).text() == str(second)
        assert page.details.item(0, 2).text() == "待筛选 OK/board_2.png"
        assert page.ok_button.isVisible(), page.job.status.text()
        page.ok_button.click()
        ok_page = window.ok_samples_page
        assert window.stack.currentIndex() == window.supplemental_index
        assert window.ok_tabs.currentIndex() == window.ok_dataset_index
        assert window.ok_dataset_picker.currentData() == page.ok_candidates
        finish_task(ok_page)
        assert ok_page.images.input.text() == ok_page.labels.input.text() == page.ok_candidates.root
        assert ok_page.list.rowCount() == 2
        assert [(ok_page.list.item(row, 0).text(), ok_page.list.item(row, 1).text()) for row in range(2)] == [
            ("board.png", "空标签"), ("board_2.png", "缺少标签"),
        ]
    finally:
        window.close()


@pytest.mark.parametrize("allow_directory", [False, True])
def test_dataset_dropdown_only_opens_at_arrow_and_lists_registered_data(tmp_path, qt_app, allow_directory):
    from importlib.resources import files

    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QStyle, QStyleOptionComboBox

    from pcb_evaluation.dataset_catalog import Dataset, DatasetCatalog
    from pcb_evaluation.workbench_widgets import CatalogController, DatasetPicker

    controller = CatalogController(DatasetCatalog(tmp_path / "datasets.json"))
    registered = Dataset.from_paths(tmp_path / "boards", "PCB boards")
    picker = DatasetPicker(controller, allow_directory=allow_directory)
    picker.setStyleSheet(files("pcb_evaluation").joinpath("theme.qss").read_text(encoding="utf-8"))
    picker.resize(360, 35)
    picker.show()
    try:
        controller.add(registered)
        assert picker.currentIndex() == -1
        assert [picker.itemText(row) for row in range(picker.count())] == [registered.name]

        field = picker.lineEdit() if allow_directory else picker
        QTest.mouseClick(field, Qt.MouseButton.LeftButton, pos=field.rect().center())
        assert not picker.view().isVisible()

        option = QStyleOptionComboBox()
        picker.initStyleOption(option)
        arrow = picker.style().subControlRect(QStyle.ComplexControl.CC_ComboBox, option,
                                              QStyle.SubControl.SC_ComboBoxArrow, picker)
        QTest.mouseClick(picker, Qt.MouseButton.LeftButton, pos=arrow.center())
        QTest.qWait(qt_app.doubleClickInterval())
        view = picker.view()
        assert view.isVisible()
        item = view.model().index(0, 0)
        position = view.visualRect(item).center()
        QTest.mouseMove(view.viewport(), position)
        QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=position)
        assert picker.selected_dataset() == registered
        assert not view.isVisible()
    finally:
        picker.close()


def test_preprocessing_import_is_temporary_and_exports_yolo_by_ratio(tmp_path, qt_app, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from pcb_evaluation.dataset_catalog import Dataset, DatasetCatalog
    from pcb_evaluation.desktop import EvaluationWindow
    from pcb_evaluation import workbench_widgets
    from pcb_evaluation.processing_pages import PREPROCESS_OPERATIONS
    from pcb_evaluation.xanylabeling import annotation_document, rectangle_shape
    from pcb_evaluation.yolo_test import scan_test_split

    first = Dataset.from_paths(tmp_path / "first")
    second = Dataset.from_paths(tmp_path / "second")
    root = tmp_path / "second"
    root.mkdir()
    Image.new("RGB", (20, 20)).save(root / "board.png")
    write_json(root / "board.json", annotation_document("board.png", (20, 20), [
        rectangle_shape("banmian;cahua", (2, 2, 9, 9)),
    ]))
    Image.new("RGB", (20, 20)).save(root / "missing.png")
    monkeypatch.setattr(QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Yes)
    window = EvaluationWindow(Runs(tmp_path / "runs"))
    try:
        window.catalog.add(first)
        window.dataset_stats_page.dataset_picker.select(first)
        window.dataset_handoff(first, "preprocess")
        picker = window.preprocessing_page.dataset
        assert picker.currentData() == first
        monkeypatch.setattr(workbench_widgets, "choose_dataset", lambda _parent: second)
        picker.import_button.click()
        assert picker.currentData() == second
        stats = window.dataset_stats_page.dataset_picker
        assert stats.currentData() == first
        assert second not in [stats.itemData(index) for index in range(stats.count())]
        assert list(DatasetCatalog(window.catalog.catalog.path).entries.values()) == [first]

        page = window.preprocessing_page
        index = next(index for index, (_, operation, _) in enumerate(PREPROCESS_OPERATIONS) if operation == "yolo")
        page.operation.button(index).click()
        assert not page.yolo_augmentation.enabled_checkbox.isChecked()
        page.yolo_ratios["train"].setValue(0)
        page.yolo_ratios["test"].setValue(100)
        page.preview_yolo()
        page.job.pending.result(timeout=20)
        page.job.poll()
        assert "已配对待转换 1 张" in page.job.status.text()
        assert page.details.item(0, 0).text() == "missing.png"
        assert not page.job.progress.isHidden()
        labels_index = next(index for index, (_, operation, _) in enumerate(PREPROCESS_OPERATIONS)
                            if operation == "labels")
        page.operation.button(labels_index).click()
        assert page.current_operation() == "labels"
        assert page.details.rowCount() == 0 and not page.job.status.text()
        assert page.job.progress.isHidden()
        page.operation.button(index).click()
        assert page.details.rowCount() == 0
        page.start_button.click()
        page.job.pending.result(timeout=20)
        page.job.poll()
        output = page.yolo_result
        assert output is not None, page.job.status.text()
        assert (output / "labels" / "test" / "board.txt").read_text().split()[0] == "0"
        assert not (output / "images" / "train").exists()
        assert "train: null" in (output / "data.yaml").read_text()
        assert not (output / "images" / "test" / "missing.png").exists()
        assert len(scan_test_split(output / "data.yaml")["samples"]) == 1

        for number in (2, 3):
            name = f"board{number}.png"
            Image.new("RGB", (20, 20)).save(root / name)
            write_json((root / name).with_suffix(".json"), annotation_document(name, (20, 20), []))
        for split, ratio in (("train", 90), ("val", 10), ("test", 0)):
            page.yolo_ratios[split].setValue(ratio)
        page.yolo_augmentation.enabled_checkbox.setChecked(True)
        assert not page.yolo_augmentation.splits["test"].isEnabled()
        page.yolo_augmentation.splits["val"].setChecked(True)
        page.preview_yolo()
        page.job.pending.result(timeout=20)
        page.job.poll()
        assert "train 2 张原图" in page.job.status.text()
        assert "val 1 张原图 + 1 张增强图" in page.job.status.text()
        page.start_button.click()
        page.job.pending.result(timeout=20)
        page.job.poll()
        output = page.yolo_result
        assert output is not None, page.job.status.text()
        assert len(list((output / "images" / "train").glob("*.png"))) == 2
        assert len(list((output / "images" / "val").glob("*_a1.png"))) == 1
        assert not (output / "images" / "test").exists()
        assert list(DatasetCatalog(window.catalog.catalog.path).entries.values()) == [first]
        picker.select(first)
        assert picker.currentData() == first
    finally:
        window.close()


@pytest.mark.parametrize(("page_name", "scan_name"), [
    ("training_split_page", "scan"), ("dataset_stats_page", "scan_button"),
])
def test_data_source_chooses_registered_datasets_and_accepts_directory_paths(
    tmp_path, qt_app, monkeypatch, page_name, scan_name,
):
    from PySide6.QtWidgets import QFileDialog

    from pcb_evaluation import workbench_widgets
    from pcb_evaluation.dataset_catalog import Dataset
    from pcb_evaluation.desktop import EvaluationWindow

    registered = Dataset.from_paths(tmp_path / "existing", "Existing", "images", "labels")
    new_dataset = Dataset.from_paths(tmp_path / "new", "New", "images", "labels")
    directory = tmp_path / "direct"
    directory.mkdir()
    window = EvaluationWindow(Runs(tmp_path / "runs"))
    try:
        page = getattr(window, page_name)
        source = page.data_source
        scan = getattr(page, scan_name)
        picker = source.dataset_picker
        window.catalog.add(registered)
        assert not scan.isEnabled()
        picker.select(registered)
        assert scan.isEnabled() and source.value() == registered
        source.show_directory(registered.root)
        assert source.value() == registered

        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_args: str(directory))
        source.browse_button.click()
        assert source.value() == str(directory)
        assert len(window.catalog.catalog.entries) == 1

        window.catalog.add(Dataset.from_paths(tmp_path / "other"))
        assert source.value() == str(directory)
        picker.select(registered)
        picker.lineEdit().setText(str(directory))
        assert source.value() == str(directory)
        picker.select(registered)
        assert source.value() == registered

        monkeypatch.setattr(workbench_widgets, "choose_dataset", lambda _parent: new_dataset)
        picker.import_button.click()
        assert source.value() == new_dataset
        assert window.dataset_stats_page.dataset_picker.findData(new_dataset) >= 0
        assert window.training_split_page.dataset_picker.findData(new_dataset) >= 0
        window.catalog.remove(new_dataset)
        assert not source.value() and not scan.isEnabled()
    finally:
        window.close()


def test_unified_export_page_exports_the_unsaved_split_and_all_formats(tmp_path, qt_app, monkeypatch):
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QFileDialog

    from pcb_evaluation.dataset_processing import preprocess_dataset
    from pcb_evaluation.desktop import EvaluationWindow
    from pcb_evaluation.training_split import SplitEntry, load_manifest, save_manifest
    from pcb_evaluation.xanylabeling import annotation_document, rectangle_shape
    from pcb_evaluation.dataset_catalog import Dataset

    source = tmp_path / "source"
    source.mkdir()
    entries = []
    for name in ("a", "b"):
        Image.new("RGB", (32, 32)).save(source / f"{name}.png")
        write_json(source / f"{name}.json", annotation_document(
            f"{name}.png", (32, 32), [rectangle_shape("hanmian;maoci", (3, 4, 18, 22))]
        ))
        entries.append(SplitEntry(f"{name}.png", f"{name}.json", ("hanmian;maoci",)))
    saved = tmp_path / "original.csv"
    save_manifest(saved, source, entries)
    destination = tmp_path / "exports"
    destination.mkdir()

    def wait_for_export(page):
        for _ in range(150):
            if page.job.pending is None:
                break
            QTest.qWait(20)
        assert page.job.pending is None and page.result is not None, page.job.status.text()
        return page.result

    window = EvaluationWindow(Runs(tmp_path / "runs"))
    try:
        window.resize(980, 650)
        window.show()
        window.stats_tabs.setCurrentIndex(window.training_split_index)
        window.open_group(window.stats_group)
        split = window.training_split_page
        split.display(*load_manifest(saved), path=saved)
        split.images.selectRow(1)
        split.move_selected("val")
        assert split.dirty
        split.export.click()

        page = window.format_export_page
        assert window.stats_tabs.currentIndex() == window.formats_index
        assert page.current_format() == "YOLO" and page.source.currentData() == "current"
        assert len(page.formats.buttons()) == 4 and all(item.isVisible() for item in page.formats.buttons())
        assert "含未保存调整" in page.summary.text() and "val 1" in page.summary.text()
        assert page.yolo_area.isVisible()
        page.yolo_options.augmentation.enabled_checkbox.setChecked(False)
        page.output.input.setText(str(destination))
        page.export_button.click()
        output = wait_for_export(page)
        assert (output / "images" / "val" / "b.png").is_file()
        assert {entry.image: entry.split for entry in load_manifest(saved)[1]} == {"a.png": "train", "b.png": "train"}
        assert split.path == output / "split_manifest.csv" and not split.dirty

        for index, target in ((1, "COCO"), (2, "VOC")):
            page.formats.button(index).click()
            assert page.current_format() == target and page.full.isVisible() and not page.yolo_area.isVisible()
            page.export_button.click()
            output = wait_for_export(page)
            assert (output / "images" / "val" / "b.png").is_file()

        page.source.setCurrentIndex(page.source.findData("file"))
        page.manifest.input.setText(str(saved))
        page.export_button.click()
        output = wait_for_export(page)
        assert (output / "images" / "train" / "b.png").is_file()

        roi_output, datasets, _, _ = preprocess_dataset(Dataset.from_paths(source), destination, "roi")
        page.formats.button(3).click()
        classification_notice = page.summary.text()
        previous_status = page.job.status.text()
        page.export_button.click()
        assert page.job.pending is None and page.job.status.text() == previous_status
        page.formats.button(0).click()
        assert page.summary.text() != classification_notice
        page.formats.button(3).click()
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_args: str(roi_output))
        page.classification.import_button.click()
        assert page.classification.currentData() == datasets[0]
        assert page.current_format() == "classification" and page.classification_row.isVisible()
        assert not page.source.isVisible() and not page.full.isVisible()
        assert page.classification_area.isVisible()
        assert not page.classification_split.isChecked()
        assert not page.classification_augmentation.enabled_checkbox.isChecked()
        assert all(not field.isChecked() for field in page.classification_augmentation.splits.values())
        page.export_button.click()
        output = wait_for_export(page)
        assert len(list(output.rglob("*.png"))) == 2
    finally:
        window.close()


def test_preannotation_review_opens_result_and_unregistering_keeps_files(tmp_path, qt_app, monkeypatch):
    from PySide6.QtTest import QTest

    from pcb_evaluation.dataset_catalog import Dataset, DatasetCatalog, scan_labelme
    from pcb_evaluation.desktop import EvaluationWindow
    from pcb_evaluation.xanylabeling import annotation_document

    result_root = tmp_path / "preannotation" / "data"
    result_root.mkdir(parents=True)
    image = result_root / "frame.png"
    sidecar = image.with_suffix(".json")
    Image.new("RGB", (48, 32)).save(image)
    document = {**annotation_document(image.name, (48, 32), []), "pcb_preannotation_pending": True}
    write_json(sidecar, document)
    result = Dataset.from_paths(result_root, "预标注结果")
    kept_root = tmp_path / "other"
    kept_root.mkdir()
    Image.new("RGB", (32, 32)).save(kept_root / "other.png")
    kept = Dataset.from_paths(kept_root, "另一数据集")
    window = EvaluationWindow(Runs(tmp_path / "runs"))
    try:
        window.show()
        browser = window.catalog_page
        assert not browser.remove_dataset_button.isEnabled()
        window.catalog.add(kept)
        browser.picker.select(kept)
        browser.scanned(scan_labelme(kept))
        browser.category.setCurrentIndex(browser.category.findText("全部有效 JSON"))
        browser.search.setText("other")
        preannotation = window.preannotation_page
        window.management_tabs.setCurrentIndex(window.preannotation_tab)
        assert not preannotation.tiled_inference.isChecked() and not preannotation.tile_rows.isEnabled()
        assert not preannotation.tile_rows.isVisible()
        preannotation.dataset.select(kept)
        preannotation.weights.input.setText("model.pt")
        requested = []
        monkeypatch.setattr(preannotation.job, "start", lambda *args, **_options: requested.append(args[-1]))
        preannotation.start()
        assert not requested[-1].tiled_inference
        preannotation.tiled_inference.setChecked(True)
        assert preannotation.tile_rows.isVisible() and preannotation.tile_columns.isVisible()
        preannotation.tile_rows.setValue(3)
        preannotation.tile_columns.setValue(4)
        preannotation.start()
        assert requested[-1].tiled_inference
        assert (requested[-1].tile_rows, requested[-1].tile_columns) == (3, 4)
        preannotation.finished((result_root.parent, [result], 1, []))
        preannotation.review.click()
        for _ in range(100):
            if browser.job.pending is None:
                break
            QTest.qWait(20)
        assert browser.job.pending is None
        assert window.management_tabs.currentIndex() == window.catalog_tab
        assert browser.picker.currentData() == result and browser.confirm_button.isVisible()
        assert browser.category.findText("待确认标注") >= 0
        assert browser.category.currentText() == "全部图片" and not browser.search.text()
        assert browser.counter.text() == "1 / 1"
        assert browser.confirm_button.text() == "确认并下一张"
        assert "已确认 0 / 1 张" in browser.job.status.text()
        assert not browser.statistics.isEnabled()

        stats = window.dataset_stats_page
        stats.dataset_picker.select(result)
        assert stats.data_source.value() == result
        browser.remove_dataset_button.click()

        assert browser.picker.currentData() is None and browser.counter.text() == "0 / 0"
        assert not browser.remove_dataset_button.isEnabled() and not preannotation.review.isEnabled()
        assert stats.dataset_picker.currentData() is None and not stats.data_source.value()
        assert list(DatasetCatalog(window.catalog.catalog.path).entries.values()) == [kept]
        assert image.is_file() and read_json(sidecar) == document
    finally:
        window.close()


def test_preannotation_review_skips_confirmed_and_resumes_after_reopen(tmp_path, qt_app):
    from PySide6.QtTest import QTest

    from pcb_evaluation.dataset_catalog import Dataset, DatasetCatalog
    from pcb_evaluation.desktop import EvaluationWindow
    from pcb_evaluation.xanylabeling import annotation_document

    root = tmp_path / "batch" / "data"
    root.mkdir(parents=True)
    images = tuple(f"{letter}.png" for letter in "abcde")
    for name in images:
        path = root / name
        Image.new("RGB", (48, 32)).save(path)
        document = annotation_document(name, (48, 32), [])
        if name in {"b.png", "d.png", "e.png"}:
            document["pcb_preannotation_pending"] = True
        write_json(path.with_suffix(".json"), document)
    write_json(root.parent / "result_manifest.json", {
        "workbench_result": "preannotation", "samples": [{"image": name} for name in images],
    })
    dataset = Dataset.from_paths(root, "预标注批次")
    DatasetCatalog(tmp_path / "datasets.json").add(dataset)

    def enter_review(window):
        window.show()
        window.management_tabs.setCurrentIndex(window.preannotation_tab)
        preannotation = window.preannotation_page
        assert preannotation.review.isEnabled()
        preannotation.review.click()
        browser = window.catalog_page
        for _ in range(100):
            if browser.job.pending is None:
                break
            QTest.qWait(20)
        assert browser.job.pending is None and browser.picker.currentData() == dataset
        return browser

    window = EvaluationWindow(Runs(tmp_path / "runs"))
    try:
        browser = enter_review(window)
        assert browser.current.image == "b.png"
        assert "已确认 2 / 5 张" in browser.job.status.text()
        browser.confirm_button.click()
        assert browser.current.image == "d.png"
        assert "已确认 3 / 5 张" in browser.job.status.text()
        assert not read_json(root / "b.json").get("pcb_preannotation_pending")
    finally:
        window.close()

    window = EvaluationWindow(Runs(tmp_path / "runs"))
    try:
        browser = enter_review(window)
        assert browser.current.image == "d.png"
        browser.confirm_button.click()
        assert browser.current.image == "e.png"
        browser.confirm_button.click()
        assert "本批次已全部确认 · 已确认 5 / 5 张" in browser.job.status.text()
        assert browser.statistics.isEnabled() and not browser.confirm_button.isVisible()
        browser.statistics.click()
        assert window.stack.currentIndex() == window.stats_group
        assert window.training_split_page.dataset_picker.currentData() == dataset
        stats = window.dataset_stats_page
        for _ in range(100):
            if stats.pending is None:
                break
            QTest.qWait(20)
        assert stats.pending is None
    finally:
        window.close()


def test_catalog_batch_rename_and_pan_keep_the_current_image_and_view(tmp_path, qt_app, monkeypatch):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QDialog, QMenu, QMessageBox

    from pcb_evaluation import catalog_page
    from pcb_evaluation.dataset_catalog import Dataset, scan_labelme
    from pcb_evaluation.desktop import EvaluationWindow
    from pcb_evaluation.xanylabeling import annotation_document, rectangle_shape

    source = tmp_path / "dataset"
    source.mkdir()
    size = (1000, 800)
    for name in ("board-a.png", "board-b.png"):
        Image.new("RGB", size).save(source / name)
    shapes = [
        {**rectangle_shape("old", (440, 350, 480, 385)), "custom": {"keep": True}},
        rectangle_shape("other", (510, 410, 550, 450)),
    ]
    sidecar = source / "board-a.json"
    write_json(sidecar, {**annotation_document("board-a.png", size, shapes), "owner": "operator"})
    other_shapes = [rectangle_shape("hidden;edge", (440, 350, 480, 385))]
    write_json(source / "board-b.json", annotation_document("board-b.png", size, other_shapes))
    actions = []

    class RenameMenu(QMenu):
        def exec(self, _position):
            actions.extend(action.text() for action in self.actions())
            return self.actions()[0]

    def enter_new_label(dialog):
        assert dialog.windowTitle() == "批量修改标签"
        assert dialog.combo.findText("hidden;edge") >= 0
        assert dialog.combo.currentText() == ""
        dialog.combo.setEditText("新标签")
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(catalog_page, "QMenu", RenameMenu)
    monkeypatch.setattr(catalog_page.AnnotationLabelDialog, "exec", enter_new_label)
    monkeypatch.setattr(QMessageBox, "question", lambda *_args: QMessageBox.StandardButton.Yes)

    window = EvaluationWindow(Runs(tmp_path / "runs"))
    try:
        window.management_tabs.setCurrentIndex(window.catalog_tab)
        window.show()
        page = window.catalog_page
        dataset = Dataset.from_paths(source)
        page.controller.add(dataset)
        page.picker.select(dataset)
        page.scanned(scan_labelme(dataset))
        page.category.setCurrentIndex(page.category.findData("old"))
        QTest.qWait(30)
        page.viewport.zoom_at(3)
        canvas = page.canvas
        horizontal, vertical = page.viewport.horizontalScrollBar(), page.viewport.verticalScrollBar()

        def at_image(x, y):
            left, top, scale, *_ = canvas._target_geometry()
            return QPoint(round(left + x * scale), round(top + y * scale))

        for mouse_button in (Qt.MouseButton.MiddleButton, Qt.MouseButton.LeftButton):
            start = at_image(500, 400)
            end = start + QPoint(28, 20)
            prior = horizontal.value(), vertical.value()
            QTest.mousePress(canvas, mouse_button, pos=start)
            QTest.mouseMove(canvas, end)
            QTest.mouseRelease(canvas, mouse_button, pos=end)
            assert horizontal.value() < prior[0] and vertical.value() < prior[1]
        view = canvas.zoom_percent, horizontal.value(), vertical.value()

        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=at_image(460, 370))
        QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ControlModifier, pos=at_image(530, 430))
        QTest.mouseClick(canvas, Qt.MouseButton.RightButton, pos=at_image(530, 430))
        assert actions == ["批量修改标签（2 个）", "删除矩形（2 个）"]
        assert page.current.image == "board-a.png" and page.category.currentText() == "全部图片"
        assert page.category.findData("新标签") >= 0
        assert (canvas.zoom_percent, horizontal.value(), vertical.value()) == view
        saved = read_json(sidecar)
        assert saved["owner"] == "operator"
        assert saved["shapes"] == [{**shape, "label": "新标签"} for shape in shapes]
        assert read_json(source / "board-b.json")["shapes"] == other_shapes

        canvas.setFocus()
        QTest.keyClick(canvas, Qt.Key.Key_Delete)
        assert read_json(sidecar)["shapes"] == []
        assert (canvas.zoom_percent, horizontal.value(), vertical.value()) == view
    finally:
        window.close()


def test_catalog_shortcuts_edit_and_recycle_only_the_current_annotation(tmp_path, qt_app, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QDialog, QMessageBox

    from pcb_evaluation import catalog_page
    from pcb_evaluation.dataset_catalog import Dataset, scan_labelme
    from pcb_evaluation.desktop import EvaluationWindow
    from pcb_evaluation.xanylabeling import annotation_document, rectangle_shape

    source = tmp_path / "dataset"
    images, labels = source / "images", source / "labels"
    images.mkdir(parents=True)
    labels.mkdir()
    for name in ("board-a.png", "board-b.png", "board-c.png"):
        Image.new("RGB", (100, 80)).save(images / name)
    polygon = {"label": "contour", "shape_type": "polygon", "points": [[32, 34], [46, 34], [39, 49]]}
    shapes = [rectangle_shape("banmian;a", (3, 3, 14, 15)), rectangle_shape("banmian;b", (16, 3, 28, 15)), polygon]
    sidecar = labels / "board-a.json"
    write_json(sidecar, annotation_document("board-a.png", (100, 80), shapes))
    write_json(labels / "board-c.json", annotation_document(
        "board-c.png", (100, 80), [rectangle_shape("banmian;updated", (3, 3, 14, 15))],
    ))
    dataset = Dataset.from_paths(source, images="images", annotations="labels")
    recycled = tmp_path / "recycled.json"
    questions, warnings = [], []
    label_prompts = []
    answer = QMessageBox.StandardButton.Yes

    def confirm(_parent, title, *_args):
        questions.append(title)
        return answer

    def select_existing_label(dialog):
        label_prompts.append((dialog.windowTitle(), dialog.combo.currentText()))
        index = dialog.combo.findText("banmian;updated")
        assert index >= 0
        dialog.combo.setCurrentIndex(index)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(QMessageBox, "question", confirm)
    monkeypatch.setattr(QMessageBox, "warning", lambda _parent, title, *_: warnings.append(title))
    monkeypatch.setattr(catalog_page.AnnotationLabelDialog, "exec", select_existing_label)
    monkeypatch.setattr(catalog_page, "recycle_file", lambda path: path.rename(recycled))

    window = EvaluationWindow(Runs(tmp_path / "runs"))
    try:
        window.management_tabs.setCurrentIndex(window.catalog_tab)
        window.show()
        window.activateWindow()
        page = window.catalog_page
        page.controller.add(dataset)
        page.picker.select(dataset)
        page.scanned(scan_labelme(dataset))
        page.files.setFocus()
        qt_app.processEvents()
        QTest.keyClick(page.files, Qt.Key.Key_D)
        assert page.current.image == "images/board-b.png"
        assert "JSON 路径：未配对" in page.details.toPlainText()
        assert "异常项：1" in page.details.toPlainText()
        QTest.keyClick(page.files, Qt.Key.Key_A)
        assert page.current.image == "images/board-a.png"
        details = page.details.toPlainText().splitlines()
        assert details[:7] == [
            "文件名：board-a.png",
            f"图片路径：{(images / 'board-a.png').resolve()}",
            f"JSON 路径：{sidecar.resolve()}",
            "尺寸：100 × 80 像素",
            "类别：banmian;a、banmian;b、contour",
            "异常项：0",
            "标注：3 个",
        ]
        assert "1. banmian;a · rectangle · 4 点" in details
        assert "3. contour · polygon · 3 点" in details

        QTest.keyClick(page.files, Qt.Key.Key_R)
        assert page.draw.isChecked() and page.canvas.hasFocus()
        QTest.keyClick(page.canvas, Qt.Key.Key_R)
        assert not page.draw.isChecked()
        page.canvas._set_selection((0,))
        QTest.keyClick(page.canvas, Qt.Key.Key_W)
        assert read_json(sidecar)["shapes"][0]["label"] == "banmian;updated"

        QTest.keyClick(page.canvas, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
        assert page.canvas.selected_shape_indices == (0, 1, 2)
        QTest.keyClick(page.canvas, Qt.Key.Key_Q)
        assert read_json(sidecar)["shapes"] == [polygon]

        page.search.setFocus()
        QTest.keyClick(page.search, Qt.Key.Key_E)
        assert page.search.text() == "e" and questions == ["删除矩形"]
        page.reset_filters()
        page.files.setFocus()
        answer = QMessageBox.StandardButton.No
        QTest.keyClick(page.files, Qt.Key.Key_E)
        assert sidecar.exists() and not recycled.exists()

        answer = QMessageBox.StandardButton.Yes
        write_json(sidecar, {**read_json(sidecar), "description": "edited externally"})
        QTest.keyClick(page.files, Qt.Key.Key_E)
        assert warnings == ["标注回收失败"] and not recycled.exists()
        page.preview_image(page.files.currentIndex())
        QTest.keyClick(page.files, Qt.Key.Key_E)
        assert recycled.exists() and not sidecar.exists()
        assert (images / "board-a.png").exists() and page.current.annotation is None
        assert not page.remove_json.isEnabled() and "缺少标注 JSON" in page.details.toPlainText()

        QTest.keyClick(page.files, Qt.Key.Key_R)
        page.canvas.rectangle_add_requested.emit([[3, 3], [16, 25]])
        assert read_json(sidecar)["shapes"][0]["label"] == "banmian;updated"
        assert not (images / "board-a.json").exists()
        assert "异常项：0" in page.details.toPlainText()
        assert label_prompts == [("修改标签", "banmian;a"), ("新增矩形", "banmian;updated")]
    finally:
        window.close()


def test_catalog_annotation_label_dialog_matches_substrings_and_accepts_new_labels(qt_app):
    from PySide6.QtWidgets import QDialogButtonBox

    from pcb_evaluation.catalog_page import AnnotationLabelDialog

    dialog = AnnotationLabelDialog(None, "新增矩形", "标签名称", ["banmian;yiwu", "hanmian;weld"])
    try:
        combo = dialog.combo
        confirm = dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok)
        assert combo.currentIndex() == -1 and not confirm.isEnabled()
        completer = combo.completer()
        completer.setCompletionPrefix("YIW")
        matches = completer.completionModel()
        assert matches.rowCount() == 1
        assert matches.index(0, 0).data() == "banmian;yiwu"
        combo.setEditText("  ")
        assert not confirm.isEnabled()
        combo.setEditText("banmian;new")
        assert confirm.isEnabled() and combo.findText("banmian;new") == -1
    finally:
        dialog.close()


def test_catalog_annotation_label_defaults_to_last_successful_label_per_dataset(tmp_path, qt_app, monkeypatch):
    from pathlib import Path

    from PySide6.QtCore import QSignalBlocker
    from PySide6.QtWidgets import QDialog, QMessageBox

    from pcb_evaluation import catalog_page
    from pcb_evaluation.dataset_catalog import Dataset, scan_labelme
    from pcb_evaluation.desktop import EvaluationWindow

    datasets = [Dataset.from_paths(tmp_path / name) for name in ("first", "second")]
    for dataset in datasets:
        source = Path(dataset.root)
        source.mkdir()
        Image.new("RGB", (32, 32)).save(source / "board.png")

    responses = [
        ("", "hanmian;yanghua", True),
        ("hanmian;yanghua", None, True),
        ("hanmian;yanghua", "cancelled", False),
        ("hanmian;yanghua", "failed-to-save", True),
        ("hanmian;yanghua", "banmian;yiwu", True),
        ("", "second-dataset", True),
        ("banmian;yiwu", None, False),
    ]

    def choose(dialog):
        initial, replacement, accepted = responses.pop(0)
        assert dialog.combo.currentText() == initial
        assert dialog.combo.lineEdit().selectedText() == initial
        if replacement is not None:
            dialog.combo.setEditText(replacement)
        return QDialog.DialogCode.Accepted if accepted else QDialog.DialogCode.Rejected

    def fail_write(*_args, **_kwargs):
        raise OSError("could not write annotation")

    monkeypatch.setattr(catalog_page.AnnotationLabelDialog, "exec", choose)
    monkeypatch.setattr(QMessageBox, "warning", lambda *_args: None)
    window = EvaluationWindow(Runs(tmp_path / "runs"))
    try:
        page = window.catalog_page
        window.catalog.add(*datasets)

        def open_dataset(dataset):
            with QSignalBlocker(page.picker):
                page.picker.select(dataset)
            page.scanned(scan_labelme(dataset))

        points = [[3, 4], [12, 14]]
        open_dataset(datasets[0])
        page.add_rectangle(points)
        page.add_rectangle(points)
        assert [shape["label"] for shape in page.document["shapes"]] == ["hanmian;yanghua"] * 2
        page.canvas._set_selection((0, 1))
        page.rename_shape()
        with monkeypatch.context() as failure:
            failure.setattr(catalog_page, "write_json", fail_write)
            page.rename_shape()
        page.rename_shape()
        assert [shape["label"] for shape in page.document["shapes"]] == ["banmian;yiwu"] * 2

        open_dataset(datasets[1])
        page.add_rectangle(points)
        assert page.document["shapes"][0]["label"] == "second-dataset"
        open_dataset(datasets[0])
        page.add_rectangle(points)
        assert not responses and len(page.document["shapes"]) == 2
    finally:
        window.close()


def test_catalog_annotation_label_dialog_tab_completes_unique_matches_without_saving(qt_app):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from pcb_evaluation.catalog_page import AnnotationLabelDialog

    dialog = AnnotationLabelDialog(None, "新增矩形", "标签名称", ["hanmian;yanghua", "hanmian;weld"])
    try:
        dialog.show()
        qt_app.processEvents()
        combo = dialog.combo
        editor = combo.lineEdit()
        completer = combo.completer()

        combo.setEditText("HANMIAN;yang")
        QTest.keyClick(editor, Qt.Key.Key_Tab)
        assert combo.currentText() == "hanmian;yanghua"
        assert combo.currentIndex() == combo.findText("hanmian;yanghua")
        assert dialog.isVisible()

        combo.setEditText("hanmian;yangh")
        QTest.keyClick(editor, Qt.Key.Key_Tab)
        assert combo.currentText() == "hanmian;yanghua"

        combo.setEditText("hanmian;we")
        completer.setCompletionPrefix(combo.currentText())
        completer.complete()
        popup = completer.popup()
        assert popup.isVisible()
        QTest.keyClick(popup, Qt.Key.Key_Tab)
        assert combo.currentText() == "hanmian;weld"
        assert dialog.isVisible() and not popup.isVisible()

        combo.setEditText("hanmian")
        completer.setCompletionPrefix(combo.currentText())
        completer.complete()
        popup.setCurrentIndex(completer.completionModel().index(0, 0))
        QTest.keyClick(popup, Qt.Key.Key_Tab)
        assert combo.currentText() == "hanmian"
        assert dialog.isVisible() and not popup.isVisible()

        combo.setFocus()
        combo.setEditText("hanmian;new")
        QTest.keyClick(editor, Qt.Key.Key_Tab)
        assert combo.currentText() == "hanmian;new"
        assert dialog.isVisible()
    finally:
        dialog.close()


def test_window_waits_for_active_dataset_scan_after_confirming_exit(tmp_path, qt_app, monkeypatch):
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QMessageBox
    from pcb_evaluation import dataset_stats_page
    from pcb_evaluation.desktop import EvaluationWindow

    started, stopping, finish = Event(), Event(), Event()

    def scan(_directory, cancel, *, progress, workers):
        started.set()
        assert cancel.wait(5)
        stopping.set()
        assert finish.wait(5)

    prompts = []
    choice = QMessageBox.StandardButton.No

    def confirm(_window, _title, message, *_):
        prompts.append(message)
        return choice

    monkeypatch.setattr(dataset_stats_page, "scan_dataset", scan)
    monkeypatch.setattr(QMessageBox, "question", confirm)
    window = EvaluationWindow(Runs(tmp_path / "runs"))
    window.show()
    window.timer.setInterval(10)
    try:
        window.dataset_stats_page.data_source.input.setText(str(tmp_path))
        window.dataset_stats_page.start_scan()
        assert started.wait(5)
        assert not window.close()
        assert "数据统计" in prompts[-1]
        assert not window.dataset_stats_page.cancel.is_set()

        choice = QMessageBox.StandardButton.Yes
        assert not window.close()
        assert stopping.wait(5)
        assert window.isVisible()
        assert not window.centralWidget().isEnabled()
        finish.set()
        for _ in range(100):
            if not window.isVisible():
                break
            QTest.qWait(20)
        assert not window.isVisible()
        assert len(prompts) == 2
    finally:
        finish.set()
        choice = QMessageBox.StandardButton.Yes
        window.close()


def test_saved_comparison_rejects_zero_matches_until_image_source_is_verified(tmp_path, qt_app):
    from time import monotonic, sleep

    from pcb_evaluation.dataset_catalog import Dataset
    from pcb_evaluation.desktop import EvaluationWindow

    source, annotations = tmp_path / "images", tmp_path / "labels"
    source.mkdir()
    annotations.mkdir()
    image = source / "board.png"
    Image.new("RGB", (16, 16)).save(image)
    store = Runs(tmp_path / "runs")
    run_id = "000000000001"
    write_json(store.directory(run_id) / "manifest.json", {
        "id": run_id, "source": str(source), "created_at": "2026-12-01", "status": "completed",
        "weights": "detector.pt", "weights_sha256": "test", "inference": {"imgsz": 640, "conf": 0.25, "iou": 0.7},
        "images": [{"image": image.name, "state": "ok", "boxes": 0, "size": [16, 16], "version": file_version(image)}],
    })
    other_source = tmp_path / "other-images"
    other_source.mkdir()
    other_run = "000000000002"
    manifest = store.manifest(run_id)
    write_json(store.directory(other_run) / "manifest.json", {
        **manifest, "id": other_run, "source": str(other_source), "created_at": "2026-11-01",
    })
    window = EvaluationWindow(store)
    try:
        window.comparison_tabs.setCurrentIndex(1)
        assert window.comparison_tabs.widget(0).isAncestorOf(window.tile_weights)
        assert window.comparison_tabs.widget(1).isAncestorOf(window.run_selector)
        assert str(source) in window.comparison_source.text()
        assert not window.source.input.text() and not window.annotations.input.text()
        window.annotations.input.setText(str(annotations))

        def check_pairing():
            window.check_comparison_button.click()
            deadline = monotonic() + 5
            while window.comparison_preview.pending is not None and monotonic() < deadline:
                qt_app.processEvents()
                sleep(0.02)
            assert window.comparison_preview.pending is None

        assert not window.calculate_button.isEnabled()
        check_pairing()
        assert "零配对" in window.comparison_preview.status.text()
        assert not window.calculate_button.isEnabled()
        with pytest.raises(ValueError, match="没有有效的同图人工 JSON"):
            store.calculate(run_id, {"annotations": str(annotations)})

        dataset = Dataset.from_paths(tmp_path, images="images", annotations="labels")
        window.catalog.add(dataset)
        window.annotation_datasets.select(dataset)
        check_pairing()
        assert "缺 JSON 1 张" in window.comparison_preview.status.text()
        assert window.calculate_button.isEnabled()
        report = store.calculate(run_id, {"annotations": str(annotations), "dataset": dataset})
        assert report["summary"]["confirmed_ok"] == 1
        assert report["images"][0]["truth"] == []

        write_json(annotations / "reviewed.json", {"imagePath": "board.png", "shapes": [
            {"label": "hanmian", "shape_type": "rectangle", "points": [[1, 1], [8, 8]]},
        ]})
        report = store.calculate(run_id, {"annotations": str(annotations), "dataset": dataset})
        assert report["overall"]["fn"] == 1
        assert report["images"][0]["annotation"] == "reviewed.json"
        window.run_selector.setCurrentIndex(window.run_selector.findData(other_run))
        assert str(other_source) in window.comparison_source.text()
        assert not window.annotations.input.text() and window.annotation_datasets.selected_dataset() is None
        assert not window.check_comparison_button.isEnabled()
    finally:
        window.close()


def test_tile_comparison_runs_selected_crops_and_counts_missing_labels_as_ok(tmp_path, qt_app, monkeypatch):
    from time import monotonic, sleep
    from types import SimpleNamespace

    import numpy as np

    from pcb_evaluation import evaluation
    from pcb_evaluation.dataset_catalog import Dataset
    from pcb_evaluation.desktop import EvaluationWindow
    from pcb_evaluation.xanylabeling import annotation_document, rectangle_shape

    source = tmp_path / "dataset"
    images, labels = source / "images" / "batch", source / "labels"
    images.mkdir(parents=True)
    labels.mkdir()
    names = ["defect", "ok", "okquiet", "missing", "missingquiet", "pending"]
    for name in names:
        Image.new("RGB", (32, 24), (0 if name.endswith("quiet") else 255, 0, 0)).save(images / f"{name}.png")
    manual = labels / "defect-manual.json"
    write_json(manual, annotation_document("batch/defect.png", (32, 24), [
        rectangle_shape("hanmian;yanghua", (1, 1, 12, 14)),
    ]))
    for name in ("ok", "okquiet", "pending"):
        document = annotation_document(f"batch/{name}.png", (32, 24), [])
        if name == "pending":
            document["pcb_preannotation_pending"] = True
        write_json(labels / f"{name}.json", document)
    original = manual.read_bytes()
    weights = tmp_path / "detector.pt"
    weights.write_bytes(b"test weights")
    calls = []

    class Detector:
        task = "detect"
        names = {0: "hanmian"}

        def __init__(self, model_path):
            assert model_path == str(weights)

        def predict(self, source, **options):
            assert isinstance(source, Image.Image) and source.size == (32, 24)
            assert options["conf"] == 0.31
            calls.append(source.size)
            hit = bool(source.getpixel((0, 0))[0])

            def tensor(values):
                return SimpleNamespace(cpu=lambda: np.asarray(values))

            boxes = SimpleNamespace(xyxy=tensor([[1, 1, 12, 14]] if hit else []),
                                    conf=tensor([0.9] if hit else []), cls=tensor([0] if hit else []))
            return [SimpleNamespace(orig_shape=(24, 32), boxes=boxes, names=self.names)]

    monkeypatch.setattr(evaluation, "yolo_factory", lambda: Detector)
    store = Runs(tmp_path / "runs")
    window = EvaluationWindow(store)
    try:
        dataset = Dataset.from_paths(source, images="images", annotations="labels")
        window.catalog.add(dataset)
        assert window.comparison_tabs.currentIndex() == 0
        window.tile_datasets.select(dataset)
        window.tile_weights.input.setText(str(weights))
        window.tile_inference_inputs["conf"].setValue(0.31)
        window.tile_button.click()
        run_id = window.active_run
        assert run_id, window.tile_status.text()
        deadline = monotonic() + 10
        while window.active_run and monotonic() < deadline:
            window.poll()
            sleep(0.02)
        assert window.active_run is None
        assert store.status(run_id)["status"] == "completed", window.tile_status.text()
        report = store.report(run_id, "latest")
        assert window.report == report and window.evaluation_tabs.currentIndex() == window.report_index
        assert len(calls) == len(names)
        assert report["parameters"]["grid"] == [1, 1] and report["parameters"]["label_level"] == "coarse"
        assert [report["overall"][key] for key in ("tp", "fp", "fn")] == [1, 2, 0]
        assert {key: report["summary"][key] for key in ("evaluated", "evaluated_missing_annotations", "pending",
                                                        "confirmed_ok", "ok_with_predictions")} == {
            "evaluated": 5, "evaluated_missing_annotations": 2, "pending": 1,
            "confirmed_ok": 4, "ok_with_predictions": 2,
        }
        rows = {item["image"]: item for item in report["images"]}
        assert rows["batch/defect.png"]["truth"][0]["full_label"] == "hanmian;yanghua"
        for name in ("missing", "missingquiet"):
            assert rows[f"batch/{name}.png"]["annotation_missing"]
            assert rows[f"batch/{name}.png"]["truth"] == [] and not rows[f"batch/{name}.png"]["problems"]
        assert read_json(store.directory(run_id) / "predictions/batch/defect.json")["shapes"][0]["label"] == "hanmian"
        assert manual.read_bytes() == original
        assert not list(images.glob("*.json"))

        write_json(labels / "missing-reviewed.json", annotation_document("batch/missing.png", (32, 24), [
            rectangle_shape("hanmian;yanghua", (1, 1, 12, 14)),
        ]))
        refreshed = store.calculate(run_id, {"annotations": str(labels)})
        assert refreshed["overall"]["tp"] == 2
        assert refreshed["summary"]["evaluated_missing_annotations"] == 1
        assert len(calls) == len(names)
    finally:
        store.cancel.set()
        store.executor.shutdown(wait=True)
        window.close()


def test_cancelled_inference_persists_interrupted_status(tmp_path, monkeypatch):
    from pcb_evaluation import evaluation

    source = tmp_path / "images"
    source.mkdir()
    for name in ("a.png", "b.png"):
        Image.new("RGB", (8, 8)).save(source / name)
    weights = tmp_path / "detector.pt"
    weights.write_bytes(b"test weights")
    predicting, finish = Event(), Event()
    predictions = []

    class Detector:
        task = "detect"

        def __init__(self, _weights):
            pass

    def predict(_model, _rgb, name, _options):
        predictions.append(name)
        predicting.set()
        assert finish.wait(5)
        return {"shapes": [], "imageWidth": 8, "imageHeight": 8}

    monkeypatch.setattr(evaluation, "yolo_factory", lambda: Detector)
    monkeypatch.setattr(evaluation.grid, "predict_grid", predict)
    store = Runs(tmp_path / "runs")
    run = store.start({"source": str(source), "weights": str(weights)})
    try:
        assert predicting.wait(5)
        assert store.tasks.active_names() == ("推理或补分类",)
        store.tasks.request_stop()
    finally:
        finish.set()
        store.executor.shutdown(wait=True)

    assert len(predictions) == 1
    assert store.manifest(run["id"])["status"] == "interrupted"
    assert not store.tasks.has_work()
