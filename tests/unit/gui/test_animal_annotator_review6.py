"""Animal Annotator fixes from GLIDER Review 6 (LL-63)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import QProcess, QRect, QSettings

from glider.gui.animal_annotator import grid_page, train_dialog
from glider.gui.animal_annotator.availability import TRAINING_DEPS_NOTICE
from glider.gui.animal_annotator.grid_page import GridPage
from glider.gui.animal_annotator.train_dialog import TrainDialog
from glider.gui.animal_annotator.window import AnimalAnnotatorWindow, SamWorker
from glider.gui.widgets.eta import EtaTracker
from glider.vision.training.project import FrameRecord, StudioProject
from tests.unit.gui.test_animal_annotator import MOUSE
from tests.unit.vision.test_annotator_core import _label_all


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _window(qtbot, tmp_path) -> AnimalAnnotatorWindow:
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    w = AnimalAnnotatorWindow(settings=settings)
    qtbot.addWidget(w)
    w.show()
    qtbot.waitExposed(w)
    return w


@pytest.fixture
def window(qtbot, tmp_path):
    return _window(qtbot, tmp_path)


# ----------------------------------------------------------------------
# 1. no project: real ways forward, not a pointer to the File menu
# ----------------------------------------------------------------------


def test_no_project_offers_new_and_open(window):
    grid = window._grid
    assert grid._body.currentIndex() == 2
    assert grid.empty_new_btn.isVisible() and grid.empty_new_btn.isEnabled()
    assert grid.empty_open_btn.isVisible() and grid.empty_open_btn.isEnabled()
    assert "File menu" not in grid.gallery.empty_text
    # The File menu items stay.
    assert [a.text() for a in window._file_actions][:2] == ["New Project…", "Open Project…"]


def test_empty_buttons_reach_the_window_dialogs(qtbot, tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr(
        AnimalAnnotatorWindow, "_open_project_dialog", lambda self: opened.append("open")
    )
    monkeypatch.setattr(AnimalAnnotatorWindow, "_new_project", lambda self: opened.append("new"))
    w = _window(qtbot, tmp_path)
    w._grid.empty_open_btn.click()
    w._grid.empty_new_btn.click()
    assert opened == ["open", "new"]


def test_opening_a_project_leaves_the_no_project_page(window, tmp_path):
    project = StudioProject.create(tmp_path / "proj", "Test", MOUSE)
    window.open_project(project.folder)
    assert window._grid._body.currentIndex() == 1  # no images yet: Add Images


# ----------------------------------------------------------------------
# 2. training's next step: track videos with the model
# ----------------------------------------------------------------------


def test_track_videos_with_the_trained_model(qtbot, window, tmp_path, monkeypatch):
    monkeypatch.setattr(train_dialog, "training_available", lambda: True)
    project = StudioProject.create(tmp_path / "proj", "Test", MOUSE)
    window.open_project(project.folder)
    window._train()
    dialog = window._train_dialog
    assert not dialog._track_btn.isEnabled()

    run = project.folder / "runs" / "train-1"
    best = run / "weights" / "best.pt"
    best.parent.mkdir(parents=True)
    best.write_bytes(b"weights")
    dialog._run_dir = run
    dialog._process = MagicMock(spec=QProcess)
    dialog._finish(ok=True)

    assert dialog._track_btn.isEnabled()
    status = dialog._status.text()
    assert str(best) in status and "Track videos with this model" in status
    with qtbot.waitSignal(window.track_videos_requested) as blocker:
        dialog._track_btn.click()
    assert blocker.args == [best]
    assert isinstance(blocker.args[0], Path)


def test_track_button_stays_off_without_best_pt(qtbot, tmp_path, monkeypatch):
    monkeypatch.setattr(train_dialog, "training_available", lambda: True)
    project = StudioProject.create(tmp_path / "proj", "Test", MOUSE)
    dialog = TrainDialog(project)
    qtbot.addWidget(dialog)
    dialog._run_dir = project.folder / "runs" / "train-1"
    dialog._process = MagicMock(spec=QProcess)
    dialog._finish(ok=False)
    assert not dialog._track_btn.isEnabled()


# ----------------------------------------------------------------------
# 3. time left
# ----------------------------------------------------------------------


def test_training_progress_shows_time_left(qtbot, tmp_path):
    project = StudioProject.create(tmp_path / "proj", "Test", MOUSE)
    dialog = TrainDialog(project)
    qtbot.addWidget(dialog)
    clock = _Clock()
    dialog._eta = EtaTracker(clock)
    dialog._progress.setRange(0, 100)

    dialog._note_epoch("      1/100      1.2G      2.31  ")
    assert dialog._progress.format() == "Epoch 1 of 100"  # nothing completed yet
    clock.now += 4
    dialog._note_epoch("      1/100      1.2G      2.10  ")
    assert dialog._progress.format() == "Epoch 1 of 100"
    clock.now += 2  # epoch 1 took 6 s in all
    dialog._note_epoch("      2/100      1.2G      2.01  ")
    assert dialog._progress.format() == "Epoch 2 of 100 · about 10 min left"
    clock.now = 6 * 11
    dialog._note_epoch("     12/100      1.2G      1.50  ")
    assert dialog._progress.format() == "Epoch 12 of 100 · about 9 min left"


def test_extraction_progress_shows_time_left(qtbot):
    grid = GridPage()
    qtbot.addWidget(grid)
    clock = _Clock()
    grid.set_busy(True, "1 of 2: a.avi")
    grid._eta = EtaTracker(clock)
    grid.set_progress(0, 200)
    assert grid.status_text.text() == "1 of 2: a.avi"
    clock.now += 3
    grid.set_progress(1, 200)
    assert grid.status_text.text() == "1 of 2: a.avi · about 10 min left"
    # The next video is a new count: no carried-over estimate.
    grid.set_busy(True, "2 of 2: b.avi")
    grid.set_progress(0, 200)
    assert grid.status_text.text() == "2 of 2: b.avi"


# ----------------------------------------------------------------------
# 4. the grid says which split each video is in
# ----------------------------------------------------------------------


def test_video_filter_shows_each_whole_videos_split(qtbot, tmp_path):
    project = StudioProject.create(tmp_path / "proj", "Test", MOUSE)
    project.videos["arena"] = "/v/arena.avi"
    project.videos["arena2"] = "/v/arena2.avi"
    project.frames += [
        FrameRecord("arena_0", "arena", 0, split="train"),
        FrameRecord("arena_1", "arena", 1, split="val"),
        FrameRecord("arena2_0", "arena2", 0, split="val"),
    ]
    grid = GridPage()
    qtbot.addWidget(grid)
    grid.set_project(project)
    labels = [a.text() for a in grid.video_menu.actions() if a.isCheckable()]
    assert labels == ["All videos", "arena.avi", "arena2.avi (val)"]


# ----------------------------------------------------------------------
# 5. fits a 1280 x 800 screen
# ----------------------------------------------------------------------


def test_window_opens_inside_a_1280x800_screen(qtbot, tmp_path, monkeypatch):
    from glider.gui.shell import app_shell

    usable = QRect(0, 0, 1280, 800 - 48)  # a 1280 x 800 laptop less its taskbar
    monkeypatch.setattr(app_shell, "primary_available_geometry", lambda: usable)
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    w = AnimalAnnotatorWindow(settings=settings)
    qtbot.addWidget(w)
    assert usable.contains(w.geometry())
    assert w.minimumWidth() <= usable.width() and w.minimumHeight() <= usable.height()
    assert w.minimumSizeHint().height() <= usable.height()


# ----------------------------------------------------------------------
# 6. training dependencies
# ----------------------------------------------------------------------


def test_missing_ultralytics_is_said_up_front(qtbot, tmp_path, monkeypatch):
    monkeypatch.setattr(grid_page, "training_available", lambda: False)
    w = _window(qtbot, tmp_path)
    grid = w._grid
    assert grid.deps_notice.isVisible()
    assert TRAINING_DEPS_NOTICE in grid.deps_notice.text()

    project = StudioProject.create(tmp_path / "proj", "Test", MOUSE)
    w.open_project(project.folder)
    assert grid.add_btn.isEnabled()  # labelling still works
    assert not grid.train_btn.isEnabled()
    assert grid.train_btn.toolTip() == TRAINING_DEPS_NOTICE
    grid.set_busy(True, "x")
    grid.set_busy(False)
    assert not grid.train_btn.isEnabled()  # busy ending does not switch it back on
    assert grid.deps_notice.isVisible()


def test_train_button_on_when_ultralytics_is_there(qtbot, tmp_path, monkeypatch):
    monkeypatch.setattr(grid_page, "training_available", lambda: True)
    grid = GridPage()
    qtbot.addWidget(grid)
    grid.set_project(StudioProject.create(tmp_path / "proj", "Test", MOUSE))
    assert grid.train_btn.isEnabled()
    assert grid.deps_notice.isHidden()


def test_train_dialog_refuses_to_start_without_ultralytics(qtbot, tmp_path, monkeypatch):
    monkeypatch.setattr(train_dialog, "training_available", lambda: False)
    project = StudioProject.create(tmp_path / "proj", "Test", MOUSE)
    project.videos["a"] = "/v/a.avi"
    project.frames += [FrameRecord(f"a_{i}", "a", i, split="train") for i in range(3)]
    _label_all(project, project.frames)

    started = []
    monkeypatch.setattr(QProcess, "start", lambda *a, **k: started.append(a))
    dialog = TrainDialog(project)
    qtbot.addWidget(dialog)
    assert not dialog._start_btn.isEnabled()
    assert TRAINING_DEPS_NOTICE in dialog._status.text()
    dialog._start()  # even if called directly
    assert not dialog.running and not started
    assert not (project.folder / "data.yaml").exists()


# ----------------------------------------------------------------------
# 7. SAM download notice
# ----------------------------------------------------------------------


class _FakeSegmenter:
    on_disk = False

    def __init__(self, model):
        self.model = model

    def weights_on_disk(self) -> bool:
        return self.on_disk

    def load(self) -> None:
        raise ImportError("stop here")


@pytest.mark.parametrize(("on_disk", "expected"), [(False, "Downloading"), (True, "Loading")])
def test_sam_first_use_says_it_is_downloading(monkeypatch, on_disk, expected):
    from glider.vision.training import sam

    monkeypatch.setattr(_FakeSegmenter, "on_disk", on_disk)
    monkeypatch.setattr(sam, "SamSegmenter", _FakeSegmenter)
    worker = SamWorker()
    statuses = []
    worker.status.connect(lambda _r, text: statuses.append(text))
    worker.run(1, "mobile_sam.pt", "k", None, [], [], None)
    assert statuses[0].startswith(expected)
    if not on_disk:
        assert statuses[0] == (
            "Downloading Segment Anything model (MobileSAM, about 39 MB) — first use only…"
        )
