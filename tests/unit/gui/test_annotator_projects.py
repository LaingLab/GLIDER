"""LL-116: getting from one annotator project to another, once one is open."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QSettings

from glider.gui.animal_annotator.window import MAX_RECENT, AnimalAnnotatorWindow
from glider.vision.training.project import StudioProject
from tests.unit.gui.test_animal_annotator import MOUSE


def _settings(tmp_path) -> QSettings:
    return QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)


@pytest.fixture
def window(qtbot, tmp_path):
    w = AnimalAnnotatorWindow(settings=_settings(tmp_path))
    qtbot.addWidget(w)
    return w


def _projects(tmp_path, *names):
    return [StudioProject.create(tmp_path / n, n, MOUSE) for n in names]


def _menu_texts(menu):
    return [a.text() for a in menu.actions() if not a.isSeparator()]


def test_the_switcher_is_there_once_a_project_is_open(window, tmp_path):
    (a,) = _projects(tmp_path, "Alpha")
    assert not window._grid.project_btn.isVisibleTo(window)
    window.open_project(a.folder)
    assert window._grid.project_btn.isVisibleTo(window)
    texts = _menu_texts(window._grid.project_menu)
    assert texts[:2] == ["New Project…", "Open Project…"]
    assert texts[-1] == "Close Project"


def test_the_switcher_lists_other_recent_projects_and_opens_them(window, tmp_path):
    a, b = _projects(tmp_path, "Alpha", "Beta")
    window.open_project(a.folder)
    window.open_project(b.folder)
    menu = window._grid.project_menu
    texts = _menu_texts(menu)
    assert "Alpha" in texts and "Beta" not in texts  # not the one already open
    next(a_ for a_ in menu.actions() if a_.text() == "Alpha").trigger()
    assert window._project.name == "Alpha"


def test_new_and_open_from_the_switcher_reach_the_dialogs(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QDialog, QFileDialog

    from glider.gui.animal_annotator import window as window_module

    (a,) = _projects(tmp_path, "Alpha")
    window.open_project(a.folder)
    seen = []
    monkeypatch.setattr(
        QFileDialog,
        "getExistingDirectory",
        lambda *a, **k: seen.append("open") or "",
    )
    monkeypatch.setattr(
        window_module.NewProjectDialog,
        "exec",
        lambda self: seen.append("new") or QDialog.DialogCode.Rejected,
    )
    for action in window._grid.project_menu.actions()[:2]:
        action.trigger()
    assert seen == ["new", "open"]
    assert window._project.name == "Alpha"  # cancelling both leaves it open


def test_close_project_goes_back_and_stays_closed_next_launch(qtbot, tmp_path):
    settings = _settings(tmp_path)
    (a,) = _projects(tmp_path, "Alpha")
    first = AnimalAnnotatorWindow(settings=settings)
    qtbot.addWidget(first)
    first.open_project(a.folder)
    first.close_project()
    assert first._project is None
    assert first._grid._body.currentIndex() == 2  # the no-project page
    second = AnimalAnnotatorWindow(settings=settings)
    qtbot.addWidget(second)
    assert second._project is None
    # ...with the project one click away.
    assert [b.text() for b in second._grid.recent_buttons] == ["Alpha"]
    second._grid.recent_buttons[0].click()
    assert second._project is not None and second._project.name == "Alpha"


def test_recent_projects_are_newest_first_deduplicated_and_capped(window, tmp_path):
    projects = _projects(tmp_path, *[f"P{i}" for i in range(MAX_RECENT + 2)])
    for p in projects:
        window.open_project(p.folder)
    window.open_project(projects[0].folder)
    names = [n for n, _ in window.recent_projects()]
    assert names[0] == "P0"
    assert len(names) == MAX_RECENT and len(set(names)) == MAX_RECENT


def test_a_deleted_project_drops_out_of_recent(window, tmp_path):
    import shutil

    a, b = _projects(tmp_path, "Alpha", "Beta")
    window.open_project(a.folder)
    window.open_project(b.folder)
    shutil.rmtree(a.folder)
    assert [n for n, _ in window.recent_projects()] == ["Beta"]


def test_file_menu_has_open_recent_and_close(window, tmp_path):
    a, b = _projects(tmp_path, "Alpha", "Beta")
    window.open_project(a.folder)
    window.open_project(b.folder)
    assert window._close_action.isEnabled()
    recent = _menu_texts(window._recent_menu)
    assert len(recent) == 1 and recent[0].startswith("Alpha")
    window._recent_menu.actions()[0].trigger()
    assert window._project.name == "Alpha"
    window._close_action.trigger()
    assert window._project is None and not window._close_action.isEnabled()


def test_no_switching_while_frames_are_being_extracted(window, tmp_path):
    (a,) = _projects(tmp_path, "Alpha")
    window.open_project(a.folder)
    window._grid.set_busy(True, "Extracting")
    assert not window._grid.project_btn.isEnabled()
    window._grid.set_busy(False)
    assert window._grid.project_btn.isEnabled()


def test_corrupt_recent_setting_is_ignored(tmp_path, qtbot):
    settings = _settings(tmp_path)
    settings.setValue("animal_annotator/recent_projects", "{not json")
    w = AnimalAnnotatorWindow(settings=settings)
    qtbot.addWidget(w)
    assert w.recent_projects() == []
