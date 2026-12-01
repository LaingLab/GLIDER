"""MainWindow run lifecycle, file handling and dirty tracking (LL-92, LL-107)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox

from glider.core.experiment_session import ExperimentSession, SessionState
from glider.core.glider_core import GliderCore
from glider.gui import main_window as mw_module
from glider.gui.main_window import PAGE_EXPERIMENT, MainWindow

pytestmark = pytest.mark.usefixtures("qtbot")


def _no_dialogs(monkeypatch):
    for name in ("critical", "warning", "information"):
        monkeypatch.setattr(QMessageBox, name, lambda *a, **k: None)


def _save(tmp_path, name, zones=None) -> str:
    session = ExperimentSession()
    session.metadata.name = name
    if zones is not None:
        session.zones.zones = zones
    path = tmp_path / f"{name}.glider"
    session.save(str(path))
    return str(path)


# --- double Start -------------------------------------------------------------


async def test_a_second_start_while_the_first_is_starting_makes_no_folder(tmp_path, monkeypatch):
    # LL-92: state stays IDLE while the first Start connects, so a double tap
    # made a second run folder and moved the recorders into it.
    core = create_autospec(GliderCore, instance=True)
    core.state = SessionState.IDLE
    core.is_experiment_busy = False
    release = asyncio.Event()

    async def slow_start():
        await release.wait()

    core.start_experiment.side_effect = slow_start

    w = MainWindow.__new__(MainWindow)
    w._core = core
    w._manual_run_busy = False
    w._run_header = None
    w._live_run_folder = None
    w._start_in_flight = False
    w._show_status_message = lambda *a, **k: None
    w._notify_user = lambda *a, **k: pytest.fail(f"unexpected dialog: {a}")
    made: list[Path] = []

    def prepare():
        folder = tmp_path / f"run{len(made) + 1}"
        folder.mkdir()
        made.append(folder)
        return folder

    w._prepare_run_folder = prepare
    monkeypatch.setattr(
        mw_module,
        "compute_readiness",
        lambda _core: SimpleNamespace(missing_field=None, identity_message=None),
    )

    first = asyncio.ensure_future(w._start_async())
    await asyncio.sleep(0)
    # The second tap must return at once, not queue a second start behind it.
    await asyncio.wait_for(w._start_async(), timeout=2.0)
    release.set()
    await first

    assert made == [tmp_path / "run1"]
    assert w._live_run_folder == tmp_path / "run1"
    core.set_recording_directory.assert_called_once_with(tmp_path / "run1")
    core.start_experiment.assert_awaited_once()


# --- the Pi's Switch to Desktop ----------------------------------------------


def test_switch_to_desktop_builds_the_menus(qtbot, main_window_factory):
    # LL-107: the gear (New/Open/Save/Exit) is hidden by the switch and a
    # runner launch never built the menus, so nothing could save or undo.
    w = main_window_factory(desktop_mode=False)
    assert w._menus == []
    w._switch_to_desktop_mode()

    titles = [m.title().replace("&", "") for m in w._menus]
    assert {"File", "Edit"} <= set(titles)
    file_menu = w._menus[titles.index("File")]
    texts = {a.text().replace("&", "") for a in file_menu.actions()}
    assert {"New", "Open...", "Save", "Save As...", "Exit"} <= texts
    assert hasattr(w, "_undo_action")


# --- opening a file ----------------------------------------------------------


def test_a_file_with_a_bad_zone_leaves_the_open_experiment_alone(
    qtbot, main_window_factory, tmp_path, monkeypatch
):
    _no_dialogs(monkeypatch)
    w = main_window_factory()
    good = _save(tmp_path, "good")
    assert w._load_experiment_path(good)
    session_before = w._core.session
    zones_before = w._zone_config

    bad = _save(tmp_path, "bad", zones=[{"id": "z", "shape": "hexagon", "vertices": []}])
    assert not w._load_experiment_path(bad)

    assert w._core.session is session_before
    assert w._zone_config is zones_before
    assert w._file_watcher.path == good


def test_a_failure_after_the_swap_leaves_a_consistent_empty_experiment(
    qtbot, main_window_factory, tmp_path, monkeypatch
):
    _no_dialogs(monkeypatch)
    w = main_window_factory()
    path = _save(tmp_path, "boom")

    def explode():
        raise RuntimeError("graph failed")

    monkeypatch.setattr(w, "_populate_graph_from_session", explode)
    assert not w._load_experiment_path(path)

    assert w._core.session.file_path is None
    assert w._file_watcher.path is None
    assert not w._graph_view.nodes


def test_open_clears_the_properties_form(qtbot, main_window_factory, tmp_path, monkeypatch):
    _no_dialogs(monkeypatch)
    w = main_window_factory()
    w._node_editor._on_node_created("Delay", 0, 0)
    node_id = w._core.session.flow.nodes[0].id
    w._node_editor._on_node_selected(node_id)
    assert w._node_editor.shown_node_id == node_id

    monkeypatch.setattr(w, "_check_save", lambda: True)
    assert w._load_experiment_path(_save(tmp_path, "other"))

    assert w._node_editor.shown_node_id is None


def test_save_as_adds_the_extension_a_bare_name_lacks(
    qtbot, main_window_factory, tmp_path, monkeypatch
):
    w = main_window_factory()
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "exp1"), "")
    )
    assert w._on_save_as()
    assert (tmp_path / "exp1.glider").exists()
    assert not (tmp_path / "exp1").exists()


# --- the Experiment tab ------------------------------------------------------


def test_the_experiment_tab_is_rebuilt_when_the_session_is_replaced(
    qtbot, main_window_factory, monkeypatch
):
    w = main_window_factory()
    w._show_experiment_tab()
    assert w._stack.currentIndex() == PAGE_EXPERIMENT
    assert w._experiment_page.built_sections()

    monkeypatch.setattr(w, "_check_save", lambda: True)
    assert w._on_new()

    assert w._experiment_page.built_sections(), "the tab went blank"


# --- presets and the file watcher --------------------------------------------


def test_a_new_preset_is_watched(qtbot, main_window_factory, tmp_path, monkeypatch):
    from glider.core import presets

    monkeypatch.setattr(presets, "presets_dir", lambda: tmp_path)
    w = main_window_factory()
    monkeypatch.setattr(w, "_ask_preset_fields", lambda *a, **k: ("Mine", []))
    monkeypatch.setattr(w, "_check_save", lambda: True)
    monkeypatch.setattr(w, "_remember_current_experiment", lambda path: None)

    w._on_new_preset()

    assert w._file_watcher.path == w._core.session.file_path
    assert Path(w._file_watcher.path).parent == tmp_path


def test_a_builtin_over_my_preset_stops_watching_it(
    qtbot, main_window_factory, tmp_path, monkeypatch
):
    from glider.core import presets

    _no_dialogs(monkeypatch)
    monkeypatch.setattr(presets, "presets_dir", lambda: tmp_path)
    w = main_window_factory()
    path = _save(tmp_path, "mine")
    assert w._load_experiment_path(path)
    assert w._file_watcher.path == path

    w._on_builtin_preset_chosen(presets.BUILTIN_PRESETS[0].name)

    assert w._core.session.file_path is None
    assert w._file_watcher.path is None


# --- outside edits -----------------------------------------------------------


def test_an_outside_change_waits_for_an_open_dialog(qtbot, main_window_factory, monkeypatch):
    w = main_window_factory()
    reloads = []
    monkeypatch.setattr(w, "_on_reload_external_change", lambda: reloads.append(True))
    modal = [object()]
    monkeypatch.setattr(QApplication, "activeModalWidget", staticmethod(lambda: modal[0]))

    w._apply_external_change()
    assert reloads == [] and w._pending_external_change

    modal[0] = None
    qtbot.waitUntil(lambda: reloads == [True], timeout=3000)
    assert not w._pending_external_change


# --- dirty tracking ----------------------------------------------------------


class _FakeCameraDialog:
    """Stands in for CameraSettingsDialog: accepts with one CV change."""

    def __init__(self, camera_settings, cv_settings, **_kwargs):
        self._camera = camera_settings
        self._cv = cv_settings
        self.calibration_requested = SimpleNamespace(connect=lambda _f: None)
        self.zones_requested = SimpleNamespace(connect=lambda _f: None)

    def exec(self):
        return QDialog.DialogCode.Accepted

    def get_camera_settings(self):
        return self._camera

    def get_cv_settings(self):
        changed = self._cv.copy()
        changed.confidence_threshold = 0.77
        return changed


def test_a_cv_settings_change_marks_the_experiment_unsaved(qtbot, main_window_factory, monkeypatch):
    w = main_window_factory()
    monkeypatch.setattr(mw_module, "CameraSettingsDialog", _FakeCameraDialog)
    assert not w._core.session.is_dirty

    w._on_camera_settings()

    assert w._core.session.is_dirty
    assert w._core.session.vision["confidence_threshold"] == 0.77


def test_an_untouched_cv_settings_dialog_leaves_the_experiment_clean(
    qtbot, main_window_factory, monkeypatch
):
    class _Unchanged(_FakeCameraDialog):
        def get_cv_settings(self):
            return self._cv

    w = main_window_factory()
    monkeypatch.setattr(mw_module, "CameraSettingsDialog", _Unchanged)
    w._on_camera_settings()
    assert not w._core.session.is_dirty


# --- run-state readouts ------------------------------------------------------


def test_new_resets_the_run_state_readouts(qtbot, main_window_factory, monkeypatch):
    w = main_window_factory()
    monkeypatch.setattr(w, "_notify_user", lambda *a, **k: None)
    w._on_core_state_change(SessionState.ERROR)
    assert w._last_session_state == "ERROR"

    monkeypatch.setattr(w, "_check_save", lambda: True)
    assert w._on_new()

    assert w._last_session_state == "IDLE"


# --- a board dropping mid-run ------------------------------------------------


def test_a_board_drop_mid_run_pauses_through_the_real_core_api(qtbot, main_window_factory):
    # GliderCore has pause_experiment, not pause: the old call raised
    # AttributeError before the pause and before the dialog.
    from glider.hal.base_board import BoardConnectionState

    w = main_window_factory()
    w._core.session.state = SessionState.RUNNING
    scheduled = []
    w._run_async = lambda coro: (scheduled.append(coro.__qualname__), coro.close())
    w._show_hardware_disconnection_dialog = lambda *a: None

    w._on_hardware_connection_change("board_0", BoardConnectionState.DISCONNECTED)

    assert scheduled and scheduled[0].endswith("pause_experiment")
    w._core.session.state = SessionState.IDLE
