"""GLIDER OS's home screen as MainWindow builds it (LL-69, LL-70).

The kiosk opens on Run, which is the device tiles, the run state and Start;
tapping a tile while stopped changes that device's pin and saves it to the
experiment file the kiosk loaded.
"""

from __future__ import annotations

import asyncio
import json

import pytest
from PySide6.QtCore import QPoint

from glider.core.experiment_session import (
    BoardConfig,
    DeviceConfig,
    ExperimentSession,
    FlowConfig,
    NodeConfig,
)
from glider.core.hardware_manager import HardwareManager
from glider.gui.main_window import PAGE_OPERATOR
from glider.gui.runner.pin_picker import PinPickerDialog
from glider.gui.shell.tab_bar import TAB_KEYS
from glider.hal.mock_board import MockBoard

_DEVICES = [
    DeviceConfig("light", "DigitalOutput", "House light", "rig", {"output": 13}),
    DeviceConfig("pump", "PWMOutput", "Reward pump", "rig", {"output": 9}),
    DeviceConfig("lever", "DigitalInput", "Lever", "rig", {"input": 2}),
    DeviceConfig("cue", "DigitalOutput", "Cue light", "rig", {"output": 7}),
    DeviceConfig("tone", "DigitalOutput", "Tone", "rig", {"output": 8}),
]


def _state(name):
    return type("S", (), {"name": name})()


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    monkeypatch.setitem(HardwareManager._driver_registry, "mock", MockBoard)
    session = ExperimentSession()
    session.metadata.name = "Lever press FR5"
    session.hardware.boards.append(BoardConfig(id="rig", driver_type="mock"))
    session.hardware.devices.extend(
        DeviceConfig(d.id, d.device_type, d.name, d.board_id, dict(d.pins)) for d in _DEVICES
    )
    session._flow = FlowConfig(nodes=[NodeConfig(id="s", node_type="StartExperiment")])
    path = tmp_path / "rig.glider"
    session.save(str(path))
    return path


def _kiosk(qtbot, main_window_factory, monkeypatch, path=None, size=(800, 480)):
    w = main_window_factory(desktop_mode=False)
    loop = asyncio.get_event_loop()
    monkeypatch.setattr(w, "_run_async", lambda coro: loop.run_until_complete(coro))
    if path is not None:
        assert w._load_experiment_path(str(path))
    w.resize(*size)
    w.show()
    qtbot.waitUntil(w._pi_header.isVisible)
    return w


def test_run_is_the_first_tab_on_the_kiosk(qtbot, main_window_factory, monkeypatch):
    w = _kiosk(qtbot, main_window_factory, monkeypatch)
    assert w._tab_bar.order()[:3] == ["run", "experiment", "dashboard"]
    assert w._stack.currentIndex() == PAGE_OPERATOR
    assert w._tab_bar.current() == "run"


def test_the_desktop_keeps_its_tab_order(qtbot, main_window_factory):
    w = main_window_factory(desktop_mode=True)
    assert w._tab_bar.order() == list(TAB_KEYS)


def test_every_device_is_a_tile_and_all_fit_at_800x480(
    qtbot, main_window_factory, monkeypatch, experiment
):
    w = _kiosk(qtbot, main_window_factory, monkeypatch, experiment)
    page = w._pi_run_page
    assert list(page.devices.tiles()) == [d.id for d in _DEVICES]
    qtbot.wait(20)
    assert w.minimumSizeHint().height() <= 480 and w.height() == 480
    # Name, state and Start on the one screen, and no tile scrolled away.
    for widget in (page.header._pill, page.clock, page.control._start_btn):
        assert widget.isVisible()
        assert widget.mapTo(w, QPoint(0, widget.height())).y() <= w.height()
    assert page.header._pill.text() == "READY"
    name = w._status_strip.name_label()
    assert name.text() == "Lever press FR5" and name.isVisible()
    assert not page.devices._scroll.verticalScrollBar().isVisible()
    viewport = page.devices._scroll.viewport()
    for tile in page.devices.tiles().values():
        bottom = tile.mapTo(viewport, QPoint(0, tile.height())).y()
        assert bottom <= viewport.height(), tile.device_id


def test_a_link_change_repaints_the_tile(qtbot, main_window_factory, monkeypatch, experiment):
    from glider.hal.base_board import BoardConnectionState

    w = _kiosk(qtbot, main_window_factory, monkeypatch, experiment)
    tile = w._pi_run_page.devices.tiles()["light"]
    device = w._core.hardware_manager.get_device("light")
    device._initialized = True
    w._on_device_link_change("light", BoardConnectionState.CONNECTED)
    assert tile.link_label.text() == "●  Connected"
    w._core.hardware_manager.get_board("rig")._set_state(BoardConnectionState.DISCONNECTED)
    w._on_hardware_connection_change("rig", BoardConnectionState.DISCONNECTED)
    assert tile.link_label.text() == "●  Disconnected"
    assert tile.property("link") == "error"


def test_a_tap_while_stopped_opens_the_pin_picker(
    qtbot, main_window_factory, monkeypatch, experiment
):
    w = _kiosk(qtbot, main_window_factory, monkeypatch, experiment)
    w._pi_run_page.devices.tile_tapped.emit("light")
    dialog = w._pi_pin_dialog
    assert isinstance(dialog, PinPickerDialog) and dialog.isVisible()
    assert dialog.pin_buttons()[13].isChecked()
    # Other devices' pins are taken; the mock board has 54 digital pins.
    assert not dialog.pin_buttons()[9].isEnabled()
    assert dialog.geometry().size() == w.geometry().size()
    dialog.reject()


@pytest.mark.parametrize("live", ["RUNNING", "PAUSED", "INITIALIZING", "STOPPING"])
def test_a_tap_during_a_run_says_why_and_changes_nothing(
    qtbot, main_window_factory, monkeypatch, experiment, live
):
    w = _kiosk(qtbot, main_window_factory, monkeypatch, experiment)
    w._on_core_state_change(_state(live))
    tile = w._pi_run_page.devices.tiles()["light"]
    assert tile.pin_label.text().endswith("locked while running")
    w._pi_run_page.devices.tile_tapped.emit("light")
    assert w._pi_pin_dialog is None
    assert w._notice_bar.text().startswith("Pins are locked")
    assert not w._apply_pi_pin_change("light", {"output": 12})
    assert w._core.session.get_device("light").pins == {"output": 13}


def test_a_pin_change_is_saved_to_the_loaded_file(
    qtbot, main_window_factory, monkeypatch, experiment
):
    before = experiment.read_bytes()
    w = _kiosk(qtbot, main_window_factory, monkeypatch, experiment)
    w._pi_run_page.devices.tile_tapped.emit("light")
    dialog = w._pi_pin_dialog
    assert dialog.choose(12)
    dialog.accept()

    saved = json.loads(experiment.read_text(encoding="utf-8"))
    light = next(d for d in saved["hardware"]["devices"] if d["id"] == "light")
    assert light["pins"] == {"output": 12}
    edits = saved["metadata"]["kiosk_edits"]
    assert edits["original_path"] == str(experiment)
    import hashlib

    assert edits["original_sha256"] == hashlib.sha256(before).hexdigest()
    assert edits["pins"] == {"light": {"output": 13}}
    # The live device followed, and its old pin is free for others.
    manager = w._core.hardware_manager
    assert manager.get_device("light").pins == {"output": 12}
    assert manager.get_pin_manager("rig").get_allocation(13) is None
    assert not w._core.session.is_dirty
    tile = w._pi_run_page.devices.tiles()["light"]
    assert tile.pin_label.text() == "Pin 12 · changed here, was 13"
    assert w._notice_bar.text().startswith("Pin saved")


def test_the_change_and_its_mark_survive_a_reload(
    qtbot, main_window_factory, monkeypatch, experiment
):
    w = _kiosk(qtbot, main_window_factory, monkeypatch, experiment)
    assert w._apply_pi_pin_change("light", {"output": 12})
    again = _kiosk(qtbot, main_window_factory, monkeypatch, experiment)
    tile = again._pi_run_page.devices.tiles()["light"]
    assert again._core.hardware_manager.get_device("light").pins == {"output": 12}
    assert tile.pin_label.text() == "Pin 12 · changed here, was 13"


@pytest.mark.parametrize(
    ("pins", "problem"),
    [({"output": 9}, "Pin 9 is already used by Reward pump."), ({"output": 99}, "Pin 99 is not")],
)
def test_a_bad_pin_is_refused_and_nothing_is_saved(
    qtbot, main_window_factory, monkeypatch, experiment, pins, problem
):
    before = experiment.read_bytes()
    w = _kiosk(qtbot, main_window_factory, monkeypatch, experiment)
    assert not w._apply_pi_pin_change("light", pins)
    assert problem in w._notice_bar.text()
    assert experiment.read_bytes() == before
    assert w._core.session.metadata.kiosk_edits == {}


def test_a_save_failure_keeps_the_change_and_says_so(
    qtbot, main_window_factory, monkeypatch, experiment
):
    w = _kiosk(qtbot, main_window_factory, monkeypatch, experiment)

    def refuse(*_a, **_k):
        raise OSError("read-only USB stick")

    monkeypatch.setattr(w._core, "save_session", refuse)
    assert w._apply_pi_pin_change("light", {"output": 12})
    assert "read-only USB stick" in w._notice_bar.text()
    assert w._core.session.get_device("light").pins == {"output": 12}


def test_a_run_that_ends_says_done_until_another_experiment_opens(
    qtbot, main_window_factory, monkeypatch, experiment
):
    w = _kiosk(qtbot, main_window_factory, monkeypatch, experiment)
    pill = w._pi_run_page.header._pill
    for state in ("RUNNING", "STOPPING", "READY"):
        w._on_core_state_change(_state(state))
    assert pill.text() == "DONE"
    assert w._pi_run_page.control._start_btn.isEnabled()
    w._on_core_state_change(_state("RUNNING"))
    assert pill.text() == "RUNNING"
    w._on_core_state_change(_state("READY"))
    assert pill.text() == "DONE"
    assert w._load_experiment_path(str(experiment))
    assert pill.text() == "READY"
