"""The Pi's emergency stop and the run-lifecycle guards around it (LL-106, LL-108).

Built through MainWindow in runner mode, as the kiosk runs it.
"""

from __future__ import annotations

import pytest
from PySide6.QtCore import QPoint

from glider.core.experiment_session import SessionState
from glider.gui.runner.estop import EmergencyStopButton


def _pi(qtbot, main_window_factory):
    w = main_window_factory(desktop_mode=False)
    w.resize(480, 800)
    w.show()
    qtbot.waitUntil(w._pi_header.isVisible)
    return w


def _state(name):
    return type("S", (), {"name": name})()


def test_header_has_a_touch_sized_emergency_stop_on_every_page(qtbot, main_window_factory):
    w = _pi(qtbot, main_window_factory)
    stop = w._pi_estop_button
    assert isinstance(stop, EmergencyStopButton)
    assert stop.height() >= 44 and stop.width() >= 44
    assert stop.property("runnerAction") == "emergency"
    for go in (w.switch_to_builder, w._show_experiment_tab, w._enter_dashboard):
        go()
        assert stop.isVisibleTo(w) and stop.isEnabled()
    # Still fits the 480 px screen beside the strip and the gear.
    assert w._pi_header.minimumSizeHint().width() <= 480
    gear = w._gear_button
    assert stop.mapTo(w, QPoint(0, 0)).x() + stop.width() <= gear.mapTo(w, QPoint(0, 0)).x()


def test_header_stop_runs_the_shared_emergency_stop_handler(
    qtbot, main_window_factory, monkeypatch
):
    w = _pi(qtbot, main_window_factory)
    marker = object()
    sent = []
    monkeypatch.setattr(w._core, "emergency_stop", lambda: marker)
    monkeypatch.setattr(w, "_run_async", sent.append)
    w._pi_estop_button.click()
    assert sent == [marker]


@pytest.mark.parametrize("state", ["INITIALIZING", "STOPPING", "ERROR"])
def test_run_box_stop_is_the_emergency_stop_in_unsettled_states(
    qtbot, main_window_factory, monkeypatch, state
):
    w = _pi(qtbot, main_window_factory)
    marker = object()
    sent = []
    monkeypatch.setattr(w._core, "emergency_stop", lambda: marker)
    monkeypatch.setattr(w, "_run_async", sent.append)
    monkeypatch.setattr(w, "_notify_user", lambda *a, **k: None)
    w._on_core_state_change(_state(state))
    stop = w._run_control_panel._stop_btn
    assert stop.isVisibleTo(w._run_control_panel)
    stop.click()
    assert sent == [marker]


def test_a_function_run_shows_the_run_box_stop(qtbot, main_window_factory):
    w = _pi(qtbot, main_window_factory)
    control = w._run_control_panel
    w._runner_device_controls.set_function_running("s1", True)
    assert control._stop_btn.isVisibleTo(control) and control.stop_is_emergency
    w._runner_device_controls.set_function_running("s1", False)
    assert not control._stop_btn.isVisibleTo(control)


def test_a_failed_connect_does_not_claim_an_unsafe_state(qtbot, main_window_factory, monkeypatch):
    """INITIALIZING -> ERROR drove nothing; the critical UNSAFE notice used to
    swallow the warning naming the board that failed."""
    w = _pi(qtbot, main_window_factory)
    notices = []
    monkeypatch.setattr(w, "_notify_user", lambda title, *a, **k: notices.append(title))
    w._on_core_state_change(_state("INITIALIZING"))
    w._on_core_state_change(_state("ERROR"))
    assert not any("UNSAFE" in t for t in notices)

    w._on_core_state_change(_state("RUNNING"))
    w._on_core_state_change(_state("ERROR"))
    assert any("UNSAFE" in t for t in notices)


def test_a_second_start_while_the_first_is_starting_is_ignored(
    qtbot, main_window_factory, monkeypatch
):
    """The core stays READY across every recorder start; a second Start passed
    the state check and re-pointed the recorders at a new run folder."""
    import asyncio

    w = _pi(qtbot, main_window_factory)
    loop = asyncio.get_event_loop()
    folders = []

    async def _slow_start():
        await asyncio.sleep(0.05)

    monkeypatch.setattr(w, "_apply_recording_directory", lambda: folders.append(1))
    monkeypatch.setattr(w._core, "start_experiment", _slow_start)
    monkeypatch.setattr(
        "glider.gui.main_window.compute_readiness",
        lambda core: type("R", (), {"missing_field": None, "identity_message": None})(),
    )

    async def _double_tap():
        first = asyncio.ensure_future(w._start_async())
        await asyncio.sleep(0)  # the first is now inside start_experiment
        await w._start_async()
        await first

    loop.run_until_complete(_double_tap())
    assert folders == [1]


def test_a_function_run_counts_as_live(qtbot, main_window_factory, monkeypatch):
    """New/Open and Connect boards went through during a Control-tab function."""
    w = _pi(qtbot, main_window_factory)
    monkeypatch.setattr(w, "_notify_user", lambda *a, **k: None)
    assert w._core.state not in (SessionState.RUNNING, SessionState.PAUSED)
    assert not w._run_is_live()
    w._manual_run_busy = True
    assert w._run_is_live()
    opened = []
    monkeypatch.setattr(w._hardware_panel, "show_board_settings_dialog", lambda: opened.append(1))
    w._on_pi_connect_boards()
    assert opened == []


def test_tutorial_is_refused_during_a_run(qtbot, main_window_factory, monkeypatch):
    """Its overlay covers the whole window, Stop included."""
    from glider.gui import onboarding

    w = main_window_factory(desktop_mode=True)
    started = []
    monkeypatch.setattr(onboarding, "start_tour", lambda host: started.append(host))
    monkeypatch.setattr(w, "_run_is_live", lambda: True)
    monkeypatch.setattr("glider.gui.main_window.QMessageBox.information", lambda *a, **k: None)
    w._start_tour()
    assert started == []


def test_switch_to_desktop_builds_the_menus(qtbot, main_window_factory):
    """Runner mode skipped the menus; after the switch there was no File or Run
    menu, no Emergency Stop and an empty command palette."""
    w = _pi(qtbot, main_window_factory)
    assert w.menus() == []
    w._switch_to_desktop_mode()
    titles = [m.title().replace("&", "") for m in w.menus()]
    assert "File" in titles and "Run" in titles
    actions = [a.text().replace("&", "") for m in w.menus() for a in m.actions()]
    assert "Emergency Stop" in actions


def test_the_header_stop_is_no_taller_than_the_gear(qtbot, main_window_factory):
    """touch.qss's button min-height is content height; with the STOP's rim it
    made the header 2 px taller, which put the kiosk at 481 px on macOS."""
    w = main_window_factory(desktop_mode=False)
    w.resize(800, 480)
    w.show()
    qtbot.waitUntil(w._pi_header.isVisible)
    assert w._pi_estop_button.height() == w._gear_button.height() == 44
