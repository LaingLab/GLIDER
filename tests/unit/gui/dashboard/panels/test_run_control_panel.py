import pytest

from glider.core.experiment_session import ExperimentSession, FlowConfig, NodeConfig
from glider.gui.dashboard.panels.run_control_panel import RunControlPanel

pytestmark = pytest.mark.usefixtures("qtbot")


def _panel(qtbot, mock_core, *, board=False, has_start=False, name="Exp", touch=False):
    mock_core.hardware_manager.is_any_board_connected = lambda: board
    session = ExperimentSession()
    nodes = [NodeConfig(id="s", node_type="StartExperiment")] if has_start else []
    session._flow = FlowConfig(nodes=nodes)
    session.metadata.name = name
    mock_core.session = session
    mock_core.last_flow_duration_s = None
    p = RunControlPanel(mock_core, touch=touch)
    qtbot.addWidget(p)
    return p


def test_start_disabled_until_ready(qtbot, mock_core):
    panel = _panel(qtbot, mock_core, board=False, has_start=False)
    assert panel._start_btn.isEnabled() is False
    assert not panel._stop_btn.isVisibleTo(panel)
    assert panel._not_ready_hint.isVisibleTo(panel)


def test_start_and_stop_gated_on_the_run(qtbot, mock_core):
    panel = _panel(qtbot, mock_core, board=True, has_start=True)
    assert panel._start_btn.isEnabled() and panel._start_btn.isVisibleTo(panel)
    assert not panel._stop_btn.isVisibleTo(panel) and not panel._pause_btn.isVisibleTo(panel)

    panel.update_state("RUNNING")
    assert not panel._start_btn.isVisibleTo(panel)
    assert panel._stop_btn.isVisibleTo(panel) and panel._stop_btn.isEnabled()
    assert panel._pause_btn.text() == "Pause"

    panel.update_state("PAUSED")
    assert panel._pause_btn.text() == "Resume"

    panel.update_state("READY")
    assert panel._start_btn.isVisibleTo(panel) and panel._start_btn.isEnabled()


def test_pause_and_resume_emit(qtbot, mock_core):
    panel = _panel(qtbot, mock_core, board=True, has_start=True)
    panel.update_state("RUNNING")
    with qtbot.waitSignal(panel.pause_requested, timeout=1000):
        panel._pause_btn.click()
    panel.update_state("PAUSED")
    with qtbot.waitSignal(panel.resume_requested, timeout=1000):
        panel._pause_btn.click()


def test_start_button_emits_start_requested(qtbot, mock_core):
    panel = _panel(qtbot, mock_core, board=True, has_start=True)
    with qtbot.waitSignal(panel.start_requested, timeout=1000):
        panel._start_btn.click()


def test_stop_button_emits_stop_requested(qtbot, mock_core):
    panel = _panel(qtbot, mock_core)
    panel.update_state("RUNNING")
    with qtbot.waitSignal(panel.stop_requested, timeout=1000):
        panel._stop_btn.click()


def test_elapsed_updated_emitted_on_timer_display(qtbot, mock_core):
    panel = _panel(qtbot, mock_core)
    with qtbot.waitSignal(panel.elapsed_updated, timeout=1000) as blocker:
        panel._set_timer_display(12.34)
    assert blocker.args == ["00:12.34"]


def test_timer_snaps_to_flow_duration_on_stop(qtbot, mock_core):
    panel = _panel(qtbot, mock_core)
    panel.update_state("RUNNING")
    mock_core.last_flow_duration_s = 10.0
    with qtbot.waitSignal(panel.elapsed_updated, timeout=1000) as blocker:
        panel.update_state("STOPPED")
    assert blocker.args == ["00:10.00"]


def test_elapsed_shows_on_own_timer(qtbot, mock_core):
    panel = _panel(qtbot, mock_core)
    panel._set_timer_display(12.34)
    assert panel._timer.text() == "00:12.34"


def test_board_label_in_sub_line(qtbot, mock_core):
    panel = _panel(qtbot, mock_core, board=False, has_start=True)
    assert "None needed" in panel._sub.text()


def test_missing_field_blocks_start_with_hint(qtbot, mock_core):
    panel = _panel(qtbot, mock_core, board=True, has_start=True)
    panel.set_missing_field("Dam ID")
    assert not panel._start_btn.isEnabled()
    assert panel._not_ready_hint.text() == "Fill in Dam ID to start."
    assert panel._not_ready_hint.isVisibleTo(panel)
    panel.set_missing_field(None)
    assert panel._start_btn.isEnabled()


def _clock(monkeypatch, now):
    from glider.gui.dashboard.panels import run_control_panel as mod

    monkeypatch.setattr(mod.time, "time", lambda: now[0])


def test_pause_freezes_the_clock_without_snapping(qtbot, mock_core, monkeypatch):
    now = [1000.0]
    _clock(monkeypatch, now)
    panel = _panel(qtbot, mock_core)
    panel.update_state("RUNNING")
    panel._experiment_start_time = now[0] - 10
    panel._update_elapsed_time()
    mock_core.last_flow_duration_s = 99.0  # must not be shown while paused
    panel.update_state("PAUSED")
    assert panel._timer.text() == "00:10.00"
    assert not panel._elapsed_timer.isActive()


def test_resume_keeps_the_elapsed_time(qtbot, mock_core, monkeypatch):
    now = [1000.0]
    _clock(monkeypatch, now)
    panel = _panel(qtbot, mock_core)
    panel.update_state("RUNNING")
    panel._experiment_start_time = now[0] - 10
    panel.update_state("PAUSED")
    now[0] += 30  # time spent paused is not run time
    panel.update_state("RUNNING")
    assert panel._timer.text() == "00:10.00"
    assert panel._elapsed_timer.isActive()
    now[0] += 5
    panel._update_elapsed_time()
    assert panel._timer.text() == "00:15.00"


def test_stop_after_a_pause_shows_run_time_not_wall_time(qtbot, mock_core, monkeypatch):
    now = [1000.0]
    _clock(monkeypatch, now)
    panel = _panel(qtbot, mock_core)
    panel.update_state("RUNNING")
    now[0] += 50
    panel.update_state("PAUSED")
    now[0] += 10
    panel.update_state("PAUSED")  # a repeat callback must not restart the pause
    panel.update_state("RUNNING")
    now[0] += 10
    mock_core.last_flow_duration_s = 70.0  # wall time, pause included
    panel.update_state("STOPPING")
    assert panel._timer.text() == "01:00.00"
    panel.update_state("READY")
    assert panel._timer.text() == "01:00.00"


def test_pause_is_styled_neutral(qtbot, mock_core):
    from glider.gui.styles import load_stylesheet

    panel = _panel(qtbot, mock_core, board=True, has_start=True)
    assert panel._pause_btn.property("runnerAction") == "pause"
    assert 'QPushButton[runnerAction="pause"]' in load_stylesheet("desktop")


def test_readiness_changed_reports_board_and_flow(qtbot, mock_core):
    panel = _panel(qtbot, mock_core, board=True, has_start=True)
    assert panel.is_ready() is True
    mock_core.hardware_manager.is_any_board_connected = lambda: False
    mock_core.session.hardware.boards.append(object())  # a board is configured
    with qtbot.waitSignal(panel.readiness_changed, timeout=1000) as sig:
        panel.refresh()
    assert sig.args == [False]
    assert panel._not_ready_hint.text() == "Connect the board to start (Hardware > Connect All)."


def test_hint_names_a_missing_start_node(qtbot, mock_core):
    panel = _panel(qtbot, mock_core, board=True, has_start=False)
    assert panel._not_ready_hint.text() == "Add a Start Experiment node to the flow to start."


def test_run_clock_uses_the_ui_font_with_steady_digits(qtbot, mock_core):
    """The clock reads in the app's own face, and every digit is the same width,
    so a ticking time doesn't shuffle sideways."""
    from glider.gui.styles import load_stylesheet

    panel = _panel(qtbot, mock_core)
    panel.setStyleSheet(load_stylesheet("desktop"))
    panel._timer.ensurePolished()
    font = panel._timer.font()
    assert "mono" not in font.family().lower() and "menlo" not in font.family().lower()
    metrics = panel._timer.fontMetrics()
    widths = {metrics.horizontalAdvance(d) for d in "0123456789"}
    # fontInfo() is the face actually drawn; font().family() can be the one
    # the stylesheet asked for, installed or not.
    drawn = panel._timer.fontInfo().family()
    if len(widths) > 1 and drawn not in ("Helvetica Neue", "Segoe UI", "Roboto"):
        pytest.skip(
            f"none of the clock's fonts (Helvetica Neue, Segoe UI, Roboto) is installed; "
            f"the fallback {drawn!r} has proportional digits"
        )
    assert len(widths) == 1, widths


def test_touch_panel_hides_its_clock_and_names_the_gear(qtbot, mock_core):
    panel = _panel(qtbot, mock_core, board=False, has_start=True, touch=True)
    mock_core.session.hardware.boards.append(object())  # a board is configured, none connected
    panel.refresh()
    assert not panel._timer.isVisibleTo(panel)
    assert "⚙ › Connect boards" in panel._not_ready_hint.text()
    assert panel._not_ready_hint.text() == "Connect a board to start (⚙ › Connect boards…)."
    assert panel._not_ready_hint.isVisibleTo(panel)


def test_touch_panel_still_publishes_the_elapsed_time(qtbot, mock_core):
    panel = _panel(qtbot, mock_core, touch=True)
    with qtbot.waitSignal(panel.elapsed_updated, timeout=1000) as blocker:
        panel._set_timer_display(12.34)
    assert blocker.args == ["00:12.34"]


def test_desktop_panel_keeps_its_clock_and_hint(qtbot, mock_core):
    panel = _panel(qtbot, mock_core, board=False, has_start=True)
    mock_core.session.hardware.boards.append(object())  # a board is configured
    panel.refresh()
    assert panel._timer.isVisibleTo(panel)
    assert "Hardware > Connect All" in panel._not_ready_hint.text()


def test_hint_asks_to_name_the_animals(qtbot, mock_core):
    from types import SimpleNamespace

    mock_core.cv_processor = SimpleNamespace(
        settings=SimpleNamespace(enabled=True, identity_mode="continuity"),
        identity_unavailable_reason=None,
        identity_ready=False,
    )
    panel = _panel(qtbot, mock_core, board=True, has_start=True)
    assert not panel._start_btn.isEnabled()
    assert panel._not_ready_hint.text() == "Name the animals on the camera view."


# --- LL-106: Stop stays reachable while outputs may be live -----------------


@pytest.mark.parametrize("state", ["INITIALIZING", "STOPPING", "ERROR"])
def test_stop_is_the_emergency_stop_in_unsettled_states(qtbot, mock_core, state):
    panel = _panel(qtbot, mock_core, board=True, has_start=True, touch=True)
    panel.update_state(state)
    assert panel._stop_btn.isVisibleTo(panel) and panel._stop_btn.isEnabled()
    assert "Emergency" in panel._stop_btn.text()
    assert panel._stop_btn.property("runnerAction") == "emergency"
    assert not panel._pause_btn.isVisibleTo(panel)
    stops = []
    panel.stop_requested.connect(lambda: stops.append("stop"))
    with qtbot.waitSignal(panel.emergency_stop_requested, timeout=1000):
        panel._stop_btn.click()
    assert stops == []


def test_stop_is_the_emergency_stop_while_a_function_runs(qtbot, mock_core):
    """A Control-tab function drives outputs with the session still IDLE."""
    panel = _panel(qtbot, mock_core, board=True, has_start=True, touch=True)
    panel.update_state("READY")
    assert not panel._stop_btn.isVisibleTo(panel)

    panel.set_function_busy(True)
    assert panel._stop_btn.isVisibleTo(panel) and panel._stop_btn.isEnabled()
    assert not panel._start_btn.isEnabled()
    with qtbot.waitSignal(panel.emergency_stop_requested, timeout=1000):
        panel._stop_btn.click()

    panel.set_function_busy(False)
    assert not panel._stop_btn.isVisibleTo(panel)
    assert panel._start_btn.isEnabled()


def test_a_live_run_keeps_the_ordinary_stop(qtbot, mock_core):
    panel = _panel(qtbot, mock_core, board=True, has_start=True)
    panel.update_state("ERROR")
    panel.update_state("RUNNING")
    assert panel._stop_btn.text() == "■  Stop"
    assert panel._stop_btn.property("runnerAction") == "stop"
    with qtbot.waitSignal(panel.stop_requested, timeout=1000):
        panel._stop_btn.click()


def test_start_is_disabled_in_error_with_a_reason(qtbot, mock_core):
    """MainWindow ignores Start in ERROR; the button must not look live."""
    panel = _panel(qtbot, mock_core, board=True, has_start=True)
    panel.update_state("ERROR")
    assert not panel._start_btn.isEnabled()
    assert panel._not_ready_hint.isVisibleTo(panel)
    assert "connect the boards again" in panel._not_ready_hint.text()


def test_a_second_start_tap_is_ignored_until_the_state_moves(qtbot, mock_core):
    """The core stays READY while it starts recorders; a second tap there made
    a second run folder and moved the recorders to it (LL-108)."""
    panel = _panel(qtbot, mock_core, board=True, has_start=True)
    panel.update_state("READY")
    starts = []
    panel.start_requested.connect(lambda: starts.append(1))
    panel._start_btn.click()
    panel._on_start_clicked()  # F5-speed second tap, past the disabled button
    assert starts == [1]
    assert not panel._start_btn.isEnabled()

    panel.update_state("RUNNING")
    panel.update_state("READY")
    assert panel._start_btn.isEnabled()


def test_a_refused_start_frees_the_button_again(qtbot, mock_core):
    panel = _panel(qtbot, mock_core, board=True, has_start=True)
    panel.update_state("READY")
    panel._start_btn.click()
    assert not panel._start_btn.isEnabled()
    panel._start_pending_timer.timeout.emit()  # the state never moved
    assert panel._start_btn.isEnabled()
