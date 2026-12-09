"""
Run Control Panel - the rail's "run box".

The run clock, a board sub-line, Start / Pause-Resume / Stop, and a readiness
hint. Experiment metadata lives in RunHeader and the file actions live in the
menus.

It owns and shows the run clock: it starts/stops the elapsed timer on state
changes and snaps it to ``core.last_flow_duration_s`` at the end of a flow.
``elapsed_updated`` is still emitted for anything else that wants the text.

Stop is on screen whenever something may still be driving outputs, not only in
RUNNING / PAUSED. In INITIALIZING, STOPPING and ERROR, and while a Control-tab
function runs (the session stays IDLE then), an ordinary stop has nothing to
act on or would queue behind the hung start/stop, so the button turns into the
emergency stop: it reads "Emergency stop" and emits ``emergency_stop_requested``,
which MainWindow connects to the same ``_on_emergency_stop`` as the desktop's
Run > Emergency Stop. The Pi also has an always-visible STOP in its header
(``glider.gui.runner.estop``); this one is the run box's own.
"""

import logging
import time
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from glider.core.config import get_config
from glider.gui.runner.readiness import compute_readiness
from glider.gui.runner.run_timer import format_elapsed

if TYPE_CHECKING:
    from glider.core.glider_core import GliderCore

logger = logging.getLogger(__name__)

_LIVE_STATES = ("RUNNING", "PAUSED")
# Not a run that Stop can end, but outputs may be live: a start still
# connecting / starting recorders, a stop that has not finished, or an error
# (a failed stop, a half-connected rig). Stop shows as the emergency stop.
_UNSETTLED_STATES = ("INITIALIZING", "STOPPING", "ERROR")
# How long Start stays disabled after a tap if the state never moves.
_START_PENDING_MS = 3000


class RunControlPanel(QWidget):
    """Rail run box: clock, Start/Pause/Resume/Stop, readiness hint."""

    start_requested = Signal()
    pause_requested = Signal()
    resume_requested = Signal()
    stop_requested = Signal()
    # Stop pressed while it stands in as the emergency stop (see module doc).
    emergency_stop_requested = Signal()
    elapsed_updated = Signal(str)
    # Board + runnable flow (not the run fields): feeds the header's
    # READY / NOT READY pill so it never contradicts a disabled Start.
    readiness_changed = Signal(bool)

    def __init__(self, core: "GliderCore", parent=None, *, touch: bool = False):
        """``touch``: the Pi's run box. The page shows the clock itself, so this
        one hides its own label (``elapsed_updated`` still fires), and the
        hints name the ⚙ menu rather than the desktop's Hardware menu."""
        super().__init__(parent)
        self._core = core
        self._touch = touch

        self._experiment_start_time: float | None = None
        self._state_name = "IDLE"
        self._last_readiness = None
        self._missing_field: str | None = None
        self._was_ready: bool | None = None
        self._paused_at = 0.0
        self._paused_total = 0.0  # seconds paused so far in this run
        # A Control-tab function is running (set_function_busy).
        self._function_busy = False
        # Start was tapped and the state has not moved yet. The core stays
        # READY while it starts every recorder, so without this a second tap
        # got through and re-pointed the recorders at a new run folder.
        self._start_pending = False

        self.setObjectName("runControlPanel")
        if touch:
            # touch.qss gives the Pi's run bar a card; a QWidget subclass paints
            # a stylesheet background only with this set.
            self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._setup_ui()
        self.refresh()

    def _setup_ui(self):
        """Build the run box."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        self._timer = QLabel("00:00.00")
        self._timer.setProperty("timer", True)
        if self._touch:
            self._timer.hide()
        layout.addWidget(self._timer)
        self.elapsed_updated.connect(self._timer.setText)

        self._sub = QLabel()
        self._sub.setProperty("textRole", "muted")
        if self._touch:
            # A long board description wraps rather than widening the 480 px page.
            self._sub.setWordWrap(True)
            # The Pi's device tiles and header dots already say which boards
            # are up; this line's height went to the tiles instead (LL-69).
            self._sub.hide()
        layout.addWidget(self._sub)

        self._start_btn = QPushButton("▶  Start run")
        self._start_btn.setFixedHeight(54)
        self._start_btn.setProperty("runnerAction", "start")
        self._start_btn.setEnabled(False)
        self._start_btn.clicked.connect(self._on_start_clicked)
        layout.addWidget(self._start_btn)

        live_row = QHBoxLayout()
        live_row.setSpacing(8)
        self._pause_btn = QPushButton("Pause")
        self._pause_btn.setFixedHeight(54)
        self._pause_btn.setProperty("runnerAction", "pause")
        self._pause_btn.clicked.connect(self._on_pause_clicked)
        live_row.addWidget(self._pause_btn)
        self._stop_btn = QPushButton("■  Stop")
        self._stop_btn.setFixedHeight(54)
        self._stop_btn.setProperty("runnerAction", "stop")
        self._stop_btn.clicked.connect(self._on_stop_clicked)
        live_row.addWidget(self._stop_btn)
        layout.addLayout(live_row)

        self._not_ready_hint = QLabel("Not ready — connect a board and load an experiment")
        self._not_ready_hint.setProperty("textRole", "warning")
        self._not_ready_hint.setWordWrap(True)
        self._not_ready_hint.hide()
        layout.addWidget(self._not_ready_hint)

        # Timers
        config = get_config()
        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(config.timing.elapsed_timer_interval_ms)
        self._elapsed_timer.timeout.connect(self._update_elapsed_time)

        self._readiness_timer = QTimer(self)
        self._readiness_timer.setInterval(500)
        self._readiness_timer.timeout.connect(self._refresh_run_readiness)
        self._readiness_timer.start()

        # A start that is refused (a missing field, say) never changes the
        # state, so the click lock also lapses on its own. MainWindow refuses a
        # second start while one is in flight regardless; this is the button.
        self._start_pending_timer = QTimer(self)
        self._start_pending_timer.setSingleShot(True)
        self._start_pending_timer.setInterval(_START_PENDING_MS)
        self._start_pending_timer.timeout.connect(self._clear_start_pending)

    # --- Public API ---

    @property
    def is_live(self) -> bool:
        return self._state_name in _LIVE_STATES

    def refresh(self) -> None:
        """Re-run readiness (the session may have changed)."""
        self._last_readiness = None
        self._refresh_run_readiness()

    def is_ready(self) -> bool:
        """Board and runnable flow in place (the last value readiness_changed sent)."""
        return bool(self._was_ready)

    def set_missing_field(self, label: str | None) -> None:
        """Block Start (with a hint) until the named required field is filled."""
        self._missing_field = label
        self._last_readiness = None
        self._refresh_run_readiness()

    def set_function_busy(self, busy: bool) -> None:
        """A Control-tab function started (True) or truly ended (False).

        The session stays IDLE through a function run, so this is the only way
        the box learns that outputs may be driven; Stop shows meanwhile.
        """
        self._function_busy = bool(busy)
        self._last_readiness = None
        self._refresh_run_readiness()

    @property
    def stop_is_emergency(self) -> bool:
        """Whether Stop currently acts as the emergency stop."""
        return not self.is_live and (self._state_name in _UNSETTLED_STATES or self._function_busy)

    def update_state(self, state_name: str) -> None:
        """Update UI based on core state changes."""
        previous = self._state_name
        self._state_name = state_name
        if state_name != previous:
            self._clear_start_pending(refresh=False)
        self._refresh_run_readiness()

        # Start/stop elapsed timer. Paused stretches are not run time.
        now = time.time()
        if previous == "PAUSED" and state_name != "PAUSED":
            self._paused_total += now - self._paused_at
        if state_name == "RUNNING":
            if previous != "PAUSED" or self._experiment_start_time is None:
                self._experiment_start_time = now
                self._paused_total = 0.0
            self._elapsed_timer.start()
            self._update_elapsed_time()
        elif state_name == "PAUSED":
            # Freeze the display on its current value; no flow-duration snap.
            if previous != "PAUSED":
                self._paused_at = now
            self._elapsed_timer.stop()
        else:
            self._elapsed_timer.stop()
            # When the flow has completed, snap the displayed elapsed time
            # to the flow's *logical* duration rather than leaving it on the
            # last QTimer tick (which includes teardown latency — closing
            # recorder files, atomic-renaming output, driving devices low,
            # and so on, which adds a variable 100-400ms on a Pi). This is
            # what keeps a ``Delay(10s)`` flow display 10.00s instead of
            # 10.11s / 10.43s run-to-run.
            self._snap_timer_to_flow_duration()

    # --- Internal methods ---

    def _on_start_clicked(self) -> None:
        if self._start_pending:
            return
        self._start_pending = True
        self._start_btn.setEnabled(False)
        self._start_pending_timer.start()
        self.start_requested.emit()

    def _clear_start_pending(self, refresh: bool = True) -> None:
        self._start_pending_timer.stop()
        if not self._start_pending:
            return
        self._start_pending = False
        if refresh:
            self._last_readiness = None
            self._refresh_run_readiness()

    def _on_stop_clicked(self) -> None:
        if self.stop_is_emergency:
            self.emergency_stop_requested.emit()
        else:
            self.stop_requested.emit()

    def _on_pause_clicked(self) -> None:
        if self._state_name == "PAUSED":
            self.resume_requested.emit()
        else:
            self.pause_requested.emit()

    def _refresh_run_readiness(self) -> None:
        """Recompute readiness; update the sub-line, buttons and hint."""
        r = compute_readiness(self._core)
        live = self.is_live
        missing = self._missing_field or r.missing_field
        emergency = self.stop_is_emergency
        key = (r, live, self._state_name, missing, emergency, self._start_pending)
        if key == self._last_readiness:
            return
        self._last_readiness = key
        if r.all_ready != self._was_ready:
            self._was_ready = r.all_ready
            self.readiness_changed.emit(r.all_ready)
        self._sub.setText(str(r.board_label) if r.board_ready else "No board connected")
        self._start_btn.setVisible(not live)
        self._pause_btn.setVisible(live)
        self._stop_btn.setVisible(live or emergency)
        self._pause_btn.setText("Resume" if self._state_name == "PAUSED" else "Pause")
        self._set_stop_mode(emergency)
        # In ERROR a start is refused (MainWindow ignores it), so the button
        # must not look live: only a successful connect clears the error.
        in_error = self._state_name == "ERROR"
        ready = r.all_ready and not missing and not in_error
        self._start_btn.setEnabled(ready and not live and not self._start_pending and not emergency)
        self._stop_btn.setEnabled(live or emergency)
        if in_error:
            self._not_ready_hint.setText(
                "Error — connect the boards again to clear it (⚙ › Connect boards…)."
                if self._touch
                else "Error — connect the boards again to clear it (Hardware > Connect All)."
            )
        elif missing:
            self._not_ready_hint.setText(f"Fill in {missing} to start.")
        elif not r.board_ready:
            self._not_ready_hint.setText(
                "Connect a board to start (⚙ › Connect boards…)."
                if self._touch
                else "Connect the board to start (Hardware > Connect All)."
            )
        elif r.identity_message:
            self._not_ready_hint.setText(r.identity_message.rstrip(".") + ".")
        else:
            self._not_ready_hint.setText("Add a Start Experiment node to the flow to start.")
        self._not_ready_hint.setVisible(not ready and not live)

    def _set_stop_mode(self, emergency: bool) -> None:
        """Label and style Stop as the ordinary stop or the emergency stop."""
        action = "emergency" if emergency else "stop"
        if self._stop_btn.property("runnerAction") == action:
            return
        self._stop_btn.setText("■  Emergency stop" if emergency else "■  Stop")
        self._stop_btn.setProperty("runnerAction", action)
        # Re-polish so the dynamic property restyles the button.
        self._stop_btn.style().unpolish(self._stop_btn)
        self._stop_btn.style().polish(self._stop_btn)

    def _update_elapsed_time(self) -> None:
        """Emit the live elapsed time (see ``format_elapsed`` for the format)."""
        if self._experiment_start_time is None:
            return
        self._set_timer_display(time.time() - self._experiment_start_time - self._paused_total)

    def _snap_timer_to_flow_duration(self) -> None:
        """On flow end, freeze the timer on the flow's logical duration.

        The QTimer's last tick was up to one interval before the state change,
        and the state change fired *after* teardown. ``core.last_flow_duration_s``
        is anchored to flow-engine start/end and is the truth-of-record.
        """
        duration = self._core.last_flow_duration_s
        if duration is None:
            # No flow ran (or in progress) — leave the last live tick as
            # the display. Happens on cleanup paths that don't correspond
            # to a flow termination.
            return
        # The flow's duration is wall time; take this run's pauses back out.
        self._set_timer_display(max(0.0, duration - self._paused_total))

    def _set_timer_display(self, elapsed: float) -> None:
        """Format ``elapsed`` (seconds) and publish it (also shown on the clock label)."""
        self.elapsed_updated.emit(format_elapsed(elapsed))

    # --- Cleanup ---

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        """Stop the QTimers so they don't fire against a dying widget."""
        for timer in (self._elapsed_timer, self._readiness_timer, self._start_pending_timer):
            try:
                timer.stop()
            except Exception:
                # Qt objects may already be partially torn down.
                logger.debug("Timer stop failed during close", exc_info=True)
        super().closeEvent(event)
