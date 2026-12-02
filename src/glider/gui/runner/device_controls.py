"""Runner Device Controls — touch controls generated from each device's actions.

Instead of a fixed list of supported device families, this widget builds one
control per controllable action of every configured device, choosing the widget
from that action's declared value semantics (``device.value_spec(action)``):

* switch-kind value -> a stateful ON/OFF switch,
* whole-number value -> a slider (commit-on-release) paired with a bounded spin
  box for precise entry (nudge by the declared step, or type an exact value);
  a range too large for a usable slider falls back to the spin box alone,
* an action that takes no value -> a single command button,
* a readable action -> a Read button + value label (button-driven).

Custom/declarative devices therefore gain correct, range-aware controls
automatically. When a session function (a StartFunction→EndFunction chain) is
present, a Functions section of large run buttons is shown above the device
controls. This widget is PURE UI: it emits action-generic signals (and a
``function_run_requested`` signal); an external async handler dispatches device
actions through ``device.execute_action`` (the one chokepoint that clamps to the
declared range and serializes per device) and runs functions through the flow
engine's shared runner.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime
from typing import TYPE_CHECKING, NamedTuple

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QScroller,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from glider.core.config import get_config
from glider.core.graph_functions import build_picker_labels, list_graph_functions
from glider.gui.device_status import (
    device_state_display,
    link_status_color,
    link_status_text,
)
from glider.gui.widgets.schema_form import build_schema_widgets, read_schema_widget
from glider.hal.value_spec import KIND_SWITCH, KIND_WHOLE

if TYPE_CHECKING:
    from glider.core.hardware_manager import HardwareManager

_CONTROL_MIN_HEIGHT = 72  # touch-target floor (matches the runner tab height)
_COMPACT_MIN_HEIGHT = 32  # desktop: a mouse target
_SPACING = 10

logger = logging.getLogger(__name__)

# A range with more discrete steps than this is not usefully draggable on a
# ~400px touch track, so it renders as precise entry alone (no slider).
_SLIDER_MAX_STEPS = 4096

# Actions whose value is a readable measurement rather than a command.
_READ_ACTIONS = ("read", "read_voltage", "read_analog", "read_digital")

# Standard digital primitives that are subsumed by the single stateful switch
# (the "set" action), so they are not rendered as separate buttons.
_SWITCH_REDUNDANT = ("on", "off", "toggle")

# Secondary helper actions covered by a primary control of the same device.
_SECONDARY = ("set_percent",)


class _RowRefs(NamedTuple):
    dot: QLabel
    value: QLabel
    link: QLabel
    manual: QLabel


class RunnerDeviceControls(QWidget):
    """Touch controls generated from every device's declared actions."""

    # (device_id, action_name, value)
    action_write_requested = Signal(str, str, object)
    # (device_id, action_name) — an action that takes no value
    action_fire_requested = Signal(str, str)
    # (device_id, action_name) — a readable action
    read_requested = Signal(str, str)
    # (start_node_id) — run a graph function from its tap button
    function_run_requested = Signal(str)
    # (running) — a function run started / truly ended; the run box shows its
    # Stop (as an emergency stop) meanwhile, since the session stays IDLE.
    function_running_changed = Signal(bool)
    # (device_id, action_name, [positional args]) -- an action driven with the
    # values from its declared argument fields.
    action_call_requested = Signal(str, str, object)

    def __init__(
        self,
        hardware_manager: HardwareManager,
        session_fn: Callable[[], object] | None = None,
        parent: QWidget | None = None,
        compact: bool = False,
    ):
        super().__init__(parent)
        self._hardware_manager = hardware_manager
        # Desktop (mouse) sizing: smaller controls, and no "Set" caption,
        # since the device row above already names what the control drives.
        self._compact = compact
        self._min_h = _COMPACT_MIN_HEIGHT if compact else _CONTROL_MIN_HEIGHT
        # Returns the current ExperimentSession (or None). When absent, the
        # Functions section is never built (used by device-only tests).
        self._session_fn = session_fn
        # value-label widgets keyed by (dev_id, action) for read display updates
        self._value_labels: dict[tuple[str, str], QLabel] = {}
        # interactive widgets keyed by (dev_id, action) -> {role: widget}, for
        # driving and for tests
        self._widgets: dict[tuple[str, str], dict[str, QWidget]] = {}
        # function run buttons keyed by start_node_id -> (button, base_label)
        self._function_buttons: dict[str, tuple[QPushButton, str]] = {}
        # last device-confirmed value per (dev_id, action) slider, so a failed
        # write can revert the control to what the device actually holds
        self._committed: dict[tuple[str, str], int] = {}
        self.setObjectName("runnerDeviceControls")
        self._rows: dict[str, _RowRefs] = {}
        self._state_name = "IDLE"
        self._value_timer = QTimer(self)
        self._value_timer.setInterval(get_config().timing.device_refresh_interval_ms)
        self._value_timer.timeout.connect(self.refresh_values)
        self._setup_ui()

    # --- UI scaffolding ---

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(_SPACING)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._scroll.setStyleSheet("background-color: transparent;")
        QScroller.grabGesture(
            self._scroll.viewport(), QScroller.ScrollerGestureType.LeftMouseButtonGesture
        )

        self._content = QWidget()
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(0, 0, 0, 0)
        self._content_layout.setSpacing(_SPACING)
        self._scroll.setWidget(self._content)
        layout.addWidget(self._scroll, 1)

        # Persistent status strip: failures and clamp/load warnings land here as
        # icon + text and stay until superseded, since a touch-screen operator
        # never sees a transient status-bar toast. Hidden until there's news.
        self._status = QLabel()
        self._status.setObjectName("runnerStatusStrip")
        self._status.setWordWrap(True)
        self._status.setVisible(False)
        layout.addWidget(self._status)

    # --- Control planning ---

    def _controls_for(self, device) -> list[tuple[str, str, object]]:
        """Return ``(kind, action, spec)`` descriptors for a device's controls.

        Order follows the device's own action order (stable across refreshes).
        Redundant digital primitives and secondary helpers are skipped when a
        primary control already covers them, so a digital output shows one
        switch (not On/Off/Toggle) and a PWM output shows one slider (not also
        ``set_percent``).
        """
        actions = list(device.actions.keys())
        has_switch = any(
            (s := device.value_spec(a)) is not None and s.kind == KIND_SWITCH for a in actions
        )
        has_primary_value = any(device.value_spec(a) is not None for a in actions)
        controls: list[tuple[str, str, object]] = []
        read_seen = False
        # A device with several sensors (a plugin pod reading two analog
        # inputs, say) lists the reads it wants as rows of their own, as
        # {action: label}. Everything else keeps one read display per device.
        own_rows = _declared_reads(device)
        for action in actions:
            spec = device.value_spec(action)
            # A read action is a measurement, not a command — classify it first,
            # even though its value_spec carries the reading's range (which nodes
            # use). Otherwise a whole-number read spec (e.g. AnalogInput "read")
            # would render as a write slider that calls read() with an argument.
            if action in own_rows:
                # For a read row, the third slot carries the button's label.
                controls.append(("read", action, own_rows[action]))
            elif action in _READ_ACTIONS or action.startswith("read"):
                if not read_seen and not own_rows:  # one read display per device
                    controls.append(("read", action, None))
                    read_seen = True
            elif spec is not None and spec.kind == KIND_SWITCH:
                controls.append(("switch", action, spec))
            elif spec is not None and spec.kind == KIND_WHOLE:
                if action in _SECONDARY and has_primary_value:
                    continue
                controls.append(("slider", action, spec))
            elif action in _SWITCH_REDUNDANT and has_switch:
                continue
            elif _needs_args(device, action):
                # An action with required arguments must never become a plain
                # fire button: that button called execute_action(action) with
                # none of them, which is a TypeError every time it is pressed.
                schema = _args_schema(device, action)
                if schema:
                    controls.append(("action_args", action, schema))
                # No declared schema means there is nothing to send. Omitted
                # rather than shown disabled: the runner is a touchscreen with
                # no tooltips, so a dead control explains nothing.
            else:
                controls.append(("button", action, None))
        return controls

    # --- Public API ---

    def refresh(self) -> None:
        """Rebuild the Functions section and all device sections.

        Functions (from the session graph) render above the device controls in
        the single shared scroll area, so a touchscreen operator scrolls one
        list. Both are rebuilt together since either can change on a load.
        """
        while self._content_layout.count():
            item = self._content_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        self._value_labels.clear()
        self._widgets.clear()
        self._function_buttons.clear()
        self._committed.clear()
        self._rows.clear()

        functions_section = self._make_functions_section()
        if functions_section is not None:
            self._content_layout.addWidget(functions_section)

        added = functions_section is not None
        for dev_id, device in self._hardware_manager.devices.items():
            section = self._make_device_section(dev_id, device)
            if section is not None:
                self._content_layout.addWidget(section)
                added = True
        if not added:
            empty = QLabel("No devices yet. Add a board and devices in the Design tab.")
            empty.setProperty("textRole", "muted")
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty.setWordWrap(True)
            self._content_layout.addWidget(empty)
        self._content_layout.addStretch(1)

    def _make_functions_section(self) -> QWidget | None:
        """Build the Functions run-button section, or None when there are none.

        Only complete functions (a reachable EndFunction) are offered — an
        incomplete chain would only ever time out. Duplicate display names are
        disambiguated; each button still binds by ``start_node_id``.
        """
        if self._session_fn is None:
            return None
        session = self._session_fn()
        infos = [f for f in list_graph_functions(session) if f.has_end]
        if not infos:
            return None

        section = QWidget()
        layout = QVBoxLayout(section)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        heading = QLabel("Functions")
        heading.setProperty("class", "device-section-header")
        layout.addWidget(heading)

        for label, start_node_id in build_picker_labels(infos):
            btn = QPushButton(label)
            btn.setMinimumHeight(self._min_h)
            btn.clicked.connect(
                lambda _=False, sid=start_node_id: self.function_run_requested.emit(sid)
            )
            self._function_buttons[start_node_id] = (btn, label)
            layout.addWidget(btn)
        return section

    def set_function_running(self, start_node_id: str, running: bool) -> None:
        """Show a per-button running affordance (disabled + 'Running…').

        Re-enabled only when the caller reports the run truly ended, so the
        button never invites a second tap while the chain may still be driving
        hardware.
        """
        # Before the button lookup: the run is real even if a refresh rebuilt
        # the section under it.
        self.function_running_changed.emit(bool(running))
        entry = self._function_buttons.get(start_node_id)
        if entry is None:
            return
        btn, base_label = entry
        btn.setEnabled(not running)
        btn.setText(f"{base_label} — Running…" if running else base_label)

    def _make_device_section(self, dev_id: str, device) -> QWidget | None:
        controls = self._controls_for(device)
        if not controls:
            return None
        section = QWidget()
        layout = QVBoxLayout(section)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        layout.addWidget(self._make_status_row(dev_id, device))

        for kind, action, spec in controls:
            builder = {
                "switch": self._make_switch,
                "slider": self._make_slider,
                "read": self._make_read,
                "button": self._make_button,
                "action_args": self._make_action_args,
            }[kind]
            layout.addWidget(builder(dev_id, action, spec))
        # After the controls exist: a rebuilt switch must read what the device
        # holds, or a tap meant to turn an ON output off would send ON.
        self._sync_controls(dev_id, device)
        return section

    def _sync_controls(self, dev_id: str, device) -> None:
        """Set a device's switches and sliders to the value it holds now.

        Quietly (no write is sent). A slider being dragged or a spin box being
        typed into is left alone, so a refresh never yanks a control out from
        under the operator. A device that does not expose its value keeps
        whatever the control shows.
        """
        for (wid_dev, action), widgets in self._widgets.items():
            if wid_dev != dev_id:
                continue
            value = _held_value(device, action)
            if value is None:
                continue
            switch = widgets.get("switch")
            if switch is not None:
                if isinstance(value, bool):
                    _set_switch_quiet(switch, value)
                continue
            if (
                "spin" not in widgets
                or isinstance(value, bool)
                or not isinstance(value, (int, float))
            ):
                continue
            value = int(value)
            spin, slider = widgets.get("spin"), widgets.get("slider")
            if (slider is not None and slider.isSliderDown()) or (
                spin is not None and spin.hasFocus()
            ):
                continue
            if spin is not None:
                _set_quiet(spin, value)
            if slider is not None:
                _set_quiet(slider, value)
            self._committed[(dev_id, action)] = value

    def _make_status_row(self, dev_id: str, device) -> QWidget:
        """Dot, name and type, live value; plus a 'set by you' line under it."""
        row = QWidget()
        row.setProperty("deviceRow", True)
        grid = QGridLayout(row)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(0)
        dot = QLabel("●")
        dot.setProperty("deviceDot", True)
        name = QLabel(dev_id)
        name.setProperty("class", "device-section-header")
        kind = QLabel(getattr(device, "device_type", ""))
        kind.setProperty("textRole", "muted")
        value = QLabel()
        value.setProperty("deviceValue", True)
        value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        link = QLabel()
        link.setProperty("textRole", "muted")
        manual = QLabel()
        manual.setProperty("textRole", "muted")
        manual.hide()
        grid.addWidget(dot, 0, 0, 2, 1)
        grid.addWidget(name, 0, 1)
        grid.addWidget(value, 0, 2, 2, 1)
        grid.addWidget(kind, 1, 1)
        grid.addWidget(manual, 2, 1, 1, 2)
        grid.setColumnStretch(1, 1)
        self._rows[dev_id] = _RowRefs(dot, value, link, manual)
        self._paint_row(dev_id, device)
        return row

    def _paint_row(self, dev_id: str, device) -> None:
        refs = self._rows[dev_id]
        text, _colour, _size = device_state_display(device)
        refs.value.setText(text.replace("\n", "  "))
        link = getattr(device, "link_state", None)
        refs.dot.setStyleSheet(f"color: {link_status_color(link)};")
        refs.dot.setToolTip(link_status_text(link))
        refs.link.setText(link_status_text(link))

    def refresh_values(self) -> None:
        devices = self._hardware_manager.devices
        for dev_id in self._rows:
            device = devices.get(dev_id)
            if device is not None:
                self._paint_row(dev_id, device)
                # The flow, or Stop driving outputs low, moves values too.
                self._sync_controls(dev_id, device)

    def update_state(self, state_name: str) -> None:
        previous, self._state_name = self._state_name, state_name
        if state_name == "RUNNING" and previous not in ("RUNNING", "PAUSED"):
            # A new run: last run's "set by you" notes no longer apply.
            for refs in self._rows.values():
                refs.manual.hide()
                refs.manual.clear()
        if state_name == "RUNNING":
            self._value_timer.start()
        else:
            self._value_timer.stop()
            self.refresh_values()

    def closeEvent(self, event) -> None:
        self._value_timer.stop()
        super().closeEvent(event)

    # --- Control builders ---

    def _labeled(self, action: str, unit: str = "") -> QLabel:
        text = _title(action) + (f" ({unit})" if unit else "")
        return QLabel(text)

    def _captioned(self, action: str) -> bool:
        """Whether a control gets its action caption ("Set", "Pulse", ...)."""
        return not (self._compact and action == "set")

    def _make_switch(self, dev_id: str, action: str, spec) -> QWidget:
        block = QWidget()
        row = QHBoxLayout(block)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(_SPACING)
        if self._captioned(action):
            row.addWidget(self._labeled(action))
        switch = QPushButton("OFF")
        switch.setCheckable(True)
        switch.setMinimumHeight(self._min_h)
        if self._compact:
            switch.setProperty("deviceSwitch", True)
            switch.setFixedWidth(64)

        def _on_toggle(checked: bool) -> None:
            switch.setText("ON" if checked else "OFF")
            self.action_write_requested.emit(dev_id, action, bool(checked))

        switch.toggled.connect(_on_toggle)
        if self._compact:
            row.addWidget(switch)
            row.addStretch(1)
        else:
            row.addWidget(switch, 1)
        self._widgets[(dev_id, action)] = {"switch": switch}
        return block

    def _make_slider(self, dev_id: str, action: str, spec) -> QWidget:
        block = QWidget()
        layout = QVBoxLayout(block)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        if self._captioned(action):
            layout.addWidget(self._labeled(action, spec.unit))

        row = QHBoxLayout()
        row.setSpacing(_SPACING)

        spin = QSpinBox()
        spin.setRange(spec.min, spec.max)
        spin.setSingleStep(max(1, spec.step))
        spin.setMinimumHeight(self._min_h)

        steps = (spec.max - spec.min) // max(1, spec.step)
        slider = None
        if steps <= _SLIDER_MAX_STEPS:
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(spec.min, spec.max)
            slider.setSingleStep(max(1, spec.step))
            slider.setMinimumHeight(self._min_h)

            # Live readout during drag, but commit (write) only on release, so
            # dragging never ramps the device through intermediate values.
            # sliderReleased fires only after the handle itself was pressed, so
            # a change made any other way -- a tap or hold on the track (page
            # step), the arrow keys -- commits as it happens; otherwise the
            # display would show a value that was never sent.
            def _on_value(v: int) -> None:
                _set_quiet(spin, v)
                if not slider.isSliderDown():
                    self.action_write_requested.emit(dev_id, action, v)

            slider.valueChanged.connect(_on_value)
            slider.sliderReleased.connect(
                lambda: self.action_write_requested.emit(dev_id, action, slider.value())
            )
            row.addWidget(slider, 1)

        # The spin box is the precise-entry path: type a value or nudge by step;
        # committing it writes and syncs the slider.
        def _commit_spin() -> None:
            if slider is not None:
                _set_quiet(slider, spin.value())
            self.action_write_requested.emit(dev_id, action, spin.value())

        spin.editingFinished.connect(_commit_spin)
        row.addWidget(spin)
        layout.addLayout(row)
        self._widgets[(dev_id, action)] = {"spin": spin, "slider": slider}
        # Seed the confirmed value to what the control starts at.
        self._committed[(dev_id, action)] = spin.value()
        return block

    def _make_button(self, dev_id: str, action: str, spec) -> QWidget:
        btn = QPushButton(_title(action))
        btn.setMinimumHeight(self._min_h)
        btn.clicked.connect(lambda _=False: self.action_fire_requested.emit(dev_id, action))
        self._widgets[(dev_id, action)] = {"button": btn}
        return btn

    def _make_action_args(self, dev_id: str, action: str, schema) -> QWidget:
        """Labelled fields plus a fire button, for an action with arguments.

        Stored under an ``args`` key rather than ``spin``/``slider`` on
        purpose: those keys drive the optimistic-revert path in
        on_action_failed, and there is no single committed value to snap an
        argument form back to.
        """
        block = QWidget()
        layout = QVBoxLayout(block)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self._labeled(action))

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        fields: dict[str, tuple] = {}
        build_schema_widgets(form, schema, fields)
        for widget, _ftype in fields.values():
            widget.setMinimumHeight(self._min_h)
        layout.addLayout(form)

        btn = QPushButton(_title(action))
        btn.setMinimumHeight(self._min_h)
        btn.clicked.connect(
            lambda _=False: self.action_call_requested.emit(
                dev_id,
                action,
                [read_schema_widget(w, t) for w, t in fields.values()],
            )
        )
        layout.addWidget(btn)

        self._widgets[(dev_id, action)] = {"args": fields, "button": btn}
        return block

    def _make_read(self, dev_id: str, action: str, label) -> QWidget:
        block = QWidget()
        row = QHBoxLayout(block)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(_SPACING)
        read_btn = QPushButton(label or "Read")
        read_btn.setMinimumHeight(self._min_h)
        read_btn.clicked.connect(lambda _=False: self.read_requested.emit(dev_id, action))
        value_label = QLabel("—")
        self._value_labels[(dev_id, action)] = value_label
        self._widgets[(dev_id, action)] = {"read": read_btn}
        row.addWidget(read_btn)
        row.addWidget(value_label, 1)
        return block

    def set_read_value(self, dev_id: str, action: str, text: str) -> None:
        lbl = self._value_labels.get((dev_id, action))
        if lbl is not None:
            lbl.setText(text)

    # --- Status + optimistic feedback ---

    _LEVEL_ICON = {"error": "✗", "warn": "⚠", "info": "·"}

    def show_status(self, text: str, level: str = "error") -> None:
        """Show a persistent icon+text notice (text, not color alone)."""
        self._status.setText(f"{self._LEVEL_ICON.get(level, '·')}  {text}")
        self._status.setProperty("level", level)
        self._status.setVisible(True)
        # Re-polish so the dynamic 'level' property restyles the strip.
        self._status.style().unpolish(self._status)
        self._status.style().polish(self._status)

    def clear_status(self) -> None:
        self._status.clear()
        self._status.setVisible(False)

    def on_action_succeeded(self, dev_id: str, action: str, *value) -> None:
        """A write/command succeeded: record the confirmed slider value, clear status.

        Recording the confirmed value lets a *later* failed write revert the
        slider to what the device actually holds rather than the rejected value.
        """
        key = (dev_id, action)
        widgets = self._widgets.get(key, {})
        if value and ("spin" in widgets or "slider" in widgets):
            try:
                self._committed[key] = int(value[0])
            except (TypeError, ValueError):
                pass  # non-numeric value: keep the last committed one
        device = self._hardware_manager.devices.get(dev_id)
        if device is not None and dev_id in self._rows:
            self._paint_row(dev_id, device)
            self._sync_controls(dev_id, device)
        refs = self._rows.get(dev_id)
        if refs is not None and self._state_name in ("RUNNING", "PAUSED"):
            refs.manual.setText(f"set by you {datetime.now():%H:%M}")
            refs.manual.show()
        self.clear_status()

    def on_action_failed(self, dev_id: str, action: str, message: str) -> None:
        """A write failed: revert an optimistic control and surface the failure."""
        key = (dev_id, action)
        widgets = self._widgets.get(key, {})
        switch = widgets.get("switch")
        if switch is not None:
            # The switch optimistically flipped on tap; put it back -- to what
            # the device holds when it says, since a refresh may already have.
            device = self._hardware_manager.devices.get(dev_id)
            held = _held_value(device, action) if device is not None else None
            if isinstance(held, bool):
                _set_switch_quiet(switch, held)
            else:
                _set_switch_quiet(switch, not switch.isChecked())
        elif "spin" in widgets or "slider" in widgets:
            # The slider/spin shows the rejected value; snap it back to the last
            # value the device confirmed so the UI can't imply a set that failed.
            revert_to = self._committed.get(key)
            if revert_to is not None:
                if widgets.get("spin") is not None:
                    _set_quiet(widgets["spin"], revert_to)
                if widgets.get("slider") is not None:
                    _set_quiet(widgets["slider"], revert_to)
        self.show_status(message, level="error")


def _needs_args(device, action: str) -> bool:
    """Whether ``action`` cannot be called with no arguments.

    Asks the device first; falls back to signature introspection for a plugin
    device predating ``action_needs_args``, so an unknown device never gets a
    button that raises TypeError on the first press.
    """
    asker = getattr(device, "action_needs_args", None)
    if callable(asker):
        try:
            return bool(asker(action))
        except Exception:
            logger.debug(
                "action_needs_args(%r) raised; inspecting the signature instead",
                action,
                exc_info=True,
            )
    import inspect

    try:
        parameters = inspect.signature(device.actions[action]).parameters.values()
    except (KeyError, TypeError, ValueError):
        return False
    return any(
        param.default is inspect.Parameter.empty
        and param.kind in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD)
        for param in parameters
    )


def _args_schema(device, action: str) -> list[dict]:
    """The device's declared argument fields for ``action`` (empty if none)."""
    asker = getattr(device, "action_args_schema", None)
    if not callable(asker):
        return []
    try:
        return list(asker(action) or [])
    except Exception:
        return []


def _declared_reads(device) -> dict[str, str]:
    """The reads a device asks to show as separate rows, as ``{action: label}``.

    Read from the device's optional ``RUNNER_READS``: a mapping of action to
    button label, or a sequence of actions (labelled from their names). Only
    actions the device really has, and that need no arguments, are kept, so a
    stale or awkward declaration can neither add a dead button nor take the
    runner down.
    """
    try:
        declared = getattr(device, "RUNNER_READS", None) or {}
        if not isinstance(declared, dict):
            declared = {name: _title(name) for name in declared}
        actions = device.actions
        return {
            str(name): str(label)
            for name, label in declared.items()
            if name in actions and not _needs_args(device, name)
        }
    except Exception:
        logger.debug("Could not read RUNNER_READS from %s", device, exc_info=True)
        return {}


def _title(action: str) -> str:
    """Humanize an action identifier for display (``set_angle`` -> ``Set Angle``)."""
    return action.replace("_", " ").title()


def _set_quiet(widget, value) -> None:
    """Set a widget's value without emitting its change signals (avoids loops)."""
    widget.blockSignals(True)
    widget.setValue(value)
    widget.blockSignals(False)


def _set_switch_quiet(switch: QPushButton, on: bool) -> None:
    """Show a switch as ``on`` without sending a write."""
    switch.blockSignals(True)
    switch.setChecked(on)
    switch.setText("ON" if on else "OFF")
    switch.blockSignals(False)


# Where the built-in devices keep the value their last write left, per action:
# a digital output's ``set`` is ``_state``, a PWM output's is ``_value``, a
# servo's ``set_angle`` is ``_angle``. A device keeping it elsewhere is not
# seeded (its control shows its default, as before).
_HELD_VALUE_ATTRS = {"set": ("_state", "_value"), "set_angle": ("_angle",)}


def _held_value(device, action: str):
    """The value ``device`` holds for ``action``, or None if it does not say."""
    for attr in _HELD_VALUE_ATTRS.get(action, ()):
        value = getattr(device, attr, None)
        if value is not None:
            return value
    return None
