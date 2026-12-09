"""
Device Control Panel - Dock widget for direct device I/O control.

Provides digital output (ON/OFF/Toggle), PWM control, servo control,
and analog/digital input reading with continuous polling support.
"""

import logging
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from glider.core.device_drive import set_digital, set_pwm, toggle_digital
from glider.gui.device_status import link_is_usable, link_status_text
from glider.gui.widgets.schema_form import build_schema_widgets, read_schema_widget

if TYPE_CHECKING:
    from glider.core.hardware_manager import HardwareManager

logger = logging.getLogger(__name__)


class DeviceControlPanel(QWidget):
    """Panel for direct device I/O control."""

    status_message = Signal(str, int)  # message, timeout_ms
    analog_value_received = Signal(int, int)  # pin, value

    # Device types whose live value can be read from this panel's Read controls.
    READABLE_DEVICE_TYPES = ("DigitalInput", "AnalogInput", "ADS1115", "GenericI2C")

    def __init__(self, hardware_manager: "HardwareManager", run_async_fn, parent=None):
        super().__init__(parent)
        self._hardware_manager = hardware_manager
        self._run_async = run_async_fn

        # Async task tracking
        self._pending_tasks: set = set()

        # Real-time callback tracking for analog inputs
        self._analog_callback_board = None
        self._analog_callback_pin = None
        self._analog_callback_func = None

        # PWM debounce
        self._pwm_debounce_timer = None
        self._pending_pwm_value = 0
        # True while an Auto-poll read is in flight (see _poll_input).
        self._poll_busy = False
        self._pending_pwm_device = None

        # action name -> {field key: (widget, ftype)} for the currently
        # selected device. Cleared with the buttons; a stale widget from the
        # previous device would be read on the next press.
        self._action_arg_widgets: dict[str, dict[str, tuple]] = {}
        # action name -> its button, so the link gating can be re-applied to a
        # panel that is already open without rebuilding anything.
        self._action_buttons: dict[str, QPushButton] = {}
        # Actions this panel can never press whatever the link does: they take
        # arguments the device declares no schema for. Held apart from the link
        # gating so a reconnect does not light them up.
        self._undrivable_actions: set[str] = set()

        self._setup_ui()
        self.analog_value_received.connect(self._on_analog_value_received)

    def _setup_ui(self):
        """Build the device control panel UI."""
        # Wrap in scroll area for touch screens
        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)

        control_scroll = QScrollArea()
        control_scroll.setWidgetResizable(True)
        control_scroll.setFrameShape(QFrame.Shape.NoFrame)
        control_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        control_widget = QWidget()
        control_widget.setMinimumWidth(240)
        self._control_layout = QVBoxLayout(control_widget)
        self._control_layout.setContentsMargins(6, 6, 6, 6)
        self._control_layout.setSpacing(8)

        # Device selector row
        device_layout = QHBoxLayout()
        device_layout.setSpacing(6)
        device_label = QLabel("Device:")
        device_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._device_combo = QComboBox()
        self._device_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._device_combo.currentTextChanged.connect(self._on_device_selected)
        device_layout.addWidget(device_label)
        device_layout.addWidget(self._device_combo, 1)
        self._control_layout.addLayout(device_layout)

        # Output Controls group
        self._control_group = QGroupBox("Output Controls")
        self._control_group_layout = QVBoxLayout(self._control_group)
        self._control_group_layout.setContentsMargins(8, 12, 8, 8)
        self._control_group_layout.setSpacing(8)

        # Digital output controls
        self._digital_widget = QWidget()
        digital_layout = QHBoxLayout(self._digital_widget)
        digital_layout.setContentsMargins(0, 0, 0, 0)
        digital_layout.setSpacing(4)
        self._on_btn = QPushButton("ON")
        self._on_btn.setMinimumHeight(32)
        self._on_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._on_btn.clicked.connect(lambda: self._set_digital_output(True))
        self._off_btn = QPushButton("OFF")
        self._off_btn.setMinimumHeight(32)
        self._off_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._off_btn.clicked.connect(lambda: self._set_digital_output(False))
        self._toggle_btn = QPushButton("Toggle")
        self._toggle_btn.setMinimumHeight(32)
        self._toggle_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._toggle_btn.clicked.connect(self._toggle_digital_output)
        digital_layout.addWidget(self._on_btn)
        digital_layout.addWidget(self._off_btn)
        digital_layout.addWidget(self._toggle_btn)
        self._control_group_layout.addWidget(self._digital_widget)

        # Actions declared by the device itself. Everything above is a control
        # for one hardcoded device type; this is the one that works for a device
        # type core has never heard of, which is every plugin device.
        self._actions_widget = QWidget()
        self._actions_layout = QHBoxLayout(self._actions_widget)
        self._actions_layout.setContentsMargins(0, 0, 0, 0)
        self._actions_layout.setSpacing(4)
        self._control_group_layout.addWidget(self._actions_widget)

        # Argument fields for the actions that declare them. A row of buttons
        # has nowhere to put a period and a duration; this is where they go.
        self._action_args_widget = QWidget()
        self._action_args_layout = QFormLayout(self._action_args_widget)
        self._action_args_layout.setContentsMargins(0, 4, 0, 0)
        self._control_group_layout.addWidget(self._action_args_widget)

        # PWM control row
        self._pwm_widget = QWidget()
        pwm_layout = QHBoxLayout(self._pwm_widget)
        pwm_layout.setContentsMargins(0, 0, 0, 0)
        pwm_layout.setSpacing(6)
        pwm_label = QLabel("PWM:")
        pwm_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._pwm_spinbox = QSpinBox()
        self._pwm_spinbox.setRange(0, 255)
        self._pwm_spinbox.setMinimumHeight(35)
        self._pwm_spinbox.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._pwm_spinbox.valueChanged.connect(self._on_pwm_changed)
        self._pwm_slider = QSlider(Qt.Orientation.Horizontal)
        self._pwm_slider.setRange(0, 255)
        self._pwm_slider.hide()
        self._pwm_spinbox.valueChanged.connect(self._pwm_slider.setValue)
        pwm_layout.addWidget(pwm_label)
        pwm_layout.addWidget(self._pwm_spinbox, 1)
        self._control_group_layout.addWidget(self._pwm_widget)
        self._pwm_widget.hide()

        self._control_layout.addWidget(self._control_group)

        # Input Reading group
        input_group = QGroupBox("Input Reading")
        input_group_layout = QVBoxLayout(input_group)
        input_group_layout.setContentsMargins(8, 12, 8, 8)
        input_group_layout.setSpacing(8)

        self._input_value_label = QLabel("--")
        self._input_value_label.setWordWrap(True)
        self._input_value_label.setProperty("inputValue", True)
        self._input_value_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._input_value_label.setMinimumHeight(48)
        self._input_value_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        input_group_layout.addWidget(self._input_value_label)

        self._read_btn = QPushButton("Read")
        self._read_btn.setMinimumHeight(32)
        self._read_btn.clicked.connect(self._read_input_once)
        input_group_layout.addWidget(self._read_btn)

        poll_row = QHBoxLayout()
        poll_row.setSpacing(8)
        self._continuous_checkbox = QCheckBox("Auto")
        self._continuous_checkbox.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        # Wire the checkbox to its handler. Without this, toggling "Auto" did
        # nothing at all — the handler existed only as dead code.
        self._continuous_checkbox.stateChanged.connect(self._on_continuous_changed)
        poll_row.addWidget(self._continuous_checkbox)

        poll_label = QLabel("Interval:")
        poll_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        poll_row.addWidget(poll_label)

        self._poll_spinbox = QSpinBox()
        self._poll_spinbox.setRange(50, 5000)
        self._poll_spinbox.setValue(100)
        self._poll_spinbox.setSuffix(" ms")
        self._poll_spinbox.setMinimumHeight(28)
        self._poll_spinbox.valueChanged.connect(self._on_poll_interval_changed)
        poll_row.addWidget(self._poll_spinbox)

        input_group_layout.addLayout(poll_row)
        self._input_group = input_group
        self._control_layout.addWidget(input_group)

        # Timer for continuous reading
        self._input_poll_timer = QTimer(self)
        self._input_poll_timer.timeout.connect(self._poll_input)

        # Status display
        self._device_status_label = QLabel("No device selected")
        self._device_status_label.setWordWrap(True)
        self._device_status_label.setProperty("textRole", "muted")
        self._device_status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._control_layout.addWidget(self._device_status_label)

        self._control_layout.addStretch()

        control_scroll.setWidget(control_widget)
        outer_layout.addWidget(control_scroll)

    # --- Public API ---

    def refresh_devices(self):
        """Refresh the device selector combo box."""
        self._device_combo.clear()
        self._device_combo.addItem("-- Select Device --", None)

        for device_id, device in self._hardware_manager.devices.items():
            device_name = getattr(device, "name", device_id)
            device_type = getattr(device, "device_type", "unknown")
            self._device_combo.addItem(f"{device_name} ({device_type})", device_id)

    def refresh_link_state(self) -> None:
        """Repaint the status line and re-gate the buttons for the selection.

        The gating used to be evaluated only when a device was *selected*, so a
        peripheral dropping while this panel was open left every button live
        over a label still reading "Ready" -- a press that is certain to fail,
        offered as though it were not.

        Deliberately not ``_on_device_selected``: that rebuilds the argument
        fields, which would discard the period and duration an operator had
        already typed into them. Nothing here is rebuilt.
        """
        device = self._get_selected_device()
        if device is None:
            return
        device_type = getattr(device, "device_type", "unknown")
        link = getattr(device, "link_state", None)
        self._device_status_label.setText(f"Status: {link_status_text(link)} | Type: {device_type}")
        self._apply_action_link_state(device)

    def stop_polling(self):
        """Stop all continuous input reading."""
        self._input_poll_timer.stop()
        self._stop_analog_callback()
        if self._continuous_checkbox.isChecked():
            self._continuous_checkbox.setChecked(False)

    # --- Internal methods ---

    def _on_device_selected(self, text: str) -> None:
        """Handle device selection change."""
        self._input_poll_timer.stop()
        self._continuous_checkbox.setChecked(False)
        self._input_value_label.setText("--")

        device_id = self._device_combo.currentData()
        if device_id is None:
            self._device_status_label.setText("Status: No device selected")
            self._input_group.setEnabled(False)
            self._clear_action_buttons()
            return

        device = self._hardware_manager.get_device(device_id)
        if device is None:
            self._device_status_label.setText("Status: Device not found")
            self._input_group.setEnabled(False)
            self._clear_action_buttons()
            return

        device_type = getattr(device, "device_type", "unknown")
        link = getattr(device, "link_state", None)
        self._device_status_label.setText(f"Status: {link_status_text(link)} | Type: {device_type}")

        # Enable/disable input reading based on device type
        is_input_device = device_type in self.READABLE_DEVICE_TYPES
        self._input_group.setEnabled(is_input_device)

        # Show/hide appropriate output controls based on device type
        is_digital_output = device_type == "DigitalOutput"
        is_pwm_output = device_type == "PWMOutput"
        is_output = is_digital_output or is_pwm_output

        # A device with no bespoke control still has its declared actions.
        # is_output is passed in rather than branched around here, so the
        # clear (and hiding the argument fields) always happens -- switching
        # to a DigitalOutput/PWMOutput must not leave the previous device's
        # buttons or fields on screen.
        has_actions = self._build_action_buttons(device, is_output=is_output)

        self._control_group.setVisible(is_output or has_actions)
        self._digital_widget.setVisible(is_digital_output)
        self._pwm_widget.setVisible(is_pwm_output)
        self._actions_widget.setVisible(has_actions)
        if is_pwm_output:
            # Range from the device's declared spec, not a hardcoded 0-255, so a
            # higher-resolution PWM board (12-bit -> 0-4095) is controllable here.
            spec = device.value_spec("set") if hasattr(device, "value_spec") else None
            lo, hi = (spec.min, spec.max) if spec is not None else (0, 255)
            current_value = getattr(device, "_value", 0)
            # Signals blocked across setRange too: a narrower range clamps the
            # previous device's value, and that valueChanged would be written
            # (debounced) to the device just selected.
            for widget in (self._pwm_spinbox, self._pwm_slider):
                widget.blockSignals(True)
                try:
                    widget.setRange(lo, hi)
                    widget.setValue(current_value)
                finally:
                    widget.blockSignals(False)

    def _clear_action_buttons(self) -> None:
        self._action_arg_widgets.clear()
        self._action_buttons.clear()
        self._undrivable_actions.clear()
        for layout in (self._actions_layout, self._action_args_layout):
            while layout.count():
                item = layout.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    # setParent(None) first: deleteLater only *queues*
                    # destruction, so without this the previous device's
                    # buttons remain children -- and remain clickable -- until
                    # the event loop turns.
                    widget.setParent(None)
                    widget.deleteLater()

    def _build_action_buttons(self, device, *, is_output: bool = False) -> bool:
        """One button per action the device declares, plus any argument fields.

        This is how a Maimu gets its ``on`` and ``off`` -- which is how you
        tell which of six stimulators on the bench is the one you just added --
        and how any plugin device gets manual control without core knowing its
        type.

        An action that takes arguments is pressable when the device declares
        them in ``ACTION_ARGS_SCHEMA``: the fields render beneath the button
        row and the values are passed positionally in the declared order. An
        action that takes arguments and declares none stays disabled, because
        the panel genuinely has nothing to send; the tooltip says where to
        drive it from instead.

        Buttons are dead while the link is down. Offering a press that is
        certain to fail is worse than greying it.

        Always clears the previous device's buttons and argument fields first,
        even for a device the panel drives through DigitalOutput/PWMOutput's
        bespoke controls (``is_output``) -- without this, a device with a
        declared ``ACTION_ARGS_SCHEMA`` left its live argument fields on
        screen, editable, under the new device's ON/OFF/Toggle row.

        Returns whether any button was built. Never raises: a device with an
        awkward ``actions`` property must not take the panel down mid-session.
        """
        self._clear_action_buttons()
        if is_output:
            self._action_args_widget.setVisible(False)
            return False
        try:
            actions = dict(getattr(device, "actions", {}) or {})
        except Exception:
            logger.warning("Could not read actions from %s", device, exc_info=True)
            return False

        built = False
        for name in actions:
            needs_args = self._needs_args(device, name)
            schema = self._args_schema(device, name) if needs_args else []

            button = QPushButton(name)
            button.setMinimumHeight(32)
            button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            # Connected unconditionally, and availability carried entirely by
            # setEnabled: a disabled QPushButton emits nothing, and the link can
            # come back under a panel that is already open.
            button.clicked.connect(
                lambda _checked=False, action=name: self._run_device_action(action)
            )
            self._action_buttons[name] = button

            if needs_args and not schema:
                self._undrivable_actions.add(name)
                button.setEnabled(False)
                button.setToolTip(
                    f"{name} takes arguments this device does not declare; "
                    "drive it from a Device Action node or a node for this device."
                )

            if schema:
                fields: dict[str, tuple] = {}
                build_schema_widgets(self._action_args_layout, schema, fields)
                self._action_arg_widgets[name] = fields

            self._actions_layout.addWidget(button)
            built = True

        self._apply_action_link_state(device)
        self._action_args_widget.setVisible(bool(self._action_arg_widgets))
        return built

    def _apply_action_link_state(self, device) -> None:
        """Gate the built buttons (and their fields) on the device's link.

        Shared by the build and by :meth:`refresh_link_state`, so a link that
        moves under an open panel is gated by exactly the rule that gated it at
        selection time. Touches enablement and tooltips only -- never the field
        values, which belong to the operator.
        """
        link = getattr(device, "link_state", None)
        usable = link_is_usable(link)
        state_word = link_status_text(link).lower()
        for name, button in self._action_buttons.items():
            if name in self._undrivable_actions:
                continue  # dead for a reason no reconnect can fix
            button.setEnabled(usable)
            button.setToolTip(
                f"Run {name} on this device"
                if usable
                else f"{name} is unavailable while the device is {state_word}"
            )
            for widget, _ftype in self._action_arg_widgets.get(name, {}).values():
                widget.setEnabled(usable)

    @staticmethod
    def _needs_args(device, action: str) -> bool:
        """Whether ``action`` cannot be called with no arguments.

        Asks the device, which is the thing that knows. Falls back to
        signature introspection for a device predating ``action_needs_args``
        (a plugin pinned to an older core), so an unknown device is never
        offered a press that would raise TypeError.
        """
        asker = getattr(device, "action_needs_args", None)
        if callable(asker):
            try:
                return bool(asker(action))
            except Exception:
                logger.debug("action_needs_args failed for %s", action, exc_info=True)
        import inspect

        try:
            func = device.actions[action]
            parameters = inspect.signature(func).parameters.values()
        except (KeyError, TypeError, ValueError):
            return False
        return any(
            param.default is inspect.Parameter.empty
            and param.kind in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD)
            for param in parameters
        )

    @staticmethod
    def _args_schema(device, action: str) -> list[dict]:
        """The device's declared argument fields for ``action`` (empty if none)."""
        asker = getattr(device, "action_args_schema", None)
        if not callable(asker):
            return []
        try:
            return list(asker(action) or [])
        except Exception:
            logger.debug("action_args_schema failed for %s", action, exc_info=True)
            return []

    def _action_args(self, action: str) -> list:
        """Current values of ``action``'s argument fields, in declared order.

        Order is the schema's, because they are passed positionally: swapped,
        a pulse would run a 10 ms train for 500 seconds.
        """
        fields = self._action_arg_widgets.get(action, {})
        return [read_schema_widget(widget, ftype) for widget, ftype in fields.values()]

    def _run_device_action(self, action: str) -> None:
        """Run one action on the selected device, with any declared arguments."""
        device = self._get_selected_device()
        if device is None:
            return
        args = self._action_args(action)

        async def _run():
            try:
                result = await device.execute_action(action, *args)
                # A read-type action (a plugin's read_hcho, say) returns its value;
                # show it, since the panel is the only place a manual read lands.
                if result is None:
                    self._device_status_label.setText(f"Status: ran {action!r}")
                else:
                    self._device_status_label.setText(f"Status: {action} = {result}")
            except Exception as exc:  # noqa: BLE001 - surfaced to the user
                logger.exception("Device action %s failed", action)
                self._device_status_label.setText(f"Status: {action!r} failed - {exc}")

        self._run_async(_run())

    def _get_selected_device(self):
        """Get the currently selected device."""
        device_id = self._device_combo.currentData()
        if device_id is None:
            return None
        return self._hardware_manager.get_device(device_id)

    def _set_digital_output(self, value: bool) -> None:
        """Set digital output to HIGH or LOW."""
        device = self._get_selected_device()
        if device is None:
            QMessageBox.warning(self, "No Device", "Please select a device first.")
            return

        async def set_output():
            try:
                await set_digital(device, value)

                state = "ON" if value else "OFF"
                self._device_status_label.setText(f"Status: Output set to {state}")
            except Exception as e:
                # Not a modal box: exec() here would run a nested event loop
                # inside this task, and every other task that wakes meanwhile
                # (the flow, a pause, the recorders) is refused and never resumes.
                logger.error(f"Set output error: {e}")
                self._device_status_label.setText(f"Status: Set output FAILED - {e}")

        self._run_async(set_output())

    def _toggle_digital_output(self) -> None:
        """Toggle digital output."""
        device = self._get_selected_device()
        if device is None:
            QMessageBox.warning(self, "No Device", "Please select a device first.")
            return

        async def toggle():
            try:
                await toggle_digital(device)
                self._device_status_label.setText("Status: Output toggled")
            except Exception as e:
                # Status label, not a modal box (see set_output above).
                logger.error(f"Toggle error: {e}")
                self._device_status_label.setText(f"Status: Toggle FAILED - {e}")

        self._run_async(toggle())

    def _on_pwm_changed(self, value: int) -> None:
        """Handle PWM slider change (debounced)."""
        device = self._get_selected_device()
        if device is None:
            return

        self._pending_pwm_value = value
        self._pending_pwm_device = device

        if self._pwm_debounce_timer is None:
            self._pwm_debounce_timer = QTimer()
            self._pwm_debounce_timer.setSingleShot(True)
            self._pwm_debounce_timer.timeout.connect(self._send_pending_pwm)

        self._pwm_debounce_timer.start(50)

    def _send_pending_pwm(self) -> None:
        """Send the most recent pending PWM value."""
        device = self._pending_pwm_device
        value = self._pending_pwm_value

        async def _apply():
            try:
                await set_pwm(device, value)
                self._device_status_label.setText(f"Status: PWM set to {value}")
            except Exception as e:
                logger.error(f"PWM error: {e}")
                self._device_status_label.setText(f"Status: PWM FAILED - {e}")

        self._run_async(_apply())

    def _on_servo_changed(self, angle: int) -> None:
        """Handle servo slider change."""
        device = self._get_selected_device()
        if device is None:
            return

        async def set_servo():
            try:
                if hasattr(device, "set_angle"):
                    await device.set_angle(angle)
                elif hasattr(device, "board"):
                    pin = list(device.pins.values())[0] if device.pins else 0
                    await device.board.write_servo(pin, angle)
                self._device_status_label.setText(f"Status: Servo set to {angle}\u00b0")
            except Exception as e:
                logger.error(f"Servo error: {e}")

        self._run_async(set_servo())

    def _read_input_once(self) -> None:
        """Read the input value once."""
        device = self._get_selected_device()
        if device is None:
            QMessageBox.warning(self, "No Device", "Please select a device first.")
            return

        device_type = getattr(device, "device_type", "")
        if device_type not in self.READABLE_DEVICE_TYPES:
            QMessageBox.warning(
                self,
                "Invalid Device",
                "Please select a DigitalInput, AnalogInput, or ADS1115 device.",
            )
            return

        async def read_value():
            try:
                # Auto-initialize if not initialized
                if not getattr(device, "_initialized", False):
                    self._device_status_label.setText("Status: Initializing device...")
                    await device.initialize()
                    logger.info(f"Auto-initialized device for reading: {device.id}")

                if device_type == "DigitalInput":
                    if hasattr(device, "read"):
                        value = await device.read()
                        display = "HIGH (1)" if value else "LOW (0)"
                        self._input_value_label.setText(display)
                        self._device_status_label.setText(f"Status: Digital input = {display}")
                    else:
                        pin = device.pins.get("input", list(device.pins.values())[0])
                        value = await device.board.read_digital(pin)
                        display = "HIGH (1)" if value else "LOW (0)"
                        self._input_value_label.setText(display)
                        self._device_status_label.setText(f"Status: Digital input = {display}")
                elif device_type == "AnalogInput":
                    if hasattr(device, "read") and hasattr(device, "read_voltage"):
                        raw_value = await device.read()
                        voltage = await device.read_voltage()
                        display = f"{raw_value}\n{voltage:.2f}V"
                        self._input_value_label.setText(display)
                        self._device_status_label.setText(
                            f"Status: Analog = {raw_value} ({voltage:.2f}V)"
                        )
                    elif hasattr(device, "read"):
                        raw_value = await device.read()
                        voltage = (raw_value / 1023.0) * 5.0
                        display = f"{raw_value}\n{voltage:.2f}V"
                        self._input_value_label.setText(display)
                        self._device_status_label.setText(
                            f"Status: Analog = {raw_value} ({voltage:.2f}V)"
                        )
                    else:
                        pin = device.pins.get("input", list(device.pins.values())[0])
                        raw_value = await device.board.read_analog(pin)
                        voltage = (raw_value / 1023.0) * 5.0
                        display = f"{raw_value}\n{voltage:.2f}V"
                        self._input_value_label.setText(display)
                        self._device_status_label.setText(
                            f"Status: Analog = {raw_value} ({voltage:.2f}V)"
                        )
                elif device_type == "ADS1115":
                    channel = device._config.settings.get("channel", 0)
                    raw_value = await device.read(channel)
                    voltage = await device.read_voltage(channel)
                    display = f"{raw_value}\n{voltage:.3f}V"
                    self._input_value_label.setText(display)
                    self._device_status_label.setText(
                        f"Status: ADS1115 Ch{channel} = {raw_value} ({voltage:.3f}V)"
                    )
                elif device_type == "GenericI2C":
                    value = await device.read()
                    self._input_value_label.setText(f"{value}\n0x{value:X}")
                    self._device_status_label.setText(f"Status: I2C read = {value} (0x{value:X})")
            except Exception as e:
                logger.error(f"Read error: {e}")
                self._input_value_label.setText("ERROR")
                self._device_status_label.setText(f"Status: Read failed - {e}")

        self._run_async(read_value())

    def _on_continuous_changed(self, state: int) -> None:
        """Handle continuous checkbox state change."""
        if state == Qt.CheckState.Checked.value:
            device = self._get_selected_device()
            if device is None:
                self._continuous_checkbox.setChecked(False)
                QMessageBox.warning(self, "No Device", "Please select a device first.")
                return

            device_type = getattr(device, "device_type", "")
            if device_type not in self.READABLE_DEVICE_TYPES:
                self._continuous_checkbox.setChecked(False)
                QMessageBox.warning(
                    self,
                    "Invalid Device",
                    "Please select a DigitalInput, AnalogInput, or ADS1115 device.",
                )
                return

            if device_type == "AnalogInput":
                self._start_analog_callback(device)
            elif device_type == "ADS1115":
                interval = self._poll_spinbox.value()
                self._input_poll_timer.start(interval)
                self._device_status_label.setText(f"Status: ADS1115 polling ({interval}ms)")
            else:
                interval = self._poll_spinbox.value()
                self._input_poll_timer.start(interval)
                self._device_status_label.setText(f"Status: Continuous reading ({interval}ms)")
        else:
            self._stop_analog_callback()
            self._input_poll_timer.stop()
            self._device_status_label.setText("Status: Continuous reading stopped")

    def _start_analog_callback(self, device) -> None:
        """Start real-time analog monitoring using board callbacks."""
        self._stop_analog_callback()

        pin = device.pins.get("input", list(device.pins.values())[0])
        board = device.board

        def analog_callback(callback_pin: int, value: int) -> None:
            self.analog_value_received.emit(callback_pin, value)

        board.register_callback(pin, analog_callback)
        logger.debug(f"Registered analog UI callback for pin {pin}")

        self._analog_callback_board = board
        self._analog_callback_pin = pin
        self._analog_callback_func = analog_callback

        self._device_status_label.setText("Status: Real-time monitoring (callback)")
        logger.info(f"Started real-time analog callback for pin {pin}")

    def _stop_analog_callback(self) -> None:
        """Stop real-time analog monitoring."""
        if self._analog_callback_board is not None and self._analog_callback_func is not None:
            try:
                self._analog_callback_board.unregister_callback(
                    self._analog_callback_pin, self._analog_callback_func
                )
                logger.info(f"Stopped analog callback for pin {self._analog_callback_pin}")
            except Exception as e:
                logger.debug(f"Error unregistering callback: {e}")

        self._analog_callback_board = None
        self._analog_callback_pin = None
        self._analog_callback_func = None

    @Slot(int, int)
    def _on_analog_value_received(self, pin: int, value: int) -> None:
        """Handle real-time analog value updates."""
        device = self._get_selected_device()
        if device is not None and hasattr(device, "_reference_voltage"):
            ref_voltage = device._reference_voltage
        else:
            ref_voltage = 5.0

        voltage = (value / 1023.0) * ref_voltage
        display = f"{value}\n{voltage:.2f}V"
        self._input_value_label.setText(display)

    def _on_poll_interval_changed(self, value: int) -> None:
        """Handle poll interval change."""
        if self._input_poll_timer.isActive():
            self._input_poll_timer.setInterval(value)
            self._device_status_label.setText(f"Status: Poll interval changed to {value}ms")

    def _poll_input(self) -> None:
        """Poll the input value (called by timer)."""
        device = self._get_selected_device()
        if device is None:
            self._input_poll_timer.stop()
            self._continuous_checkbox.setChecked(False)
            return

        device_type = getattr(device, "device_type", "")
        if device_type not in self.READABLE_DEVICE_TYPES:
            self._input_poll_timer.stop()
            self._continuous_checkbox.setChecked(False)
            return

        # Back-pressure: a read slower than the interval (BLE, a busy bus) would
        # otherwise queue a new task every tick, without bound. Skip the tick.
        if self._poll_busy:
            return
        self._poll_busy = True

        async def read_value():
            try:
                if device_type == "DigitalInput":
                    if hasattr(device, "read"):
                        value = await device.read()
                    else:
                        pin = device.pins.get("input", list(device.pins.values())[0])
                        value = await device.board.read_digital(pin)
                    display = "HIGH (1)" if value else "LOW (0)"
                    self._input_value_label.setText(display)
                elif device_type == "AnalogInput":
                    if hasattr(device, "read"):
                        raw_value = await device.read()
                    else:
                        pin = device.pins.get("input", list(device.pins.values())[0])
                        raw_value = await device.board.read_analog(pin)

                    if hasattr(device, "_reference_voltage"):
                        ref_voltage = device._reference_voltage
                    else:
                        ref_voltage = 5.0
                    voltage = (raw_value / 1023.0) * ref_voltage
                    display = f"{raw_value}\n{voltage:.2f}V"
                    self._input_value_label.setText(display)
                elif device_type == "ADS1115":
                    channel = device._config.settings.get("channel", 0)
                    raw_value = await device.read(channel)
                    voltage = await device.read_voltage(channel)
                    display = f"{raw_value}\n{voltage:.3f}V"
                    self._input_value_label.setText(display)
                elif device_type == "GenericI2C":
                    value = await device.read()
                    self._input_value_label.setText(f"{value}\n0x{value:X}")
            except Exception as e:
                logger.error(f"Poll read error: {e}")
                self._input_poll_timer.stop()
                self._continuous_checkbox.setChecked(False)
                self._input_value_label.setText("ERROR")
            finally:
                self._poll_busy = False

        try:
            self._run_async(read_value())
        except Exception:
            self._poll_busy = False
            raise

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        """Stop timers before teardown so they don't fire on a dead widget."""
        for attr in ("_input_poll_timer", "_pwm_debounce_timer"):
            timer = getattr(self, attr, None)
            if timer is not None:
                try:
                    timer.stop()
                except Exception:
                    logger.debug("Timer %s stop failed during teardown", attr, exc_info=True)
        super().closeEvent(event)
