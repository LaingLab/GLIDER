"""The Pi header's Emergency Stop button.

The desktop has Run > Emergency Stop (Ctrl+Shift+Escape); the kiosk has no
menu bar and no keyboard, so before this its only stop was the Run page's Stop,
shown in RUNNING / PAUSED alone. A function run from the Control tab, a stop
that hangs in STOPPING or a slow connect in INITIALIZING left nothing to press.

This sits in the header beside the gear, so it is on screen on every tab and in
every state. It only emits ``clicked``; MainWindow connects it to the same
``_on_emergency_stop`` handler the desktop menu action uses. One tap, no
confirmation: an emergency stop that asks first is not one.
"""

from __future__ import annotations

from PySide6.QtWidgets import QPushButton, QSizePolicy, QWidget

#: Touch floor for the header row (the gear beside it is 44 x 44).
ESTOP_HEIGHT = 44
ESTOP_MIN_WIDTH = 76


class EmergencyStopButton(QPushButton):
    """A red, always-enabled STOP for the Pi header."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("STOP", parent)
        self.setObjectName("piEmergencyStop")
        # Shares the desktop's destructive style hook; touch.qss paints it solid.
        self.setProperty("runnerAction", "emergency")
        self.setAccessibleName("Emergency stop")
        self.setToolTip("Emergency stop: drive every output safe and stop the flow")
        self.setFixedHeight(ESTOP_HEIGHT)
        self.setMinimumWidth(ESTOP_MIN_WIDTH)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
