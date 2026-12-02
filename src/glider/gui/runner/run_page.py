"""The Pi's home screen: run state, device tiles, camera slot, Start/Stop.

GLIDER OS opens here (LL-69). Top to bottom: the run header (clock, animal,
state pill, run fields), one large tile per device, the camera when it is
streaming, and the run bar. At 800x480 all of it fits under the kiosk header
with two rows of tiles; more devices than that scroll inside the tile area,
never the page.

Self-contained. MainWindow owns the session, the core and the camera; it feeds
this page ``update_state`` / ``refresh``, drops a camera widget into
``camera_slot``, listens to the four forwarded run signals and to
``device_tapped`` (a tile asking to change its pin).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QFontMetrics, QPainter, QPalette
from PySide6.QtWidgets import QLabel, QSizePolicy, QVBoxLayout, QWidget

from glider.gui.dashboard.panels.run_control_panel import RunControlPanel
from glider.gui.dashboard.panels.run_header import RunHeader
from glider.gui.runner.device_grid import DeviceCardGrid

if TYPE_CHECKING:
    from glider.core.glider_core import GliderCore


#: Run states in which a tile's pin cannot be changed (LL-70: locked during a run).
_PINS_LOCKED = ("RUNNING", "PAUSED", "INITIALIZING", "STOPPING")


class _FitClock(QLabel):
    """The big clock: its digits shrink to fit rather than widening the page.

    The stylesheet asks for 64 px of a monospace face, and how wide eight digits
    of that are depends on which face the platform has; a page that took its
    minimum width from them could be pushed past the screen. So the clock asks
    for no width of its own and, when the width it gets is too little, paints
    the text at the largest size that fits.
    """

    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt override
        return QSize(1, super().minimumSizeHint().height())

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt override
        area = self.contentsRect()
        font = self.font()
        width = QFontMetrics(font).horizontalAdvance(self.text())
        if width <= area.width() or width <= 0:
            super().paintEvent(event)
            return
        if font.pixelSize() > 0:
            font.setPixelSize(max(1, font.pixelSize() * area.width() // width))
        else:
            font.setPointSizeF(max(1.0, font.pointSizeF() * area.width() / width))
        painter = QPainter(self)
        painter.setFont(font)
        painter.setPen(self.palette().color(QPalette.ColorRole.WindowText))
        painter.drawText(area, int(self.alignment()), self.text())


class PiRunPage(QWidget):
    start_requested = Signal()
    stop_requested = Signal()
    pause_requested = Signal()
    resume_requested = Signal()
    #: A device tile was tapped: its device id.
    device_tapped = Signal(str)

    def __init__(self, core: GliderCore, parent=None):
        super().__init__(parent)
        self.setObjectName("piRunPage")

        self.header = RunHeader(core, touch=True)
        # The clock rides on the header's pill row: a line of its own cost
        # the tiles a whole row at 800x480.
        self.clock = _FitClock("00:00.00")
        self.clock.setObjectName("piRunClock")
        self.clock.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.clock.setProperty("live", False)
        self.header.add_leading(self.clock)
        self.devices = DeviceCardGrid(core)
        self.devices.tile_tapped.connect(self.device_tapped)
        self.camera_slot = QWidget()
        QVBoxLayout(self.camera_slot).setContentsMargins(0, 0, 0, 0)
        # Like the cards, the video gives way on a short screen (it clips).
        self.camera_slot.setMinimumHeight(1)
        self.camera_slot.hide()
        self.control = RunControlPanel(core, touch=True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        layout.addWidget(self.header)
        layout.addWidget(self.devices, 1)
        layout.addWidget(self.camera_slot)
        layout.addWidget(self.control)

        self.control.elapsed_updated.connect(self.clock.setText)
        self.control.readiness_changed.connect(self.header.set_ready)
        # The control computed its first readiness before this connection.
        self.header.set_ready(self.control.is_ready())
        self.control.start_requested.connect(self.start_requested)
        self.control.stop_requested.connect(self.stop_requested)
        self.control.pause_requested.connect(self.pause_requested)
        self.control.resume_requested.connect(self.resume_requested)

    def update_state(self, state_name: str) -> None:
        self.header.update_state(state_name)
        self.control.update_state(state_name)
        live = state_name == "RUNNING"
        self.devices.set_live(live)
        # Pins stay put from the moment a run starts until it has fully ended.
        self.devices.set_pins_locked(state_name in _PINS_LOCKED)
        self.clock.setProperty("live", live)
        self.clock.style().unpolish(self.clock)
        self.clock.style().polish(self.clock)

    def refresh(self) -> None:
        """The session changed: reread the title block, readiness and devices."""
        self.header.refresh()
        self.control.refresh()
        self.devices.refresh_devices()

    def set_camera_visible(self, visible: bool) -> None:
        self.camera_slot.setVisible(visible)
