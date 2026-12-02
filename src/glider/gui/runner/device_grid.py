"""The kiosk's home screen body: one large tile per device (LL-69, LL-70).

Each tile is the device's name, its link in words and colour ("Connected" on
green, "Disconnected" on red, and the tile's rim follows), its current value,
and its pin. Three columns on an 800 px screen, two on a narrower one, in a
vertical scroll area that only scrolls when there are more devices than fit.

Tapping a tile asks to change that device's pin (``tile_tapped``); the window
decides whether it may. While a run is live the tiles say their pins are
locked, and why.

The tiles repaint from the hardware manager: on a timer while a run is live
(``set_live``), on every link change the window forwards (``update_states``),
and whenever the page comes back on screen. Colours come from ``touch.qss``
through the ``deviceTile`` / ``link`` / ``edited`` properties; the value badge
keeps the one inline style, since its colour is per value.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QScroller,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from glider.core.config import get_config
from glider.gui.device_status import device_state_display, link_status_text, link_strip_state
from glider.gui.runner.pin_edit import can_edit_pins, original_pins
from glider.gui.styles import colors, radius
from glider.hal.base_board import ConnectionState

if TYPE_CHECKING:
    from glider.core.glider_core import GliderCore

#: Tile height. Two rows of these, the run header and the Start bar fit the
#: 400 px under the kiosk's header at 800x480.
TILE_HEIGHT = 88
#: Below this width the grid drops to two columns (480 px portrait).
_THREE_COLUMNS_FROM = 640
_EMPTY_TEXT = "No devices yet. Add a board on the Dashboard › Hardware tab."


def link_words(state: object) -> str:
    """The tile's link word: "Connected" where the strip says ready.

    The home screen is read from across the room, and the question asked of it
    is "is it plugged in?", so the connected state gets that word; every other
    state keeps the word the rest of the app uses.
    """
    if state is ConnectionState.CONNECTED:
        return "Connected"
    return link_status_text(state)


class DeviceTile(QFrame):
    """One device: name, value, link, pin. Emits ``clicked`` on a tap."""

    clicked = Signal()

    def __init__(self, device_id: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.device_id = device_id
        self.setProperty("deviceTile", True)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFixedHeight(TILE_HEIGHT)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._pressed = False

        col = QVBoxLayout(self)
        col.setContentsMargins(12, 8, 12, 8)
        col.setSpacing(4)

        top = QHBoxLayout()
        top.setSpacing(8)
        self.name_label = QLabel()
        self.name_label.setObjectName("deviceTileName")
        # Clip a long name rather than let it widen the column.
        self.name_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        top.addWidget(self.name_label, 1)
        self.value_label = QLabel()
        self.value_label.setObjectName("deviceTileValue")
        self.value_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.value_label.setMinimumWidth(64)
        top.addWidget(self.value_label)
        col.addLayout(top)

        self.link_label = QLabel()
        self.link_label.setObjectName("deviceTileLink")
        col.addWidget(self.link_label)

        self.pin_label = QLabel()
        self.pin_label.setObjectName("deviceTilePin")
        self.pin_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        col.addWidget(self.pin_label)

    # A QFrame, not a button: a button would paint its own pressed look over
    # the tile's colours. Press and release on the tile counts as a tap.
    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt override
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = True
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt override
        tapped = self._pressed and self.rect().contains(event.position().toPoint())
        self._pressed = False
        super().mouseReleaseEvent(event)
        if tapped and event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()

    def paint_device(self, device, pins: dict[str, int], moved: dict[str, int], locked: bool):
        """Show ``device``'s state; ``moved`` maps changed roles to their first pin."""
        self.name_label.setText(getattr(device, "name", None) or self.device_id)

        link = getattr(device, "link_state", None)
        level = link_strip_state(link)
        self.link_label.setText(f"●  {link_words(link)}")
        self._set_property(self, "link", level)
        self._set_property(self.link_label, "link", level)

        text, color, _size = device_state_display(device)
        self.value_label.setText(text.replace("\n", "  "))
        self.value_label.setStyleSheet(
            f"QLabel {{ background-color: {color}; color: {colors.TEXT_PRIMARY};"
            f" font-size: 17px; font-weight: bold; border-radius: {radius.MEDIUM}px;"
            " padding: 2px 10px; border: none; }"
        )

        self.pin_label.setText(self._pin_text(device, pins, moved, locked))
        self._set_property(self.pin_label, "edited", bool(moved))
        self._set_property(self.pin_label, "locked", locked)

    @staticmethod
    def _pin_text(device, pins: dict[str, int], moved: dict[str, int], locked: bool) -> str:
        if not pins:
            return "No pin to change"
        if len(pins) == 1:
            where = f"Pin {next(iter(pins.values()))}"
        else:
            where = "Pins " + ", ".join(str(p) for p in pins.values())
        was = ", ".join(str(p) for p in moved.values())
        if locked:
            if moved:
                where += f" (was {was})"
            return f"{where} · locked while running"
        if moved:
            return f"{where} · changed here, was {was}"
        if not can_edit_pins(device):
            return where
        return f"{where} · tap to change"

    @staticmethod
    def _set_property(widget: QWidget, name: str, value) -> None:
        if widget.property(name) == value:
            return
        widget.setProperty(name, value)
        widget.style().unpolish(widget)
        widget.style().polish(widget)


class DeviceCardGrid(QWidget):
    """Every device in the loaded experiment as a :class:`DeviceTile`."""

    #: A tile was tapped: the device id.
    tile_tapped = Signal(str)

    def __init__(self, core: GliderCore, parent=None):
        super().__init__(parent)
        self._core = core
        self._tiles: dict[str, DeviceTile] = {}
        self._columns = 2
        self._locked = False

        self._empty = QLabel(_EMPTY_TEXT)
        self._empty.setWordWrap(True)
        self._empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty.setProperty("textRole", "muted")
        self._grid = QGridLayout()
        self._grid.setSpacing(8)

        body = QWidget()
        column = QVBoxLayout(body)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(8)
        column.addWidget(self._empty)
        column.addLayout(self._grid)
        column.addStretch()

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setWidget(body)
        # The tiles give up their room first when the page is short, so the
        # run bar under them stays on the screen.
        self._scroll.setMinimumHeight(1)
        self._scroll.viewport().setAutoFillBackground(False)
        body.setAutoFillBackground(False)
        QScroller.grabGesture(
            self._scroll.viewport(), QScroller.ScrollerGestureType.LeftMouseButtonGesture
        )
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self._scroll)

        self._poll = QTimer(self)
        self._poll.setInterval(get_config().timing.device_refresh_interval_ms)
        self._poll.timeout.connect(self.update_states)

        self.refresh_devices()

    # --- public API ---

    def tiles(self) -> dict[str, DeviceTile]:
        return self._tiles

    def columns(self) -> int:
        return self._columns

    def refresh_devices(self) -> None:
        """Rebuild the tiles from the hardware manager's devices."""
        for tile in self._tiles.values():
            tile.setParent(None)
            tile.deleteLater()
        self._tiles.clear()
        devices = self._core.hardware_manager.devices
        self._empty.setVisible(not devices)
        for device_id in devices:
            tile = DeviceTile(device_id)
            tile.clicked.connect(lambda d=device_id: self.tile_tapped.emit(d))
            self._tiles[device_id] = tile
        self._lay_out()
        self.update_states()

    def update_states(self) -> None:
        """Repaint every tile from its device."""
        session = getattr(self._core, "session", None)
        for device_id, tile in self._tiles.items():
            device = self._core.hardware_manager.get_device(device_id)
            if device is None:
                continue
            tile.paint_device(
                device,
                self._pins_of(session, device_id, device),
                self._moved(session, device_id),
                self._locked,
            )

    def set_live(self, live: bool) -> None:
        """Poll the states while a run is live; repaint once when it ends."""
        if live:
            self._poll.start()
        else:
            self._poll.stop()
            self.update_states()

    def set_pins_locked(self, locked: bool) -> None:
        """Say on every tile that its pin cannot change (a run is live)."""
        if locked != self._locked:
            self._locked = locked
            self.update_states()

    def pins_locked(self) -> bool:
        return self._locked

    # --- internals ---

    @staticmethod
    def _pins_of(session, device_id: str, device) -> dict[str, int]:
        # The session's copy first: a pin just changed there is what the file
        # says, before the live device has finished moving.
        config = session.get_device(device_id) if session is not None else None
        pins = getattr(config, "pins", None)
        if not isinstance(pins, dict):
            pins = getattr(device, "pins", None)
        return dict(pins) if isinstance(pins, dict) else {}

    @staticmethod
    def _moved(session, device_id: str) -> dict[str, int]:
        try:
            return original_pins(session, device_id)
        except AttributeError:  # a mock session with no hardware block
            return {}

    def _lay_out(self) -> None:
        for tile in self._tiles.values():
            self._grid.removeWidget(tile)
        for col in range(max(self._grid.columnCount(), 3)):
            self._grid.setColumnStretch(col, 1 if col < self._columns else 0)
        for i, tile in enumerate(self._tiles.values()):
            self._grid.addWidget(tile, *divmod(i, self._columns))

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().resizeEvent(event)
        columns = 3 if event.size().width() >= _THREE_COLUMNS_FROM else 2
        if columns != self._columns:
            self._columns = columns
            self._lay_out()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().showEvent(event)
        # A manual control on the Dashboard tab may have moved a value while
        # this page was hidden and nothing was polling.
        self.update_states()
