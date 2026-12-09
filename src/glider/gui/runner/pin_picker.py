"""The kiosk's pin picker: a finger-sized grid of the pins a device may use.

Opened from a device tile on the home screen (LL-70). It fills the window, so
it needs no scrolling at 800x480 for a board of up to ~40 pins, and every pin
is a button at least 64x52. Pins the device cannot use are not offered; pins
another device holds are shown greyed with that device's name, so the reason
is on the button rather than in an error after the tap.

The dialog only collects a choice. Whether it is applied -- and saved to the
experiment file -- is the window's call, after it re-checks the choice.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QScroller,
    QVBoxLayout,
    QWidget,
)

_PIN_BUTTON_SIZE = (64, 52)


class PinPickerDialog(QDialog):
    """Choose a new pin for each of a device's pin roles.

    Args:
        device_name: Shown in the title.
        roles: The device's current pins, role -> pin.
        options: The pins the device may use, in order.
        owners: Pins held by other devices -> the holder's name.
        kind: How the options are described ("digital", "PWM"...).
    """

    def __init__(
        self,
        device_name: str,
        roles: dict[str, int],
        options: list[int],
        owners: dict[int, str],
        kind: str = "board",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("piPinPicker")
        self.setWindowTitle(f"Change pin: {device_name}")
        self.setModal(True)
        self._original = dict(roles)
        self._chosen = dict(roles)
        self._options = list(options)
        self._owners = dict(owners)
        self._role = next(iter(roles))

        col = QVBoxLayout(self)
        col.setContentsMargins(16, 12, 16, 12)
        col.setSpacing(8)

        title = QLabel(f"Change pin — {device_name}")
        title.setObjectName("piPinPickerTitle")
        col.addWidget(title)
        self._hint = QLabel()
        self._hint.setProperty("textRole", "muted")
        self._hint.setWordWrap(True)
        col.addWidget(self._hint)
        self._kind = kind

        # One toggle per role, only when there is more than one to choose.
        self._role_buttons: dict[str, QPushButton] = {}
        if len(roles) > 1:
            role_row = QHBoxLayout()
            role_group = QButtonGroup(self)
            for role in roles:
                button = QPushButton(role.replace("_", " "))
                button.setCheckable(True)
                button.setMinimumHeight(44)
                button.setProperty("pinRole", True)
                button.clicked.connect(lambda _=False, r=role: self.select_role(r))
                role_group.addButton(button)
                role_row.addWidget(button)
                self._role_buttons[role] = button
            col.addLayout(role_row)

        body = QWidget()
        self._grid = QGridLayout(body)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(6)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(body)
        QScroller.grabGesture(
            scroll.viewport(), QScroller.ScrollerGestureType.LeftMouseButtonGesture
        )
        col.addWidget(scroll, 1)

        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._pin_buttons: dict[int, QPushButton] = {}
        for pin in self._options:
            button = QPushButton()
            button.setCheckable(True)
            button.setMinimumSize(*_PIN_BUTTON_SIZE)
            button.setProperty("pinChoice", True)
            button.clicked.connect(lambda _=False, p=pin: self.choose(p))
            self._group.addButton(button)
            self._pin_buttons[pin] = button
        self._lay_out_pins(8)

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        self._cancel = QPushButton("Cancel")
        self._cancel.setMinimumHeight(54)
        self._cancel.clicked.connect(self.reject)
        self._save = QPushButton("Save pin")
        self._save.setMinimumHeight(54)
        self._save.setProperty("runnerAction", "start")
        self._save.clicked.connect(self.accept)
        buttons.addWidget(self._cancel, 1)
        buttons.addWidget(self._save, 2)
        col.addLayout(buttons)

        self.select_role(self._role)

    # --- public API ---

    def new_pins(self) -> dict[str, int]:
        """The device's pins as chosen, role -> pin."""
        return dict(self._chosen)

    def changed(self) -> bool:
        return self._chosen != self._original

    def pin_buttons(self) -> dict[int, QPushButton]:
        return dict(self._pin_buttons)

    def select_role(self, role: str) -> None:
        """Show the grid for ``role``: its pin checked, everything else's taken."""
        self._role = role
        if role in self._role_buttons:
            self._role_buttons[role].setChecked(True)
        siblings = {p: r for r, p in self._chosen.items() if r != role}
        for pin, button in self._pin_buttons.items():
            holder = self._owners.get(pin)
            if holder is None and pin in siblings:
                holder = f"its {siblings[pin].replace('_', ' ')}"
            button.setText(f"{pin}\n{holder}" if holder else str(pin))
            button.setEnabled(holder is None)
            button.setProperty("taken", holder is not None)
            button.style().unpolish(button)
            button.style().polish(button)
        current = self._pin_buttons.get(self._chosen[role])
        if current is not None:
            current.setChecked(True)
        self._refresh()

    def choose(self, pin: int) -> bool:
        """Pick ``pin`` for the current role; False if it is not on offer."""
        button = self._pin_buttons.get(pin)
        if button is None or not button.isEnabled():
            return False
        button.setChecked(True)
        self._chosen[self._role] = pin
        self._refresh()
        return True

    # --- internals ---

    def _refresh(self) -> None:
        was = self._original[self._role]
        now = self._chosen[self._role]
        if now == was:
            self._hint.setText(
                f"Now on pin {was}. Tap a free {self._kind} pin; greyed pins are in use."
            )
        else:
            self._hint.setText(f"Pin {was} → {now}. Saved to the experiment file.")
        self._save.setEnabled(self.changed())

    def _lay_out_pins(self, columns: int) -> None:
        for button in self._pin_buttons.values():
            self._grid.removeWidget(button)
        for i, button in enumerate(self._pin_buttons.values()):
            self._grid.addWidget(button, *divmod(i, columns))

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().resizeEvent(event)
        spare = event.size().width() - 32
        self._lay_out_pins(max(4, min(12, spare // (_PIN_BUTTON_SIZE[0] + 6))))
