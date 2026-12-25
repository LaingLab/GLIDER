"""The top-level navigation: Dashboard | Experiment | Run, centered.

GLIDER used to have two surfaces and a menu item that toggled between them
(``View ▸ Dashboard``), which worked while there were two. There are now three,
and a hidden toggle cannot express three -- nor tell you which one you are on.
This is that toggle promoted to something you can see.

**It is deliberately ignorant.** The bar knows three string keys and nothing
else: not the stack, not the pages, not ``MainWindow``. It emits
:attr:`ShellTabBar.tab_selected` when a button is pressed, and
:meth:`ShellTabBar.set_current` moves the highlight without emitting. Those two
halves are what let the owner wire it in both directions -- every existing
programmatic switch (``switch_to_builder``, the Pi layout action, the menu
toggle) moves the highlight through ``set_current`` without the bar ever
calling back into the code that just moved it.

**Centered means centered on the window, not on the buttons.** A stretch of equal
weight either side, and nothing else in the row. The temptation is to hang a
status item off one end, and the moment anything does, the group stops being
centered and starts drifting by the width of whatever was added -- which reads
as a rendering bug, because it is not obvious there is anything over there.
Status belongs on :class:`~glider.gui.shell.status_strip.StatusStrip`, one row
below, which is built to carry it.

**Touch mode** (:meth:`ShellTabBar.set_touch_mode`, off by default) is the Pi's
version of the row: no Tools tab, and the other three share the full width
instead of huddling in the middle. It is reversible, and ``False`` restores the
centered desktop row.

**No color is set from Python here**, following the rest of ``shell/``: every
part carries an ``objectName`` and ``desktop.qss`` owns the appearance.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QSizePolicy,
    QToolButton,
    QWidget,
)

__all__ = ["TAB_BAR_HEIGHT", "TAB_KEYS", "TAB_LABELS", "TOUCH_TAB_KEYS", "ShellTabBar"]

#: Row height in pixels -- a *minimum*, not a fixed size. Deliberately a little
#: under :data:`~glider.gui.shell.status_strip.STRIP_HEIGHT` so that on the
#: Dashboard, where both rows are visible, the pair reads as one chrome block
#: with the navigation on top rather than as two competing bars.
#:
#: A minimum rather than ``setFixedHeight`` because the touch sheet gives these
#: buttons finger-sized padding, and a fixed 36px row clips them on the Pi
#: instead of growing. The stylesheet owns the tab size; this owns the floor.
TAB_BAR_HEIGHT = 36

#: The tabs, in order. These strings are the API: the owner maps them to pages.
#:
#: Experiment comes first because it is the order the work happens in: you name
#: the experiment and enter its subjects before there is anything worth wiring
#: on the Dashboard, and you cannot Run either of them until both are done. It
#: is also the tab the window opens on once an experiment exists, and a first
#: tab that is not the landing tab reads as a bug.
TAB_KEYS: tuple[str, ...] = ("experiment", "dashboard", "run", "tools")

#: The kiosk's order. GLIDER OS's home screen is Run -- the devices and the
#: Start button -- because a Pi is switched on to run a protocol that is
#: already written, so its first tab is that and not the one you write it on.
TOUCH_TAB_KEYS: tuple[str, ...] = ("run", "experiment", "dashboard", "tools")

#: What each key is called on screen.
TAB_LABELS: dict[str, str] = {
    "dashboard": "Dashboard",
    "experiment": "Experiment",
    "run": "Run",
    "tools": "Tools",
}


class ShellTabBar(QFrame):
    """A centered, exclusive row of three tabs.

    Args:
        parent: Standard Qt parent.

    Signals:
        tab_selected: Emitted with a key from :data:`TAB_KEYS` when the *user*
            presses a tab. Never emitted by :meth:`set_current`.
    """

    tab_selected = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("shellTabBar")
        self.setMinimumHeight(TAB_BAR_HEIGHT)

        row = QHBoxLayout(self)
        self._row = row
        row.setContentsMargins(8, 0, 8, 0)
        row.setSpacing(4)
        row.addStretch(1)

        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._buttons: dict[str, QToolButton] = {}

        for key in TAB_KEYS:
            button = QToolButton(self)
            button.setObjectName("shellTab")
            button.setText(TAB_LABELS[key])
            button.setCheckable(True)
            button.setAutoRaise(True)
            # Qt gives a QToolButton the arrow cursor even when it behaves as a
            # navigation control; the pointing hand is what says "this moves
            # you" before you have learned the bar.
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda _checked, k=key: self._on_clicked(k))
            self._group.addButton(button)
            row.addWidget(button)
            self._buttons[key] = button

        row.addStretch(1)
        self._desktop_policy = self._buttons[TAB_KEYS[0]].sizePolicy()
        # Ignored, not Expanding: the stretch alone sets the width, so the
        # three tabs split the row evenly whatever the platform's font makes
        # of each label (Expanding still floors each tab at its text width).
        self._touch_policy = QSizePolicy(
            QSizePolicy.Policy.Ignored, self._desktop_policy.verticalPolicy()
        )
        self._buttons[TAB_KEYS[0]].setChecked(True)
        self._current = TAB_KEYS[0]

    # ------------------------------------------------------------ touch mode

    def set_touch_mode(self, enabled: bool) -> None:
        """Drop Tools, put Run first and stretch the tabs across the row, or undo it.

        The two end stretches go to zero and the tabs take stretch one, so the
        tabs are the only thing that can take the width (a zero-stretch spacer
        still expands, and would otherwise claim a share of it); an Ignored
        width and equal stretch make the shares equal.
        """
        order = TOUCH_TAB_KEYS if enabled else TAB_KEYS
        for key in order:
            self._row.removeWidget(self._buttons[key])
        for offset, key in enumerate(order):
            self._row.insertWidget(1 + offset, self._buttons[key])
        for key, button in self._buttons.items():
            if key == "tools":
                button.setVisible(not enabled)
            else:
                button.setSizePolicy(self._touch_policy if enabled else self._desktop_policy)
        spacer, tab = (0, 1) if enabled else (1, 0)
        last = self._row.count() - 1
        for index in range(last + 1):
            self._row.setStretch(index, spacer if index in (0, last) else tab)

    # ------------------------------------------------------------- selection

    def _on_clicked(self, key: str) -> None:
        """A user press. Re-pressing the current tab is swallowed.

        Qt would otherwise deliver ``clicked`` for a tab that is already
        checked, and the owner would run a page switch to the page it is on --
        which, on the Dashboard, means the camera panel is torn out and put
        back for nothing.
        """
        if key == self._current:
            return
        self._current = key
        self.tab_selected.emit(key)

    def current(self) -> str:
        """The highlighted tab's key."""
        return self._current

    def set_current(self, key: str) -> None:
        """Move the highlight without emitting :attr:`tab_selected`.

        This is the return path for switches that did not start here -- the
        View menu, the Pi touchscreen layout action, a run starting. Unknown
        keys are ignored rather than raising: a caller that has drifted out of
        step should leave the bar alone, not take the window down.
        """
        button = self._buttons.get(key)
        if button is None:
            return
        self._current = key
        was_blocked = button.blockSignals(True)
        button.setChecked(True)
        button.blockSignals(was_blocked)

    def buttons(self) -> dict[str, QToolButton]:
        """The tab buttons by key, for tests and for the command palette."""
        return dict(self._buttons)

    def order(self) -> list[str]:
        """The keys in the order the row shows them, hidden ones included."""
        found = (self._row.itemAt(i).widget() for i in range(self._row.count()))
        by_button = {button: key for key, button in self._buttons.items()}
        return [by_button[w] for w in found if w in by_button]
