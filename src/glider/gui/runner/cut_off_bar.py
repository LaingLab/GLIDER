"""The Pi's "last run was cut off" banner.

Shown at startup when the previous run was still live when GLIDER stopped (a
power cut, or a crash the service restarted from). One 44 px row, so the kiosk
still fits its 480 px screen: the message, the run's folder elided in the middle
(the end of the path, the run folder's own name, is the part that matters), and
OK. Unlike the notice bar it is not replaced by later notices; it stays until
somebody taps OK. It does step aside while the notice bar is up (see
:meth:`CutOffBar.yield_to`): the two rows together would push the landscape
kiosk past 480 px, and a critical notice is the one that must be read first.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QToolButton, QWidget

from glider.kiosk import InterruptedRun


def _display_path(folder: Path) -> str:
    try:
        return "~/" + folder.relative_to(Path.home()).as_posix()
    except ValueError:
        return str(folder)


class CutOffBar(QFrame):
    dismissed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("piCutOffBar")
        self._lead = QLabel()
        self._lead.setObjectName("piCutOffLead")
        self._path = QLabel()
        self._path.setObjectName("piCutOffPath")
        self._path.setTextFormat(Qt.TextFormat.PlainText)
        self._path.setMinimumWidth(1)  # elide, never widen the window
        self._full_path = ""
        self._pending = False  # a cut-off run is waiting for OK
        self._yield_to: QWidget | None = None
        self._ok = QToolButton()
        self._ok.setObjectName("piCutOffOk")
        self._ok.setText("OK")
        self._ok.setAccessibleName("Dismiss cut-off run notice")
        self._ok.setFixedSize(56, 44)
        self._ok.clicked.connect(self._dismiss)
        row = QHBoxLayout(self)
        row.setContentsMargins(6, 0, 0, 0)
        row.setSpacing(6)
        row.addWidget(self._lead)
        row.addWidget(self._path, 1)
        row.addWidget(self._ok)
        self.hide()

    def show_run(self, run: InterruptedRun) -> None:
        if run.folder is not None:
            self._lead.setText("⚠  Last run was cut off. Its data:")
            self._full_path = _display_path(run.folder)
        else:
            self._lead.setText("⚠  Last run was cut off before it had a data folder.")
            self._full_path = ""
        tip = f"Started {run.started}" if run.started else ""
        if run.folder is not None:
            tip = f"{run.folder}\n{tip}".strip()
        self.setToolTip(tip)
        self._pending = True
        self._fit()
        self._sync()

    def is_pending(self) -> bool:
        return self._pending

    def yield_to(self, other: QWidget) -> None:
        """Hide while *other* (the notice bar) is showing, and come back after."""
        self._yield_to = other
        other.installEventFilter(self)
        self._sync()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if watched is self._yield_to and event.type() in (QEvent.Type.Show, QEvent.Type.Hide):
            self._sync()
        return super().eventFilter(watched, event)

    def _sync(self) -> None:
        other = self._yield_to
        blocked = other is not None and not other.isHidden()
        self.setVisible(self._pending and not blocked)

    def text(self) -> str:
        return f"{self._lead.text()} {self._full_path}".strip()

    def _dismiss(self) -> None:
        self._pending = False
        self.hide()
        self.dismissed.emit()

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        width = max(1, self._path.width())
        self._path.setText(
            self._path.fontMetrics().elidedText(
                self._full_path, Qt.TextElideMode.ElideMiddle, width
            )
        )
