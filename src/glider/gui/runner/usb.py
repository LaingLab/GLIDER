"""Experiments on a USB stick: the watcher that notices one, and the picker.

The image mounts sticks read-only under ``/media/glider-usb/<partition>``
(see packaging/pi). The watcher polls the mount roots -- a stat or two every
couple of seconds, far simpler than following udev, and it cannot miss a mount
that happened before GLIDER started -- and says when ``.glider`` files appear.
The roots are injectable so tests can point it at a temporary folder.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from glider.kiosk import find_glider_files

POLL_MS = 2000


class UsbWatcher(QObject):
    """Emits ``files_found`` with every ``.glider`` file on the sticks, when new ones appear.

    Only on a change for the better: a stick left in does not re-announce itself
    every poll, and pulling one out is silent. Taking a stick out and putting it
    back announces it again.
    """

    files_found = Signal(list)  # list[Path], all the files now present

    def __init__(self, roots: list[Path], parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._roots = list(roots)
        self._seen: set[Path] = set()
        self._timer = QTimer(self)
        self._timer.setInterval(POLL_MS)
        self._timer.timeout.connect(self.poll)

    @property
    def roots(self) -> list[Path]:
        return list(self._roots)

    def start(self) -> None:
        self._timer.start()

    def stop(self) -> None:
        self._timer.stop()

    def files(self) -> list[Path]:
        return find_glider_files(self._roots)

    def poll(self) -> list[Path]:
        files = self.files()
        new = set(files) - self._seen
        self._seen = set(files)
        if new:
            self.files_found.emit(files)
        return files


def _label_for(path: Path, roots: list[Path]) -> str:
    """``name`` over ``stick/folder``, for a picker button."""
    where = path.parent
    for root in roots:
        try:
            where = path.parent.relative_to(root)
            break
        except ValueError:
            continue
    return f"{path.stem}\n{where.as_posix()}"


class UsbPicker(QDialog):
    """Big buttons, one per experiment on the stick, and Not now.

    Opened with ``open()`` (window-modal, not a nested event loop), filling the
    window: it is a touch screen, so the choices are the whole screen.
    """

    chosen = Signal(Path)

    def __init__(
        self,
        files: list[Path],
        roots: list[Path],
        note: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("usbPicker")
        self.setWindowTitle("Load from USB stick")
        self.setModal(True)
        self._buttons: list[QPushButton] = []

        column = QVBoxLayout(self)
        column.setContentsMargins(12, 12, 12, 12)
        column.setSpacing(8)
        title = QLabel("Load an experiment from the USB stick")
        title.setObjectName("usbPickerTitle")
        title.setWordWrap(True)
        column.addWidget(title)
        if note:
            hint = QLabel(note)
            hint.setObjectName("usbPickerNote")
            hint.setWordWrap(True)
            column.addWidget(hint)

        body = QWidget()
        rows = QVBoxLayout(body)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(8)
        for path in files:
            button = QPushButton(_label_for(path, roots))
            button.setObjectName("usbPickButton")
            button.setMinimumHeight(64)
            button.setToolTip(str(path))
            button.clicked.connect(lambda _=False, p=path: self._choose(p))
            rows.addWidget(button)
            self._buttons.append(button)
        rows.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(body)
        column.addWidget(scroll, 1)

        footer = QHBoxLayout()
        footer.addStretch(1)
        self._cancel = QPushButton("Not now")
        self._cancel.setObjectName("usbPickCancel")
        self._cancel.setMinimumHeight(56)
        self._cancel.clicked.connect(self.reject)
        footer.addWidget(self._cancel)
        column.addLayout(footer)

        if parent is not None:
            self.resize(parent.size())

    def buttons(self) -> list[QPushButton]:
        return list(self._buttons)

    def _choose(self, path: Path) -> None:
        self.accept()
        self.chosen.emit(path)
