"""Autosave the open experiment to a recovery file, and find it after a crash.

While the session is dirty, :class:`Autosaver` writes it about once a minute to
``~/.glider/recovery/`` -- never to the user's own file. A clean save, a
discarded change, a new or opened experiment, or a clean exit deletes it, so a
recovery file that is still there at the next launch means GLIDER did not get
the chance to: it crashed, or the machine went down.

One file per experiment. A saved experiment's file is keyed by a hash of its
path, so reopening it after a crash finds the same slot; an untitled one is
keyed by the process that owns it. Each file is a small envelope around the
session's own ``to_dict`` -- the same serializer a save uses -- with the
original path, the name, the time and the owning process beside it::

    {"format": "glider-recovery", "version": 1, "original_path": ..., "name": ...,
     "saved_at": ..., "pid": ..., "session": {...}}

Not while a run is live. A save serializes the session and fsyncs the write on
the GUI thread; that is a millisecond or two on a desktop SSD but unbounded on
a Pi's SD card, and a run does not edit the experiment anyway. The tick after
the run ends picks the work up.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QObject, QTimer
from PySide6.QtWidgets import QMessageBox, QWidget

from glider.core.experiment_session import ExperimentSession
from glider.core.fileio import atomic_write_text

if TYPE_CHECKING:
    from glider.core.glider_core import GliderCore

logger = logging.getLogger(__name__)

FORMAT = "glider-recovery"
VERSION = 1
SUFFIX = ".recovery"
DEFAULT_INTERVAL_MS = 60_000


def default_recovery_dir() -> Path:
    """``<user config dir>/recovery`` -- ``~/.glider/recovery`` unless redirected.

    Read from the config rather than ``Path.home()`` so the GUI tests' autouse
    fixture, which points the config dir at a tmp path, keeps every window they
    build out of the developer's real folder.
    """
    from glider.core.config import get_config

    return Path(get_config().paths.user_config_dir) / "recovery"


def recovery_key(original_path: str | None, pid: int | None = None) -> str:
    """File stem for an experiment: ``<name>-<hash of its path>``, or ``untitled-<pid>``."""
    if not original_path:
        return f"untitled-{os.getpid() if pid is None else pid}"
    normalised = os.path.normcase(os.path.abspath(original_path))
    digest = hashlib.sha1(normalised.encode("utf-8")).hexdigest()[:12]
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(original_path).stem)[:40] or "experiment"
    return f"{stem}-{digest}"


def _pid_alive(pid: int) -> bool:
    """Whether process *pid* is running. False when it cannot be told."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        # os.kill(pid, 0) on Windows is TerminateProcess, so ask the kernel.
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


@dataclass(frozen=True)
class RecoveryFile:
    """One recovery file on disk, as found at launch."""

    path: Path
    original_path: str | None
    name: str
    saved_at: datetime
    pid: int

    @classmethod
    def read(cls, path: Path) -> RecoveryFile:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != FORMAT or not isinstance(data.get("session"), dict):
            raise ValueError(f"{path} is not a GLIDER recovery file")
        return cls(
            path=Path(path),
            original_path=data.get("original_path") or None,
            name=str(data.get("name") or ""),
            saved_at=datetime.fromisoformat(data["saved_at"]),
            pid=int(data.get("pid") or 0),
        )

    def load_session(self) -> ExperimentSession:
        """The saved session, tied to its original file and marked unsaved."""
        data = json.loads(self.path.read_text(encoding="utf-8"))
        session = ExperimentSession.from_dict(data["session"])
        if self.original_path:
            session.attach_file(self.original_path)
        return session

    def original_changed_since(self) -> bool:
        """The original file was written after this copy was taken."""
        if not self.original_path:
            return False
        try:
            mtime = os.path.getmtime(self.original_path)
        except OSError:
            return False
        # A second of slack: the wall clock ticks coarsely on Windows, and a
        # file written in the same instant is not a later change.
        return mtime > self.saved_at.timestamp() + 1.0

    def original_missing(self) -> bool:
        return bool(self.original_path) and not os.path.exists(self.original_path)

    def discard(self) -> None:
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass  # already gone is what discard wants
        except OSError:
            logger.warning("Could not delete recovery file %s", self.path, exc_info=True)


def find_recovery_files(recovery_dir: Path) -> list[RecoveryFile]:
    """Recovery files left by a GLIDER that is no longer running, newest first.

    A file whose owner is still running belongs to another open GLIDER window:
    that work is not lost, and restoring it here would fork it.
    """
    if not recovery_dir.is_dir():
        return []
    found: list[RecoveryFile] = []
    me = os.getpid()
    for path in recovery_dir.glob(f"*{SUFFIX}"):
        try:
            rec = RecoveryFile.read(path)
        except Exception:
            logger.warning("Skipping unreadable recovery file %s", path, exc_info=True)
            continue
        if rec.pid != me and _pid_alive(rec.pid):
            continue
        found.append(rec)
    found.sort(key=lambda r: r.saved_at, reverse=True)
    return found


class Autosaver(QObject):
    """Write the open session to a recovery file on a timer while it is dirty.

    Args:
        core: Supplies the session (``core.session``), read every tick since
            New and Open replace the object.
        recovery_dir: Where recovery files go. Created on first write.
        interval_ms: Time between ticks.
        is_live: True while a run is live; a tick then skips the write.
        enabled: False where autosave does not apply (the Pi kiosk).
    """

    def __init__(
        self,
        core: GliderCore,
        recovery_dir: Path | None = None,
        interval_ms: int = DEFAULT_INTERVAL_MS,
        is_live: Callable[[], bool] = lambda: False,
        enabled: Callable[[], bool] = lambda: True,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._core = core
        self._dir = Path(recovery_dir) if recovery_dir is not None else default_recovery_dir()
        self._is_live = is_live
        self._enabled = enabled
        # The file this process last wrote (or took over on a restore).
        self._current: Path | None = None
        # The session JSON that write captured, so an unchanged session is not
        # written (and fsynced) again. Compared by content: modified_at comes
        # from a wall clock that ticks every 15.6 ms on Windows.
        self._written_snapshot: str | None = None
        self._timer = QTimer(self)
        self._timer.setInterval(int(interval_ms))
        self._timer.timeout.connect(self.tick)

    @property
    def recovery_dir(self) -> Path:
        return self._dir

    @property
    def current_file(self) -> Path | None:
        return self._current

    @property
    def interval_ms(self) -> int:
        return self._timer.interval()

    def start(self) -> None:
        self._timer.start()

    def stop(self) -> None:
        self._timer.stop()

    def pending(self) -> list[RecoveryFile]:
        """Recovery files from a GLIDER that did not exit cleanly, newest first."""
        return [r for r in find_recovery_files(self._dir) if r.path != self._current]

    def tick(self) -> None:
        """Save if there is unsaved work; drop the recovery file if there is none."""
        session = getattr(self._core, "session", None)
        if session is None or not session.is_dirty:
            self.discard()
            return
        if not self._enabled() or self._is_live():
            return
        self.save_now()

    def save_now(self) -> Path | None:
        """Write the session's recovery file now. Never raises."""
        session = getattr(self._core, "session", None)
        if session is None:
            return None
        original = session.file_path
        path = self._dir / f"{recovery_key(original)}{SUFFIX}"
        try:
            snapshot = json.dumps(self._snapshot(session), indent=2)
            if snapshot == self._written_snapshot and path == self._current and path.exists():
                return path
            envelope = {
                "format": FORMAT,
                "version": VERSION,
                "original_path": str(original) if original else None,
                "name": session.metadata.name or "",
                "saved_at": datetime.now().isoformat(),
                "pid": os.getpid(),
                "session": json.loads(snapshot),
            }
            text = json.dumps(envelope, indent=2)
            self._dir.mkdir(parents=True, exist_ok=True)
            atomic_write_text(path, text)
        except Exception:
            logger.warning("Autosave to %s failed", path, exc_info=True)
            return None
        if self._current is not None and self._current != path:
            # Saved As somewhere else, or an untitled experiment got a name.
            self._unlink(self._current)
        self._current = path
        self._written_snapshot = snapshot
        logger.debug("Autosaved to %s", path)
        return path

    def _snapshot(self, session: ExperimentSession) -> dict[str, Any]:
        """The session as a save would write it, without changing the session.

        ``core.sync_session_for_save`` copies the live CV configuration in
        before a save; that mutates and re-dirties the session, so the vision
        block is overlaid on the copy here instead.
        """
        data = session.to_dict()
        cv = getattr(self._core, "cv_processor", None)
        settings = getattr(cv, "settings", None)
        if settings is not None and hasattr(settings, "to_dict"):
            try:
                data["vision"] = settings.to_dict()
            except Exception:
                logger.debug("Could not snapshot vision settings", exc_info=True)
        return data

    def adopt(self, path: Path) -> None:
        """Take over *path* (a restored recovery file) as this process's own."""
        self._current = Path(path)
        self._written_snapshot = None

    def discard(self) -> None:
        """Delete this process's recovery file: the work was saved or dropped."""
        if self._current is not None:
            self._unlink(self._current)
        self._current = None
        self._written_snapshot = None

    @staticmethod
    def _unlink(path: Path) -> None:
        try:
            path.unlink()
        except FileNotFoundError:
            pass  # already gone is what unlink wants
        except OSError:
            logger.warning("Could not delete recovery file %s", path, exc_info=True)


RESTORE = "restore"
DISCARD = "discard"
LATER = "later"


def describe(rec: RecoveryFile) -> str:
    """The prompt's body: what the copy is, and when it was taken."""
    name = rec.name or (Path(rec.original_path).stem if rec.original_path else "")
    title = f'"{name}"' if name else "an untitled experiment"
    when = rec.saved_at.strftime("%Y-%m-%d %H:%M")
    lines = [
        f"GLIDER closed without saving {title}. A recovery copy saved at {when} is available.",
        "",
    ]
    if rec.original_path:
        lines.append(f"Original file: {rec.original_path}")
        if rec.original_missing():
            lines.append("The original file no longer exists.")
        elif rec.original_changed_since():
            lines.append("The original file was changed after this copy was saved.")
    else:
        lines.append("It was never saved to a file.")
    lines += [
        "",
        "Restore opens it with unsaved changes. Nothing is written to the original "
        "file until you save. Discard deletes the recovery copy.",
    ]
    return "\n".join(lines)


def ask_restore(parent: QWidget | None, rec: RecoveryFile) -> str:
    """Ask what to do with *rec*: :data:`RESTORE`, :data:`DISCARD` or :data:`LATER`."""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Question)
    box.setWindowTitle("Recover Unsaved Work")
    box.setText(describe(rec))
    restore = box.addButton("Restore", QMessageBox.ButtonRole.AcceptRole)
    discard = box.addButton("Discard", QMessageBox.ButtonRole.DestructiveRole)
    later = box.addButton("Not Now", QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(restore)
    # Esc or the close button keeps the copy for next time rather than losing it.
    box.setEscapeButton(later)
    box.exec()
    clicked = box.clickedButton()
    if clicked is restore:
        return RESTORE
    if clicked is discard:
        return DISCARD
    return LATER
