"""State the Pi kiosk keeps across power cuts: the last experiment and the live run.

The Pi is switched on beside a rig to run a protocol somebody already wrote. So
the kiosk remembers the experiment it last had open (a copy, so the stick or
folder it came from can go away) and loads it at startup, and it leaves a marker
while a run is live, so after a power cut it can say that the run was cut off and
where its data is. A power cut never restarts a run: the experiment loads and
waits for Start.

Everything lives under one folder, ``~/.glider/kiosk`` by default
(``$GLIDER_KIOSK_DIR`` overrides it)::

    current/<name>.glider   the last experiment (the only file in there)
    last.json               where it came from, and the source's sha256
    active_run.json         present only while a run is live
    interrupted_run.json    a run the last boot found cut off, until dismissed

Nothing here imports Qt; the window drives it (see ``MainWindow.start_kiosk``).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from glider.core.fileio import atomic_write_bytes, atomic_write_text

logger = logging.getLogger(__name__)

KIOSK_DIR_ENV = "GLIDER_KIOSK_DIR"
USB_ROOTS_ENV = "GLIDER_USB_ROOTS"
#: Where the image's udev rule mounts sticks, one folder per partition
#: (packaging/pi/stage-glider/files/glider-usb-mount). /media/glider is where
#: udisks2 would put them, should a desktop automounter get there first.
DEFAULT_USB_ROOTS = (Path("/media/glider-usb"), Path("/media/glider"))
SUFFIX = ".glider"

#: Written into a cut-off run's folder, so whoever copies the data off later
#: knows the files end mid-run without having to ask the Pi.
INTERRUPTED_NOTE = "RUN_CUT_OFF.txt"


def default_kiosk_dir() -> Path:
    override = os.environ.get(KIOSK_DIR_ENV)
    return Path(override) if override else Path.home() / ".glider" / "kiosk"


def default_usb_roots() -> list[Path]:
    """The folders whose subfolders are mounted sticks; ``$GLIDER_USB_ROOTS`` overrides."""
    override = os.environ.get(USB_ROOTS_ENV)
    if override:
        return [Path(p) for p in override.split(os.pathsep) if p]
    return list(DEFAULT_USB_ROOTS)


def find_glider_files(roots: list[Path]) -> list[Path]:
    """Every ``.glider`` file on the sticks mounted under *roots*.

    Each subfolder of a root is one mounted stick. Looks at the top of the stick
    and one folder down -- enough for "a folder of protocols", and bounded, so a
    stick full of video is not walked on every poll. Hidden entries (``.Trash``,
    macOS ``._`` droppings) are skipped. Sorted, so the picker's order is stable.
    """
    found: list[Path] = []
    for root in roots:
        for stick in _subdirs(root):
            found += _glider_files_in(stick)
            for folder in _subdirs(stick):
                found += _glider_files_in(folder)
    return sorted(found, key=lambda p: (str(p.parent).lower(), p.name.lower()))


def is_under(path: str | Path, roots: list[Path]) -> bool:
    try:
        resolved = Path(path).resolve()
    except (OSError, RuntimeError):
        return False
    for root in roots:
        with contextlib.suppress(OSError, RuntimeError):
            if resolved.is_relative_to(root.resolve()):
                return True
    return False


def recording_dir_unusable(rec_dir: str, usb_roots: list[Path]) -> bool:
    """Whether a file's recording folder cannot hold runs on this Pi.

    A ``.glider`` written on a lab PC carries that PC's folder (``C:\\Data``,
    say), which on Linux is a relative path that would land beside wherever the
    service started; and one pointing at the stick is read-only. Either way the
    runs belong in the Pi's data folder instead.
    """
    if not rec_dir:
        return False
    path = Path(rec_dir)
    return not path.is_absolute() or is_under(path, usb_roots)


def _subdirs(folder: Path) -> list[Path]:
    try:
        return sorted(p for p in folder.iterdir() if not p.name.startswith(".") and p.is_dir())
    except OSError:
        return []


def _glider_files_in(folder: Path) -> list[Path]:
    try:
        return [
            p
            for p in folder.iterdir()
            if p.suffix.lower() == SUFFIX and not p.name.startswith(".") and p.is_file()
        ]
    except OSError:
        return []


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fsync_dir(folder: Path) -> None:
    """Make a rename in *folder* survive a power cut (POSIX; a no-op elsewhere)."""
    if os.name != "posix":
        return
    try:
        fd = os.open(folder, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass  # directory fsync is unsupported on some filesystems; best effort
    finally:
        os.close(fd)


@dataclass(frozen=True)
class InterruptedRun:
    """A run that was live when the Pi lost power (or GLIDER died)."""

    folder: Path | None
    experiment: str
    started: str


class KioskState:
    """The kiosk's persistent folder. *root* is injectable for tests."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else default_kiosk_dir()

    # --- paths -------------------------------------------------------------

    @property
    def _current_dir(self) -> Path:
        return self.root / "current"

    @property
    def _last_json(self) -> Path:
        return self.root / "last.json"

    @property
    def _active_run(self) -> Path:
        return self.root / "active_run.json"

    @property
    def _interrupted_run(self) -> Path:
        return self.root / "interrupted_run.json"

    def _ensure(self) -> None:
        self._current_dir.mkdir(parents=True, exist_ok=True)

    # --- last experiment ---------------------------------------------------

    def last_experiment(self) -> Path | None:
        """The copy to load at startup, or None if there is none (or it is gone)."""
        info = self._read_json(self._last_json)
        name = info.get("file") if info else None
        if isinstance(name, str):
            path = self._current_dir / Path(name).name
            if path.is_file():
                return path
        # last.json lost (or never written): any copy in current/ will do.
        files = _glider_files_in(self._current_dir) if self._current_dir.is_dir() else []
        return files[0] if len(files) == 1 else None

    def is_kiosk_copy(self, path: str | Path) -> bool:
        return is_under(path, [self._current_dir])

    def matches_last(self, data: bytes) -> bool:
        """Whether *data* is byte-for-byte the file the last experiment was copied from."""
        info = self._read_json(self._last_json)
        return (
            bool(info)
            and info.get("sha256") == _sha256(data)
            and self.last_experiment() is not None
        )

    def stage(self, data: bytes) -> Path:
        """Write *data* beside the kiosk copy, for the caller to check before :meth:`promote`.

        The caller validates the staged bytes rather than the source, so a stick
        pulled out between the check and the copy cannot leave half a file.
        """
        self._ensure()
        staged = self.root / "incoming.glider"
        atomic_write_bytes(staged, data)
        return staged

    def promote(self, staged: Path, name: str, source: str | Path) -> Path:
        """Make a staged file the last experiment, under its original *name*."""
        self._ensure()
        data = staged.read_bytes()
        target = self._current_dir / (Path(name).stem + SUFFIX)
        os.replace(staged, target)
        for other in _glider_files_in(self._current_dir):
            if other != target:
                with contextlib.suppress(OSError):
                    other.unlink()
        _fsync_dir(self._current_dir)
        info = {
            "file": target.name,
            "source": str(source),
            "sha256": _sha256(data),
            "copied": datetime.now().isoformat(timespec="seconds"),
        }
        atomic_write_text(self._last_json, json.dumps(info, indent=2))
        _fsync_dir(self.root)
        return target

    def remember(self, source: str | Path) -> Path | None:
        """Copy an experiment the operator opened, so the next boot loads it.

        A no-op for the kiosk copy itself (its own saves already land there).
        Best-effort: returns None rather than raising if the copy fails.
        """
        if self.is_kiosk_copy(source):
            return Path(source)
        try:
            data = Path(source).read_bytes()
            return self.promote(self.stage(data), Path(source).name, source)
        except OSError:
            logger.warning("Could not keep a copy of %s for the next boot", source, exc_info=True)
            return None

    # --- live-run marker ---------------------------------------------------

    def begin_run(self, folder: Path | None, experiment: str | None) -> None:
        """Mark a run as live. Written (and fsynced) before the run starts."""
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            info = {
                "folder": str(folder) if folder is not None else "",
                "experiment": experiment or "",
                "started": datetime.now().isoformat(timespec="seconds"),
            }
            atomic_write_text(self._active_run, json.dumps(info, indent=2))
            _fsync_dir(self.root)
        except OSError:
            logger.warning("Could not write the live-run marker", exc_info=True)

    def end_run(self) -> None:
        """The run ended on the app's own terms (Stop, e-stop, the flow finishing)."""
        try:
            self._active_run.unlink(missing_ok=True)
            _fsync_dir(self.root)
        except OSError:
            logger.warning("Could not clear the live-run marker", exc_info=True)

    def recover_interrupted(self) -> InterruptedRun | None:
        """At startup: turn a leftover live-run marker into a cut-off run.

        Called once, before anything can start a new run. Leaves a note in the
        run's folder and keeps the record until :meth:`dismiss_interrupted`, so
        a second power cut before anyone looked does not lose the message.
        """
        info = self._read_json(self._active_run)
        if info is None:
            if self._active_run.exists():  # unreadable: the cut hit mid-write
                with contextlib.suppress(OSError):
                    self._active_run.unlink()
            return self.pending_interrupted()
        try:
            atomic_write_text(self._interrupted_run, json.dumps(info, indent=2))
            self._active_run.unlink(missing_ok=True)
            _fsync_dir(self.root)
        except OSError:
            logger.warning("Could not record the cut-off run", exc_info=True)
        run = self._as_run(info)
        if run.folder is not None and run.folder.is_dir():
            note = run.folder / INTERRUPTED_NOTE
            with contextlib.suppress(OSError):
                if not note.exists():
                    note.write_text(
                        "This run was cut off: GLIDER was not running when it "
                        f"should have been (power loss or crash).\nStarted: {run.started}\n"
                        f"Experiment: {run.experiment}\n"
                        "The data files end where the run stopped; the last few "
                        "seconds before the cut may be missing.\n",
                        encoding="utf-8",
                    )
        return run

    def pending_interrupted(self) -> InterruptedRun | None:
        info = self._read_json(self._interrupted_run)
        return self._as_run(info) if info is not None else None

    def dismiss_interrupted(self) -> None:
        with contextlib.suppress(OSError):
            self._interrupted_run.unlink(missing_ok=True)

    # --- helpers -----------------------------------------------------------

    @staticmethod
    def _as_run(info: dict) -> InterruptedRun:
        folder = info.get("folder") or ""
        return InterruptedRun(
            folder=Path(folder) if folder else None,
            experiment=str(info.get("experiment") or ""),
            started=str(info.get("started") or ""),
        )

    @staticmethod
    def _read_json(path: Path) -> dict | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) else None
