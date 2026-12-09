"""Where GLIDER's log goes on disk: one file per launch, the last few kept (LL-43).

Until this existed the log went to stdout only, which in a packaged build is a
console nobody has open. An unexpected error was in no file at all, so a bug
report could carry nothing but the operator's memory of it.

Each launch writes ``~/.glider/logs/glider-<date>-<time>-<pid>.log``. A file
is capped at :data:`MAX_BYTES` (one rolled-over ``.1`` beside it), so a slot
that raises on every frame cannot fill the disk over a long session, and only
the newest :data:`KEEP` launches are kept.

``GLIDER_LOG_DIR`` overrides the folder. The test suite sets it, so no test
writes into the real home folder.

Nothing here imports Qt: ``glider doctor`` reports the folder before Qt loads.
"""

from __future__ import annotations

import logging
import logging.handlers
import os
import time
from collections import deque
from pathlib import Path

#: Launches whose logs are kept; older ones are deleted at the next launch.
KEEP = 20

#: Size at which one launch's log rolls over to ``<name>.1``.
MAX_BYTES = 10 * 1024 * 1024

ENV_VAR = "GLIDER_LOG_DIR"

LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

_PREFIX = "glider-"
_SUFFIX = ".log"

_current: Path | None = None
_handler: logging.Handler | None = None

logger = logging.getLogger(__name__)


def log_dir() -> Path:
    """The folder the launch logs go in (not created here)."""
    override = os.environ.get(ENV_VAR)
    if override:
        return Path(override)
    try:
        from glider.core.config import get_config

        base = get_config().paths.user_config_dir
    except Exception:  # noqa: BLE001 - an unreadable config must not lose the log
        base = Path.home() / ".glider"
    return Path(base) / "logs"


def current_log_file() -> Path | None:
    """This launch's log file, or None when :func:`start_session_log` has not run."""
    return _current


def _launch_logs(folder: Path) -> list[Path]:
    """Every launch's main log in *folder*, oldest first (the names sort by time)."""
    return sorted(p for p in folder.glob(f"{_PREFIX}*{_SUFFIX}") if p.is_file())


def prune(folder: Path, keep: int = KEEP) -> list[Path]:
    """Delete all but the newest *keep* launch logs, with their rollovers.

    Returns what was deleted. A file another GLIDER still has open (Windows
    refuses to delete it) is left for the next launch.
    """
    removed: list[Path] = []
    launches = _launch_logs(folder)
    for main in launches[: max(0, len(launches) - keep)]:
        for path in [main, *folder.glob(main.name + ".*")]:
            try:
                path.unlink()
                removed.append(path)
            except OSError:
                pass  # still open (another GLIDER running); pruned next launch
    return removed


def start_session_log(
    folder: Path | None = None,
    *,
    keep: int = KEEP,
    level: int = logging.DEBUG,
) -> Path | None:
    """Send the root logger to a new file for this launch and prune old ones.

    Idempotent: a second call returns the file the first one opened. Returns
    None, having logged why, when the folder cannot be written -- GLIDER runs
    on without a file rather than refusing to start.
    """
    global _current, _handler
    if _handler is not None:
        return _current
    folder = folder if folder is not None else log_dir()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = folder / f"{_PREFIX}{stamp}-{os.getpid()}{_SUFFIX}"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        # Before opening ours, so this launch's file always survives.
        prune(folder, keep=max(0, keep - 1))
        handler = logging.handlers.RotatingFileHandler(
            path, maxBytes=MAX_BYTES, backupCount=1, encoding="utf-8"
        )
    except OSError as e:
        logger.warning(
            "Could not open a log file in %s (%s); logging to the console only", folder, e
        )
        return None
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logging.getLogger().addHandler(handler)
    _handler, _current = handler, path
    return path


def stop_session_log() -> None:
    """Detach and close the file :func:`start_session_log` opened (for tests)."""
    global _current, _handler
    if _handler is not None:
        logging.getLogger().removeHandler(_handler)
        _handler.close()
    _handler = None
    _current = None


def tail(path: Path | None = None, lines: int = 50) -> str:
    """The last *lines* lines of *path* (default: this launch's log), or ""."""
    path = path if path is not None else _current
    if path is None:
        return ""
    if _handler is not None and path == _current:
        _handler.flush()
    kept: deque[str] = deque(maxlen=lines)
    # The rolled-over half first, so a file that has just rolled over still
    # gives a full tail.
    for part in (path.with_name(path.name + ".1"), path):
        try:
            with open(part, encoding="utf-8", errors="replace") as f:
                kept.extend(f)
        except OSError:
            continue
    return "".join(kept).rstrip("\n")
