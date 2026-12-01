"""Log an unexpected error, and tell the operator once, instead of printing it.

PySide6 hands an exception that escapes a slot to ``sys.excepthook`` and keeps
running; the default hook prints it to a console nobody is watching, so the
error is in no log and nobody hears of it. An exception in an asyncio task
nobody awaited goes the same way through the loop's exception handler.

This logs both with their tracebacks and shows **one** non-modal notice per
session (LL-42). Deliberately nothing more:

* No emergency stop. An error in, say, a camera preview slot says nothing about
  the outputs; stopping a run for it would cost the experiment. The notice
  asks the operator to check instead.
* One notice, not one per error. A slot that raises on every frame would
  otherwise bury the screen; the rest go to the log only.
* Thread-safe. ``sys.excepthook`` runs on whichever thread raised, so the notice
  is posted to the GUI thread through a queued signal.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from collections.abc import Callable
from types import TracebackType
from typing import Any

from PySide6.QtCore import QObject, Signal, Slot

logger = logging.getLogger(__name__)

#: Longest error summary put in the notice; the log has the whole thing.
_SUMMARY_LIMIT = 300

NOTICE_TITLE = "Unexpected error"


def _summary(exc_type: type[BaseException], exc: BaseException | None) -> str:
    text = f"{exc_type.__name__}: {exc}" if exc is not None and str(exc) else exc_type.__name__
    if len(text) > _SUMMARY_LIMIT:
        text = text[: _SUMMARY_LIMIT - 1] + "…"
    return text


def notice_text(summary: str) -> str:
    """The body of the one notice."""
    return (
        f"GLIDER hit an unexpected error and carried on:\n\n{summary}\n\n"
        "Nothing was stopped. Check that the experiment and any hardware outputs "
        "are in the state you expect. The full details are in the log; further "
        "unexpected errors this session are logged without another notice."
    )


class UnexpectedErrorNotice(QObject):
    """Installs the hooks; create it on the GUI thread.

    Args:
        notify: ``notify(title, text)``, called on the GUI thread for the first
            unexpected error only. Must not block (no ``exec()``).
    """

    _raised = Signal(str)

    def __init__(self, notify: Callable[[str, str], None], parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._notify = notify
        self._shown = False
        self._previous_hook: Callable[..., Any] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._previous_loop_handler: Callable[..., Any] | None = None
        self._raised.connect(self._show)

    @property
    def shown(self) -> bool:
        """Whether the session's one notice has been shown."""
        return self._shown

    def install(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        """Take over ``sys.excepthook`` and, if given, *loop*'s exception handler."""
        self._previous_hook = sys.excepthook
        sys.excepthook = self._excepthook
        if loop is not None:
            self._loop = loop
            self._previous_loop_handler = loop.get_exception_handler()
            loop.set_exception_handler(self._loop_exception_handler)

    def uninstall(self) -> None:
        """Put back what :meth:`install` replaced."""
        if self._previous_hook is not None and sys.excepthook == self._excepthook:
            sys.excepthook = self._previous_hook
        self._previous_hook = None
        if self._loop is not None and not self._loop.is_closed():
            self._loop.set_exception_handler(self._previous_loop_handler)
        self._loop = None
        self._previous_loop_handler = None

    # ----------------------------------------------------------------- hooks

    def _excepthook(
        self,
        exc_type: type[BaseException],
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if issubclass(exc_type, (KeyboardInterrupt, SystemExit)):
            (self._previous_hook or sys.__excepthook__)(exc_type, exc, tb)
            return
        try:
            logger.error("Unhandled exception", exc_info=(exc_type, exc, tb))
            self._post(_summary(exc_type, exc))
        except Exception:  # noqa: BLE001 - the hook itself must never raise
            sys.__excepthook__(exc_type, exc, tb)

    def _loop_exception_handler(
        self, loop: asyncio.AbstractEventLoop, context: dict[str, Any]
    ) -> None:
        # The default handler logs the message and traceback (asyncio logger).
        if self._previous_loop_handler is not None:
            self._previous_loop_handler(loop, context)
        else:
            loop.default_exception_handler(context)
        exc = context.get("exception")
        # Exception, not BaseException: CancelledError is a cancel, not a fault.
        if isinstance(exc, Exception):
            self._post(_summary(type(exc), exc))

    def _post(self, summary: str) -> None:
        if self._shown:
            return
        try:
            self._raised.emit(summary)  # queued when raised off the GUI thread
        except RuntimeError:
            pass  # the QObject is gone (interpreter shutdown); it is logged

    @Slot(str)
    def _show(self, summary: str) -> None:
        if self._shown:
            return
        # Latched before notifying: if notify itself raises, that comes back
        # through the hook and must not show (or recurse into) another one.
        self._shown = True
        self._notify(NOTICE_TITLE, notice_text(summary))
