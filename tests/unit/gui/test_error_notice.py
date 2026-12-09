"""An unexpected slot or task error is logged and shown once, and stops nothing."""

from __future__ import annotations

import asyncio
import logging
import sys
import threading

import pytest
from PySide6.QtCore import QObject, QThread, QTimer, Signal

from glider.gui.error_notice import NOTICE_TITLE, UnexpectedErrorNotice


@pytest.fixture
def notices(qtbot):
    shown: list[tuple[str, str, QThread]] = []

    def notify(title: str, text: str) -> None:
        shown.append((title, text, QThread.currentThread()))

    guard = UnexpectedErrorNotice(notify)
    guard.install()
    yield guard, shown
    guard.uninstall()


def _raise(message: str = "boom") -> None:
    raise RuntimeError(message)


def test_a_slot_exception_is_logged_and_shown_once(qtbot, notices, caplog):
    """PySide6 passes it to sys.excepthook and carries on; the default hook
    only printed it to a console, so it was in no log."""
    guard, shown = notices

    class _Emitter(QObject):
        fired = Signal()

    emitter = _Emitter()
    emitter.fired.connect(lambda: _raise("first"))
    with caplog.at_level(logging.ERROR, logger="glider.gui.error_notice"):
        emitter.fired.emit()
        QTimer.singleShot(0, lambda: _raise("second"))
        qtbot.waitUntil(lambda: len(caplog.records) >= 2, timeout=2000)
        qtbot.wait(50)

    # Only this test's own errors: a timer left over from an earlier test can
    # fire inside this window and is logged here too.
    ours = [
        r.exc_info[1].args[0]
        for r in caplog.records
        if r.exc_info and r.exc_info[1].args and r.exc_info[1].args[0] in ("first", "second")
    ]
    assert ours == ["first", "second"]
    assert len(shown) == 1  # one notice a session
    title, text, _thread = shown[0]
    assert title == NOTICE_TITLE
    assert "RuntimeError: first" in text
    assert "Nothing was stopped" in text


def test_an_error_on_another_thread_is_shown_on_the_gui_thread(qtbot, notices):
    guard, shown = notices

    def worker() -> None:
        try:
            _raise("off thread")
        except RuntimeError:
            sys.excepthook(*sys.exc_info())

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    qtbot.waitUntil(lambda: bool(shown), timeout=2000)

    assert shown[0][2] is QThread.currentThread()  # the test runs on the GUI thread
    assert "off thread" in shown[0][1]


def test_a_failing_notify_does_not_recurse(qtbot):
    calls: list[str] = []

    def notify(_title: str, _text: str) -> None:
        calls.append("notify")
        raise ValueError("the notice itself failed")

    guard = UnexpectedErrorNotice(notify)
    guard.install()
    try:
        QTimer.singleShot(0, _raise)
        qtbot.waitUntil(lambda: bool(calls), timeout=2000)
        qtbot.wait(100)
    finally:
        guard.uninstall()
    assert calls == ["notify"]


def test_keyboard_interrupt_goes_to_the_previous_hook(qtbot, monkeypatch):
    seen: list[type] = []
    monkeypatch.setattr(sys, "excepthook", lambda t, v, tb: seen.append(t))
    shown: list[str] = []
    guard = UnexpectedErrorNotice(lambda title, text: shown.append(text))
    guard.install()
    try:
        sys.excepthook(KeyboardInterrupt, KeyboardInterrupt(), None)
    finally:
        guard.uninstall()
    qtbot.wait(20)
    assert seen == [KeyboardInterrupt]
    assert shown == []


def test_uninstall_restores_the_hooks(qtbot):
    loop = asyncio.new_event_loop()
    try:
        previous = sys.excepthook
        guard = UnexpectedErrorNotice(lambda title, text: None)
        guard.install(loop)
        assert sys.excepthook != previous
        assert loop.get_exception_handler() is not None
        guard.uninstall()
        assert sys.excepthook == previous
        assert loop.get_exception_handler() is None
    finally:
        loop.close()


def test_an_unretrieved_task_error_is_shown_and_a_cancel_is_not(qtbot, caplog):
    shown: list[str] = []
    loop = asyncio.new_event_loop()
    guard = UnexpectedErrorNotice(lambda title, text: shown.append(text))
    guard.install(loop)
    try:
        with caplog.at_level(logging.ERROR):
            loop.call_exception_handler(
                {"message": "Task was cancelled", "exception": asyncio.CancelledError()}
            )
            qtbot.wait(20)
            assert shown == []
            loop.call_exception_handler(
                {"message": "Task exception was never retrieved", "exception": OSError("bus")}
            )
            qtbot.waitUntil(lambda: bool(shown), timeout=2000)
        assert "OSError: bus" in shown[0]
        # Still logged by asyncio's default handler, traceback and all.
        assert any("never retrieved" in r.getMessage() for r in caplog.records)
    finally:
        guard.uninstall()
        loop.close()


def test_an_exception_ending_a_plain_thread_is_logged_and_shown(qtbot, notices, caplog):
    """threading.excepthook, not sys.excepthook, sees these (LL-42)."""
    guard, shown = notices

    def worker() -> None:
        _raise("thread died")

    with caplog.at_level(logging.ERROR, logger="glider.gui.error_notice"):
        thread = threading.Thread(target=worker, name="ll42-worker")
        thread.start()
        thread.join()
        qtbot.waitUntil(lambda: bool(shown), timeout=2000)

    assert "RuntimeError: thread died" in shown[0][1]
    assert guard.summary == "RuntimeError: thread died"
    record = next(r for r in caplog.records if "ll42-worker" in r.getMessage())
    assert record.exc_info[1].args == ("thread died",)


def test_uninstall_restores_the_thread_hook(qtbot):
    previous = threading.excepthook
    guard = UnexpectedErrorNotice(lambda title, text: None)
    guard.install()
    assert threading.excepthook != previous
    guard.uninstall()
    assert threading.excepthook == previous


def test_the_notice_names_the_log_file(qtbot, tmp_path):
    from glider import log_files
    from glider.gui.error_notice import notice_text

    log_files.stop_session_log()
    try:
        path = log_files.start_session_log(tmp_path)
        assert str(path) in notice_text("RuntimeError: x")
    finally:
        log_files.stop_session_log()
    assert "no log file" in notice_text("RuntimeError: x")
