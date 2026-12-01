"""A worker retired by closing the window must not reach the reopened one.

The window is kept and reopened, so a re-gate or export still running when it
closed would otherwise land its finished() on whatever run the reopened window
has started since -- tearing down that run's thread and resetting its bars.
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QThread  # noqa: E402

from glider.gui.pose_batch.regate_worker import RegateWorker  # noqa: E402
from glider.gui.pose_batch.window import PoseBatchWindow  # noqa: E402


@pytest.fixture
def window(qtbot):
    win = PoseBatchWindow()
    qtbot.addWidget(win)
    return win


def _attach_regate(window, worker):
    """Wire ``worker`` exactly as _start_regate does, without starting it."""
    window._regate_worker = worker
    window._regate_thread = QThread(window)
    worker.progress.connect(window._on_progress)
    worker.log.connect(window._add_log)
    worker.finished.connect(window._on_regate_finished)
    worker.failed.connect(window._on_regate_failed)


def test_a_retired_regate_cannot_finish_the_next_run(window):
    old = RegateWorker([], {})
    _attach_regate(window, old)
    window.close()
    assert window._regate_worker is None

    # Reopened, and a new re-gate is under way.
    new = RegateWorker([], {})
    _attach_regate(window, new)
    new_thread = window._regate_thread
    window._overall_bar.setRange(0, 10)
    window._overall_bar.setValue(3)

    old.progress.emit(9, 9)
    old.finished.emit(5, 0)

    assert window._regate_thread is new_thread, "the new run's thread was torn down"
    assert window._overall_bar.value() == 3


def test_a_signal_already_queued_from_a_retired_worker_is_ignored(window):
    """Disconnecting cannot recall a signal queued just before it."""
    old = RegateWorker([], {})
    _attach_regate(window, old)
    new = RegateWorker([], {})
    # The old worker is still connected, but it is no longer the window's.
    window._regate_worker = new
    thread = window._regate_thread

    old.finished.emit(5, 0)
    assert window._regate_thread is thread

    # The current worker's own finished still tears its run down.
    new.finished.connect(window._on_regate_finished)
    new.finished.emit(1, 0)
    assert window._regate_thread is None
