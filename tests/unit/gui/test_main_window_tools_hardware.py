"""LL-99: the window's hardware actions, the install paths and the landing New.

* Hardware > Connect All / Disconnect All (and the toolbar's Connect) are
  refused while a run, or a Control-tab function, is live.
* Install GPU Support cannot start a second pip while one is running, and an
  install that raises closes its progress window instead of stranding it.
* An extra's install that raises frees its card rather than leaving it busy.
* New from the landing page stays there when New was cancelled.
"""

from __future__ import annotations

import asyncio

import pytest
from PySide6.QtWidgets import QMessageBox

from glider.gui.main_window import PAGE_EXPERIMENT, PAGE_LANDING

pytestmark = pytest.mark.usefixtures("qtbot")


@pytest.fixture
def no_dialogs(monkeypatch):
    """Record QMessageBox.information calls instead of opening a modal."""
    shown: list[tuple] = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: shown.append(a))
    return shown


def _capture_async(window, monkeypatch) -> list:
    """Collect the coroutines the window hands to ``_run_async``, unstarted."""
    coros: list = []
    monkeypatch.setattr(window, "_run_async", coros.append)
    return coros


def _run(coro) -> None:
    asyncio.get_event_loop().run_until_complete(coro)


# ------------------------------------------------------ connect / disconnect


@pytest.mark.parametrize("handler", ["_on_connect_hardware", "_on_disconnect_hardware"])
def test_connect_and_disconnect_all_are_refused_while_a_run_is_live(
    main_window_factory, monkeypatch, no_dialogs, handler
):
    w = main_window_factory(desktop_mode=True)
    monkeypatch.setattr(w, "_run_is_live", lambda: True)
    started: list = []
    monkeypatch.setattr(w, "_run_async", lambda coro: (started.append(coro), coro.close()))

    getattr(w, handler)()

    assert started == []
    assert no_dialogs, "the user should be told why nothing happened"


def test_disconnect_all_still_runs_when_nothing_is_live(main_window_factory, monkeypatch):
    w = main_window_factory(desktop_mode=True)
    started: list = []
    monkeypatch.setattr(w, "_run_async", lambda coro: (started.append(coro), coro.close()))

    w._on_disconnect_hardware()

    assert len(started) == 1


def test_connect_is_refused_during_a_control_tab_function(
    main_window_factory, monkeypatch, no_dialogs
):
    """The core's own guard looks at the session state, which a manual
    function run leaves IDLE; the window's flag is the only sign of it."""
    w = main_window_factory(desktop_mode=True)
    w._manual_run_busy = True
    started: list = []
    monkeypatch.setattr(w, "_run_async", lambda coro: (started.append(coro), coro.close()))

    w._on_connect_hardware()

    assert started == []


# ---------------------------------------------------------------- installs


def test_gpu_install_is_not_started_twice(main_window_factory, monkeypatch, no_dialogs):
    from glider.vision import gpu_setup

    w = main_window_factory(desktop_mode=True)

    async def _never_finishes(driver, on_output=None):
        await asyncio.sleep(3600)

    monkeypatch.setattr(gpu_setup, "install_cuda_torch", _never_finishes)

    coros = _capture_async(w, monkeypatch)

    w._install_cuda_torch((12, 8))
    w._install_cuda_torch((12, 8))

    assert len(coros) == 1
    assert no_dialogs, "the second request should say an install is under way"
    coros[0].close()


def test_gpu_install_that_raises_closes_its_progress_window(
    main_window_factory, monkeypatch, qtbot
):
    from glider.vision import gpu_setup

    w = main_window_factory(desktop_mode=True)

    async def _boom(driver, on_output=None):
        raise OSError("no installer")

    monkeypatch.setattr(gpu_setup, "install_cuda_torch", _boom)
    reported: list = []
    monkeypatch.setattr(QMessageBox, "exec", lambda box: reported.append(box.text()))

    coros = _capture_async(w, monkeypatch)

    w._install_cuda_torch((12, 8))
    _run(coros[0])
    qtbot.waitUntil(lambda: bool(reported))

    assert "no installer" in reported[0]
    assert w._gpu_install_running is False


def test_extra_install_that_raises_frees_its_card(main_window_factory, monkeypatch, qtbot):
    from glider.plugins import installer

    w = main_window_factory(desktop_mode=True)

    async def _boom(extra, runner=None, on_output=None):
        raise OSError("no installer")

    monkeypatch.setattr(installer, "install_extra", _boom)
    statuses: list = []
    monkeypatch.setattr(
        w,
        "_tool_pages",
        lambda: [type("P", (), {"set_install_status": lambda s, *a, **k: statuses.append(k)})()],
    )
    monkeypatch.setattr(QMessageBox, "exec", lambda box: None)

    coros = _capture_async(w, monkeypatch)

    w._on_install_extra("vision")
    _run(coros[0])
    qtbot.waitUntil(lambda: len(statuses) >= 2)

    assert statuses[-1] == {"busy": False}


# ----------------------------------------------------------------- landing


def test_landing_new_stays_put_when_new_is_cancelled(main_window_factory, monkeypatch):
    w = main_window_factory(desktop_mode=True)
    w.show()
    assert w._stack.currentIndex() == PAGE_LANDING
    monkeypatch.setattr(w, "_check_save", lambda: False)

    w._landing_page.new_requested.emit()

    assert w._stack.currentIndex() == PAGE_LANDING
    # pytest-qt closes the window before monkeypatch is undone, and closeEvent
    # asks _check_save too: left patched, the close is refused, the shown
    # window outlives its event loop, and the process dies at exit (127).
    monkeypatch.undo()


def test_landing_new_still_enters_the_experiment_tab(main_window_factory):
    w = main_window_factory(desktop_mode=True)
    w.show()

    w._landing_page.new_requested.emit()

    assert w._stack.currentIndex() == PAGE_EXPERIMENT
