"""The active-node highlight reaches the canvas on the GUI thread (LL-75).

With the flow loop thread on (``timing.flow_loop_thread``), FlowEngine fires
its node-active callback on that thread. The canvas calls
``QGraphicsItem.update()`` and ``QTimer.singleShot`` in response, which must
run on the GUI thread: off it they can crash, and the clear timer lands on a
thread with no Qt event loop, so the node stays lit.
"""

from __future__ import annotations

import threading


def _record_highlight_threads(window):
    calls = []
    window._graph_view.set_node_active = lambda node_id, active: calls.append(
        (node_id, active, threading.get_ident())
    )
    return calls


def test_highlight_from_the_flow_thread_runs_on_the_gui_thread(qtbot, main_window_factory):
    w = main_window_factory(desktop_mode=True)
    calls = _record_highlight_threads(w)
    gui_thread = threading.get_ident()

    flow_thread = threading.Thread(
        target=w._core.flow_engine._notify_node_active, args=("n1", True), name="flow"
    )
    flow_thread.start()
    flow_thread.join()

    qtbot.waitUntil(lambda: bool(calls), timeout=2000)
    assert calls == [("n1", True, gui_thread)]


def test_highlight_from_the_gui_thread_is_still_immediate(qtbot, main_window_factory):
    # Thread off (the default): the flow runs on the GUI loop, and the
    # highlight must land synchronously as it always has, not a turn later.
    w = main_window_factory(desktop_mode=True)
    calls = _record_highlight_threads(w)

    w._core.flow_engine._notify_node_active("n1", True)

    assert calls == [("n1", True, threading.get_ident())]
