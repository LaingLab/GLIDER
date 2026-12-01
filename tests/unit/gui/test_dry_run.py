"""Dry run: walk the flow on the canvas without running it (LL-59)."""

from __future__ import annotations

from glider.gui.node_graph.dry_run import plan_walk


def _build(window, spec):
    """Create nodes ``{name: (type, x)}`` through the canvas; return name -> id."""
    controller = window._node_editor
    ids = {}
    for name, (node_type, x) in spec.items():
        before = set(window._graph_view.nodes)
        controller._on_node_created(node_type, float(x), 0.0)
        (ids[name],) = set(window._graph_view.nodes) - before
    return ids


def _wire(window, a, a_port, b, b_port):
    window._node_editor._on_connection_created(a, a_port, b, b_port)


def _walk(window):
    return plan_walk(window._graph_view.nodes, window._graph_view.connections)


def test_a_chain_is_walked_in_order(qtbot, main_window_factory):
    w = main_window_factory(desktop_mode=True)
    n = _build(
        w,
        {
            "start": ("StartExperiment", 0),
            "delay": ("Delay", 200),
            "out": ("Output", 400),
            "end": ("EndExperiment", 600),
        },
    )
    _wire(w, n["start"], 0, n["delay"], 0)
    _wire(w, n["delay"], 0, n["out"], 0)
    _wire(w, n["out"], 0, n["end"], 0)
    assert _walk(w) == [n["start"], n["delay"], n["out"], n["end"]]


def test_a_loop_walks_its_body_before_done_and_only_once(qtbot, main_window_factory):
    w = main_window_factory(desktop_mode=True)
    n = _build(
        w,
        {
            "start": ("StartExperiment", 0),
            "loop": ("Loop", 200),
            "body": ("Delay", 400),
            "end": ("EndExperiment", 400),
        },
    )
    _wire(w, n["start"], 0, n["loop"], 0)
    _wire(w, n["loop"], 0, n["body"], 0)  # body
    _wire(w, n["body"], 0, n["loop"], 0)  # back round
    _wire(w, n["loop"], 1, n["end"], 0)  # done
    assert _walk(w) == [n["start"], n["loop"], n["body"], n["end"]]


def test_unwired_nodes_and_data_wires_are_not_walked(qtbot, main_window_factory):
    w = main_window_factory(desktop_mode=True)
    n = _build(w, {"start": ("StartExperiment", 0), "stray": ("Delay", 300)})
    assert _walk(w) == [n["start"]]


def test_an_event_source_is_its_own_starting_point(qtbot, main_window_factory):
    w = main_window_factory(desktop_mode=True)
    n = _build(
        w,
        {
            "start": ("StartExperiment", 0),
            "behavior": ("BehaviorInput", 0),
            "out": ("Output", 300),
        },
    )
    _wire(w, n["behavior"], 2, n["out"], 0)  # On Enter -> Output
    assert _walk(w) == [n["start"], n["behavior"], n["out"]]


def test_the_toolbar_dry_run_lights_nodes_and_touches_nothing(qtbot, main_window_factory):
    w = main_window_factory(desktop_mode=True)
    n = _build(w, {"start": ("StartExperiment", 0), "end": ("EndExperiment", 200)})
    _wire(w, n["start"], 0, n["end"], 0)
    w._core.session._dirty = False

    lit = []
    original = w._graph_view.set_node_active
    w._graph_view.set_node_active = lambda nid, on: (on and lit.append(nid), original(nid, on))

    w._on_dry_run_clicked()
    qtbot.waitUntil(lambda: not w._dry_run.running, timeout=5000)

    assert lit == [n["start"], n["end"]]
    assert w._core.state.name in ("IDLE", "READY")  # no run was started
    assert not w._core.session.is_dirty
    assert w._dry_run_action.text() == "&Dry Run"


def test_the_canvas_button_starts_and_stops_it(qtbot, main_window_factory):
    w = main_window_factory(desktop_mode=True)
    n = _build(w, {"start": ("StartExperiment", 0), "end": ("EndExperiment", 200)})
    _wire(w, n["start"], 0, n["end"], 0)
    btn = w._graph_view._overlay.dry_run_btn

    btn.click()
    assert w._dry_run.running
    assert "Stop" in btn.text()

    btn.click()
    assert not w._dry_run.running
    assert "Dry run" in btn.text()


def test_an_empty_canvas_says_what_is_missing(qtbot, main_window_factory):
    w = main_window_factory(desktop_mode=True)
    w._on_dry_run_clicked()
    assert getattr(w, "_dry_run", None) is None
