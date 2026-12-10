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
    n = _build(w, {"start": ("StartExperiment", 0), "delay": ("Delay", 200)})
    _wire(w, n["start"], 0, n["delay"], 0)  # a 1 s Delay: still going when clicked again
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


# --- real timing and Starts side by side (LL-118) ------------------------------


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def _dry_run(w, clock, speed=1.0):
    from glider.gui.node_graph.dry_run import DryRun, build_sim_graph

    session = w._core.session

    def settings(nid):
        config = session.get_node(nid)
        return dict(config.state or {}) if config else {}

    view = w._graph_view
    graph = build_sim_graph(view.nodes, view.connections, settings)
    return DryRun(view, graph, speed=speed, clock=clock)


def test_two_starts_play_side_by_side_on_the_delays_own_timing(qtbot, main_window_factory):
    w = main_window_factory(desktop_mode=True)
    n = _build(
        w,
        {
            "a": ("StartExperiment", 0),
            "da": ("Delay", 200),
            "b": ("StartExperiment", 0),
            "db": ("Delay", 200),
        },
    )
    w._graph_view.nodes[n["b"]].setPos(0, 300)
    w._graph_view.nodes[n["db"]].setPos(200, 300)
    _wire(w, n["a"], 0, n["da"], 0)
    _wire(w, n["b"], 0, n["db"], 0)
    controller = w._node_editor
    controller._on_node_property_changed(n["da"], "duration", 3.0)
    controller._on_node_property_changed(n["db"], "duration", 1.0)

    events = []
    view = w._graph_view
    view.set_node_active = lambda nid, on, color=None: events.append((clock.t, nid, on))
    clock = _Clock()
    run = _dry_run(w, clock)
    run.start()
    assert (0.0, n["da"], True) in events and (0.0, n["db"], True) in events

    clock.t = 1.5
    run._tick()
    assert (1.5, n["db"], False) in events  # B's 1 s Delay is over...
    assert (1.5, n["da"], False) not in events  # ...A's 3 s one is not
    clock.t = 3.5
    run._tick()
    assert (3.5, n["da"], False) in events
    assert not run.running  # nothing left: finished by itself


def test_speed_plays_faster_and_can_change_mid_run(qtbot, main_window_factory):
    w = main_window_factory(desktop_mode=True)
    n = _build(w, {"s": ("StartExperiment", 0), "d": ("Delay", 200)})
    _wire(w, n["s"], 0, n["d"], 0)
    w._node_editor._on_node_property_changed(n["d"], "duration", 60.0)

    clock = _Clock()
    run = _dry_run(w, clock, speed=10.0)
    run.start()
    clock.t = 3.0
    run._tick()
    assert run.elapsed == 30.0 and run.running
    run.set_speed(60.0)
    clock.t = 4.0
    run._tick()
    assert run.elapsed == 90.0 and not run.running  # the 60 s Delay is done


def test_the_speed_button_cycles_and_reaches_a_running_dry_run(qtbot, main_window_factory):
    w = main_window_factory(desktop_mode=True)
    n = _build(w, {"s": ("StartExperiment", 0), "d": ("Delay", 200)})
    _wire(w, n["s"], 0, n["d"], 0)
    view = w._graph_view
    btn = view._overlay.dry_speed_btn
    assert btn.text() == "1×"

    w._on_dry_run_clicked()
    assert w._dry_run.running and w._dry_run.speed == 1.0
    btn.click()
    assert btn.text() == "10×" and w._dry_run.speed == 10.0
    assert "10×" in w.statusBar().currentMessage()
    btn.click()
    btn.click()
    assert btn.text() == "1×" and view.dry_run_speed == 1.0
    w._dry_run.stop()
    assert "stopped" in w.statusBar().currentMessage()
