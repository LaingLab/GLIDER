"""Multi-box flows on the canvas: box names on Starts, and per-box colours.

A Start node with a box name shows "Box: <name>" and a stripe in that box's
colour; while a run is going, each node lights in the colour of the box whose
chain entered it. A flow with no box names looks exactly as before.
"""

from __future__ import annotations

import contextvars

from glider.core import flow_engine as fe
from glider.gui.node_graph.dry_run import DryRun, build_sim_graph
from glider.gui.styles import colors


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


def _name_box(window, node_id, box):
    window._node_editor._on_node_property_changed(node_id, "box", box)


def test_palette_is_by_box_order_and_none_outside_a_box():
    boxes = ["Box 1", "Box 2"]
    assert colors.box_color_for("Box 1", boxes) == colors.box_color(0)
    assert colors.box_color_for("Box 2", boxes) == colors.box_color(1)
    assert colors.box_color_for("", boxes) is None
    assert colors.box_color_for("Nope", boxes) is None
    assert colors.box_color(0) != colors.box_color(1)
    assert colors.box_color(len(colors.BOX_COLORS)) == colors.box_color(0)


def test_a_named_start_shows_its_box_and_colour(qtbot, main_window_factory):
    w = main_window_factory(desktop_mode=True)
    n = _build(w, {"a": ("StartExperiment", 0), "b": ("StartExperiment", 0)})
    _name_box(w, n["a"], "Box 1")
    _name_box(w, n["b"], "Box 2")

    items = w._graph_view.nodes
    assert items[n["a"]].subtitle == "Box: Box 1"
    assert items[n["b"]].subtitle == "Box: Box 2"
    assert items[n["a"]].box_color == colors.box_color(0)
    assert items[n["b"]].box_color == colors.box_color(1)
    assert w._core.session.get_node(n["a"]).state["box"] == "Box 1"


def test_an_unnamed_start_among_boxes_is_flagged(qtbot, main_window_factory):
    w = main_window_factory(desktop_mode=True)
    n = _build(w, {"a": ("StartExperiment", 0), "b": ("StartExperiment", 0)})
    _name_box(w, n["a"], "Box 1")

    item = w._graph_view.nodes[n["b"]]
    assert item.subtitle == "No box name"
    assert item._subtitle_warn
    assert item.box_color is None


def test_a_single_unnamed_start_looks_as_before(qtbot, main_window_factory):
    w = main_window_factory(desktop_mode=True)
    n = _build(w, {"a": ("StartExperiment", 0)})
    w._node_editor.refresh_node_subtitles()
    item = w._graph_view.nodes[n["a"]]
    assert item.subtitle == ""
    assert item.box_color is None


def test_clearing_a_box_name_updates_the_other_starts(qtbot, main_window_factory):
    w = main_window_factory(desktop_mode=True)
    n = _build(w, {"a": ("StartExperiment", 0), "b": ("StartExperiment", 0)})
    _name_box(w, n["a"], "Box 1")
    assert w._graph_view.nodes[n["b"]].subtitle == "No box name"
    _name_box(w, n["a"], "")
    assert w._graph_view.nodes[n["b"]].subtitle == ""


def test_running_nodes_light_in_their_boxs_colour(qtbot, main_window_factory):
    w = main_window_factory(desktop_mode=True)
    n = _build(
        w,
        {"a": ("StartExperiment", 0), "b": ("StartExperiment", 0), "d": ("Delay", 200)},
    )
    _name_box(w, n["a"], "Box 1")
    _name_box(w, n["b"], "Box 2")
    w._core.setup_flow()

    # As the engine would: the callback runs inside the box's task context.
    ctx = contextvars.copy_context()
    ctx.run(fe._current_box.set, "Box 2")
    ctx.run(w._core.flow_engine._notify_node_active, n["d"], True)

    item = w._graph_view.nodes[n["d"]]
    assert item._active
    assert item.active_color == colors.box_color(1)


def test_outside_a_box_nodes_light_green(qtbot, main_window_factory):
    w = main_window_factory(desktop_mode=True)
    n = _build(w, {"a": ("StartExperiment", 0), "d": ("Delay", 200)})
    w._core.setup_flow()
    w._core.flow_engine._notify_node_active(n["d"], True)
    item = w._graph_view.nodes[n["d"]]
    assert item._active
    assert item.active_color is None


def test_dry_run_lights_each_chain_in_its_boxs_colour(qtbot, main_window_factory):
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
    _name_box(w, n["a"], "Box 1")
    _name_box(w, n["b"], "Box 2")
    _wire(w, n["a"], 0, n["da"], 0)
    _wire(w, n["b"], 0, n["db"], 0)

    lit = []
    view = w._graph_view
    view.set_node_active = lambda nid, active, color=None: active and lit.append((nid, color))
    session = w._core.session
    graph = build_sim_graph(
        view.nodes, view.connections, lambda nid: dict(session.get_node(nid).state or {})
    )
    run = DryRun(view, graph)
    run.start()  # both Starts and their Delays light at once
    run.stop()

    colour = dict(lit)
    assert colour[n["da"]] == colors.box_color(0)
    assert colour[n["db"]] == colors.box_color(1)


def test_box_finished_message_names_the_boxes_left(qtbot, main_window_factory):
    w = main_window_factory(desktop_mode=True)
    n = _build(w, {"a": ("StartExperiment", 0), "b": ("StartExperiment", 0)})
    _name_box(w, n["a"], "Box 1")
    _name_box(w, n["b"], "Box 2")
    w._core.setup_flow()
    engine = w._core.flow_engine
    engine._boxes_running = {"Box 2"}

    w._on_box_finished("Box 1")
    assert "Box 1 finished" in w.statusBar().currentMessage()
    assert "Box 2" in w.statusBar().currentMessage()

    engine._boxes_running = set()
    w._on_box_finished("Box 2")
    assert "All boxes done" in w.statusBar().currentMessage()


def test_box_colours_never_look_like_a_node_state():
    taken = {
        c.lower() for c in (colors.SUCCESS, colors.NODE_SELECTED, colors.WARNING, colors.ERROR)
    }
    assert not taken & {c.lower() for c in colors.BOX_COLORS}
    assert len(set(colors.BOX_COLORS)) == len(colors.BOX_COLORS)


def test_a_box_start_offers_the_experiments_subjects(qtbot, main_window_factory):
    from glider.core.experiment_session import Subject

    w = main_window_factory(desktop_mode=True)
    w._core.session.metadata.add_subject(Subject(subject_id="M001", name="Ada"))
    choices = w._node_editor._box_subject_choices("")
    assert choices[0] == ("No subject", "")
    assert ("M001 · Ada", "M001") in choices
    # A subject saved in the file but since removed stays visible, flagged.
    assert ("M404 (not in subjects)", "M404") in w._node_editor._box_subject_choices("M404")


def test_a_saved_camera_that_is_unplugged_stays_listed(qtbot, main_window_factory):
    w = main_window_factory(desktop_mode=True)
    choices = w._node_editor._box_camera_choices("cam_3")
    assert choices[0] == ("No camera", "")
    assert ("cam_3 (not connected)", "cam_3") in choices


def test_box_subtitle_shows_camera_and_subject(qtbot, main_window_factory):
    w = main_window_factory(desktop_mode=True)
    n = _build(w, {"a": ("StartExperiment", 0)})
    _name_box(w, n["a"], "Box 1")
    w._node_editor._on_node_property_changed(n["a"], "camera", "cam_1")
    w._node_editor._on_node_property_changed(n["a"], "subject", "M001")
    assert w._graph_view.nodes[n["a"]].subtitle == "Box: Box 1 · cam_1 · M001"
    state = w._core.session.get_node(n["a"]).state
    assert state["camera"] == "cam_1" and state["subject"] == "M001"


def test_selecting_a_box_start_builds_its_properties(qtbot, main_window_factory):
    w = main_window_factory(desktop_mode=True)
    n = _build(w, {"a": ("StartExperiment", 0)})
    _name_box(w, n["a"], "Box 1")
    # Builds the Box / Camera / Subject rows without raising.
    w._node_editor._update_properties_panel(n["a"])
