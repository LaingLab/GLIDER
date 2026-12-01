"""Graph view: stale selection, duplicate / mismatched wires, port fill, fit zoom (LL-108)."""

import pytest

from glider.gui.node_graph.graph_view import NodeGraphView
from glider.gui.node_graph.port_item import PortType


@pytest.fixture
def view(qtbot):
    v = NodeGraphView()
    v.resize(800, 600)
    qtbot.addWidget(v)
    return v


def _pair(view):
    """Start (exec out + data out) and Output (exec in + data in)."""
    a = view.add_node("a", "StartExperiment", 0, 0)
    a.add_output_port("next", PortType.EXEC)
    a.add_output_port("value", PortType.DATA)
    b = view.add_node("b", "Output", 300, 0)
    b.add_input_port("exec", PortType.EXEC)
    b.add_input_port("value", PortType.DATA)
    return a, b


def _created(view):
    emitted = []
    view.connection_created.connect(lambda *args: emitted.append(args))
    return emitted


def test_removing_a_selected_node_drops_it_from_the_selection(view):
    """Qt sends no deselection for an item removed from the scene. The stale id
    made the next Delete (after Undo restored the node) delete it again."""
    view.add_node("n1", "Delay", 0, 0)
    view._on_node_selected("n1", True)
    view.remove_node("n1")
    assert view._selected_nodes == []

    view.add_node("n2", "Delay", 0, 0)
    view._on_node_selected("n2", True)
    view.clear_graph()
    assert view._selected_nodes == []


def test_the_same_wire_cannot_be_drawn_twice(view):
    a, b = _pair(view)
    emitted = _created(view)
    assert view._emit_connection(a, a.output_ports[0], b, b.input_ports[0])
    view.add_connection("c1", "a", 0, "b", 0)  # as the controller does
    # Second drag of the same wire, from either end.
    assert not view._emit_connection(a, a.output_ports[0], b, b.input_ports[0])
    assert not view._emit_connection(b, b.input_ports[0], a, a.output_ports[0])
    assert emitted == [("a", 0, "b", 0, "exec")]


def test_exec_cannot_be_wired_to_data(view):
    a, b = _pair(view)
    emitted = _created(view)
    assert not view._emit_connection(a, a.output_ports[0], b, b.input_ports[1])
    assert not view._emit_connection(a, a.output_ports[1], b, b.input_ports[0])
    assert emitted == []


def test_port_fill_follows_the_wires(view):
    """A refused wire left its ports drawn connected, and a deleted one never cleared."""
    a, b = _pair(view)
    view._emit_connection(a, a.output_ports[0], b, b.input_ports[1])  # refused
    assert not a.output_ports[0].is_connected and not b.input_ports[1].is_connected

    view.add_connection("c1", "a", 0, "b", 0)
    assert a.output_ports[0].is_connected and b.input_ports[0].is_connected
    view.remove_connection("c1")
    assert not a.output_ports[0].is_connected and not b.input_ports[0].is_connected


def test_fit_to_screen_stays_inside_the_zoom_limits(qtbot, view):
    """One small node in a big view fits at ~6x; past the max, wheel and +/-
    refused every step until Home."""
    view.resize(1600, 1200)
    view.show()
    qtbot.waitExposed(view)
    view.add_node("n1", "Delay", 0, 0)
    view.fit_to_screen()
    assert view._zoom_min <= view._zoom <= view._zoom_max
    assert view.transform().m11() == pytest.approx(view._zoom)
    before = view._zoom
    view.zoom_out()
    assert view._zoom < before
