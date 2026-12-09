"""What a node shows on its face, and how easy its ports are to hit (LL-59)."""

from __future__ import annotations

from PySide6.QtCore import QPointF

from glider.core.experiment_session import DeviceConfig
from glider.gui.node_graph.port_item import PortItem


def _make(window, node_type: str):
    """Create a node through the canvas, as dropping it from the library does."""
    controller = window._node_editor
    before = set(window._graph_view.nodes)
    controller._on_node_created(node_type, 0.0, 0.0)
    (node_id,) = set(window._graph_view.nodes) - before
    return controller, node_id, window._graph_view.nodes[node_id]


def test_a_node_that_needs_a_device_says_it_has_none(qtbot, main_window_factory):
    window = main_window_factory(desktop_mode=True)
    _, _, item = _make(window, "Output")
    assert item.subtitle == "No device"
    assert item._subtitle_warn


def test_a_bound_node_names_its_device(qtbot, main_window_factory):
    window = main_window_factory(desktop_mode=True)
    session = window._core.session
    session.add_device(
        DeviceConfig(
            id="led1", device_type="DigitalOutput", name="Cue LED", board_id="b", pins={"pin": 13}
        )
    )
    controller, node_id, item = _make(window, "Output")

    controller._on_node_device_changed(node_id, "led1")

    assert item.subtitle == "Cue LED"
    assert not item._subtitle_warn


def test_behavior_input_says_what_it_watches(qtbot, main_window_factory):
    window = main_window_factory(desktop_mode=True)
    controller, node_id, item = _make(window, "BehaviorInput")
    assert item.subtitle == "No behavior set"

    controller._on_node_property_changed(node_id, "target_behavior", "grooming")
    assert item.subtitle == "Watches: grooming"


def test_behavior_input_ports_explain_themselves(qtbot, main_window_factory):
    window = main_window_factory(desktop_mode=True)
    _, _, item = _make(window, "BehaviorInput")
    tips = {p.name: p.toolTip() for p in item.output_ports}
    assert "True while the target behavior is confirmed" in tips["Active"]
    assert all(tips.values()), tips


def test_ports_sit_below_the_subtitle(qtbot, main_window_factory):
    window = main_window_factory(desktop_mode=True)
    _, _, item = _make(window, "Output")
    first = item.input_ports[0]
    assert first.pos().y() > item.HEADER_HEIGHT + item.SUBTITLE_HEIGHT


def test_a_port_is_hit_well_outside_its_drawn_marker(qtbot, main_window_factory):
    """The marker is a 12 px dot; the hit area is bigger."""
    window = main_window_factory(desktop_mode=True)
    _, _, item = _make(window, "Output")
    port = item.output_ports[0]
    near = port.scenePos() + QPointF(0, PortItem.PORT_RADIUS + 3)  # just off the dot
    assert window._graph_view._port_at(near, snap=False) is port


def test_a_drop_snaps_to_a_nearby_port(qtbot, main_window_factory):
    window = main_window_factory(desktop_mode=True)
    _, _, item = _make(window, "Output")
    port = item.input_ports[0]
    view = window._graph_view
    scale = view.transform().m11() or 1.0
    off = (PortItem.HIT_RADIUS + 2) / scale  # outside the hit area, inside the snap
    assert view._port_at(port.scenePos() + QPointF(-off, 0), snap=False) is None
    assert view._port_at(port.scenePos() + QPointF(-off, 0)) is port
