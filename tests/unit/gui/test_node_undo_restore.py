"""Undo/redo of node delete/create keeps the real type, state and edges (F4)."""

import pytest

from glider.core.experiment_session import ExperimentSession
from glider.gui.commands import UndoStack
from glider.gui.node_graph.graph_view import NodeGraphView
from glider.gui.panels.node_editor_controller import NodeEditorController

pytestmark = pytest.mark.usefixtures("qtbot")


def _controller(qtbot):
    view = NodeGraphView()
    qtbot.addWidget(view)
    session = ExperimentSession()
    ctrl = NodeEditorController(view, lambda: session, None, UndoStack(), core=None)
    ctrl.connect_graph_signals()
    return ctrl, view, session


def test_undo_delete_restores_zone_node_and_its_connection(qtbot):
    ctrl, view, session = _controller(qtbot)
    ctrl._on_node_created("ZoneInput:z1", 0, 0)
    ctrl._on_node_created("Output", 200, 0)
    zone_id, out_id = (n.id for n in session.flow.nodes)
    ctrl._on_connection_created(zone_id, 2, out_id, 0, "exec")
    view.add_connection(session.flow.connections[0].id, zone_id, 2, out_id, 0)

    view.node_deleted.emit(zone_id)
    view.remove_node(zone_id)
    assert session.get_node(zone_id) is None and not session.flow.connections

    ctrl._undo_stack.undo()

    restored = session.get_node(zone_id)
    assert restored.node_type == "ZoneInput"
    assert restored.state["zone_id"] == "z1"
    assert view.nodes[zone_id]._actual_node_type == "ZoneInput"
    assert len(session.flow.connections) == 1
    assert len(view.connections) == 1


def test_redo_create_keeps_state_and_runner_visibility(qtbot):
    ctrl, view, session = _controller(qtbot)
    ctrl._on_node_created("ZoneInput:z1", 0, 0)
    node_id = session.flow.nodes[0].id

    ctrl._undo_stack.undo()
    assert session.get_node(node_id) is None
    ctrl._undo_stack.redo()

    assert session.get_node(node_id).state["zone_id"] == "z1"
    assert view.nodes[node_id]._actual_node_type == "ZoneInput"


def test_redo_create_keeps_edits_made_after_creation(qtbot):
    # LL-107: property, device and move edits are not on the stack, so redo
    # rebuilt the node from its creation snapshot and silently reset them.
    ctrl, view, session = _controller(qtbot)
    ctrl._on_node_created("Delay", 0, 0)
    node_id = session.flow.nodes[0].id
    session.update_node_state(node_id, {"duration": 30})
    session.get_node(node_id).device_id = "led_1"
    view.nodes[node_id].setPos(120, 80)
    ctrl._on_node_moved(node_id, 120, 80)

    ctrl._undo_stack.undo()
    assert session.get_node(node_id) is None
    ctrl._undo_stack.redo()

    restored = session.get_node(node_id)
    assert restored.state["duration"] == 30
    assert restored.device_id == "led_1"
    assert tuple(restored.position) == (120, 80)
    assert (view.nodes[node_id].pos().x(), view.nodes[node_id].pos().y()) == (120, 80)


def test_undo_and_redo_of_a_start_function_refresh_the_function_list(qtbot):
    ctrl, view, session = _controller(qtbot)
    ctrl._on_node_created("StartFunction", 0, 0)
    emitted = []
    ctrl.flow_functions_changed.connect(lambda: emitted.append(True))

    ctrl._undo_stack.undo()
    assert emitted, "undo of the create left the function in the library"

    emitted.clear()
    ctrl._undo_stack.redo()
    node_id = session.flow.nodes[0].id
    view.node_deleted.emit(node_id)
    view.remove_node(node_id)
    ctrl._undo_stack.undo()
    emitted.clear()
    ctrl._undo_stack.redo()  # redo of the delete
    assert emitted, "redo of the delete left the function in the library"


def test_properties_form_follows_its_node_through_undo(qtbot):
    from PySide6.QtWidgets import QLabel, QWidget

    ctrl, view, session = _controller(qtbot)

    class _Host:
        widget = None

        def setWidget(self, w):  # noqa: N802 - Qt-shaped
            self.widget = w

    host = _Host()
    ctrl.set_properties_dock(host)
    ctrl._on_node_created("Delay", 0, 0)
    node_id = session.flow.nodes[0].id
    ctrl._on_node_selected(node_id)
    assert ctrl.shown_node_id == node_id

    ctrl._undo_stack.undo()
    ctrl.sync_properties_panel()

    assert ctrl.shown_node_id is None
    assert isinstance(host.widget, QWidget)
    texts = [label.text() for label in host.widget.findChildren(QLabel)]
    assert texts == ["Select a node to view properties"]
