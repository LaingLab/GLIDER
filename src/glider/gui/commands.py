"""
Undo/Redo Command Pattern Implementation for GLIDER.

This module contains command classes for undoable operations in the
node graph editor. Commands accept a controller object that provides:
  - _graph_view: NodeGraphView instance
  - _session (property): current ExperimentSession or None
  - setup_node_ports(node_item, node_type): set up ports on a node
"""

import copy
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from glider.gui.panels.node_editor_controller import NodeEditorController


def _remove_node(controller: "NodeEditorController", node_id: str):
    """Take a node off the graph and the session; return its live config.

    The returned copy carries whatever was done to the node since it was
    created -- property edits, device binding, the position it was dragged
    to -- none of which is on the undo stack, so a redo that rebuilt the node
    from an older snapshot silently reset all of it.

    A removed StartFunction takes its function off the node library, the same
    signal :meth:`NodeEditorController.restore_node` sends when one comes back.
    """
    live = None
    session = controller._session
    if session:
        config = session.get_node(node_id)
        if config is not None:
            live = copy.deepcopy(config)
            item = controller._graph_view.nodes.get(node_id)
            if item is not None:
                live.position = (item.pos().x(), item.pos().y())
    controller._graph_view.remove_node(node_id)
    if session:
        session.remove_node(node_id)
    controller.flow_functions_changed.emit()
    return live


class Command:
    """Base class for undoable commands."""

    def execute(self) -> None:
        """Execute the command."""
        raise NotImplementedError

    def undo(self) -> None:
        """Undo the command."""
        raise NotImplementedError

    def redo(self) -> None:
        """Redo the command. Default re-executes."""
        self.execute()

    def description(self) -> str:
        """Human-readable description."""
        return "Unknown command"


class CreateNodeCommand(Command):
    """Command for creating a node.

    Holds a snapshot of the node's config (real type, state such as
    ``zone_id``/``function_start_id``, ``visible_in_runner``) so redo rebuilds
    the node as it was, not as a bare default of its type. Undo re-takes the
    snapshot from the live node, so edits made after creation survive too.
    """

    def __init__(self, controller: "NodeEditorController", config, display_name: str):
        self._controller = controller
        self._config = copy.deepcopy(config)
        self._display_name = display_name
        self._node_id = config.id

    def execute(self) -> None:
        """Create the node."""
        # Node is already created when command is recorded
        pass

    def undo(self) -> None:
        """Delete the node, remembering it as it is now."""
        live = _remove_node(self._controller, self._node_id)
        if live is not None:
            self._config = live

    def redo(self) -> None:
        """Re-create the node with the original ID."""
        self._controller.restore_node(self._config, self._display_name)

    def description(self) -> str:
        return f"Create {self._display_name}"


class DeleteNodeCommand(Command):
    """Command for deleting a node.

    ``connections`` are the edges ``session.remove_node`` cascaded away with
    the node; undo puts them back too.
    """

    def __init__(
        self, controller: "NodeEditorController", config, display_name: str, connections=()
    ):
        self._controller = controller
        self._config = copy.deepcopy(config)
        self._display_name = display_name
        self._connections = copy.deepcopy(list(connections))
        self._node_id = config.id

    def execute(self) -> None:
        """Delete is already done when command is recorded."""
        pass

    def undo(self) -> None:
        """Restore the node and its connections."""
        self._controller.restore_node(self._config, self._display_name, self._connections)

    def redo(self) -> None:
        """Re-delete the node, remembering it as it is now."""
        live = _remove_node(self._controller, self._node_id)
        if live is not None:
            self._config = live

    def description(self) -> str:
        return f"Delete {self._display_name}"


class MoveNodeCommand(Command):
    """Command for moving a node."""

    def __init__(
        self,
        controller: "NodeEditorController",
        node_id: str,
        old_x: float,
        old_y: float,
        new_x: float,
        new_y: float,
    ):
        self._controller = controller
        self._node_id = node_id
        self._old_x = old_x
        self._old_y = old_y
        self._new_x = new_x
        self._new_y = new_y

    def execute(self) -> None:
        """Move is already done when command is recorded."""
        pass

    def undo(self) -> None:
        """Move node back to original position."""
        node_item = self._controller._graph_view.nodes.get(self._node_id)
        if node_item:
            node_item.setPos(self._old_x, self._old_y)
        session = self._controller._session
        if session:
            session.update_node_position(self._node_id, self._old_x, self._old_y)

    def redo(self) -> None:
        """Move node to new position."""
        node_item = self._controller._graph_view.nodes.get(self._node_id)
        if node_item:
            node_item.setPos(self._new_x, self._new_y)
        session = self._controller._session
        if session:
            session.update_node_position(self._node_id, self._new_x, self._new_y)

    def description(self) -> str:
        return "Move node"


class CreateConnectionCommand(Command):
    """Command for creating a connection."""

    def __init__(
        self,
        controller: "NodeEditorController",
        conn_id: str,
        from_node: str,
        from_port: int,
        to_node: str,
        to_port: int,
        conn_type: str,
    ):
        self._controller = controller
        self._conn_id = conn_id
        self._from_node = from_node
        self._from_port = from_port
        self._to_node = to_node
        self._to_port = to_port
        self._conn_type = conn_type

    def execute(self) -> None:
        """Connection is already created when command is recorded."""
        pass

    def undo(self) -> None:
        """Remove the connection."""
        self._controller._graph_view.remove_connection(self._conn_id)
        session = self._controller._session
        if session:
            session.remove_connection(self._conn_id)

    def redo(self) -> None:
        """Re-create the connection."""
        self._controller._graph_view.add_connection(
            self._conn_id,
            self._from_node,
            self._from_port,
            self._to_node,
            self._to_port,
        )
        session = self._controller._session
        if session:
            from glider.core.experiment_session import ConnectionConfig

            conn_config = ConnectionConfig(
                id=self._conn_id,
                from_node=self._from_node,
                from_output=self._from_port,
                to_node=self._to_node,
                to_input=self._to_port,
                connection_type=self._conn_type,
            )
            session.add_connection(conn_config)

    def description(self) -> str:
        return "Create connection"


class DeleteConnectionCommand(Command):
    """Command for deleting a connection."""

    def __init__(self, controller: "NodeEditorController", conn_id: str, conn_data: dict):
        self._controller = controller
        self._conn_id = conn_id
        self._conn_data = conn_data

    def execute(self) -> None:
        """Deletion is already done when command is recorded."""
        pass

    def undo(self) -> None:
        """Restore the connection."""
        data = self._conn_data
        self._controller._graph_view.add_connection(
            data["id"], data["from_node"], data["from_port"], data["to_node"], data["to_port"]
        )
        session = self._controller._session
        if session:
            from glider.core.experiment_session import ConnectionConfig

            conn_config = ConnectionConfig(
                id=data["id"],
                from_node=data["from_node"],
                from_output=data["from_port"],
                to_node=data["to_node"],
                to_input=data["to_port"],
                connection_type=data.get("conn_type", "data"),
            )
            session.add_connection(conn_config)

    def redo(self) -> None:
        """Re-delete the connection."""
        self._controller._graph_view.remove_connection(self._conn_id)
        session = self._controller._session
        if session:
            session.remove_connection(self._conn_id)

    def description(self) -> str:
        return "Delete connection"


class PropertyChangeCommand(Command):
    """Command for changing a node property."""

    def __init__(
        self, controller: "NodeEditorController", node_id: str, prop_name: str, old_value, new_value
    ):
        self._controller = controller
        self._node_id = node_id
        self._prop_name = prop_name
        self._old_value = old_value
        self._new_value = new_value

    def execute(self) -> None:
        """Property is already changed when command is recorded."""
        pass

    def undo(self) -> None:
        """Restore old property value."""
        session = self._controller._session
        if session:
            session.update_node_state(self._node_id, {self._prop_name: self._old_value})

    def redo(self) -> None:
        """Re-apply new property value."""
        session = self._controller._session
        if session:
            session.update_node_state(self._node_id, {self._prop_name: self._new_value})

    def description(self) -> str:
        return f"Change {self._prop_name}"


class UndoStack:
    """Manages undo/redo history."""

    def __init__(self, max_size: int = 100):
        self._undo_stack: list[Command] = []
        self._redo_stack: list[Command] = []
        self._max_size = max_size

    def push(self, command: Command) -> None:
        """Add a command to the undo stack."""
        self._undo_stack.append(command)
        # Clear redo stack when new command is added
        self._redo_stack.clear()
        # Limit stack size
        if len(self._undo_stack) > self._max_size:
            self._undo_stack.pop(0)

    def undo(self) -> Command | None:
        """Undo the last command."""
        if not self._undo_stack:
            return None
        command = self._undo_stack.pop()
        command.undo()
        self._redo_stack.append(command)
        return command

    def redo(self) -> Command | None:
        """Redo the last undone command."""
        if not self._redo_stack:
            return None
        command = self._redo_stack.pop()
        command.redo()
        self._undo_stack.append(command)
        return command

    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

    def clear(self) -> None:
        """Clear both stacks."""
        self._undo_stack.clear()
        self._redo_stack.clear()

    def undo_description(self) -> str:
        """Get description of next undo action."""
        if self._undo_stack:
            return self._undo_stack[-1].description()
        return ""

    def redo_description(self) -> str:
        """Get description of next redo action."""
        if self._redo_stack:
            return self._redo_stack[-1].description()
        return ""
