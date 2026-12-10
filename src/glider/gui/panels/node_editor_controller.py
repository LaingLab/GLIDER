"""
Node Editor Controller - Controller for node graph callbacks and properties panel.

Manages node creation/deletion/selection/movement, connection creation/deletion,
properties panel updates, and undo/redo command integration.
"""

import copy
import logging
import uuid
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from glider.gui.commands import (
    CreateConnectionCommand,
    CreateNodeCommand,
    DeleteConnectionCommand,
    DeleteNodeCommand,
    UndoStack,
)

if TYPE_CHECKING:
    from glider.core.hardware_manager import HardwareManager
    from glider.gui.node_graph.graph_view import NodeGraphView
    from glider.vision.zones import ZoneConfiguration

logger = logging.getLogger(__name__)


def node_category_for_type(node_type: str) -> str:
    """Return the graph styling category for a runtime node type."""
    normalized_type = node_type.replace(" ", "")
    categories = {
        "logic": {
            "StartExperiment",
            "EndExperiment",
            "Delay",
            "Timer",
            "FunctionCall",
            "StartFunction",
            "EndFunction",
        },
        "interface": {"Loop", "WaitForInput", "ZoneInput", "BehaviorInput"},
        "hardware": {"Output", "Input", "MotorGovernor"},
    }

    for category, node_types in categories.items():
        if normalized_type in node_types:
            return category
    return "default"


def merge_behavior_setting(state: dict, behavior_key: str, field_key: str, value: Any) -> dict:
    """Return a state with behavior_settings[key][field]=value (read-modify-write).

    Editor-side RMW so the session's existing shallow update_node_state can
    persist a nested change without a new session method.
    """
    behavior_settings = dict(state.get("behavior_settings", {}))
    per = dict(behavior_settings.get(behavior_key, {}))
    per[field_key] = value
    behavior_settings[behavior_key] = per
    return {**state, "behavior_settings": behavior_settings}


class NodeEditorController(QObject):
    """Controller for node graph callbacks and properties panel."""

    flow_functions_changed = Signal()
    undo_redo_changed = Signal()
    status_message = Signal(str, int)  # message, timeout_ms

    def __init__(
        self,
        graph_view: "NodeGraphView",
        session_fn,
        hardware_manager: "HardwareManager",
        undo_stack: UndoStack,
        core,
        parent=None,
    ):
        """
        Args:
            graph_view: NodeGraphView instance
            session_fn: Callable that returns the current ExperimentSession (or None)
            hardware_manager: HardwareManager instance
            undo_stack: UndoStack instance
            core: GliderCore instance (for flow_engine binding)
        """
        super().__init__(parent)
        self._graph_view = graph_view
        self._session_fn = session_fn
        self._hardware_manager = hardware_manager
        self._undo_stack = undo_stack
        self._core = core

        # Zone configuration
        self._zone_config = None

        # Properties dock reference (set by MainWindow)
        self._properties_dock = None
        # The node whose form is on show, so it can be dropped when that node
        # goes away rather than keep writing to whatever now has its id.
        self._shown_node_id: str | None = None

    @property
    def _session(self):
        return self._session_fn()

    # --- Public API ---

    def connect_graph_signals(self) -> None:
        """Connect graph view signals to this controller."""
        self._graph_view.node_created.connect(self._on_node_created)
        self._graph_view.node_deleted.connect(self._on_node_deleted)
        self._graph_view.node_selected.connect(self._on_node_selected)
        self._graph_view.node_moved.connect(self._on_node_moved)
        self._graph_view.connection_created.connect(self._on_connection_created)
        self._graph_view.connection_deleted.connect(self._on_connection_deleted)

    def set_properties_dock(self, properties_dock) -> None:
        """Set the properties dock widget reference."""
        self._properties_dock = properties_dock

    def set_zone_configuration(self, config: "ZoneConfiguration") -> None:
        """Set the zone configuration."""
        self._zone_config = config

    @property
    def shown_node_id(self) -> str | None:
        """The node whose properties form is on show, if any."""
        return self._shown_node_id

    def clear_properties_panel(self) -> None:
        """Put the "select a node" placeholder back in the properties panel.

        For whenever the node on show is gone: a form left up keeps writing
        ``update_node_state`` calls by id, which land on a same-id node in a
        newly opened file, or nowhere.
        """
        self._shown_node_id = None
        if self._properties_dock is None:
            return
        placeholder = QWidget()
        layout = QVBoxLayout(placeholder)
        layout.addWidget(QLabel("Select a node to view properties"))
        layout.addStretch()
        self._properties_dock.setWidget(placeholder)

    def sync_properties_panel(self) -> None:
        """Rebuild the form on show from the session, or clear it if its node went.

        After an undo/redo the node may be gone, or back with a different
        config than the one the form was built from.
        """
        node_id = self._shown_node_id
        if node_id is None:
            return
        session = self._session
        if node_id in self._graph_view.nodes and session and session.get_node(node_id):
            self._update_properties_panel(node_id)
        else:
            self.clear_properties_panel()

    def setup_node_ports(self, node_item, node_type: str) -> None:
        """Set up input/output ports for a node based on its type."""
        from glider.gui.node_graph.port_item import PortType

        nt = node_type.replace(" ", "")

        port_configs = {
            "StartExperiment": ([], [">next"]),
            "EndExperiment": ([">exec"], []),
            "Delay": ([">exec"], [">next"]),
            "Timer": ([], [">Tick", "Count"]),
            "Loop": ([">exec"], [">body", ">done"]),
            "WaitForInput": ([">exec"], [">triggered"]),
            "Output": ([">exec"], [">next"]),
            "Input": ([">exec"], ["value", ">next"]),
            "MotorGovernor": ([">exec"], [">next"]),
            "StartFunction": ([], [">next"]),
            "EndFunction": ([">exec"], []),
            "FunctionCall": ([">exec"], [">next"]),
            "ZoneInput": (
                [],
                ["Occupied", "Object Count", ">On Enter", ">On Exit", "Visible"],
            ),
            "BehaviorInput": (
                [],
                ["Active", "Behavior", ">On Enter", ">On Exit", "Visible"],
            ),
        }

        if nt in port_configs:
            inputs, outputs = port_configs[nt]
        else:
            # Anything not in the table -- every plugin node -- describes its
            # own ports in its NodeDefinition, which is more reliable than the
            # old generic one-in-one-out fallback. That fallback silently drew
            # the wrong shape for any node that was not exec-in/exec-out, which
            # is how Behavior Input ended up with On Enter unreachable.
            inputs, outputs = self._ports_from_definition(nt)

        for port_name in inputs:
            if port_name.startswith(">"):
                node_item.add_input_port(port_name[1:], PortType.EXEC)
            else:
                node_item.add_input_port(port_name, PortType.DATA)

        for port_name in outputs:
            if port_name.startswith(">"):
                node_item.add_output_port(port_name[1:], PortType.EXEC)
            else:
                node_item.add_output_port(port_name, PortType.DATA)

        # Hovering a port says what it carries, from the node's own definition.
        # A row of bare names like Active / Behavior / Visible otherwise reads
        # as settings rather than values you can wire onward (LL-59).
        ins, outs = NodeEditorController._port_descriptions(nt)
        for port in getattr(node_item, "input_ports", ()):
            if ins.get(port.name):
                port.setToolTip(ins[port.name])
        for port in getattr(node_item, "output_ports", ()):
            if outs.get(port.name):
                port.setToolTip(outs[port.name])

    @staticmethod
    def _port_descriptions(node_type: str) -> tuple[dict[str, str], dict[str, str]]:
        """``{port name: description}`` for inputs and outputs, if defined."""
        from glider.core.flow_engine import FlowEngine

        node_class = FlowEngine.get_node_class(node_type)
        definition = getattr(node_class, "definition", None) if node_class else None
        if definition is None:
            return {}, {}

        def _map(ports):
            out = {}
            for p in ports:
                text = getattr(p, "description", "") or ""
                kind = "exec" if p.port_type.name == "EXEC" else "value"
                out[p.name] = f"{p.name} ({kind}): {text}" if text else ""
            return out

        return _map(definition.inputs), _map(definition.outputs)

    # --- What each node is bound to, shown on its face ---

    def subtitle_for(self, config) -> tuple[str, bool]:
        """The line under a node's title, and whether it flags a problem.

        * a bound device: its name, so a graph says which LED or pump each
          node drives without clicking through them;
        * a node that needs a device and has none: "No device", as a warning;
        * Behavior Input: which behaviour (and animal) it watches.
        """
        session = self._session
        state = config.state or {}
        if config.device_id:
            device = session.get_device(config.device_id) if session else None
            if device is None:
                hw = getattr(self, "_hardware_manager", None)
                device = hw.get_device(config.device_id) if hw is not None else None
            if device is None:
                return f"{config.device_id} (missing)", True
            return getattr(device, "name", "") or config.device_id, False
        if config.node_type == "StartExperiment":
            box = str(state.get("box") or "").strip()
            if box:
                parts = [f"Box: {box}"]
                for key in ("camera", "subject"):
                    value = str(state.get(key) or "").strip()
                    if value:
                        parts.append(value)
                return " · ".join(parts), False
            from glider.core.flow_engine import session_box_names

            if session and session_box_names(session):
                # Other Starts have boxes: this one would end them all.
                return "No box name", True
            return "", False
        if config.node_type == "BehaviorInput":
            behavior = (state.get("target_behavior") or "").strip()
            if not behavior:
                return "No behavior set", True
            animal = (state.get("animal") or "").strip()
            return (f"Watches: {behavior} · {animal}" if animal else f"Watches: {behavior}"), False
        if self._takes_device(config.node_type):
            return "No device", True
        return "", False

    def _box_camera_choices(self, current: str) -> list[tuple[str, str]]:
        """(label, camera id) for a box's Camera list: none, then each camera.

        A saved camera that is not connected now stays listed, so opening the
        file on a rig with the cameras unplugged does not lose the setting.
        """
        core = getattr(self, "_core", None)
        manager = getattr(core, "multi_camera_manager", None)
        ids = list(getattr(manager, "cameras", {}) or {})
        try:
            from glider.gui.multi_camera.camera_names import CameraLabels

            names = CameraLabels()
        except Exception:  # noqa: BLE001 - labels are a nicety
            names = None
        choices = [("No camera", "")]
        for cid in ids:
            label = names.display_name(cid) if names is not None else cid
            choices.append((label if label == cid else f"{label} ({cid})", cid))
        if current and current not in ids:
            choices.append((f"{current} (not connected)", current))
        return choices

    def _box_subject_choices(self, current: str) -> list[tuple[str, str]]:
        """(label, subject ID) for a box's Subject list, from the experiment's subjects."""
        metadata = getattr(self._session, "metadata", None)
        choices = [("No subject", "")]
        known = set()
        for subject in getattr(metadata, "subjects", None) or ():
            sid = getattr(subject, "subject_id", "") or subject.id
            known.add(sid)
            name = getattr(subject, "name", "")
            choices.append((f"{sid} · {name}" if name else sid, sid))
        if current and current not in known:
            choices.append((f"{current} (not in subjects)", current))
        return choices

    def _box_color_of(self, config):
        """A boxed Start node's colour, or None for any other node."""
        if config.node_type != "StartExperiment":
            return None
        from glider.core.flow_engine import session_box_names
        from glider.gui.styles.colors import box_color_for

        box = str((config.state or {}).get("box") or "").strip()
        return box_color_for(box, session_box_names(self._session))

    def refresh_node_subtitles(self, node_id: str | None = None) -> None:
        """Update the subtitle on one node, or on every node in the graph."""
        session = self._session
        graph = getattr(self, "_graph_view", None)
        if session is None or graph is None:
            return
        items = getattr(graph, "nodes", {})
        ids = [node_id] if node_id else list(items)
        for nid in ids:
            item = items.get(nid)
            config = session.get_node(nid)
            if item is None or config is None or not hasattr(item, "set_subtitle"):
                continue
            before = item.subtitle
            text, warn = self.subtitle_for(config)
            item.set_subtitle(text, warn=warn)
            if hasattr(item, "set_box_color"):
                item.set_box_color(self._box_color_of(config))
            if item.subtitle != before and hasattr(graph, "refresh_wires"):
                graph.refresh_wires(nid)

    #: Built-ins that take a device but predate the REQUIRES_DEVICE flag.
    DEVICE_NODE_TYPES = frozenset(
        {"Output", "Input", "WaitForInput", "MotorGovernor", "DeviceAction"}
    )

    def _takes_device(self, node_type: str) -> bool:
        """Whether this node type is offered a device selector."""
        return node_type in self.DEVICE_NODE_TYPES or self._node_requires_device(node_type)

    @staticmethod
    def _node_requires_device(node_type: str) -> bool:
        """Whether this node type asks to be bound to a device."""
        from glider.core.flow_engine import FlowEngine

        node_class = FlowEngine.get_node_class(node_type)
        return bool(getattr(node_class, "REQUIRES_DEVICE", False)) if node_class else False

    @staticmethod
    def _ports_from_definition(node_type: str) -> tuple[list[str], list[str]]:
        """Port names for a node type, read off its own NodeDefinition.

        Exec ports are marked with a leading ">" to match the hand-written
        table. Falls back to one exec in and one exec out for a type that is
        not registered at all, which is the shape most nodes have.
        """
        from glider.core.flow_engine import FlowEngine
        from glider.nodes.base_node import PortType as NodePortType

        node_class = FlowEngine.get_node_class(node_type)
        definition = getattr(node_class, "definition", None) if node_class else None
        if definition is None:
            return ([">in"], [">out"])

        def _names(ports):
            return [(">" if p.port_type is NodePortType.EXEC else "") + p.name for p in ports]

        return _names(definition.inputs), _names(definition.outputs)

    def restore_node(self, config, display_name: str, connections=()) -> None:
        """Put a node (and edges) back the way a fresh create builds it.

        Used by undo/redo: the graph item needs its real type, category and
        port signals, and the session a copy of the full config.
        """
        x, y = config.position
        node_item = self._graph_view.add_node(config.id, display_name, x, y)
        category = node_category_for_type(config.node_type)
        node_item._category = category
        node_item._header_color = node_item.CATEGORY_COLORS.get(
            category, node_item.CATEGORY_COLORS["default"]
        )
        node_item._actual_node_type = config.node_type
        node_item._definition_id = None
        self.setup_node_ports(node_item, config.node_type)
        self._graph_view._connect_port_signals(node_item)

        session = self._session
        if session:
            session.add_node(copy.deepcopy(config))
        for conn in connections:
            try:
                self._graph_view.add_connection(
                    conn.id, conn.from_node, conn.from_output, conn.to_node, conn.to_input
                )
            except ValueError:
                continue  # the other end is gone too; its own undo restores it
            if session:
                session.add_connection(copy.deepcopy(conn))
        self.refresh_node_subtitles(config.id)
        self.flow_functions_changed.emit()

    # --- Node graph event handlers ---

    def _on_node_created(self, node_type: str, x: float, y: float) -> None:
        """Handle node creation from graph view."""
        from glider.core.experiment_session import NodeConfig

        display_name = node_type
        actual_node_type = node_type
        definition_id = None
        initial_state = {}

        session = self._session

        if node_type.startswith("FunctionCall:"):
            start_node_id = node_type.split(":", 1)[1]
            actual_node_type = "FunctionCall"
            if session:
                start_node = session.get_node(start_node_id)
                if start_node and start_node.state:
                    display_name = start_node.state.get("function_name", "Function")
                else:
                    display_name = "Function"
                initial_state["function_start_id"] = start_node_id
                initial_state["function_name"] = display_name
        elif node_type.startswith("ZoneInput:"):
            zone_id = node_type.split(":", 1)[1]
            actual_node_type = "ZoneInput"
            if self._zone_config:
                for zone in self._zone_config.zones:
                    if zone.id == zone_id:
                        display_name = f"Zone: {zone.name}"
                        initial_state["zone_id"] = zone_id
                        initial_state["zone_name"] = zone.name
                        break
                else:
                    display_name = "Zone Input"
                    initial_state["zone_id"] = zone_id
            else:
                display_name = "Zone Input"
                initial_state["zone_id"] = zone_id

        node_id = f"{actual_node_type.lower()}_{uuid.uuid4().hex[:8]}"

        category = node_category_for_type(actual_node_type)

        node_item = self._graph_view.add_node(node_id, display_name, x, y)
        node_item._category = category
        node_item._header_color = node_item.CATEGORY_COLORS.get(
            category, node_item.CATEGORY_COLORS["default"]
        )
        node_item._actual_node_type = actual_node_type
        node_item._definition_id = definition_id

        self.setup_node_ports(node_item, actual_node_type)

        self._graph_view._connect_port_signals(node_item)

        node_config = NodeConfig(
            id=node_id,
            node_type=actual_node_type,
            position=(x, y),
            state=initial_state,
            device_id=None,
            visible_in_runner=category == "interface",
        )
        if session:
            session.add_node(node_config)
        self.refresh_node_subtitles(node_id)

        command = CreateNodeCommand(self, node_config, display_name)
        self._undo_stack.push(command)
        self.undo_redo_changed.emit()

        self.status_message.emit(f"Created node: {display_name}", 2000)

    def _on_node_deleted(self, node_id: str) -> None:
        """Handle node deletion from graph view."""
        session = self._session
        node_config = session.get_node(node_id) if session else None
        connections = []
        if session:
            # remove_node cascades these away; the undo command restores them.
            connections = [
                c for c in session.flow.connections if node_id in (c.from_node, c.to_node)
            ]
            session.remove_node(node_id)

        node_item = self._graph_view.nodes.get(node_id)
        if node_config is not None and node_item is not None:
            node_config = copy.deepcopy(node_config)
            node_config.position = (node_item.pos().x(), node_item.pos().y())
            command = DeleteNodeCommand(self, node_config, node_item.node_type, connections)
            self._undo_stack.push(command)
            self.undo_redo_changed.emit()
        if node_id == self._shown_node_id:
            self.clear_properties_panel()

        self.status_message.emit(f"Deleted node: {node_id}", 2000)

    def _on_node_selected(self, node_id: str) -> None:
        """Handle node selection from graph view."""
        self._update_properties_panel(node_id)
        self.status_message.emit(f"Selected: {node_id}", 1000)

    def _on_node_moved(self, node_id: str, x: float, y: float) -> None:
        """Handle node movement from graph view."""
        session = self._session
        if session:
            session.update_node_position(node_id, x, y)

    def _on_connection_created(
        self, from_node: str, from_port: int, to_node: str, to_port: int, conn_type: str = "data"
    ) -> None:
        """Handle connection creation from graph view."""
        from glider.core.experiment_session import ConnectionConfig

        connection_id = f"conn_{uuid.uuid4().hex[:8]}"

        self._graph_view.add_connection(connection_id, from_node, from_port, to_node, to_port)

        session = self._session
        if session:
            conn_config = ConnectionConfig(
                id=connection_id,
                from_node=from_node,
                from_output=from_port,
                to_node=to_node,
                to_input=to_port,
                connection_type=conn_type,
            )
            session.add_connection(conn_config)
            logger.info(
                f"Saved connection: {from_node}:{from_port} -> {to_node}:{to_port} (type: {conn_type})"
            )

        command = CreateConnectionCommand(
            self, connection_id, from_node, from_port, to_node, to_port, conn_type
        )
        self._undo_stack.push(command)
        self.undo_redo_changed.emit()

        self.status_message.emit(f"Connected: {from_node} -> {to_node}", 2000)

        self.flow_functions_changed.emit()

    def _on_connection_deleted(self, connection_id: str) -> None:
        """Handle connection deletion from graph view."""
        conn_data = {"id": connection_id}

        session = self._session
        if session:
            conn_config = session.get_connection(connection_id)
            if conn_config:
                conn_data["from_node"] = conn_config.from_node
                conn_data["from_port"] = conn_config.from_output
                conn_data["to_node"] = conn_config.to_node
                conn_data["to_port"] = conn_config.to_input
                conn_data["conn_type"] = conn_config.connection_type

            session.remove_connection(connection_id)

        command = DeleteConnectionCommand(self, connection_id, conn_data)
        self._undo_stack.push(command)
        self.undo_redo_changed.emit()

        self.status_message.emit(f"Deleted connection: {connection_id}", 2000)

        self.flow_functions_changed.emit()

    @staticmethod
    def _add_section_header(layout: QFormLayout, text: str) -> None:
        """Add an uppercase section header label spanning the full row."""
        header = QLabel(text)
        header.setProperty("class", "props-section-header")
        layout.addRow(header)

    @staticmethod
    def _add_divider(layout: QFormLayout) -> None:
        """Add a horizontal divider line spanning the full row."""
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setProperty("class", "props-divider")
        layout.addRow(line)

    def _update_properties_panel(self, node_id: str) -> None:
        """Update the properties panel for the selected node."""
        if self._properties_dock is None:
            return

        node_item = self._graph_view.nodes.get(node_id)
        if node_item is None:
            return

        session = self._session
        node_config = None
        if session:
            node_config = session.get_node(node_id)

        props_widget = QWidget()
        props_layout = QFormLayout(props_widget)
        props_layout.setContentsMargins(12, 12, 12, 12)
        props_layout.setVerticalSpacing(6)

        # -- Node Info section --
        self._add_section_header(props_layout, "NODE INFO")
        props_layout.addRow("ID:", QLabel(node_id))
        props_layout.addRow("Type:", QLabel(node_item.node_type))

        if hasattr(node_item, "_actual_node_type") and node_item._actual_node_type:
            node_type = node_item._actual_node_type.replace(" ", "")
        else:
            node_type = node_item.node_type.replace(" ", "")

        self._add_divider(props_layout)

        # Add device selector for I/O nodes
        # A node gets a device selector if core knows it needs one, or if its
        # class says so. The list is the built-ins that predate the flag;
        # anything else -- including every plugin node -- declares
        # REQUIRES_DEVICE and is offered the same selector.
        if self._takes_device(node_type):
            self._add_section_header(props_layout, "DEVICE")
            device_combo = QComboBox()
            device_combo.addItem("-- Select Device --", None)
            current_device_id = node_config.device_id if node_config else None
            current_index = 0

            for i, (dev_id, device) in enumerate(self._hardware_manager.devices.items()):
                device_name = getattr(device, "name", dev_id)
                device_type = getattr(device, "device_type", "")
                device_combo.addItem(f"{device_name} ({device_type})", dev_id)
                if dev_id == current_device_id:
                    current_index = i + 1

            device_combo.setCurrentIndex(current_index)
            device_combo.currentIndexChanged.connect(
                lambda idx, nid=node_id, combo=device_combo: self._on_node_device_changed(
                    nid, combo.currentData()
                )
            )
            props_layout.addRow("Device:", device_combo)

            if node_type == "DeviceAction":
                self._add_section_header(props_layout, "ACTION")
                action_combo = QComboBox()
                action_combo.setEditable(True)
                # Offer the bound device's available actions, if any.
                bound_id = node_config.device_id if node_config else None
                if bound_id:
                    dev = self._hardware_manager.get_device(bound_id)
                    if dev is not None and hasattr(dev, "actions"):
                        try:
                            action_combo.addItems(list(dev.actions.keys()))
                        except Exception:
                            logger.debug(
                                "Could not list actions for device %s", bound_id, exc_info=True
                            )
                saved_action = ""
                if node_config and node_config.state:
                    saved_action = node_config.state.get("action_name", "")
                if saved_action:
                    action_combo.setCurrentText(saved_action)
                else:
                    # addItems selected the device's first action, which the
                    # node does not have: it runs "No action specified". Show
                    # the empty action the node actually holds.
                    action_combo.setCurrentIndex(-1)
                action_combo.currentTextChanged.connect(
                    lambda txt, nid=node_id: self._on_node_property_changed(nid, "action_name", txt)
                )
                props_layout.addRow("Action:", action_combo)

                args_edit = QLineEdit()
                args_edit.setPlaceholderText("constant args, e.g. on  or  20,10")
                saved_args = ""
                if node_config and node_config.state:
                    saved_args = node_config.state.get("arguments", "")
                args_edit.setText(saved_args)
                args_edit.textChanged.connect(
                    lambda txt, nid=node_id: self._on_node_property_changed(nid, "arguments", txt)
                )
                props_layout.addRow("Arguments:", args_edit)

                note = QLabel(
                    "Args are split on commas and passed to the action (numbers "
                    "auto-detected). Used when no data inputs are wired — e.g. a "
                    "BLE 'write' with 'on' / 'off' / '20,10'."
                )
                note.setProperty("textRole", "muted")
                note.setWordWrap(True)
                props_layout.addRow(note)

        elif node_type == "ZoneInput":
            self._add_section_header(props_layout, "ZONE")
            saved_state = (node_config.state if node_config else None) or {}
            animal_combo = QComboBox()
            animal_combo.setEditable(True)
            animal_combo.addItem("Any")
            animal_combo.addItems(self._known_animals())
            animal_combo.setCurrentText(saved_state.get("animal") or "Any")
            animal_combo.currentTextChanged.connect(
                lambda txt, nid=node_id: self._on_node_property_changed(
                    nid, "animal", "" if txt.strip() in ("", "Any") else txt.strip()
                )
            )
            props_layout.addRow("Animal:", animal_combo)
            note = QLabel(
                "Pick a named animal to react only to it "
                "(set names in Camera settings \u2192 Identity)."
            )
            note.setProperty("textRole", "muted")
            note.setWordWrap(True)
            props_layout.addRow(note)

        elif node_type == "BehaviorInput":
            self._add_section_header(props_layout, "BEHAVIOR")
            saved_state = (node_config.state if node_config else None) or {}

            # Editable so a graph can be authored before any model is loaded,
            # but populated from the loaded model's vocabulary when there is
            # one -- a mistyped label silently never fires, which is the worst
            # failure mode available to a closed-loop stimulus.
            behavior_combo = QComboBox()
            behavior_combo.setEditable(True)
            known = self._known_behaviors()
            if known:
                behavior_combo.addItems(known)
            behavior_combo.lineEdit().setPlaceholderText(
                "behavior label" if known else "start live behavior to list the model's labels"
            )
            saved_behavior = saved_state.get("target_behavior", "")
            behavior_combo.setCurrentText(saved_behavior)
            behavior_combo.currentTextChanged.connect(
                lambda txt, nid=node_id: self._on_node_property_changed(
                    nid, "target_behavior", txt.strip()
                )
            )
            props_layout.addRow("Behavior:", behavior_combo)

            animal_combo = QComboBox()
            animal_combo.setEditable(True)
            animal_combo.addItem("Any")
            animal_combo.addItems(self._known_animals())
            animal_combo.setCurrentText(saved_state.get("animal") or "Any")
            animal_combo.currentTextChanged.connect(
                lambda txt, nid=node_id: self._on_node_property_changed(
                    nid, "animal", "" if txt.strip() in ("", "Any") else txt.strip()
                )
            )
            props_layout.addRow("Animal:", animal_combo)
            if not saved_state.get("animal") and self._identity_on():
                id_note = QLabel("With identity on, pick an animal \u2014 Any receives nothing.")
                id_note.setProperty("textRole", "muted")
                id_note.setWordWrap(True)
                props_layout.addRow(id_note)

            frames_spin = QSpinBox()
            frames_spin.setRange(1, 300)
            frames_spin.setSuffix(" frames")
            frames_spin.setValue(int(saved_state.get("min_frames", 5)))
            frames_spin.setToolTip(
                "Consecutive frames carrying the behavior before it counts as "
                "entered, and the same number without it before it counts as left."
            )
            frames_spin.valueChanged.connect(
                lambda val, nid=node_id: self._on_node_property_changed(nid, "min_frames", val)
            )
            props_layout.addRow("Confirm over:", frames_spin)

            note = QLabel(
                "Per-frame classification is noisy, so a single stray frame must "
                "not fire hardware. The confirmation delays the trigger: at 30 fps, "
                "5 frames is about 167 ms on top of inference."
            )
            note.setProperty("textRole", "muted")
            note.setWordWrap(True)
            props_layout.addRow(note)

        elif node_type == "Delay":
            self._add_section_header(props_layout, "CONFIGURATION")

            saved_duration = 1.0
            saved_unit = "seconds"
            if node_config and node_config.state:
                saved_duration = float(node_config.state.get("duration", 1.0))
                saved_unit = node_config.state.get("unit", "seconds")

            duration_spin = QDoubleSpinBox()
            duration_spin.setDecimals(3)
            duration_spin.setRange(0.0, 3_600_000.0)
            duration_spin.setValue(saved_duration)
            duration_spin.valueChanged.connect(
                lambda val, nid=node_id: self._on_node_property_changed(nid, "duration", val)
            )

            unit_combo = QComboBox()
            unit_combo.addItem("sec", "seconds")
            unit_combo.addItem("ms", "milliseconds")
            unit_combo.setCurrentIndex(0 if saved_unit == "seconds" else 1)
            unit_combo.currentIndexChanged.connect(
                lambda _idx, nid=node_id, c=unit_combo: self._on_node_property_changed(
                    nid, "unit", c.currentData()
                )
            )

            props_layout.addRow("Duration:", duration_spin)
            props_layout.addRow("Unit:", unit_combo)

        elif node_type == "Timer":
            self._add_section_header(props_layout, "CONFIGURATION")

            saved_interval = 1.0
            saved_unit = "seconds"
            if node_config and node_config.state:
                saved_interval = float(node_config.state.get("interval", 1.0))
                saved_unit = node_config.state.get("unit", "seconds")

            interval_spin = QDoubleSpinBox()
            interval_spin.setDecimals(3)
            interval_spin.setRange(0.0, 3_600_000.0)
            interval_spin.setValue(saved_interval)
            interval_spin.valueChanged.connect(
                lambda val, nid=node_id: self._on_node_property_changed(nid, "interval", val)
            )

            unit_combo = QComboBox()
            unit_combo.addItem("sec", "seconds")
            unit_combo.addItem("ms", "milliseconds")
            unit_combo.setCurrentIndex(0 if saved_unit == "seconds" else 1)
            unit_combo.currentIndexChanged.connect(
                lambda _idx, nid=node_id, c=unit_combo: self._on_node_property_changed(
                    nid, "unit", c.currentData()
                )
            )

            props_layout.addRow("Interval:", interval_spin)
            props_layout.addRow("Unit:", unit_combo)

        elif node_type == "StartExperiment":
            self._add_section_header(props_layout, "BOX")
            box_edit = QLineEdit()
            box_edit.setPlaceholderText("Optional, e.g. Box 1")
            box_edit.setText(str((node_config.state or {}).get("box", "")) if node_config else "")
            box_edit.setToolTip(
                "Name the box (rig) this Start runs. With several named Starts, "
                "each End finishes only its own box, and the run ends when every "
                "box has finished."
            )
            box_edit.textChanged.connect(
                lambda text, nid=node_id: self._on_node_property_changed(nid, "box", text.strip())
            )
            props_layout.addRow("Box name:", box_edit)

            state = (node_config.state or {}) if node_config else {}
            camera_combo = QComboBox()
            camera_combo.setToolTip(
                "The camera that films this box. Its video is saved in the box's "
                "folder and stops when the box reaches its End."
            )
            for label, value in self._box_camera_choices(state.get("camera", "")):
                camera_combo.addItem(label, value)
            camera_combo.setCurrentIndex(max(0, camera_combo.findData(state.get("camera", ""))))
            camera_combo.currentIndexChanged.connect(
                lambda _i, c=camera_combo, nid=node_id: self._on_node_property_changed(
                    nid, "camera", c.currentData()
                )
            )
            props_layout.addRow("Camera:", camera_combo)

            subject_combo = QComboBox()
            subject_combo.setToolTip(
                "The animal in this box. It goes in the box's data and event "
                "file headers and its box.json."
            )
            for label, value in self._box_subject_choices(state.get("subject", "")):
                subject_combo.addItem(label, value)
            subject_combo.setCurrentIndex(max(0, subject_combo.findData(state.get("subject", ""))))
            subject_combo.currentIndexChanged.connect(
                lambda _i, c=subject_combo, nid=node_id: self._on_node_property_changed(
                    nid, "subject", c.currentData()
                )
            )
            props_layout.addRow("Subject:", subject_combo)

            info_label = QLabel(
                "Leave empty for one box. To run several boxes at once, add a Start "
                "for each box and name each one. Each box records its own session "
                "(video, data, events) into a folder named for it, and nodes light "
                "up in their box's colour."
            )
            info_label.setWordWrap(True)
            info_label.setProperty("textRole", "muted")
            props_layout.addRow(info_label)

        elif node_type == "StartFunction":
            self._add_section_header(props_layout, "FUNCTION")
            name_edit = QLineEdit()
            name_edit.setPlaceholderText("Enter function name")
            saved_name = "MyFunction"
            if node_config and node_config.state:
                saved_name = node_config.state.get("function_name", "MyFunction")
            name_edit.setText(saved_name)
            name_edit.textChanged.connect(
                lambda text, nid=node_id: self._on_node_property_changed(nid, "function_name", text)
            )
            props_layout.addRow("Function Name:", name_edit)

            info_label = QLabel("Connect to EndFunction to define a reusable function.")
            info_label.setWordWrap(True)
            info_label.setProperty("textRole", "muted")
            props_layout.addRow(info_label)

        # Value control for Output node
        if node_type == "Output":
            self._add_divider(props_layout)
            self._add_section_header(props_layout, "VALUE")
            bound_device_type = None
            if node_config and node_config.device_id:
                bound_device = self._hardware_manager.get_device(node_config.device_id)
                if bound_device:
                    bound_device_type = getattr(bound_device, "device_type", None)

            if bound_device_type == "PWMOutput":
                pwm_spin = QSpinBox()
                # Range from the bound device's declared spec, not a hardcoded
                # 0-255, so a higher-resolution PWM board (12-bit -> 0-4095) is
                # authorable and the editor matches what the node will write.
                spec = bound_device.value_spec("set")
                lo, hi = (spec.min, spec.max) if spec is not None else (0, 255)
                pwm_spin.setRange(lo, hi)
                if spec is not None:
                    pwm_spin.setSingleStep(max(1, spec.step))
                # With nothing saved the node writes its own default (1), not 0.
                saved_value = 1
                if node_config and node_config.state:
                    saved_value = node_config.state.get("value", 1)
                pwm_spin.setValue(int(saved_value))
                pwm_spin.valueChanged.connect(
                    lambda val, nid=node_id: self._on_node_property_changed(nid, "value", val)
                )
                props_layout.addRow(f"PWM Value ({lo}-{hi}):", pwm_spin)
            else:
                from PySide6.QtWidgets import QRadioButton

                value_layout = QHBoxLayout()
                high_radio = QRadioButton("HIGH")
                low_radio = QRadioButton("LOW")

                saved_value = 1
                if node_config and node_config.state:
                    saved_value = node_config.state.get("value", 1)

                if saved_value:
                    high_radio.setChecked(True)
                else:
                    low_radio.setChecked(True)

                value_layout.addWidget(high_radio)
                value_layout.addWidget(low_radio)
                high_radio.toggled.connect(
                    lambda checked, nid=node_id: self._on_node_property_changed(
                        nid, "value", 1 if checked else 0
                    )
                )
                value_widget = QWidget()
                value_widget.setLayout(value_layout)
                props_layout.addRow("Value:", value_widget)

        elif node_type == "MotorGovernor":
            self._add_section_header(props_layout, "ACTION")
            action_combo = QComboBox()
            action_combo.addItem("Move Up", "up")
            action_combo.addItem("Move Down", "down")
            action_combo.addItem("Stop", "stop")

            saved_action = "stop"
            if node_config and node_config.state:
                saved_action = node_config.state.get("action", "stop")

            action_map = {"up": 0, "down": 1, "stop": 2}
            action_combo.setCurrentIndex(action_map.get(saved_action, 2))

            action_combo.currentIndexChanged.connect(
                lambda idx, nid=node_id, combo=action_combo: self._on_node_property_changed(
                    nid, "action", combo.currentData()
                )
            )
            props_layout.addRow("Action:", action_combo)

        elif node_type == "Loop":
            self._add_section_header(props_layout, "LOOP SETTINGS")
            count_spin = QSpinBox()
            count_spin.setRange(0, 10000)
            count_spin.setSpecialValueText("Infinite")
            saved_count = 0
            if node_config and node_config.state:
                saved_count = node_config.state.get("count", 0)
            count_spin.setValue(saved_count)
            count_spin.valueChanged.connect(
                lambda val, nid=node_id: self._on_node_property_changed(nid, "count", val)
            )
            props_layout.addRow("Iterations:", count_spin)

            delay_spin = QDoubleSpinBox()
            delay_spin.setRange(0.0, 3600.0)
            delay_spin.setDecimals(2)
            delay_spin.setSingleStep(0.1)
            saved_delay = 1.0
            if node_config and node_config.state:
                saved_delay = node_config.state.get("delay", 1.0)
            delay_spin.setValue(saved_delay)
            delay_spin.setSuffix(" sec")
            delay_spin.valueChanged.connect(
                lambda val, nid=node_id: self._on_node_property_changed(nid, "delay", val)
            )
            props_layout.addRow("Delay:", delay_spin)

            # When set, running the enclosing function from a Runner/dashboard
            # button prompts the operator for the iteration count (one-shot);
            # find_run_param picks this Loop up via the prompt_count flag.
            prompt_check = QCheckBox("Prompt for iterations when run")
            saved_prompt = False
            if node_config and node_config.state:
                saved_prompt = node_config.state.get("prompt_count", False)
            prompt_check.setChecked(saved_prompt)
            prompt_check.toggled.connect(
                lambda checked, nid=node_id: self._on_node_property_changed(
                    nid, "prompt_count", checked
                )
            )
            props_layout.addRow(prompt_check)

        if node_type == "WaitForInput":
            bound = None
            if node_config and node_config.device_id:
                bound = self._hardware_manager.get_device(node_config.device_id)
            behaviors = list(getattr(bound, "input_behaviors", []) or [])

            if behaviors:
                self._add_divider(props_layout)
                self._add_section_header(props_layout, "INPUT BEHAVIOR")
                beh_combo = QComboBox()
                for b in behaviors:
                    beh_combo.addItem(b.label, b.key)
                saved_key = (node_config.state or {}).get("input_behavior", behaviors[0].key)
                idx = beh_combo.findData(saved_key)
                beh_combo.setCurrentIndex(idx if idx >= 0 else 0)
                beh_combo.currentIndexChanged.connect(
                    lambda _i, nid=node_id, c=beh_combo: (
                        self._on_node_property_changed(nid, "input_behavior", c.currentData()),
                        self._update_properties_panel(nid),
                    )
                )
                props_layout.addRow("Behavior:", beh_combo)

                behavior = next(
                    (b for b in behaviors if b.key == beh_combo.currentData()), behaviors[0]
                )
                from glider.gui.widgets.schema_form import build_schema_widgets

                saved_vals = (
                    (node_config.state or {}).get("behavior_settings", {}).get(behavior.key, {})
                )
                out: dict = {}
                build_schema_widgets(
                    props_layout,
                    behavior.settings,
                    out,
                    values=saved_vals,
                    devices=self._hardware_manager.devices,
                )
                for fkey, (widget, ftype) in out.items():
                    self._connect_behavior_widget(node_id, behavior.key, fkey, widget, ftype)

                timeout_spin = QDoubleSpinBox()
                timeout_spin.setRange(0.0, 3600.0)
                timeout_spin.setDecimals(1)
                timeout_spin.setSpecialValueText("No timeout")
                timeout_spin.setValue((node_config.state or {}).get("timeout", 0.0))
                timeout_spin.setSuffix(" sec")
                timeout_spin.valueChanged.connect(
                    lambda val, nid=node_id: self._on_node_property_changed(nid, "timeout", val)
                )
                props_layout.addRow("Timeout:", timeout_spin)
            else:
                self._add_divider(props_layout)
                self._add_section_header(props_layout, "INPUT SETTINGS")
                mode_combo = QComboBox()
                mode_combo.addItem("Digital (Rising Edge)", "digital")
                mode_combo.addItem("Analog (Threshold)", "analog")
                mode_combo.addItem("Revolution (Turns)", "revolution")
                mode_combo.addItem("Move Counts", "counts")

                saved_mode = "digital"
                if node_config and node_config.state:
                    saved_mode = node_config.state.get("threshold_mode", "digital")

                mode_idx = mode_combo.findData(saved_mode)
                mode_combo.setCurrentIndex(mode_idx if mode_idx >= 0 else 0)
                mode_combo.currentIndexChanged.connect(
                    lambda idx, nid=node_id, combo=mode_combo: self._on_node_property_changed(
                        nid, "threshold_mode", combo.currentData()
                    )
                )
                props_layout.addRow("Mode:", mode_combo)

                threshold_spin = QSpinBox()
                threshold_spin.setRange(0, 65535)
                saved_threshold = 512
                if node_config and node_config.state:
                    saved_threshold = node_config.state.get("threshold", 512)
                threshold_spin.setValue(saved_threshold)
                threshold_spin.valueChanged.connect(
                    lambda val, nid=node_id: self._on_node_property_changed(nid, "threshold", val)
                )
                props_layout.addRow("Threshold:", threshold_spin)

                direction_combo = QComboBox()
                direction_combo.addItem("Above Threshold", "above")
                direction_combo.addItem("Below Threshold", "below")

                saved_direction = "above"
                if node_config and node_config.state:
                    saved_direction = node_config.state.get("threshold_direction", "above")

                direction_combo.setCurrentIndex(0 if saved_direction == "above" else 1)
                direction_combo.currentIndexChanged.connect(
                    lambda idx, nid=node_id, combo=direction_combo: self._on_node_property_changed(
                        nid, "threshold_direction", combo.currentData()
                    )
                )
                props_layout.addRow("Direction:", direction_combo)

                # Revolution mode: how many full turns to wait for. Applies only
                # when Mode is "Revolution (Turns)"; ignored otherwise.
                turns_spin = QSpinBox()
                turns_spin.setRange(1, 100000)
                saved_turns = 1
                if node_config and node_config.state:
                    saved_turns = node_config.state.get("turns_target", 1)
                turns_spin.setValue(saved_turns)
                turns_spin.valueChanged.connect(
                    lambda val, nid=node_id: self._on_node_property_changed(
                        nid, "turns_target", val
                    )
                )
                props_layout.addRow("Turns:", turns_spin)

                # Move Counts mode: signed displacement to travel from the start
                # before stopping. Applies only when Mode is "Move Counts".
                counts_target_spin = QSpinBox()
                counts_target_spin.setRange(1, 10_000_000)
                saved_counts_target = 400
                if node_config and node_config.state:
                    saved_counts_target = node_config.state.get("counts_target", 400)
                counts_target_spin.setValue(saved_counts_target)
                counts_target_spin.valueChanged.connect(
                    lambda val, nid=node_id: self._on_node_property_changed(
                        nid, "counts_target", val
                    )
                )
                props_layout.addRow("Move counts:", counts_target_spin)

                # Revolution mode: sensor full-scale range (e.g. 4096 for the
                # 12-bit AS5600 raw angle). A reading jump larger than half this
                # is treated as one wrap-around / completed turn.
                counts_spin = QSpinBox()
                counts_spin.setRange(2, 65535)
                saved_counts = 4096
                if node_config and node_config.state:
                    saved_counts = node_config.state.get("counts_per_turn", 4096)
                counts_spin.setValue(saved_counts)
                counts_spin.valueChanged.connect(
                    lambda val, nid=node_id: self._on_node_property_changed(
                        nid, "counts_per_turn", val
                    )
                )
                props_layout.addRow("Counts/Turn:", counts_spin)

                # Revolution mode "ramp down to landing": as the angle nears the
                # wrap, ease a motor's PWM from drive speed down to a creep so it
                # coasts almost nothing and lands on ~0. Applies only in revolution
                # mode with a ramp device selected.
                ramp_check = QCheckBox("Ramp down to landing (revolution)")
                saved_ramp = False
                if node_config and node_config.state:
                    saved_ramp = node_config.state.get("ramp_down", False)
                ramp_check.setChecked(saved_ramp)
                ramp_check.toggled.connect(
                    lambda checked, nid=node_id: self._on_node_property_changed(
                        nid, "ramp_down", checked
                    )
                )
                props_layout.addRow(ramp_check)

                ramp_device_combo = QComboBox()
                ramp_device_combo.addItem("-- Ramp Device (PWM) --", None)
                saved_ramp_device = None
                if node_config and node_config.state:
                    saved_ramp_device = node_config.state.get("ramp_device_id")
                ramp_current_index = 0
                ramp_idx = 1
                for dev_id, device in self._hardware_manager.devices.items():
                    if getattr(device, "device_type", "") != "PWMOutput":
                        continue
                    device_name = getattr(device, "name", dev_id)
                    ramp_device_combo.addItem(f"{device_name} (PWMOutput)", dev_id)
                    if dev_id == saved_ramp_device:
                        ramp_current_index = ramp_idx
                    ramp_idx += 1
                ramp_device_combo.setCurrentIndex(ramp_current_index)
                ramp_device_combo.currentIndexChanged.connect(
                    lambda idx, nid=node_id, combo=ramp_device_combo: (
                        self._on_node_property_changed(nid, "ramp_device_id", combo.currentData())
                    )
                )
                props_layout.addRow("Ramp Device:", ramp_device_combo)

                drive_pwm_spin = QSpinBox()
                drive_pwm_spin.setRange(0, 255)
                saved_drive_pwm = 100
                if node_config and node_config.state:
                    saved_drive_pwm = node_config.state.get("drive_pwm", 100)
                drive_pwm_spin.setValue(saved_drive_pwm)
                drive_pwm_spin.valueChanged.connect(
                    lambda val, nid=node_id: self._on_node_property_changed(nid, "drive_pwm", val)
                )
                props_layout.addRow("Drive PWM:", drive_pwm_spin)

                creep_pwm_spin = QSpinBox()
                creep_pwm_spin.setRange(0, 255)
                saved_creep_pwm = 30
                if node_config and node_config.state:
                    saved_creep_pwm = node_config.state.get("creep_pwm", 30)
                creep_pwm_spin.setValue(saved_creep_pwm)
                creep_pwm_spin.valueChanged.connect(
                    lambda val, nid=node_id: self._on_node_property_changed(nid, "creep_pwm", val)
                )
                props_layout.addRow("Creep PWM:", creep_pwm_spin)

                ramp_zone_spin = QSpinBox()
                ramp_zone_spin.setRange(1, 65535)
                saved_ramp_zone = 512
                if node_config and node_config.state:
                    saved_ramp_zone = node_config.state.get("ramp_zone", 512)
                ramp_zone_spin.setValue(saved_ramp_zone)
                ramp_zone_spin.valueChanged.connect(
                    lambda val, nid=node_id: self._on_node_property_changed(nid, "ramp_zone", val)
                )
                props_layout.addRow("Ramp Zone (counts):", ramp_zone_spin)

                # Landing tolerance: stop the moment the angle is within this many
                # counts of 0 (either side of the wrap), instead of needing a clean
                # 4095->0 jump. 0 disables it (pure wrap detection). Keeps the motor
                # moving at landing, avoiding a low-PWM stall short of the target.
                land_tol_spin = QSpinBox()
                land_tol_spin.setRange(0, 65535)
                saved_land_tol = 0
                if node_config and node_config.state:
                    saved_land_tol = node_config.state.get("land_tolerance", 0)
                land_tol_spin.setValue(saved_land_tol)
                land_tol_spin.setSpecialValueText("Off (exact wrap)")
                land_tol_spin.valueChanged.connect(
                    lambda val, nid=node_id: self._on_node_property_changed(
                        nid, "land_tolerance", val
                    )
                )
                props_layout.addRow("Landing tolerance:", land_tol_spin)

                timeout_spin = QDoubleSpinBox()
                timeout_spin.setRange(0.0, 3600.0)
                timeout_spin.setDecimals(1)
                timeout_spin.setSpecialValueText("No timeout")
                saved_timeout = 0.0
                if node_config and node_config.state:
                    saved_timeout = node_config.state.get("timeout", 0.0)
                timeout_spin.setValue(saved_timeout)
                timeout_spin.setSuffix(" sec")
                timeout_spin.valueChanged.connect(
                    lambda val, nid=node_id: self._on_node_property_changed(nid, "timeout", val)
                )
                props_layout.addRow("Timeout:", timeout_spin)

                info_label = QLabel(
                    "Digital mode: waits for rising edge (LOW \u2192 HIGH)\n"
                    "Analog mode: waits for value to cross threshold\n"
                    "Revolution mode: counts full turns of a wrap-around "
                    "sensor (e.g. AS5600)\n"
                    "Move Counts: travels 'Move counts' of displacement from the "
                    "start, then stops (bidirectional)\n"
                    "Ramp down: eases the ramp device's PWM to a creep near the "
                    "target so the motor lands on it"
                )
                info_label.setWordWrap(True)
                info_label.setProperty("textRole", "muted")
                props_layout.addRow(info_label)

        elif node_type == "DigitalRead":
            self._add_section_header(props_layout, "DIGITAL SETTINGS")
            # DigitalReadNode has full continuous-polling support in its start()/
            # _poll_loop() methods, but before this UI was added there was no way
            # to toggle it from the node editor — _continuous stayed False forever.
            continuous_check = QCheckBox("Enable continuous reading")
            saved_continuous = False
            if node_config and node_config.state:
                saved_continuous = node_config.state.get("continuous", False)
            continuous_check.setChecked(saved_continuous)
            continuous_check.toggled.connect(
                lambda checked, nid=node_id: self._on_node_property_changed(
                    nid, "continuous", checked
                )
            )
            props_layout.addRow(continuous_check)

            poll_spin = QDoubleSpinBox()
            poll_spin.setRange(0.01, 10.0)
            poll_spin.setDecimals(2)
            poll_spin.setSingleStep(0.05)
            saved_poll = 0.1
            if node_config and node_config.state:
                saved_poll = node_config.state.get("poll_interval", 0.1)
            poll_spin.setValue(saved_poll)
            poll_spin.setSuffix(" sec")
            poll_spin.valueChanged.connect(
                lambda val, nid=node_id: self._on_node_property_changed(nid, "poll_interval", val)
            )
            props_layout.addRow("Poll Interval:", poll_spin)

            info_label = QLabel(
                "Continuous mode: automatically polls the digital input at the poll\n"
                "interval. The 'value' output updates on every poll and the 'exec'\n"
                "output fires downstream nodes after each read."
            )
            info_label.setWordWrap(True)
            info_label.setProperty("textRole", "muted")
            props_layout.addRow(info_label)

        elif node_type == "AnalogRead":
            self._add_section_header(props_layout, "ANALOG SETTINGS")
            continuous_check = QCheckBox("Enable continuous reading")
            saved_continuous = False
            if node_config and node_config.state:
                saved_continuous = node_config.state.get("continuous", False)
            continuous_check.setChecked(saved_continuous)
            continuous_check.toggled.connect(
                lambda checked, nid=node_id: self._on_node_property_changed(
                    nid, "continuous", checked
                )
            )
            props_layout.addRow(continuous_check)

            poll_spin = QDoubleSpinBox()
            poll_spin.setRange(0.01, 10.0)
            poll_spin.setDecimals(2)
            poll_spin.setSingleStep(0.05)
            saved_poll = 0.05
            if node_config and node_config.state:
                saved_poll = node_config.state.get("poll_interval", 0.05)
            poll_spin.setValue(saved_poll)
            poll_spin.setSuffix(" sec")
            poll_spin.valueChanged.connect(
                lambda val, nid=node_id: self._on_node_property_changed(nid, "poll_interval", val)
            )
            props_layout.addRow("Poll Interval:", poll_spin)

            threshold_check = QCheckBox("Enable threshold checking")
            saved_threshold_enabled = False
            if node_config and node_config.state:
                saved_threshold_enabled = node_config.state.get("threshold_enabled", False)
            threshold_check.setChecked(saved_threshold_enabled)
            threshold_check.toggled.connect(
                lambda checked, nid=node_id: self._on_node_property_changed(
                    nid, "threshold_enabled", checked
                )
            )
            props_layout.addRow(threshold_check)

            threshold_spin = QSpinBox()
            threshold_spin.setRange(0, 1023)
            saved_threshold = 512
            if node_config and node_config.state:
                saved_threshold = node_config.state.get("threshold", 512)
            threshold_spin.setValue(saved_threshold)
            threshold_spin.valueChanged.connect(
                lambda val, nid=node_id: self._on_node_property_changed(nid, "threshold", val)
            )
            props_layout.addRow("Threshold:", threshold_spin)

            visible_check = QCheckBox("Show live value in dashboard")
            saved_visible = False
            if node_config and node_config.state:
                saved_visible = node_config.state.get("visible_in_runner", False)
            visible_check.setChecked(saved_visible)
            visible_check.toggled.connect(
                lambda checked, nid=node_id: self._on_node_property_changed(
                    nid, "visible_in_runner", checked
                )
            )
            props_layout.addRow(visible_check)

            info_label = QLabel(
                "Continuous mode: automatically polls sensor at poll interval.\n"
                "Threshold: output 'threshold_exceeded' will be True when value > threshold.\n"
                "Dashboard: enable to show live analog value in runner view."
            )
            info_label.setWordWrap(True)
            info_label.setProperty("textRole", "muted")
            props_layout.addRow(info_label)

        elif node_type == "AudioPlayback":
            self._add_section_header(props_layout, "AUDIO")
            file_edit = QLineEdit()
            file_edit.setReadOnly(True)
            file_edit.setPlaceholderText("No file selected")
            saved_file = ""
            if node_config and node_config.state:
                saved_file = node_config.state.get("file_path", "")
            file_edit.setText(saved_file)

            browse_btn = QPushButton("Browse...")
            browse_btn.clicked.connect(
                lambda checked, nid=node_id, le=file_edit: self._browse_audio_file(nid, le)
            )

            file_layout = QHBoxLayout()
            file_layout.addWidget(file_edit, 1)
            file_layout.addWidget(browse_btn)
            file_widget = QWidget()
            file_widget.setLayout(file_layout)
            props_layout.addRow("File:", file_widget)

            device_combo = QComboBox()
            device_combo.addItem("System Default", None)
            saved_device_index = None
            if node_config and node_config.state:
                saved_device_index = node_config.state.get("device_index")

            try:
                import sounddevice as sd

                devices = sd.query_devices()
                hostapis = sd.query_hostapis()
                api_names = {i: h["name"] for i, h in enumerate(hostapis)}
                api_priority = {
                    "Windows DirectSound": 0,
                    "Windows WASAPI": 1,
                }
                best = {}
                for i, dev in enumerate(devices):
                    if dev["max_output_channels"] > 0:
                        norm = dev["name"][:28].rstrip()
                        api = api_names.get(dev["hostapi"], "")
                        prio = api_priority.get(api, 2)
                        prev = best.get(norm)
                        if prev is None or prio < prev[0]:
                            best[norm] = (prio, i, dev["name"])

                current_idx = 0
                for _norm, (_prio, i, name) in sorted(best.items(), key=lambda kv: kv[1][1]):
                    device_combo.addItem(name, i)
                    if i == saved_device_index:
                        current_idx = device_combo.count() - 1
                device_combo.setCurrentIndex(current_idx)
            except ImportError:
                device_combo.addItem("(sounddevice not installed)", None)
            except Exception as e:
                logger.warning(f"Could not enumerate audio devices: {e}")

            def on_audio_device_changed(idx, nid=node_id, combo=device_combo):
                dev_idx = combo.currentData()
                dev_name = combo.currentText()
                self._on_node_property_changed(nid, "device_index", dev_idx)
                self._on_node_property_changed(nid, "device_name", dev_name)

            device_combo.currentIndexChanged.connect(on_audio_device_changed)
            props_layout.addRow("Output Device:", device_combo)

            volume_spin = QDoubleSpinBox()
            volume_spin.setRange(0.0, 1.0)
            volume_spin.setDecimals(2)
            volume_spin.setSingleStep(0.05)
            saved_volume = 1.0
            if node_config and node_config.state:
                saved_volume = node_config.state.get("volume", 1.0)
            volume_spin.setValue(saved_volume)
            volume_spin.valueChanged.connect(
                lambda val, nid=node_id: self._on_node_property_changed(nid, "volume", val)
            )
            props_layout.addRow("Volume:", volume_spin)

        elif node_type == "VideoPlayback":
            self._add_section_header(props_layout, "VIDEO")
            file_edit = QLineEdit()
            file_edit.setReadOnly(True)
            file_edit.setPlaceholderText("No file selected")
            saved_file = ""
            if node_config and node_config.state:
                saved_file = node_config.state.get("file_path", "")
            file_edit.setText(saved_file)

            browse_btn = QPushButton("Browse...")
            browse_btn.clicked.connect(
                lambda checked, nid=node_id, le=file_edit: self._browse_video_file(nid, le)
            )

            file_layout = QHBoxLayout()
            file_layout.addWidget(file_edit, 1)
            file_layout.addWidget(browse_btn)
            file_widget = QWidget()
            file_widget.setLayout(file_layout)
            props_layout.addRow("File:", file_widget)

            monitor_combo = QComboBox()
            screens = QApplication.screens()
            saved_monitor = -1
            if node_config and node_config.state:
                saved_monitor = node_config.state.get("monitor_index", -1)
            current_idx = 0
            for i, screen in enumerate(screens):
                geo = screen.geometry()
                label = f"{screen.name()} ({geo.width()}x{geo.height()})"
                monitor_combo.addItem(label, i)
                if i == saved_monitor:
                    current_idx = i
            monitor_combo.setCurrentIndex(current_idx)
            monitor_combo.currentIndexChanged.connect(
                lambda idx, nid=node_id, combo=monitor_combo: self._on_node_property_changed(
                    nid, "monitor_index", combo.currentData()
                )
            )
            props_layout.addRow("Monitor:", monitor_combo)

        else:
            # Anything without a hardcoded branch renders its own declared
            # schema, if it has one. This is the only route a plugin node has
            # to a properties form -- core cannot have a branch for a node type
            # it has never heard of.
            self._render_node_schema(node_id, node_type, node_config, props_layout)

        self._properties_dock.setWidget(props_widget)
        self._shown_node_id = node_id

    def _on_node_device_changed(self, node_id: str, device_id: str) -> None:
        """Handle device selection change for a node."""
        session = self._session
        if session:
            node_config = session.get_node(node_id)
            if node_config:
                node_config.device_id = device_id
                session._mark_dirty()
                logger.info(f"Node {node_id} device changed to: {device_id}")

                # Keep the runtime node in step in BOTH directions. The save
                # path reads the runtime node's binding, so leaving a stale one
                # after the selection is cleared writes the removed device
                # straight back into the file on the next save.
                runtime_node = None
                if hasattr(self._core, "flow_engine") and self._core.flow_engine:
                    runtime_node = self._core.flow_engine.get_node(node_id)
                if runtime_node is not None:
                    if device_id:
                        device = self._hardware_manager.get_device(device_id)
                        if device and hasattr(runtime_node, "bind_device"):
                            runtime_node.bind_device(device)
                            logger.info(f"Bound device '{device_id}' to runtime node {node_id}")
                    elif hasattr(runtime_node, "unbind_device"):
                        runtime_node.unbind_device()
                        logger.info(f"Unbound device from runtime node {node_id}")

                self.refresh_node_subtitles(node_id)
                self._update_properties_panel(node_id)

    def _render_node_schema(self, node_id, node_type, node_config, props_layout) -> None:
        """Render a node class's ``PROPERTIES_SCHEMA`` into the panel.

        Mirrors what device classes already get from ``SETTINGS_SCHEMA``: the
        node declares its fields as data and the panel builds the widgets, so a
        node type core has never heard of can still be configured. Values live
        in the node's state, which is what ``get_state``/``set_state`` persist
        and what the flow engine applies at load.

        Silent when the node declares nothing -- plenty of nodes have no
        properties, and an empty section header would be noise.
        """
        from glider.core.flow_engine import FlowEngine
        from glider.gui.widgets.schema_form import build_schema_widgets, read_schema_widget

        node_class = FlowEngine.get_node_class(node_type)
        # Built-in nodes keep their hand-written panels. The schema fallback is
        # the else of only the *last* if/elif chain above, so rendering a
        # built-in's schema would put a second copy of its fields beside them.
        if node_class is not None and node_class.__module__.startswith("glider.nodes."):
            return
        schema = getattr(node_class, "PROPERTIES_SCHEMA", None) if node_class else None
        if not schema:
            return

        self._add_section_header(props_layout, "PROPERTIES")
        state = (node_config.state if node_config else None) or {}
        widgets: dict[str, tuple] = {}
        build_schema_widgets(props_layout, schema, widgets, values=state)

        for key, (widget, ftype) in widgets.items():
            self._connect_schema_widget(node_id, key, widget, ftype, read_schema_widget)

    def _connect_schema_widget(self, node_id, key, widget, ftype, read) -> None:
        """Persist a schema-rendered widget's value into the node's state.

        Every widget kind exposes a different change signal, so this connects
        whichever one it has rather than asking the schema to declare it.
        """

        def _save(*_args):
            self._on_node_property_changed(node_id, key, read(widget, ftype))

        for signal_name in ("currentIndexChanged", "valueChanged", "textChanged", "toggled"):
            signal = getattr(widget, signal_name, None)
            if signal is not None:
                signal.connect(_save)
                return
        logger.debug("No change signal found for schema widget %r (%s)", key, ftype)

    def _known_animals(self) -> list[str]:
        """Names set in Camera settings -> Identity; empty if unavailable."""
        try:
            return [a["name"] for a in self._core.cv_processor.settings.animals if a.get("name")]
        except Exception:  # noqa: BLE001 - a missing list must not break the panel
            return []

    def _identity_on(self) -> bool:
        try:
            return self._core.cv_processor.settings.identity_mode != "off"
        except Exception:  # noqa: BLE001
            return False

    def _known_behaviors(self) -> list[str]:
        """Labels the currently loaded behavior model can emit, if any.

        Empty before a model is loaded, which is a normal authoring state and
        not an error: the combo stays editable so the graph can still be built.
        """
        core = getattr(self, "_core", None)
        bus = getattr(core, "live_signals", None) if core is not None else None
        try:
            return list(bus.behaviors) if bus is not None else []
        except Exception:  # noqa: BLE001 - a missing vocabulary must not break the panel
            logger.debug("Could not read the behavior vocabulary", exc_info=True)
            return []

    def _on_node_property_changed(self, node_id: str, prop_name: str, value) -> None:
        """Handle property change for a node."""
        session = self._session
        if session:
            session.update_node_state(node_id, {prop_name: value})
            logger.info(f"Node {node_id} property '{prop_name}' changed to: {value}")
            # A box name changes every Start's colour and warning, not just this one's.
            self.refresh_node_subtitles(None if prop_name == "box" else node_id)

            if prop_name == "function_name":
                self.flow_functions_changed.emit()

    def _connect_behavior_widget(self, node_id, behavior_key, field_key, widget, ftype):
        """Wire a schema-form widget to persist into behavior_settings[key][field]."""
        from glider.gui.widgets.schema_form import read_schema_widget

        def _save(*_a):
            session = self._session
            if session is None:
                return
            node_config = session.get_node(node_id)
            if node_config is None:
                return
            new_state = merge_behavior_setting(
                node_config.state or {},
                behavior_key,
                field_key,
                read_schema_widget(widget, ftype),
            )
            session.update_node_state(node_id, new_state)

        for signal_name in ("valueChanged", "toggled", "currentIndexChanged", "textChanged"):
            sig = getattr(widget, signal_name, None)
            if sig is not None:
                sig.connect(_save)
                break
        else:
            logger.warning(
                "No known change signal on behavior widget for %s.%s (%s); "
                "edits to this field will not be saved",
                behavior_key,
                field_key,
                type(widget).__name__,
            )

    def _browse_audio_file(self, node_id: str, line_edit: QLineEdit) -> None:
        """Open a file dialog to select an audio file."""
        file_path, _ = QFileDialog.getOpenFileName(
            None,
            "Select Audio File",
            "",
            "Audio Files (*.wav *.mp3);;WAV Files (*.wav);;MP3 Files (*.mp3);;All Files (*)",
        )
        if file_path:
            line_edit.setText(file_path)
            self._on_node_property_changed(node_id, "file_path", file_path)

    def _browse_video_file(self, node_id: str, line_edit: QLineEdit) -> None:
        """Open a file dialog to select a video file."""
        file_path, _ = QFileDialog.getOpenFileName(
            None,
            "Select Video File",
            "",
            "Video Files (*.mp4 *.avi *.mov *.mkv);;MP4 Files (*.mp4);;All Files (*)",
        )
        if file_path:
            line_edit.setText(file_path)
            self._on_node_property_changed(node_id, "file_path", file_path)
