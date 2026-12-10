"""
Flow Engine - Manages the logic graph execution.

Wraps the ryvencore session and handles the execution of the experiment
flow. Supports both Data Flow (reactive) and Execution Flow (imperative).
"""

import asyncio
import contextvars
import logging
import uuid
from collections.abc import Callable
from enum import Enum, auto
from typing import Any

from glider.core import flow_clock
from glider.core.flow_loop import sync_on_flow_loop, wrap_public_coroutines

logger = logging.getLogger(__name__)


# Which box (hardware rig) the running chain belongs to. A StartExperiment
# with a "box" name sets this before its chain starts; every task downstream
# inherits it, because asyncio copies the context into each new task. None
# outside a box: a single-box flow, or an event source no Start reached.
_current_box: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "glider_current_box", default=None
)


def current_box() -> str | None:
    """The box the calling task runs for, or None outside a box."""
    return _current_box.get()


def start_box_name(node: Any) -> str:
    """The box name set on a StartExperiment node, or "" for none."""
    getter = getattr(node, "setting", None)
    value = None
    if callable(getter):
        try:
            value = getter("box")
        except Exception:  # noqa: BLE001 - a node without the setting has no box
            value = None
    if value is None:
        value = (getattr(node, "_state", None) or {}).get("box")
    return str(value or "").strip()


def session_box_names(session: Any) -> list[str]:
    """Box names on a session's StartExperiment nodes, in file order.

    The same order ``FlowEngine.box_names`` gives once the session is loaded,
    so the editor (before a run) and the canvas (during one) agree on which
    colour each box gets.
    """
    names: list[str] = []
    flow = getattr(session, "flow", None)
    for config in getattr(flow, "nodes", None) or ():
        if getattr(config, "node_type", None) != "StartExperiment":
            continue
        name = str((getattr(config, "state", None) or {}).get("box") or "").strip()
        if name and name not in names:
            names.append(name)
    return names


class FlowState(Enum):
    """State of the flow engine."""

    STOPPED = auto()
    RUNNING = auto()
    PAUSED = auto()
    ERROR = auto()


class FlowEngine:
    """
    Manages the execution of the experiment flow graph.

    Uses ryvencore for graph state management. Supports:
    - Data Flow: Reactive propagation when values change
    - Execution Flow: Imperative sequence of actions
    """

    # Registry of available node types (intentionally class-level: shared across all
    # FlowEngine instances so that node registration is global and persistent)
    _node_registry: dict[str, type] = {}

    def __init__(self, hardware_manager=None):
        """
        Initialize the flow engine.

        Args:
            hardware_manager: HardwareManager instance for device access
        """
        self._hardware_manager = hardware_manager
        # Injected into nodes that ask for it, the same way hardware_manager
        # is. Set by GliderCore; left None for standalone engines and tests.
        self._live_signals: Any = None
        self._session = None  # ryvencore Session
        self._flow = None  # Current flow
        self._state = FlowState.STOPPED
        self._nodes: dict[str, Any] = {}  # node_id -> node instance
        self._connections: list[dict[str, Any]] = []  # Connection list for standalone mode
        # Track exec callbacks installed on source nodes so we can remove them
        # when the connection is torn down (prevents unbounded callback growth
        # across repeated graph edits during a session).
        #   connection_id -> (from_node_id, callback)
        self._connection_callbacks: dict[str, tuple[str, Callable[..., Any]]] = {}
        self._running_tasks: set[asyncio.Task] = set()
        # D11: warnings collected while binding nodes (a saved value now outside
        # its device's declared range). Consumed and shown once after a load.
        self._load_warnings: list[str] = []
        # A6: nodes/connections load_from_session could not build. Unlike the
        # warnings these are not consumed: start refuses while any remain.
        self._load_failures: list[str] = []
        # A8: exec propagations that fired while PAUSED, replayed on resume.
        # Each entry also carries the box the step ran for (None outside one).
        self._paused_propagations: list[tuple[str, int, str, str | None]] = []
        # One shared FlowFunctionRunner per StartFunction id (single-in-flight).
        self._function_runners: dict[str, Any] = {}

        # Callbacks
        self._state_callbacks: list[Callable[[FlowState], None]] = []
        self._node_update_callbacks: list[Callable[[str, str, Any], None]] = []
        self._error_callbacks: list[Callable[[str, Exception], None]] = []
        self._complete_callbacks: list[Callable[[], None]] = []
        self._node_active_callbacks: list[Callable[[str, bool], None]] = []
        # Multi-box runs: one StartExperiment per box, each with a box name.
        # An End reached inside a box finishes that box only; the experiment
        # completes when every box has finished.
        self._boxes_running: set[str] = set()
        self._boxes_done: list[str] = []
        self._box_start_callbacks: list[Callable[[str], None]] = []
        self._box_complete_callbacks: list[Callable[[str], None]] = []

        # Try to import ryvencore
        self._ryvencore_available = False
        try:
            import ryvencore

            self._ryvencore_available = True
            self._ryvencore = ryvencore
        except ImportError:
            logger.warning("ryvencore not available - flow engine will operate in limited mode")

    @classmethod
    def register_node(cls, node_type: str, node_class: type) -> None:
        """Register a node type."""
        cls._node_registry[node_type] = node_class
        logger.debug(f"Registered node type: {node_type}")

    @classmethod
    def get_available_nodes(cls) -> list[str]:
        """Get list of available node type names."""
        return list(cls._node_registry.keys())

    @classmethod
    def get_node_class(cls, node_type: str) -> type | None:
        """Get a node class by type name."""
        return cls._node_registry.get(node_type)

    @property
    def state(self) -> FlowState:
        """Current flow state."""
        return self._state

    @state.setter
    def state(self, value: FlowState) -> None:
        if value != self._state:
            old_state = self._state
            self._state = value
            logger.debug(f"Flow state changed: {old_state} -> {value}")
            for callback in self._state_callbacks:
                try:
                    callback(value)
                except Exception as e:
                    logger.error(f"State callback error: {e}")

    @property
    def is_running(self) -> bool:
        """Whether the flow is currently running."""
        return self._state == FlowState.RUNNING

    def consume_load_warnings(self) -> list[str]:
        """Return and clear the out-of-range-at-load warnings (D11)."""
        warnings, self._load_warnings = self._load_warnings, []
        return warnings

    @property
    def load_failures(self) -> list[str]:
        """Nodes and connections the last ``load_from_session`` had to skip."""
        return list(self._load_failures)

    def set_live_signals(self, bus: Any) -> None:
        """Set the bus that carries live vision results to nodes.

        Applied to nodes created from now on, and to any already in the flow,
        so the order of construction between core and flow does not decide
        whether a node can hear anything.
        """
        self._live_signals = bus
        for node in self._nodes.values():
            if hasattr(node, "set_live_signals"):
                node.set_live_signals(bus)

    def get_function_runner(self, start_node_id: str):
        """Return the shared FlowFunctionRunner for a function (create if needed).

        Used by both the in-graph FunctionCall binding and the Runner function
        button so every caller shares one single-in-flight runner.
        """
        from glider.nodes.flow_function_nodes import FlowFunctionRunner

        runner = self._function_runners.get(start_node_id)
        if runner is None:
            runner = FlowFunctionRunner(start_node_id, self)
            self._function_runners[start_node_id] = runner
        return runner

    async def run_function(self, start_node_id: str, on_timeout=None) -> bool:
        """Run one graph function outside an experiment (a Runner button).

        Exec propagation is gated on RUNNING, so the engine is RUNNING for the
        duration and put back after. Done here rather than by the caller: a
        public coroutine, so with the flow loop on (core/flow_loop.py) the state
        flips happen on the flow loop, between its steps, not from the GUI
        thread while a step may be reading them.

        Returns what ``FlowFunctionRunner.execute`` returns.
        """
        prev_state = self._state
        self.state = FlowState.RUNNING
        try:
            return await self.get_function_runner(start_node_id).execute(on_timeout=on_timeout)
        finally:
            self.state = prev_state

    def track_task(self, task: "asyncio.Task") -> None:
        """Register a background task so ``clear()``/``stop()`` can cancel it.

        Used by ``FlowFunctionRunner`` so an in-flight manual function run is
        cancelled on New/Open instead of running on against a torn-down graph.
        """
        self._running_tasks.add(task)
        task.add_done_callback(self._running_tasks.discard)

    @property
    def nodes(self) -> dict[str, Any]:
        """Dictionary of node instances."""
        return self._nodes.copy()

    def on_state_change(self, callback: Callable[[FlowState], None]) -> None:
        """Register callback for state changes."""
        self._state_callbacks.append(callback)

    def on_node_update(self, callback: Callable[[str, str, Any], None]) -> None:
        """Register callback for node output updates (node_id, output_name, value)."""
        self._node_update_callbacks.append(callback)

    def on_node_active(self, callback: Callable[[str, bool], None]) -> None:
        """Register callback for (node_id, active): a node is active from the
        moment execution reaches it until it fires an exec output or returns."""
        self._node_active_callbacks.append(callback)

    def _notify_node_active(self, node_id: str, active: bool) -> None:
        for callback in self._node_active_callbacks:
            try:
                callback(node_id, active)
            except Exception as e:
                logger.error(f"Node active callback error: {e}")

    def on_box_start(self, callback: Callable[[str], None]) -> None:
        """Register callback(box) for a box's StartExperiment firing."""
        self._box_start_callbacks.append(callback)

    def on_box_complete(self, callback: Callable[[str], None]) -> None:
        """Register callback(box) for a box reaching its EndExperiment.

        Fires before ``on_flow_complete`` when the last box finishes.
        """
        self._box_complete_callbacks.append(callback)

    # --- Boxes ---

    def box_names(self) -> list[str]:
        """Box names set on StartExperiment nodes, in node order, no repeats.

        Empty for an ordinary flow: then the first End ends the experiment.
        """
        names: list[str] = []
        for node in self._nodes.values():
            if self._node_type_name(node) != "StartExperiment":
                continue
            name = start_box_name(node)
            if name and name not in names:
                names.append(name)
        return names

    def box_settings(self, box: str) -> dict[str, str]:
        """The camera and subject set on *box*'s Start node ("" when unset).

        With two Starts in one box, the first that sets a value wins.
        """
        out = {"camera": "", "subject": ""}
        for node in self._nodes.values():
            if self._node_type_name(node) != "StartExperiment" or start_box_name(node) != box:
                continue
            state = getattr(node, "_state", None) or {}
            for key in out:
                if not out[key]:
                    out[key] = str(state.get(key) or "").strip()
        return out

    @property
    def boxes_running(self) -> list[str]:
        """Boxes still running in the current run, in box order."""
        return [b for b in self.box_names() if b in self._boxes_running]

    @property
    def boxes_done(self) -> list[str]:
        """Boxes that reached their End in the current run, in finishing order."""
        return list(self._boxes_done)

    def box_nodes(self, box: str) -> set[str]:
        """Node ids reachable from *box*'s StartExperiment node(s).

        Follows exec and data wires, so the box's sensors and the nodes they
        feed count too. A node two boxes share belongs to both.
        """
        graph: dict[str, list[str]] = {}
        for conn in self._connections:
            graph.setdefault(conn["from_node"], []).append(conn["to_node"])
            if conn.get("type") == "data":
                # A sensor feeding a box's node belongs to that box.
                graph.setdefault(conn["to_node"], []).append(conn["from_node"])
        seen: set[str] = set()
        stack = [
            nid
            for nid, node in self._nodes.items()
            if self._node_type_name(node) == "StartExperiment" and start_box_name(node) == box
        ]
        while stack:
            nid = stack.pop()
            if nid in seen:
                continue
            seen.add(nid)
            stack.extend(graph.get(nid, ()))
        return seen

    def box_devices(self, box: str) -> list[str]:
        """Ids of the devices bound to nodes in *box* (see ``box_nodes``)."""
        # Ids are the HardwareManager's keys; a device object's own ``id`` is
        # a uuid that the manager does not index by.
        hw = self._hardware_manager
        devices = getattr(hw, "devices", None) or {}
        key_of = {id(dev): key for key, dev in devices.items()}
        out: list[str] = []
        for nid in sorted(self.box_nodes(box)):
            device = getattr(self._nodes.get(nid), "_device", None)
            key = key_of.get(id(device)) if device is not None else None
            if key is not None and key not in out:
                out.append(key)
        return out

    @staticmethod
    def _node_type_name(node: Any) -> str:
        definition = getattr(node, "definition", None)
        name = getattr(definition, "name", None)
        if isinstance(name, str):
            return name
        return type(node).__name__.replace("Node", "")

    def _finish_box(self, box: str) -> None:
        """*box* reached its End: cancel its other chains, then report it.

        The experiment completes once no box is left running.
        """
        if box not in self._boxes_running:
            return
        self._boxes_running.discard(box)
        self._boxes_done.append(box)
        me = asyncio.current_task()
        for task in list(self._running_tasks):
            if task is me or task.done():
                continue
            try:
                task_box = task.get_context().get(_current_box)
            except Exception:  # noqa: BLE001 - a task without a context has no box
                task_box = None
            if task_box == box:
                task.cancel()
        # A box's step held over a pause must not run after its End.
        self._paused_propagations = [p for p in self._paused_propagations if p[3] != box]
        logger.info(
            "Box '%s' finished (%d of %d still running)",
            box,
            len(self._boxes_running),
            len(self._boxes_running) + len(self._boxes_done),
        )
        for callback in self._box_complete_callbacks:
            try:
                callback(box)
            except Exception as e:
                logger.error(f"Box complete callback failed: {e}")
        if not self._boxes_running:
            self._notify_complete()

    def on_error(self, callback: Callable[[str, Exception], None]) -> None:
        """Register callback for errors."""
        self._error_callbacks.append(callback)

    def on_flow_complete(self, callback: Callable[[], None]) -> None:
        """Register callback for flow completion (EndExperiment reached)."""
        self._complete_callbacks.append(callback)

    def _notify_node_update(self, node_id: str, output_name: str, value: Any) -> None:
        """Notify node update callbacks."""
        for callback in self._node_update_callbacks:
            try:
                callback(node_id, output_name, value)
            except Exception as e:
                logger.error(f"Node update callback error: {e}")

    def _notify_error(self, source: str, error: Exception) -> None:
        """Notify error callbacks."""
        for callback in self._error_callbacks:
            try:
                callback(source, error)
            except Exception as e:
                logger.error(f"Error callback failed: {e}")

    def _notify_complete(self) -> None:
        """Notify flow completion callbacks."""
        logger.info("Flow completed - EndExperiment reached")
        for callback in self._complete_callbacks:
            try:
                callback()
            except Exception as e:
                logger.error(f"Complete callback failed: {e}")

    def initialize(self) -> None:
        """Initialize the flow engine with ryvencore."""
        if self._ryvencore_available:
            self._session = self._ryvencore.Session()
            # Register our custom nodes with ryvencore
            self._register_nodes_with_ryvencore()
            # Create a new flow
            self._flow = self._session.create_flow("Main Flow")
            logger.info("Flow engine initialized with ryvencore")
        else:
            logger.info("Flow engine initialized in standalone mode")

    def _register_nodes_with_ryvencore(self) -> None:
        """Register node types with ryvencore session."""
        if not self._session:
            return

        for node_type, node_class in self._node_registry.items():
            # Only register classes that are actual ryvencore Node subclasses
            # GliderNode classes work in standalone mode and don't need ryvencore registration
            if not hasattr(node_class, "_build_identifier"):
                logger.debug(
                    f"Skipping ryvencore registration for {node_type} (standalone GliderNode)"
                )
                continue
            try:
                self._session.register_node_type(node_class)
            except Exception as e:
                logger.warning(f"Failed to register node type {node_type}: {e}")

    def _bind_function_runner(self, node, start_node_id: str) -> None:
        """
        Create and bind a FlowFunctionRunner to a FunctionCall node.

        Args:
            node: The FunctionCallNode instance
            start_node_id: ID of the StartFunction node to invoke
        """
        # One shared runner per function (keyed by StartFunction id), reused by
        # every FunctionCall node AND the Runner button, so all callers share the
        # same single-in-flight lock and completion signal.
        runner = self.get_function_runner(start_node_id)

        # Bind to the node
        if hasattr(node, "set_function_context"):
            node.set_function_context(start_node_id, runner)
            logger.info(f"Bound FlowFunctionRunner for StartFunction '{start_node_id}' to node")
        else:
            logger.warning("Node does not support set_function_context")

    def create_node(
        self,
        node_id: str,
        node_type: str,
        position: tuple = (0, 0),
        state: dict[str, Any] | None = None,
        device_id: str | None = None,
        session=None,
    ) -> Any:
        """
        Create a node instance.

        Args:
            node_id: Unique node ID
            node_type: Type of node to create
            position: (x, y) position in the graph
            state: Initial state data
            device_id: Associated device ID (for hardware nodes)
            session: ExperimentSession for accessing custom device definitions

        Returns:
            Created node instance
        """
        node_class = self._node_registry.get(node_type)
        if node_class is None:
            raise ValueError(f"Unknown node type: {node_type}")

        # Create node instance
        if self._ryvencore_available and self._flow:
            # Create through ryvencore
            node = self._flow.create_node(node_class)
            if node is None:
                # Node not registered with ryvencore - fall back to standalone
                logger.warning(
                    f"Node class {node_class} not found in ryvencore session, using standalone mode"
                )
                node = node_class()
            node._glider_id = node_id
        else:
            # Create standalone node
            node = node_class()
            node._glider_id = node_id

        # Apply initial state
        if state:
            if hasattr(node, "set_state"):
                node.set_state(state)
            elif hasattr(node, "_state"):
                node._state = state
            logger.info(f"Applied state to node {node_id}: {state}")

        # Handle FunctionCall nodes - bind the runner
        if node_type == "FunctionCall":
            logger.info("FunctionCall node detected, binding runner...")
            if state:
                # Check both key names for compatibility
                start_node_id = state.get("function_start_id") or state.get("start_node_id")
                if start_node_id:
                    self._bind_function_runner(node, start_node_id)
                else:
                    logger.warning("FunctionCall node has no function_start_id in state")

        # Give nodes that ask for it access to the hardware manager, so they
        # can reach devices other than their own bound one (e.g. revolution
        # ramp-down needs to drive a motor PWM while bound to the encoder).
        if self._hardware_manager and hasattr(node, "set_hardware_manager"):
            node.set_hardware_manager(self._hardware_manager)

        # Same idea for live vision results: a node that reacts to them says so
        # by exposing set_live_signals, and gets the bus without knowing where
        # it came from.
        if self._live_signals is not None and hasattr(node, "set_live_signals"):
            node.set_live_signals(self._live_signals)

        # Bind to device if specified
        if device_id and not self._hardware_manager:
            # Silent before: a node with a saved binding simply came back
            # unbound, with nothing in the log to say the engine had no
            # hardware manager to resolve it against.
            logger.warning(
                "Node %s names device '%s' but this flow engine has no hardware "
                "manager; the node will load unbound",
                node_id,
                device_id,
            )
        if device_id and self._hardware_manager:
            device = self._hardware_manager.get_device(device_id)
            if device and hasattr(node, "bind_device"):
                node.bind_device(device)
                logger.info(f"Bound device '{device_id}' to node {node_id}")
                # D11: a value saved under a device's *old* range may now be out
                # of range. Flag it at load time (not silently mid-run); the
                # value still clamps at execution.
                warn = getattr(node, "out_of_range_at_bind", lambda: None)()
                if warn:
                    logger.warning("Out-of-range at load: %s", warn)
                    self._load_warnings.append(warn)
            else:
                logger.warning(
                    f"Could not bind device '{device_id}' to node {node_id} (device={device})"
                )
                if device is None:
                    # The node is kept (unbound) so it survives a save; say so.
                    self._load_warnings.append(
                        f"Node '{node_id}' uses device '{device_id}', which is missing; "
                        "assign a device before running"
                    )

        # Register update callback
        if hasattr(node, "on_output_update"):
            node.on_output_update(
                lambda output, value, n=node: self._notify_node_update(n._glider_id, output, value)
            )

        self._nodes[node_id] = node
        logger.debug(f"Created node: {node_type} (ID: {node_id})")
        return node

    def remove_node(self, node_id: str) -> None:
        """Remove a node from the flow."""
        node = self._nodes.pop(node_id, None)
        if node is None:
            return

        # Tear down any connections (and their exec callbacks) that touch this
        # node. remove_connection() handles both the source-node callback list
        # and the self._connections list.
        stale_ids = [
            c["id"]
            for c in self._connections
            if c["from_node"] == node_id or c["to_node"] == node_id
        ]
        for connection_id in stale_ids:
            self.remove_connection(connection_id)

        if self._ryvencore_available and self._flow:
            try:
                self._flow.remove_node(node)
            except Exception as e:
                logger.warning(f"Error removing node from ryvencore: {e}")

        logger.debug(f"Removed node: {node_id}")

    def create_connection(
        self,
        connection_id: str,
        from_node_id: str,
        from_output: int,
        to_node_id: str,
        to_input: int,
        connection_type: str = "data",
    ) -> None:
        """
        Create a connection between nodes.

        Args:
            connection_id: Unique connection ID
            from_node_id: Source node ID
            from_output: Source output index
            to_node_id: Target node ID
            to_input: Target input index
            connection_type: "data" or "exec"
        """
        from_node = self._nodes.get(from_node_id)
        to_node = self._nodes.get(to_node_id)

        if from_node is None:
            raise ValueError(f"Source node not found: {from_node_id}")
        if to_node is None:
            raise ValueError(f"Target node not found: {to_node_id}")

        # Validate that the source output PortType matches the target input PortType
        if (
            hasattr(from_node, "definition")
            and hasattr(from_node.definition, "outputs")
            and hasattr(to_node, "definition")
            and hasattr(to_node.definition, "inputs")
        ):
            src_outputs = from_node.definition.outputs
            tgt_inputs = to_node.definition.inputs
            if from_output < len(src_outputs) and to_input < len(tgt_inputs):
                src_port_type = src_outputs[from_output].port_type
                tgt_port_type = tgt_inputs[to_input].port_type
                if src_port_type != tgt_port_type:
                    raise ValueError(
                        f"Port type mismatch: source output '{src_outputs[from_output].name}' "
                        f"on node '{from_node_id}' is {src_port_type.name}, but target input "
                        f"'{tgt_inputs[to_input].name}' on node '{to_node_id}' is "
                        f"{tgt_port_type.name}. Cannot connect {src_port_type.name} to "
                        f"{tgt_port_type.name}."
                    )

        # The ports decide what the wire carries, not the label it was saved
        # or created with: connect_nodes() and older files label an exec wire
        # "data" whenever neither port is literally named "exec" (e.g. a
        # StartFunction's "next"), and FlowFunctionRunner follows only exec
        # wires to find a function's End.
        port_type = self._source_port_type(from_node, from_output)
        if port_type is not None:
            connection_type = "exec" if port_type.name == "EXEC" else "data"

        # Store connection for standalone execution
        self._connections.append(
            {
                "id": connection_id,
                "from_node": from_node_id,
                "from_output": from_output,
                "to_node": to_node_id,
                "to_input": to_input,
                "type": connection_type,
            }
        )

        # Wire up the execution flow callback on the source node
        # Map output index to expected output name for filtering
        from_node_obj = self._nodes.get(from_node_id)
        expected_output_name = None
        if hasattr(from_node_obj, "definition") and hasattr(from_node_obj.definition, "outputs"):
            outputs = from_node_obj.definition.outputs
            if from_output < len(outputs):
                expected_output_name = outputs[from_output].name
                logger.debug(
                    f"Connection {from_node_id}:{from_output} expects output name: '{expected_output_name}'"
                )

        def on_exec_output(
            output_name,
            value,
            fn=from_node_id,
            fo=from_output,
            tn=to_node_id,
            expected=expected_output_name,
        ):
            # Only propagate if this is the correct output for this connection
            if expected is not None and output_name != expected:
                logger.debug(f"Skipping callback - output '{output_name}' != expected '{expected}'")
                return None
            logger.debug(f"Exec callback fired: {fn}:{fo} -> {tn}, flow state: {self._state}")
            # Execution has left the source node -- unless it keeps running
            # after this output (a Loop's body); then it clears on return.
            if output_name not in getattr(from_node_obj, "STAYS_ACTIVE_ON", ()):
                self._notify_node_active(fn, False)
            if self._state == FlowState.RUNNING:
                logger.info(f"Propagating execution: {fn} -> {tn}")
                task = asyncio.create_task(self._propagate_execution(fn, fo, tn))
                self._running_tasks.add(task)
                task.add_done_callback(self._running_tasks.discard)
                return task
            if self._state == FlowState.PAUSED:
                # A Delay finishing mid-pause must not lose its downstream.
                self._paused_propagations.append((fn, fo, tn, _current_box.get()))
                return None
            logger.warning(f"Skipping propagation - flow not running (state: {self._state})")
            return None

        if hasattr(from_node, "_update_callbacks"):
            from_node._update_callbacks.append(on_exec_output)
            # Remember which source node we installed this callback on so
            # remove_connection() can uninstall it. Without this bookkeeping,
            # callbacks accumulate on the source node every time the graph is
            # rewired, and stale callbacks continue firing against nodes that
            # are no longer connected.
            self._connection_callbacks[connection_id] = (from_node_id, on_exec_output)
            logger.debug(
                f"Registered exec callback on {from_node_id}, total callbacks: {len(from_node._update_callbacks)}"
            )

        if self._ryvencore_available and self._flow:
            try:
                # Get output and input ports
                output_port = from_node.outputs[from_output]
                input_port = to_node.inputs[to_input]
                self._flow.connect(output_port, input_port)
            except Exception as e:
                logger.warning(f"Error creating ryvencore connection: {e}")

        logger.debug(f"Created connection: {from_node_id}:{from_output} -> {to_node_id}:{to_input}")

    @staticmethod
    def _source_port_type(node: Any, output_index: int) -> Any:
        """The PortType of *node*'s output *output_index*, or None if unknown."""
        outputs = getattr(getattr(node, "definition", None), "outputs", None)
        if outputs is None or not 0 <= output_index < len(outputs):
            return None
        return getattr(outputs[output_index], "port_type", None)

    def _data_cycles(self) -> list[list[str]]:
        """Node cycles made only of data wires.

        Exec wires may loop (that is how a flow repeats), but a value fed back
        into its own inputs has no first value: each pass recomputes from the
        last, so what comes out depends on firing order, not on the graph.
        """
        graph: dict[str, list[str]] = {}
        for conn in self._connections:
            if conn.get("type") == "data":
                graph.setdefault(conn["from_node"], []).append(conn["to_node"])

        cycles: list[list[str]] = []
        state: dict[str, int] = {}  # 1 = on the current path, 2 = finished
        path: list[str] = []

        def visit(node_id: str) -> None:
            state[node_id] = 1
            path.append(node_id)
            for nxt in graph.get(node_id, ()):
                if state.get(nxt) == 1:
                    cycles.append(path[path.index(nxt) :])
                elif nxt not in state:
                    visit(nxt)
            path.pop()
            state[node_id] = 2

        for node_id in list(graph):
            if node_id not in state:
                visit(node_id)
        return cycles

    async def _propagate_execution(
        self, from_node_id: str, from_output: int, to_node_id: str
    ) -> float | None:
        """Propagate execution to the target node.

        Returns the latest scheduled time the target's chain reached (see
        ``GliderNode._fire_exec_output``), or None if it reported none. The
        upstream node gathers these, which is how a Loop learns when its body
        ended on the flow clock.
        """
        logger.info(f"_propagate_execution called: {from_node_id}:{from_output} -> {to_node_id}")
        to_node = self._nodes.get(to_node_id)
        if to_node is None:
            logger.error(f"Target node not found: {to_node_id}")
            return None

        # This task inherited the upstream task's context; report only this
        # node's own chain.
        flow_clock.begin_chain()
        self._notify_node_active(to_node_id, True)
        try:
            if hasattr(to_node, "execute") and callable(to_node.execute):
                logger.info(f"Executing node: {to_node_id} (type: {type(to_node).__name__})")
                try:
                    if asyncio.iscoroutinefunction(to_node.execute):
                        await to_node.execute()
                    else:
                        to_node.execute()
                    logger.info(f"Node {to_node_id} execution complete")
                except Exception as e:
                    # User-facing error handling for node execution failures
                    error_msg = (
                        f"Error executing node '{to_node_id}' ({type(to_node).__name__}): {str(e)}"
                    )
                    logger.error(error_msg, exc_info=True)
                    self._notify_error(to_node_id, e)
                    # Don't propagate execution further on error
                    return None

                # Check if this was EndExperiment - signal flow completion
                if hasattr(to_node, "definition") and to_node.definition.name == "EndExperiment":
                    box = _current_box.get()
                    if box is not None and box in self._boxes_running:
                        self._finish_box(box)
                    else:
                        self._notify_complete()
            else:
                logger.warning(f"Node {to_node_id} has no execute method")
        except Exception as e:
            # Catch-all for unexpected framework errors
            logger.critical(
                f"Critical framework error during execution propagation: {e}", exc_info=True
            )
            self._notify_error("Framework", e)
        finally:
            self._notify_node_active(to_node_id, False)
        return flow_clock.chain_end()

    def remove_connection(self, connection_id: str) -> None:
        """Remove a connection."""
        self._connections = [c for c in self._connections if c["id"] != connection_id]

        # Uninstall the exec callback we attached in create_connection(), if any.
        entry = self._connection_callbacks.pop(connection_id, None)
        if entry is not None:
            from_node_id, callback = entry
            from_node = self._nodes.get(from_node_id)
            if from_node is not None and hasattr(from_node, "_update_callbacks"):
                try:
                    from_node._update_callbacks.remove(callback)
                except ValueError:
                    # Callback may have already been cleared by the node itself;
                    # nothing to do.
                    pass

        logger.debug(f"Removed connection: {connection_id}")

    def get_node(self, node_id: str) -> Any | None:
        """Get a node by ID."""
        return self._nodes.get(node_id)

    def get_node_output(self, node_id: str, output_index: int) -> Any:
        """Get the current value of a node output."""
        node = self._nodes.get(node_id)
        if node is None:
            return None

        if hasattr(node, "outputs") and output_index < len(node.outputs):
            return node.outputs[output_index].val
        elif hasattr(node, "get_output"):
            return node.get_output(output_index)

        return None

    def set_node_input(self, node_id: str, input_index: int, value: Any) -> None:
        """Set the value of a node input."""
        node = self._nodes.get(node_id)
        if node is None:
            return

        if hasattr(node, "inputs") and input_index < len(node.inputs):
            node.inputs[input_index].update(value)
        elif hasattr(node, "set_input"):
            node.set_input(input_index, value)

    async def start(self) -> None:
        """Start flow execution."""
        if self._state == FlowState.RUNNING:
            return

        logger.info("Starting flow execution")

        self._paused_propagations.clear()
        self._boxes_running = set(self.box_names())
        self._boxes_done = []
        if self._boxes_running:
            logger.info("Multi-box run: %s", ", ".join(self.box_names()))
        self.state = FlowState.RUNNING

        # Start any continuous nodes (timers, sensors, etc.)
        for node_id, node in self._nodes.items():
            if hasattr(node, "start") and callable(node.start):
                try:
                    # A boxed Start runs its chain in that box's context.
                    ctx = contextvars.copy_context()
                    box = None
                    if self._node_type_name(node) == "StartExperiment":
                        box = start_box_name(node) or None
                    ctx.run(_current_box.set, box)
                    if box is not None:
                        for callback in self._box_start_callbacks:
                            try:
                                callback(box)
                            except Exception as e:
                                logger.error(f"Box start callback failed: {e}")
                    task = asyncio.create_task(self._run_node_start(node_id, node), context=ctx)
                    self._running_tasks.add(task)
                    task.add_done_callback(self._running_tasks.discard)
                except Exception as e:
                    logger.error(f"Error starting node {node_id}: {e}")
                    self._notify_error(node_id, e)

    async def _run_node_start(self, node_id: str, node: Any) -> None:
        """Run a node's start method."""
        try:
            if asyncio.iscoroutinefunction(node.start):
                await node.start()
            else:
                node.start()
        except Exception as e:
            logger.error(f"Error in node {node_id} start: {e}")
            self._notify_error(node_id, e)

    async def stop(self) -> None:
        """Stop flow execution."""
        if self._state == FlowState.STOPPED:
            return

        logger.info("Stopping flow execution")
        self._paused_propagations.clear()
        self._boxes_running.clear()

        # Snapshot and cancel all running tasks
        # (done callbacks mutate _running_tasks, so we must not iterate the live set)
        tasks = list(self._running_tasks)
        for task in tasks:
            task.cancel()

        # Wait for tasks to complete
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._running_tasks.clear()

        # Stop all nodes
        for node_id, node in self._nodes.items():
            if hasattr(node, "stop") and callable(node.stop):
                try:
                    if asyncio.iscoroutinefunction(node.stop):
                        await node.stop()
                    else:
                        node.stop()
                except Exception as e:
                    logger.error(f"Error stopping node {node_id}: {e}")

        self.state = FlowState.STOPPED

    async def pause(self) -> None:
        """Pause flow execution."""
        if self._state != FlowState.RUNNING:
            return

        logger.info("Pausing flow execution")
        self.state = FlowState.PAUSED

        # Pause all nodes
        for node_id, node in self._nodes.items():
            if hasattr(node, "pause") and callable(node.pause):
                try:
                    if asyncio.iscoroutinefunction(node.pause):
                        await node.pause()
                    else:
                        node.pause()
                except Exception as e:
                    logger.error(f"Error pausing node {node_id}: {e}")

    async def resume(self) -> None:
        """Resume flow execution."""
        if self._state != FlowState.PAUSED:
            return

        logger.info("Resuming flow execution")
        self.state = FlowState.RUNNING

        # Resume all nodes
        for node_id, node in self._nodes.items():
            if hasattr(node, "resume") and callable(node.resume):
                try:
                    if asyncio.iscoroutinefunction(node.resume):
                        await node.resume()
                    else:
                        node.resume()
                except Exception as e:
                    logger.error(f"Error resuming node {node_id}: {e}")

        pending, self._paused_propagations = self._paused_propagations, []
        for fn, fo, tn, box in pending:
            logger.info(f"Replaying propagation held during pause: {fn} -> {tn}")
            # Replay in the box the step was held for, so its End still
            # finishes only that box.
            ctx = contextvars.copy_context()
            ctx.run(_current_box.set, box)
            self.track_task(asyncio.create_task(self._propagate_execution(fn, fo, tn), context=ctx))

    def trigger_exec(self, node_id: str, exec_output: int = 0) -> None:
        """
        Trigger an execution flow from a node.

        Args:
            node_id: Source node ID
            exec_output: Execution output index
        """
        node = self._nodes.get(node_id)
        if node is None:
            return

        if hasattr(node, "exec_output"):
            try:
                node.exec_output(exec_output)
            except Exception as e:
                logger.error(f"Error triggering exec on node {node_id}: {e}")
                self._notify_error(node_id, e)

    # New/Open call these from the GUI thread; they cancel flow-loop tasks and
    # replace the dicts the flow loop iterates, so they run there.
    @sync_on_flow_loop
    def clear(self) -> None:
        """Clear all nodes and connections and reset state."""
        # Uninstall any exec callbacks still registered on source nodes before
        # we drop references to them (clear() is a wholesale reset, not a
        # graceful per-connection removal).
        for from_node_id, callback in self._connection_callbacks.values():
            from_node = self._nodes.get(from_node_id)
            if from_node is not None and hasattr(from_node, "_update_callbacks"):
                try:
                    from_node._update_callbacks.remove(callback)
                except ValueError:
                    pass  # callback was already removed
        self._connection_callbacks.clear()

        # Cancel any in-flight execution tasks (e.g. a function still running)
        # before dropping their nodes, so a New/Open never leaves an orphaned
        # task driving hardware against a torn-down graph.
        for task in self._running_tasks:
            if not task.done():
                task.cancel()

        self._nodes.clear()
        self._connections.clear()
        self._running_tasks.clear()
        self._function_runners.clear()
        self._paused_propagations.clear()
        self.state = FlowState.STOPPED

        if self._ryvencore_available and self._session:
            # Re-register nodes with ryvencore (ensures new flow can create them)
            self._register_nodes_with_ryvencore()
            # Remove old flow and create new one
            self._flow = self._session.create_flow("Main Flow")

        logger.info("Flow cleared")

    async def shutdown(self) -> None:
        """Shutdown the flow engine."""
        logger.info("Shutting down flow engine")
        await self.stop()
        self._nodes.clear()
        self._session = None
        self._flow = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize flow state to dictionary."""
        nodes = []
        for node_id, node in self._nodes.items():
            node_data = {
                "id": node_id,
                "node_type": type(node).__name__,
            }
            if hasattr(node, "get_state"):
                node_data["state"] = node.get_state()
            nodes.append(node_data)

        return {"nodes": nodes}

    # =========================================================================
    # Agent Tool Helper Methods
    # =========================================================================

    def get_nodes(self) -> list[dict[str, Any]]:
        """Get list of all nodes with their metadata."""
        result = []
        for node_id, node in self._nodes.items():
            node_info = {
                "id": node_id,
                "type": type(node).__name__.replace("Node", ""),
                "name": getattr(node, "name", node_id),
            }
            if hasattr(node, "get_state"):
                node_info["state"] = node.get_state()
            if hasattr(node, "_device") and node._device:
                node_info["device_id"] = node._device.id
            result.append(node_info)
        return result

    def get_connections(self) -> list[dict[str, Any]]:
        """Get list of all connections."""
        return self._connections.copy()

    def delete_node(self, node_id: str) -> bool:
        """Delete a node by ID. Returns True if deleted."""
        if node_id in self._nodes:
            self.remove_node(node_id)
            # Also remove related connections
            self._connections = [
                c
                for c in self._connections
                if c["from_node"] != node_id and c["to_node"] != node_id
            ]
            return True
        return False

    def connect_nodes(
        self,
        from_node: str,
        from_port: str,
        to_node: str,
        to_port: str,
    ) -> str:
        """
        Connect nodes by port name.

        Args:
            from_node: Source node ID or name
            from_port: Source port name (e.g., 'exec', 'value')
            to_node: Target node ID or name
            to_port: Target port name

        Returns:
            Connection ID
        """
        # Resolve node IDs if names given
        from_id = self._resolve_node_id(from_node)
        to_id = self._resolve_node_id(to_node)

        if from_id is None:
            raise ValueError(f"Source node not found: {from_node}")
        if to_id is None:
            raise ValueError(f"Target node not found: {to_node}")

        # Get port indices
        from_idx = self._get_output_index(from_id, from_port)
        to_idx = self._get_input_index(to_id, to_port)

        if from_idx is None:
            raise ValueError(f"Output port not found: {from_port}")
        if to_idx is None:
            raise ValueError(f"Input port not found: {to_port}")

        # Generate connection ID
        conn_id = f"conn_{uuid.uuid4().hex[:8]}"

        # Determine connection type
        conn_type = "exec" if from_port == "exec" or to_port == "exec" else "data"

        self.create_connection(conn_id, from_id, from_idx, to_id, to_idx, conn_type)

        return conn_id

    def disconnect_nodes(
        self,
        from_node: str,
        from_port: str,
        to_node: str,
        to_port: str,
    ) -> bool:
        """Disconnect nodes. Returns True if disconnected."""
        from_id = self._resolve_node_id(from_node)
        to_id = self._resolve_node_id(to_node)

        if from_id is None or to_id is None:
            return False

        from_idx = self._get_output_index(from_id, from_port)
        to_idx = self._get_input_index(to_id, to_port)

        # Find and remove connection
        for i, conn in enumerate(self._connections):
            if (
                conn["from_node"] == from_id
                and conn["from_output"] == from_idx
                and conn["to_node"] == to_id
                and conn["to_input"] == to_idx
            ):
                self._connections.pop(i)
                return True

        return False

    def set_node_property(self, node_id: str, property_name: str, value: Any) -> bool:
        """Set a property on a node. Returns True if successful."""
        node_id = self._resolve_node_id(node_id)
        if node_id is None:
            return False

        node = self._nodes.get(node_id)
        if node is None:
            return False

        # Reject private/internal property names for safety
        if property_name.startswith("_"):
            logger.warning(f"Rejected attempt to set private property '{property_name}'")
            return False

        # Try different ways to set property
        if hasattr(node, "set_property"):
            node.set_property(property_name, value)
            return True
        elif hasattr(node, "_state") and isinstance(node._state, dict):
            node._state[property_name] = value
            return True
        elif hasattr(node, property_name):
            setattr(node, property_name, value)
            return True

        return False

    def validate(self) -> list[str]:
        """Validate the flow graph. Returns list of error messages."""
        errors = []

        def get_node_type_name(node) -> str:
            """Get node type name from definition or class name."""
            if hasattr(node, "definition") and hasattr(node.definition, "name"):
                return node.definition.name
            return type(node).__name__.replace("Node", "")

        # Check for StartExperiment node
        has_start = any(get_node_type_name(n) == "StartExperiment" for n in self._nodes.values())
        if not has_start:
            errors.append("Missing StartExperiment node")

        # Check for disconnected nodes
        connected_nodes = set()
        for conn in self._connections:
            connected_nodes.add(conn["from_node"])
            connected_nodes.add(conn["to_node"])

        for node_id in self._nodes:
            if node_id not in connected_nodes and len(self._nodes) > 1:
                node = self._nodes[node_id]
                node_type = get_node_type_name(node)
                # Some nodes don't need connections
                if node_type not in ("StartExperiment",):
                    errors.append(f"Node '{node_id}' is not connected")

        for cycle in self._data_cycles():
            errors.append(_data_cycle_message(cycle))

        errors.extend(self.box_errors())
        errors.extend(self.box_warnings())
        return errors

    def box_errors(self) -> list[str]:
        """Box setups that cannot run: only when at least one Start has a box.

        An unnamed Start among boxed ones is refused: its End would end every
        box at once, which is the opposite of what the boxes are for.
        """
        if not self.box_names():
            return []
        unnamed = [
            nid
            for nid, node in self._nodes.items()
            if self._node_type_name(node) == "StartExperiment" and not start_box_name(node)
        ]
        if not unnamed:
            return []
        return [
            f"{len(unnamed)} Start Experiment node(s) have no box name. "
            "When one Start has a box, give every Start one."
        ]

    def box_warnings(self) -> list[str]:
        """Boxes with no End wired after them: they run until Stop is pressed.

        A warning, not an error: an End reached through a function call is
        not visible on the wires.
        """
        end_ids = {
            nid for nid, n in self._nodes.items() if self._node_type_name(n) == "EndExperiment"
        }
        return [
            f"Box '{box}' never reaches an End Experiment node, so it runs until Stop"
            for box in self.box_names()
            if not (self.box_nodes(box) & end_ids)
        ]

    def _resolve_node_id(self, node_ref: str) -> str | None:
        """Resolve a node reference (ID or name) to node ID."""
        # Direct ID match
        if node_ref in self._nodes:
            return node_ref

        # Search by name
        for node_id, node in self._nodes.items():
            if getattr(node, "name", None) == node_ref:
                return node_id

        return None

    def _get_output_index(self, node_id: str, port_name: str) -> int | None:
        """Get output port index by name."""
        node = self._nodes.get(node_id)
        if node is None:
            return None

        # Common port mappings
        port_map = {"exec": 0, "value": 0, "result": 0, "next": 0, "body": 0, "complete": 1}

        if hasattr(node, "definition") and hasattr(node.definition, "outputs"):
            for i, out in enumerate(node.definition.outputs):
                if out.name == port_name:
                    return i

        # An unknown name is an error the caller reports, not port 0: falling
        # back silently wired whatever port 0 happened to be.
        return self._alias_index(node, "outputs", port_map.get(port_name))

    def _get_input_index(self, node_id: str, port_name: str) -> int | None:
        """Get input port index by name."""
        node = self._nodes.get(node_id)
        if node is None:
            return None

        # Common port mappings
        port_map = {"exec": 0, "value": 0, "condition": 1, "duration": 1, "count": 1}

        if hasattr(node, "definition") and hasattr(node.definition, "inputs"):
            for i, inp in enumerate(node.definition.inputs):
                if inp.name == port_name:
                    return i

        return self._alias_index(node, "inputs", port_map.get(port_name))

    @staticmethod
    def _alias_index(node: Any, side: str, index: int | None) -> int | None:
        """*index* if the node has that port (or declares no ports), else None."""
        if index is None:
            return None
        ports = getattr(getattr(node, "definition", None), side, None)
        if ports is not None and index >= len(ports):
            return None
        return index

    @sync_on_flow_loop
    def load_from_session(self, session) -> None:
        """
        Load flow from an ExperimentSession.

        Args:
            session: ExperimentSession to load from
        """
        # Clear existing
        self.clear()
        self._load_failures = []
        self._load_warnings = []

        # Create nodes
        for node_config in session.flow.nodes:
            try:
                self.create_node(
                    node_id=node_config.id,
                    node_type=node_config.node_type,
                    position=node_config.position,
                    state=node_config.state,
                    device_id=node_config.device_id,
                    session=session,
                )
            except Exception as e:
                logger.error(f"Error creating node {node_config.id}: {e}")
                self._load_failures.append(
                    f"Node '{node_config.id}' ({node_config.node_type}) could not be loaded: {e}"
                )

        # Create connections
        logger.info(f"Loading {len(session.flow.connections)} connections...")
        for conn_config in session.flow.connections:
            try:
                logger.debug(
                    f"Creating connection: {conn_config.from_node}:{conn_config.from_output} -> {conn_config.to_node}:{conn_config.to_input}"
                )
                self.create_connection(
                    connection_id=conn_config.id,
                    from_node_id=conn_config.from_node,
                    from_output=conn_config.from_output,
                    to_node_id=conn_config.to_node,
                    to_input=conn_config.to_input,
                    connection_type=conn_config.connection_type,
                )
            except Exception as e:
                logger.error(f"Error creating connection {conn_config.id}: {e}")
                self._load_failures.append(
                    f"Connection {conn_config.from_node} -> {conn_config.to_node} "
                    f"could not be loaded: {e}"
                )

        # Surface them with the other load warnings, not only in the log.
        self._load_warnings.extend(self._load_failures)
        # Loaded and run as before, but said out loud: the values a data
        # cycle produces are not ones anyone designed.
        for cycle in self._data_cycles():
            message = _data_cycle_message(cycle)
            logger.warning(message)
            self._load_warnings.append(message)
        logger.info(
            f"Loaded flow with {len(self._nodes)} nodes and {len(self._connections)} connections"
        )


def _data_cycle_message(cycle: list[str]) -> str:
    loop = " -> ".join([*cycle, cycle[0]])
    return (
        f"Data wires form a loop ({loop}): a value fed back into its own "
        "inputs has no defined result"
    )


# Every public coroutine runs on the flow loop when it is on (core/flow_loop.py).
wrap_public_coroutines(FlowEngine)
