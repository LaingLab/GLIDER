"""
Base Node Class for GLIDER

Extends ryvencore.Node with GLIDER-specific functionality:
- Error handling state
- Hardware device binding
- Serialization helpers
- Async operation support
"""

import asyncio
import copy
import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import TYPE_CHECKING, Any, Optional

from glider.core import flow_clock
from glider.nodes.settings import find_field

if TYPE_CHECKING:
    from glider.hal.base_device import BaseDevice

logger = logging.getLogger(__name__)


class NodeCategory(Enum):
    """Categories of nodes in GLIDER."""

    HARDWARE = "hardware"  # Green border
    LOGIC = "logic"  # Blue border
    INTERFACE = "interface"  # Orange border


class PortType(Enum):
    """Types of node ports."""

    DATA = auto()  # Data flow
    EXEC = auto()  # Execution flow


@dataclass
class PortDefinition:
    """Definition of a node port."""

    name: str
    port_type: PortType = PortType.DATA
    data_type: type = object
    default_value: Any = None
    description: str = ""


@dataclass
class NodeDefinition:
    """Definition of a node type."""

    name: str
    category: NodeCategory
    description: str = ""
    inputs: list[PortDefinition] = field(default_factory=list)
    outputs: list[PortDefinition] = field(default_factory=list)
    color: str = "#444444"


class GliderNode(ABC):
    """
    Base class for all GLIDER nodes.

    Provides common functionality for nodes including:
    - Input/output management
    - State serialization
    - Device binding for hardware nodes
    - Async operation support
    - Error handling
    """

    # Class-level definition (override in subclasses)
    definition: NodeDefinition = NodeDefinition(
        name="GliderNode",
        category=NodeCategory.LOGIC,
        description="Base node class",
    )

    #: The settings this node reads from its saved state, as a schema (see
    #: glider.nodes.settings). The single source of each setting's default:
    #: read settings with ``self.setting(key)``, never ``self._state.get``.
    PROPERTIES_SCHEMA: list[dict[str, Any]] = []

    def __init__(self):
        """Initialize the node."""
        self._glider_id: str = ""
        self._inputs: list[Any] = []
        self._outputs: list[Any] = []
        self._state: dict[str, Any] = {}
        self._device: BaseDevice | None = None
        self._error: str | None = None
        self._enabled = True
        self._visible_in_runner = False

        # Callbacks
        self._update_callbacks: list[Callable[[str, Any], None]] = []
        self._error_callbacks: list[Callable[[Exception], None]] = []

        # Initialize ports from definition
        self._init_ports()

    def _init_ports(self) -> None:
        """Initialize input and output ports from definition."""
        for port_def in self.definition.inputs:
            self._inputs.append(port_def.default_value)
        for _port_def in self.definition.outputs:
            self._outputs.append(None)

    @property
    def id(self) -> str:
        """Node ID."""
        return self._glider_id

    @property
    def name(self) -> str:
        """Node type name."""
        return self.definition.name

    @property
    def category(self) -> NodeCategory:
        """Node category."""
        return self.definition.category

    @property
    def inputs(self) -> list[Any]:
        """Current input values."""
        return self._inputs

    @property
    def outputs(self) -> list[Any]:
        """Current output values."""
        return self._outputs

    @property
    def device(self) -> Optional["BaseDevice"]:
        """Bound hardware device."""
        return self._device

    @property
    def error(self) -> str | None:
        """Current error message, if any."""
        return self._error

    @property
    def is_enabled(self) -> bool:
        """Whether the node is enabled."""
        return self._enabled

    @property
    def visible_in_runner(self) -> bool:
        """Whether visible in runner dashboard."""
        return self._visible_in_runner

    @visible_in_runner.setter
    def visible_in_runner(self, value: bool) -> None:
        self._visible_in_runner = value

    def on_output_update(self, callback: Callable[[str, Any], None]) -> None:
        """Register callback for output updates."""
        self._update_callbacks.append(callback)

    def on_error(self, callback: Callable[[Exception], None]) -> None:
        """Register callback for errors."""
        self._error_callbacks.append(callback)

    def get_input(self, index: int) -> Any:
        """Get input value by index."""
        if 0 <= index < len(self._inputs):
            return self._inputs[index]
        return None

    def get_input_by_name(self, name: str) -> Any:
        """Get input value by name."""
        for i, port_def in enumerate(self.definition.inputs):
            if port_def.name == name:
                return self._inputs[i]
        return None

    def set_input(self, index: int, value: Any) -> None:
        """Set input value and trigger update."""
        if 0 <= index < len(self._inputs):
            self._inputs[index] = value
            self.update_event()

    def get_output(self, index: int) -> Any:
        """Get output value by index."""
        if 0 <= index < len(self._outputs):
            return self._outputs[index]
        return None

    def set_output(self, index: int, value: Any) -> None:
        """Set output value and notify listeners."""
        if 0 <= index < len(self._outputs):
            self._outputs[index] = value
            # Notify callbacks
            output_name = (
                self.definition.outputs[index].name
                if index < len(self.definition.outputs)
                else str(index)
            )
            for callback in self._update_callbacks:
                try:
                    callback(output_name, value)
                except Exception as e:
                    logger.error(f"Output callback error: {e}")

    def set_output_val(self, index: int, value: Any) -> None:
        """Alias for set_output (ryvencore compatibility)."""
        self.set_output(index, value)

    def exec_output(self, index: int = 0) -> None:
        """
        Trigger execution flow output.

        Override in subclasses that support execution flow.
        """
        pass

    # Whether this node's exec outputs carry on the time it was scheduled for.
    # False (the default): they carry the time it fired, which is right for a
    # node that may have waited on something -- a sensor, the operator, a
    # sub-flow. True suits a node that only does quick work, such as sending
    # a command: its I/O latency is then absorbed by the next Delay instead of
    # pushing back every timed node after it.
    PASSES_SCHEDULE = False

    def _exec_time(self) -> float:
        """The scheduled time this node's exec outputs carry by default."""
        if self.PASSES_SCHEDULE:
            return flow_clock.scheduled_or_now()
        return flow_clock.now()

    async def _fire_exec_output(self, output_name: str, value=True, *, at: float | None = None):
        """
        Fire callbacks for an exec output and await downstream propagation tasks.

        Unlike the synchronous exec_output(), this method collects any asyncio tasks
        returned by callbacks and awaits them, ensuring the full downstream execution
        chain completes before returning.

        ``at`` is the scheduled time handed downstream (default
        ``_exec_time()``). Returns the latest scheduled time the downstream
        chain reached -- for a chain ending in a Delay, that Delay's deadline.
        """
        if at is None:
            at = self._exec_time()
        self._on_exec_fire(output_name, at)

        tasks = []
        # Downstream tasks are created inside the callbacks, and copy this
        # context, so they inherit ``at`` as their scheduled time.
        with flow_clock.scheduled_at(at):
            for callback in self._update_callbacks:
                try:
                    result = callback(output_name, value)
                    if result is not None and asyncio.isfuture(result):
                        tasks.append(result)
                except Exception as e:
                    logger.error(f"Error triggering callback for {output_name}: {e}", exc_info=True)

        end = at
        if tasks:
            # Use return_exceptions=True so that one failing branch doesn't crash the others
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    logger.error(
                        f"Error in downstream execution branch {i} from {output_name}: {result}",
                        exc_info=True,
                    )
                elif isinstance(result, float) and result > end:
                    end = result
        flow_clock.note_chain_end(end)
        return end

    def _on_exec_fire(self, output_name: str, at: float) -> None:
        """Called as an exec output fires, with its scheduled time. Optional."""

    def bind_device(self, device: "BaseDevice") -> None:
        """
        Bind a hardware device to this node.

        Args:
            device: Device to bind
        """
        self._device = device

    def unbind_device(self) -> None:
        """Unbind the current device."""
        self._device = None

    def out_of_range_at_bind(self) -> str | None:
        """Return a warning if a saved value is outside the bound device's range.

        Called right after :meth:`bind_device` at experiment load. Nodes that
        persist a device-bound value (e.g. Output) override this to surface a
        stored value that a later range change put out of bounds — so it is
        flagged at load rather than silently clamped mid-run. Default: no value
        to check.
        """
        return None

    def enable(self) -> None:
        """Enable the node."""
        self._enabled = True

    def disable(self) -> None:
        """Disable the node."""
        self._enabled = False

    def set_error(self, error: str | None) -> None:
        """Set error state."""
        self._error = error
        if error:
            logger.error(f"Node {self._glider_id} error: {error}")

    def clear_error(self) -> None:
        """Clear error state."""
        self._error = None

    @abstractmethod
    def update_event(self) -> None:
        """
        Called when input values change.

        Override in subclasses to implement reactive behavior.
        """
        pass

    def get_state(self) -> dict[str, Any]:
        """Get serializable state."""
        return self._state.copy()

    def set_state(self, state: dict[str, Any]) -> None:
        """Restore state from dictionary."""
        self._state = state.copy()

    def setting(self, key: str) -> Any:
        """A saved setting, or its declared default when none is saved.

        Raises KeyError for a key the schema does not declare, so a typo in a
        node's code fails its tests instead of quietly reading a default.
        """
        default = self.setting_default(key)  # raises KeyError for an undeclared key
        return self._state[key] if key in self._state else default

    def setting_default(self, key: str) -> Any:
        """A setting's declared default, ignoring any saved value.

        For fallbacks that run when a saved value is absent *or unusable*
        (None, an unconnected input), where setting() would hand back the
        unusable saved value.
        """
        field = find_field(type(self).PROPERTIES_SCHEMA, key)
        if field is None:
            raise KeyError(f"{type(self).__name__} declares no setting '{key}'")
        default = field.get("default")
        return copy.deepcopy(default) if isinstance(default, (dict, list)) else default

    async def start(self) -> None:
        """
        Called when flow execution starts.

        Override for continuous nodes (timers, sensors).
        """
        pass

    async def stop(self) -> None:
        """
        Called when flow execution stops.

        Override for cleanup.
        """
        pass

    async def pause(self) -> None:
        """Called when flow is paused."""
        pass

    async def resume(self) -> None:
        """Called when flow is resumed."""
        pass

    def to_dict(self) -> dict[str, Any]:
        """Serialize node to dictionary."""
        return {
            "id": self._glider_id,
            "node_type": self.name,
            "state": self.get_state(),
            "enabled": self._enabled,
            "visible_in_runner": self._visible_in_runner,
            "device_id": self._device.id if self._device else None,
        }


class DataNode(GliderNode):
    """Base class for data processing nodes."""

    def update_event(self) -> None:
        """Process inputs and update outputs."""
        if not self._enabled:
            return

        try:
            self.process()
            self.clear_error()
        except Exception as e:
            self.set_error(str(e))

    @abstractmethod
    def process(self) -> None:
        """Process inputs and set outputs. Override in subclasses."""
        pass


class ExecNode(GliderNode):
    """Base class for execution flow nodes."""

    def __init__(self):
        super().__init__()
        self._exec_callbacks: list[Callable[[int], None]] = []

    def on_exec(self, callback: Callable[[int], None]) -> None:
        """Register callback for execution output triggers."""
        self._exec_callbacks.append(callback)

    def exec_output(self, index: int = 0) -> None:
        """Trigger execution flow output."""
        for callback in self._exec_callbacks:
            try:
                callback(index)
            except Exception as e:
                logger.error(f"Exec callback error: {e}")

    def update_event(self) -> None:
        """Data update event - may not trigger execution."""
        pass

    @abstractmethod
    async def execute(self) -> None:
        """Execute the node's action. Override in subclasses."""
        pass


class HardwareNode(ExecNode):
    """Base class for hardware interaction nodes."""

    # Tells the properties panel to offer a device selector. Declared here
    # rather than hardcoded as a list of node type names in the editor, so a
    # node type core has never heard of can still be bound to a device.
    REQUIRES_DEVICE = True

    # A command that took 130 ms to land was still the step scheduled for its
    # input's time; a Delay after it counts from that, not from the return.
    PASSES_SCHEDULE = True

    # Flow-clock time execute() began, for the timing log; None between runs.
    _exec_started: float | None = None

    definition = NodeDefinition(
        name="HardwareNode",
        category=NodeCategory.HARDWARE,
        description="Base hardware node",
        color="#2d5a2d",  # Green
    )

    def _on_exec_fire(self, output_name: str, at: float) -> None:
        # Fires once the hardware call has returned, so this is its duration.
        # Polling loops fire too, without going through execute(); those
        # are not scheduled steps and are not logged.
        started, self._exec_started = self._exec_started, None
        if started is not None:
            flow_clock.record(self, "hardware", at, started=started, done=flow_clock.now())

    async def execute(self) -> None:
        """Execute hardware operation."""
        # A failure is recorded on the node and then raised: the flow engine
        # only learns a node failed from the exception, and that is what stops
        # the run (GliderCore._on_flow_error). Swallowed, the branch just died
        # and the experiment stayed RUNNING with whatever it last drove still
        # driven.
        if self._device is None:
            self.set_error("No device bound")
            raise RuntimeError("No device bound")

        if not self._enabled:
            return

        self._exec_started = flow_clock.now()
        try:
            await self.hardware_operation()
            self.clear_error()
        except Exception as e:
            self.set_error(str(e))
            raise
        finally:
            self._exec_started = None

    @abstractmethod
    async def hardware_operation(self) -> None:
        """Perform hardware operation. Override in subclasses."""
        pass


class LogicNode(DataNode):
    """Base class for logic/math nodes."""

    definition = NodeDefinition(
        name="LogicNode",
        category=NodeCategory.LOGIC,
        description="Base logic node",
        color="#2d4a5a",  # Blue
    )


class InterfaceNode(GliderNode):
    """Base class for UI interface nodes."""

    definition = NodeDefinition(
        name="InterfaceNode",
        category=NodeCategory.INTERFACE,
        description="Base interface node",
        color="#5a4a2d",  # Orange
    )

    def __init__(self):
        super().__init__()
        self._visible_in_runner = True  # Interface nodes visible by default
        self._widget_callbacks: list[Callable[[Any], None]] = []

    def on_widget_update(self, callback: Callable[[Any], None]) -> None:
        """Register callback for widget value updates."""
        self._widget_callbacks.append(callback)

    def notify_widget(self, value: Any) -> None:
        """Notify widget of value change."""
        for callback in self._widget_callbacks:
            try:
                callback(value)
            except Exception as e:
                logger.error(f"Widget callback error: {e}")

    def update_event(self) -> None:
        """Update widget when inputs change."""
        if self._inputs:
            self.notify_widget(self._inputs[0])
