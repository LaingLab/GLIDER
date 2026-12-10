"""
Experiment Flow Nodes - Basic nodes for experiment control.

These nodes provide the core functionality for running experiments:
- StartExperiment: Entry point
- EndExperiment: Exit point
- Output: Write to a device
- Input: Read from a device
"""

import logging

from glider.core import flow_clock
from glider.hal.value_spec import clamp_to_spec
from glider.nodes.base_node import (
    GliderNode,
    NodeCategory,
    NodeDefinition,
    PortDefinition,
    PortType,
)

logger = logging.getLogger(__name__)


class StartExperimentNode(GliderNode):
    """Entry point for the experiment flow."""

    definition = NodeDefinition(
        name="StartExperiment",
        category=NodeCategory.LOGIC,
        description="Entry point - begins the experiment flow",
        inputs=[],
        outputs=[
            PortDefinition("next", PortType.EXEC, description="Triggers the next node"),
        ],
    )

    # Multi-box runs: the box (rig) this Start runs. The flow engine reads it
    # (see flow_engine.start_box_name); the editor draws its own field.
    PROPERTIES_SCHEMA = [
        {
            "key": "box",
            "label": "Box name",
            "type": "str",
            "default": "",
            "help": "Name the box this Start runs. With several named Starts, each "
            "End finishes only its own box.",
        },
        {
            "key": "camera",
            "label": "Camera",
            "type": "str",
            "default": "",
            "help": "The camera that records this box (multi-camera id, e.g. cam_1).",
        },
        {
            "key": "subject",
            "label": "Subject",
            "type": "str",
            "default": "",
            "help": "The animal in this box (a subject from the experiment's list).",
        },
    ]

    def update_event(self) -> None:
        """Called when inputs change - not used for start node."""
        pass

    async def start(self) -> None:
        """Called when experiment starts - triggers the flow."""
        logger.info(f"StartExperiment.start() called, node ID: {self._glider_id}")
        logger.info(f"  Registered callbacks: {len(self._update_callbacks)}")
        # The whole flow's schedule is anchored on the run's start.
        t0 = flow_clock.run_start()
        await self._fire_exec_output("next", at=flow_clock.now() if t0 is None else t0)

    def exec_output(self, index: int = 0) -> None:
        """Trigger execution output."""
        logger.info(
            f"StartExperiment.exec_output({index}) called, callbacks: {len(self._update_callbacks)}"
        )
        for i, callback in enumerate(self._update_callbacks):
            logger.debug(f"  Calling callback {i}")
            callback("next", True)


class EndExperimentNode(GliderNode):
    """Exit point for the experiment flow."""

    definition = NodeDefinition(
        name="EndExperiment",
        category=NodeCategory.LOGIC,
        description="Exit point - ends the experiment",
        inputs=[
            PortDefinition("exec", PortType.EXEC, description="Execution input"),
        ],
        outputs=[],
    )

    def update_event(self) -> None:
        """Called when inputs change."""
        pass

    async def execute(self) -> None:
        """Called when this node is triggered."""
        logger.info(f"EndExperimentNode.execute() called, node ID: {self._glider_id}")
        logger.info("Experiment ended")


class OutputNode(GliderNode):
    """Write a value to a device (digital HIGH/LOW or PWM 0-255)."""

    PASSES_SCHEDULE = True  # quick device I/O; see GliderNode.PASSES_SCHEDULE

    definition = NodeDefinition(
        name="Output",
        category=NodeCategory.HARDWARE,
        description="Write to a device (digital HIGH/LOW or PWM 0-255)",
        inputs=[
            PortDefinition("exec", PortType.EXEC, description="Execution input"),
            PortDefinition("value", PortType.DATA, description="Value to write"),
        ],
        outputs=[
            PortDefinition("next", PortType.EXEC, description="Triggers after write"),
        ],
    )

    PROPERTIES_SCHEMA = [
        {
            "key": "value",
            "label": "Value",
            "type": "float",
            "default": 1,
            "help": "Value written to the bound device: 1/0 for digital outputs, the "
            "device's range for PWM/servo (GLIDER clamps out-of-range values).",
        },
    ]

    def update_event(self) -> None:
        """Called when inputs change."""
        pass

    def out_of_range_at_bind(self) -> str | None:
        """Flag a saved value now outside the bound device's declared range (D11)."""
        if self._device is None or "value" not in self._state:
            return None
        spec = self._device.value_spec("set")
        value = self._state["value"]
        if spec is not None and not spec.contains(value):
            return (
                f"'{self.name}': saved value {value} is outside "
                f"{self._device.name}'s range {spec.min}–{spec.max}; it will be clamped."
            )
        return None

    async def execute(self) -> None:
        """Write the value to the bound device."""
        logger.info(f"OutputNode.execute() called, node ID: {self._glider_id}")
        logger.info(f"  Node state: {self._state}")

        # Priority: 1) Saved state, 2) Default (1 = HIGH)
        # The state is set by the properties panel when user selects HIGH/LOW or PWM value
        if "value" in self._state:
            value = self._state["value"]
            logger.info(f"  Using value from state: {value}")
        else:
            # No saved state, default to HIGH
            value = self.setting_default("value")
            logger.info(f"  Using default value: {value}")

        if self._device is not None:
            try:
                device_type = getattr(self._device, "device_type", "")
                if device_type == "PWMOutput":
                    # Clamp to the device's declared range (its "set" action)
                    # rather than a hardcoded 0-255, so a higher-resolution PWM
                    # device is not silently capped at 8-bit.
                    spec = self._device.value_spec("set")
                    if spec is not None:
                        pwm_value, _ = clamp_to_spec(value, spec)
                    else:
                        # No declared range: keep the historical 8-bit ceiling.
                        pwm_value = max(0, min(255, int(value)))
                    logger.info(f"Output: setting PWM device to {pwm_value}")
                    if hasattr(self._device, "set_value"):
                        await self._device.set_value(pwm_value)
                    elif hasattr(self._device, "board"):
                        pin = list(self._device.pins.values())[0] if self._device.pins else 0
                        await self._device.board.write_analog(pin, pwm_value)
                else:
                    # Digital device: send bool HIGH/LOW
                    bool_value = bool(value)
                    logger.info(f"Output: setting device to {'HIGH' if bool_value else 'LOW'}")
                    if hasattr(self._device, "set_state"):
                        await self._device.set_state(bool_value)
                    elif hasattr(self._device, "turn_on") and hasattr(self._device, "turn_off"):
                        if bool_value:
                            await self._device.turn_on()
                        else:
                            await self._device.turn_off()
            except Exception as e:
                logger.error(f"Output error: {e}")
                self.set_error(str(e))
        else:
            logger.warning("Output: no device bound")

        await self._fire_exec_output("next")

    def exec_output(self, index: int = 0) -> None:
        """Trigger execution output."""
        logger.info(
            f"OutputNode.exec_output({index}) called, callbacks: {len(self._update_callbacks)}"
        )
        for callback in self._update_callbacks:
            callback("next", True)


class InputNode(GliderNode):
    """Read from a device."""

    PASSES_SCHEDULE = True  # quick device I/O; see GliderNode.PASSES_SCHEDULE

    definition = NodeDefinition(
        name="Input",
        category=NodeCategory.HARDWARE,
        description="Read from a device (digital or analog)",
        inputs=[
            PortDefinition("exec", PortType.EXEC, description="Execution input"),
        ],
        outputs=[
            PortDefinition("value", PortType.DATA, description="Read value"),
            PortDefinition("next", PortType.EXEC, description="Triggers after read"),
        ],
    )

    def update_event(self) -> None:
        """Called when inputs change."""
        pass

    async def execute(self) -> None:
        """Read the value from the bound device."""
        value = None

        if self._device is not None:
            try:
                if hasattr(self._device, "read"):
                    value = await self._device.read()
                elif hasattr(self._device, "get_state"):
                    value = await self._device.get_state()
                logger.info(f"Input: read value = {value}")
            except Exception as e:
                logger.error(f"Input error: {e}")
                self.set_error(str(e))
        else:
            logger.warning("Input: no device bound")

        # Set output value
        if len(self._outputs) > 0:
            self._outputs[0] = value

        # Notify callbacks
        for callback in self._update_callbacks:
            callback("value", value)

        await self._fire_exec_output("next")

    def exec_output(self, index: int = 0) -> None:
        """Trigger execution output."""
        for callback in self._update_callbacks:
            callback("next", True)


class MotorGovernorNode(GliderNode):
    """Control a motor governor device (up/down/stop)."""

    PASSES_SCHEDULE = True  # quick device I/O; see GliderNode.PASSES_SCHEDULE

    definition = NodeDefinition(
        name="MotorGovernor",
        category=NodeCategory.HARDWARE,
        description="Control a motor governor (up/down/stop)",
        inputs=[
            PortDefinition("exec", PortType.EXEC, description="Execution input"),
        ],
        outputs=[
            PortDefinition("next", PortType.EXEC, description="Triggers after action"),
        ],
    )

    PROPERTIES_SCHEMA = [
        {
            "key": "action",
            "label": "Action",
            "type": "enum",
            "default": "stop",
            "choices": [["up", "Move up"], ["down", "Move down"], ["stop", "Stop"]],
            "help": "What the bound motor governor does.",
        },
    ]

    def update_event(self) -> None:
        """Called when inputs change."""
        pass

    async def execute(self) -> None:
        """Execute the motor governor action."""
        logger.info(f"MotorGovernorNode.execute() called, node ID: {self._glider_id}")
        logger.info(f"  Node state: {self._state}")

        # Get action from state (up, down, stop)
        action = self.setting("action")
        logger.info(f"  Action: {action}")

        if self._device is not None:
            try:
                if action == "up":
                    logger.info("MotorGovernor: moving up")
                    if hasattr(self._device, "move_up"):
                        await self._device.move_up()
                elif action == "down":
                    logger.info("MotorGovernor: moving down")
                    if hasattr(self._device, "move_down"):
                        await self._device.move_down()
                elif action == "stop":
                    logger.info("MotorGovernor: stopping")
                    if hasattr(self._device, "stop"):
                        await self._device.stop()
                else:
                    logger.warning(f"MotorGovernor: unknown action '{action}'")
            except Exception as e:
                logger.error(f"MotorGovernor error: {e}")
                self.set_error(str(e))
        else:
            logger.warning("MotorGovernor: no device bound")

        await self._fire_exec_output("next")

    def exec_output(self, index: int = 0) -> None:
        """Trigger execution output."""
        logger.info(f"MotorGovernorNode.exec_output({index}) called")
        for callback in self._update_callbacks:
            callback("next", True)


def register_experiment_nodes(flow_engine) -> None:
    """Register all experiment nodes with the flow engine."""
    flow_engine.register_node("StartExperiment", StartExperimentNode)
    flow_engine.register_node("EndExperiment", EndExperimentNode)
    # DelayNode registration intentionally removed: canonical DelayNode lives in
    # glider.nodes.logic.flow_nodes and is registered by register_logic_nodes().
    flow_engine.register_node("Output", OutputNode)
    flow_engine.register_node("Input", InputNode)
    flow_engine.register_node("MotorGovernor", MotorGovernorNode)
    logger.info("Registered experiment nodes")
