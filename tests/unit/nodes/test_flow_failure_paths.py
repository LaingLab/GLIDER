"""Flow failure and edge-case paths (LL-91).

A failing node has to reach the engine's error path, a function call that
never finished must not carry on as though it had, a cancelled wait must not
leave a motor driving, and numeric nodes must not turn bad input into a
plausible-looking command.
"""

from __future__ import annotations

import asyncio
import math

import pytest

from glider.core.flow_engine import FlowEngine
from glider.nodes.base_node import HardwareNode
from glider.nodes.control_nodes import WaitForInputNode
from glider.nodes.flow_function_nodes import (
    EndFunctionNode,
    FunctionCallNode,
    StartFunctionNode,
)
from glider.nodes.logic.control_nodes import PIDNode
from glider.nodes.logic.math_nodes import ClampNode


# -- a failing hardware node stops the run ------------------------------------
class _FailingWrite(HardwareNode):
    async def hardware_operation(self) -> None:
        raise OSError("board went away")


@pytest.fixture
def failing_node_type():
    FlowEngine.register_node("_FailingWrite", _FailingWrite)
    yield "_FailingWrite"
    FlowEngine._node_registry.pop("_FailingWrite", None)


async def test_failing_hardware_node_reaches_the_engine_error_path(failing_node_type):
    engine = FlowEngine()
    engine.create_node("hw", failing_node_type)
    engine.get_node("hw").bind_device(object())
    errors: list[tuple[str, Exception]] = []
    engine.on_error(lambda source, exc: errors.append((source, exc)))

    await engine._propagate_execution("src", 0, "hw")

    assert [source for source, _ in errors] == ["hw"]
    assert isinstance(errors[0][1], OSError)
    assert engine.get_node("hw").error == "board went away"


# -- FunctionCall ---------------------------------------------------------------
class _Runner:
    def __init__(self, result=True, exc=None):
        self._result = result
        self._exc = exc

    async def execute(self, timeout=60.0, on_timeout=None):
        if self._exc is not None:
            raise self._exc
        return self._result


def _call_node(runner):
    node = FunctionCallNode()
    node.set_function_context("start", runner)
    fired: list[str] = []
    node._update_callbacks.append(lambda name, value: fired.append(name))
    return node, fired


async def test_function_call_that_did_not_complete_raises_instead_of_continuing():
    node, fired = _call_node(_Runner(result=False))
    with pytest.raises(RuntimeError, match="did not complete"):
        await node.execute()
    assert fired == []


async def test_function_call_body_failure_raises():
    node, fired = _call_node(_Runner(exc=ValueError("body broke")))
    with pytest.raises(ValueError, match="body broke"):
        await node.execute()
    assert fired == []
    assert node.error == "body broke"


async def test_function_call_completed_fires_next():
    node, fired = _call_node(_Runner(result=True))
    await node.execute()
    assert fired == ["next"]


async def test_function_with_exec_wire_saved_as_data_still_completes():
    """connect_nodes() and older files label an exec wire "data" when neither
    port is named "exec"; the runner follows only exec wires to find End."""
    engine = FlowEngine()
    FlowEngine.register_node("StartFunction", StartFunctionNode)
    FlowEngine.register_node("EndFunction", EndFunctionNode)
    engine.create_node("start", "StartFunction")
    engine.create_node("end", "EndFunction")
    # StartFunction "next" -> EndFunction "exec", stored as "data".
    engine.create_connection("c1", "start", 0, "end", 0, connection_type="data")
    assert engine._connections[0]["type"] == "exec"

    assert await engine.run_function("start") is True


async def test_run_function_holds_running_and_restores_state():
    engine = FlowEngine()
    FlowEngine.register_node("StartFunction", StartFunctionNode)
    FlowEngine.register_node("EndFunction", EndFunctionNode)
    engine.create_node("start", "StartFunction")
    engine.create_node("end", "EndFunction")
    engine.create_connection("c1", "start", 0, "end", 0, connection_type="exec")
    seen: list = []
    engine.on_state_change(seen.append)

    assert await engine.run_function("start") is True
    assert [s.name for s in seen] == ["RUNNING", "STOPPED"]


# -- WaitForInput cancelled mid-wait -------------------------------------------
class _SteadyEncoder:
    id = "enc"

    async def read(self) -> int:
        return 1000  # never wraps: the wait never ends on its own


class _RecordingPWM:
    device_type = "PWMOutput"

    def __init__(self):
        self.writes: list[int] = []

    async def set_value(self, value: int) -> None:
        self.writes.append(value)


class _Devices:
    def __init__(self, devices):
        self._devices = devices

    def get_device(self, device_id):
        return self._devices.get(device_id)


async def test_cancelled_wait_zeroes_the_ramp_motor():
    """New/Open cancels the task (FlowEngine.clear) and stops no node."""
    pwm = _RecordingPWM()
    node = WaitForInputNode()
    node.set_state(
        {
            "threshold_mode": "revolution",
            "ramp_down": True,
            "ramp_device_id": "motor",
            "drive_pwm": 120,
            "poll_interval": 0.001,
            "timeout": 60.0,
        }
    )
    node.set_hardware_manager(_Devices({"motor": pwm}))
    node.bind_device(_SteadyEncoder())

    task = asyncio.ensure_future(node.execute())
    for _ in range(200):
        await asyncio.sleep(0.005)
        if pwm.writes:
            break
    assert pwm.writes and pwm.writes[-1] > 0, "the motor was being driven"

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert pwm.writes[-1] == 0


# -- numeric edge cases --------------------------------------------------------
def test_clamp_passes_nan_through_instead_of_returning_max():
    node = ClampNode()
    node.set_input(1, 0.0)
    node.set_input(2, 255.0)
    node.set_input(0, float("nan"))
    assert math.isnan(node.get_output(0))


def test_clamp_still_clamps():
    node = ClampNode()
    node.set_input(1, 0.0)
    node.set_input(2, 255.0)
    node.set_input(0, 900.0)
    assert node.get_output(0) == 255.0


# Setpoint 10, process value 0, Kp 1, Ki 0, Kd 1: the P term alone is 10. A
# derivative kick (10 / dt from the initial last_error of 0) saturates at 255.
_PID_INPUTS = [10.0, 0.0, 1.0, 0.0, 1.0]


def test_pid_first_sample_has_no_derivative_kick():
    node = PIDNode()
    node._inputs = list(_PID_INPUTS)
    node.process()
    assert node.get_output(0) == 10.0
    assert node.get_output(1) == 10.0


def test_pid_reset_forgets_the_last_sample():
    node = PIDNode()
    node._inputs = list(_PID_INPUTS)
    node.process()
    node.reset()
    node.process()
    assert node.get_output(0) == 10.0
