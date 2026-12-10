"""Multi-box runs: several Start/End pairs, each a named box, in one flow.

An End reached inside a box finishes that box only; the experiment completes
once every box has finished. Active-node events carry the box they ran for.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

from glider.core.flow_engine import FlowEngine, current_box, start_box_name
from glider.nodes.control_nodes import register_control_nodes
from glider.nodes.experiment_nodes import register_experiment_nodes
from glider.nodes.logic.flow_nodes import register_logic_nodes


def _engine(hardware_manager=None) -> FlowEngine:
    register_experiment_nodes(FlowEngine)
    register_control_nodes(FlowEngine)
    register_logic_nodes(FlowEngine)
    engine = FlowEngine(hardware_manager)
    engine.initialize()
    return engine


def _add_box(engine: FlowEngine, box: str, duration: float) -> None:
    """Start(box) -> Delay(duration) -> End, with ids prefixed by the box."""
    engine.create_node(f"{box}_start", "StartExperiment", state={"box": box})
    engine.create_node(f"{box}_delay", "Delay", state={"duration": duration})
    engine.create_node(f"{box}_end", "EndExperiment", state={})
    engine.create_connection(f"{box}_c0", f"{box}_start", 0, f"{box}_delay", 0, "exec")
    engine.create_connection(f"{box}_c1", f"{box}_delay", 0, f"{box}_end", 0, "exec")


async def _run(engine: FlowEngine, timeout: float = 5) -> None:
    done = asyncio.Event()
    engine.on_flow_complete(done.set)
    await engine.start()
    await asyncio.wait_for(done.wait(), timeout)
    await engine.stop()


def test_box_names_come_from_start_nodes_in_order():
    engine = _engine()
    _add_box(engine, "Box A", 0.01)
    _add_box(engine, "Box B", 0.01)
    assert engine.box_names() == ["Box A", "Box B"]
    assert start_box_name(engine.get_node("Box A_start")) == "Box A"


def test_a_flow_without_box_names_has_no_boxes():
    engine = _engine()
    engine.create_node("start", "StartExperiment", state={})
    assert engine.box_names() == []


async def test_first_box_to_end_does_not_end_the_experiment():
    engine = _engine()
    _add_box(engine, "A", 0.02)
    _add_box(engine, "B", 0.3)

    finished: list[str] = []
    completed_while: list[list[str]] = []
    engine.on_box_complete(finished.append)
    engine.on_flow_complete(lambda: completed_while.append(list(finished)))

    await _run(engine)

    assert finished == ["A", "B"]
    # The run completed only after both boxes finished, exactly once.
    assert completed_while == [["A", "B"]]
    assert engine.boxes_done == ["A", "B"]


async def test_ending_one_box_cancels_only_that_boxs_chains():
    engine = _engine()
    # Box A: Start fans out to a fast End and a slow Delay -> Output-less tail.
    engine.create_node("a_start", "StartExperiment", state={"box": "A"})
    engine.create_node("a_end", "EndExperiment", state={})
    engine.create_node("a_slow", "Delay", state={"duration": 2.0})
    engine.create_node("a_after", "Delay", state={"duration": 0.0})
    engine.create_connection("a0", "a_start", 0, "a_end", 0, "exec")
    engine.create_connection("a1", "a_start", 0, "a_slow", 0, "exec")
    engine.create_connection("a2", "a_slow", 0, "a_after", 0, "exec")
    _add_box(engine, "B", 0.3)

    entered: list[str] = []
    engine.on_node_active(lambda nid, active: active and entered.append(nid))

    loop = asyncio.get_running_loop()
    t0 = loop.time()
    await _run(engine)
    elapsed = loop.time() - t0

    # A's slow branch was cancelled when A ended, so B decided the length.
    assert elapsed < 1.5
    assert "a_after" not in entered
    assert "B_end" in entered


async def test_active_events_carry_their_box():
    engine = _engine()
    _add_box(engine, "A", 0.02)
    _add_box(engine, "B", 0.02)

    seen: dict[str, set] = {}
    engine.on_node_active(
        lambda nid, active: active and seen.setdefault(nid, set()).add(current_box())
    )
    await _run(engine)

    assert seen["A_delay"] == {"A"}
    assert seen["B_delay"] == {"B"}
    assert seen["A_end"] == {"A"}


async def test_a_node_shared_by_two_boxes_runs_in_each_boxs_color():
    engine = _engine()
    for box in ("A", "B"):
        engine.create_node(f"{box}_start", "StartExperiment", state={"box": box})
        engine.create_node(f"{box}_end", "EndExperiment", state={})
    engine.create_node("shared", "Delay", state={"duration": 0.05})
    # Both Starts feed the same Delay; it then reaches each box's End.
    engine.create_connection("s0", "A_start", 0, "shared", 0, "exec")
    engine.create_connection("s1", "B_start", 0, "shared", 0, "exec")
    engine.create_connection("e0", "shared", 0, "A_end", 0, "exec")
    engine.create_connection("e1", "shared", 0, "B_end", 0, "exec")

    boxes: list = []
    engine.on_node_active(
        lambda nid, active: active and nid == "shared" and boxes.append(current_box())
    )
    finished: list[str] = []
    engine.on_box_complete(finished.append)
    await _run(engine)

    assert sorted(boxes) == ["A", "B"]
    assert sorted(finished) == ["A", "B"]


async def test_unboxed_flow_still_ends_at_the_first_end():
    engine = _engine()
    engine.create_node("start", "StartExperiment", state={})
    engine.create_node("end", "EndExperiment", state={})
    engine.create_node("slow", "Delay", state={"duration": 2.0})
    engine.create_connection("c0", "start", 0, "end", 0, "exec")
    engine.create_connection("c1", "start", 0, "slow", 0, "exec")

    finished: list[str] = []
    engine.on_box_complete(finished.append)
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    await _run(engine)
    assert loop.time() - t0 < 1.5
    assert finished == []


def test_validate_flags_unnamed_starts_and_boxes_without_an_end():
    engine = _engine()
    _add_box(engine, "A", 0.01)
    engine.create_node("orphan_start", "StartExperiment", state={})
    engine.create_node("b_start", "StartExperiment", state={"box": "B"})
    engine.create_node("b_delay", "Delay", state={"duration": 0.01})
    engine.create_connection("b0", "b_start", 0, "b_delay", 0, "exec")

    errors = engine.validate()
    assert any("no box name" in e for e in errors)
    assert any("Box 'B' never reaches an End" in e for e in errors)
    assert engine.box_errors() == [next(e for e in errors if "no box name" in e)]
    assert not any("Box 'A'" in e for e in errors)


def test_unboxed_flow_gets_no_box_errors():
    engine = _engine()
    engine.create_node("start", "StartExperiment", state={})
    engine.create_node("end", "EndExperiment", state={})
    engine.create_connection("c0", "start", 0, "end", 0, "exec")
    assert not any("box" in e.lower() for e in engine.validate())


def test_box_devices_uses_the_hardware_managers_keys():
    led_a, led_b = object(), object()
    from glider.core.hardware_manager import HardwareManager

    hw = MagicMock(spec=HardwareManager)
    hw.devices = {"led_a": led_a, "led_b": led_b}
    engine = _engine(hw)
    _add_box(engine, "A", 0.01)
    _add_box(engine, "B", 0.01)
    engine.get_node("A_delay")._device = led_a
    engine.get_node("B_delay")._device = led_b

    assert engine.box_devices("A") == ["led_a"]
    assert engine.box_devices("B") == ["led_b"]


async def test_core_sets_only_the_finished_boxs_devices_low():
    """GliderCore drives a finished box's devices low; the others keep running."""
    from glider.core.event_logger import DeviceEventLogger
    from glider.core.glider_core import GliderCore
    from glider.core.hardware_manager import HardwareManager

    core = GliderCore.__new__(GliderCore)
    engine = MagicMock(spec=FlowEngine)
    engine.boxes_running = ["B"]
    engine.box_devices.side_effect = lambda box: {"A": ["led_a", "shared"], "B": ["shared"]}[box]
    core._flow_engine = engine
    core._event_logger = MagicMock(spec=DeviceEventLogger)
    core._hardware_manager = MagicMock(spec=HardwareManager)
    core._hardware_manager.shutdown_device = AsyncMock()
    core._background_tasks = set()
    core._box_recordings = {}
    core._box_finish_tasks = set()

    core._on_box_complete("A")
    await asyncio.gather(*core._background_tasks)

    core._event_logger.record_flow_marker.assert_called_once_with("end:A")
    core._hardware_manager.shutdown_device.assert_awaited_once_with("led_a")
