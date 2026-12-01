"""Flow-loop thread safety (LL-89) and flow-engine graph checks (LL-91).

With the flow loop thread on (core/flow_loop.py), GUI-thread callers must not
mutate what the flow loop is running, and a wedged flow loop must not leave an
e-stop half done.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
from unittest.mock import create_autospec

import pytest

from glider.core import flow_loop
from glider.core.data_recorder import DataRecorder
from glider.core.flow_engine import FlowEngine
from glider.core.flow_loop import estop_entry, sync_on_flow_loop
from glider.core.hardware_manager import HardwareManager
from glider.nodes.base_node import (
    GliderNode,
    NodeCategory,
    NodeDefinition,
    PortDefinition,
    PortType,
)
from glider.nodes.flow_function_nodes import EndFunctionNode, StartFunctionNode


@pytest.fixture
async def fl():
    started = flow_loop.start(home_loop=asyncio.get_running_loop())
    yield started
    flow_loop.stop()


def _wedge(fl) -> threading.Event:
    """Block the flow loop's thread until the returned event is set."""
    release = threading.Event()
    fl.call_soon(release.wait, 10.0)
    return release


# -- sync_on_flow_loop ---------------------------------------------------------
class _Clearer:
    def __init__(self) -> None:
        self.threads: list[threading.Thread] = []

    @sync_on_flow_loop
    def clear(self) -> str:
        self.threads.append(threading.current_thread())
        return threading.current_thread().name


async def test_sync_call_runs_on_the_flow_loop_thread(fl):
    c = _Clearer()
    # From a worker thread, as the GUI thread would: blocking the test's loop
    # (the flow loop's home) is fine here, but keep the loop free anyway.
    name = await asyncio.to_thread(c.clear)
    assert name == "glider-flow-loop"


async def test_sync_call_falls_back_when_the_flow_loop_is_wedged(fl, monkeypatch):
    monkeypatch.setattr(flow_loop, "SYNC_HOP_TIMEOUT_S", 0.05)
    release = _wedge(fl)
    try:
        c = _Clearer()
        name = await asyncio.to_thread(c.clear)
        assert name != "glider-flow-loop"
        assert len(c.threads) == 1
    finally:
        release.set()
    await asyncio.sleep(0.05)
    assert len(c.threads) == 1, "the cancelled hop must not run as well"


async def test_sync_call_passes_through_without_a_flow_loop():
    assert _Clearer().clear() == threading.current_thread().name


async def test_engine_clear_cancels_flow_loop_tasks_on_the_flow_loop(fl):
    engine = FlowEngine()
    cancelled_on: list[str] = []

    async def body():
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled_on.append(threading.current_thread().name)
            raise

    async def start_body():
        engine.track_task(asyncio.ensure_future(body()))

    await fl.run(start_body())
    await asyncio.to_thread(engine.clear)  # New/Open, from another thread
    for _ in range(100):
        if cancelled_on:
            break
        await asyncio.sleep(0.01)
    assert cancelled_on == ["glider-flow-loop"]


# -- e-stop fallback -----------------------------------------------------------
class _Stopper:
    def __init__(self) -> None:
        self.ran_on: list[str] = []

    @estop_entry
    async def emergency_stop(self) -> None:
        self.ran_on.append(threading.current_thread().name)


async def test_wedged_estop_is_also_queued_on_the_flow_loop(fl, monkeypatch):
    """The local stop cannot reach flow-loop-bound devices (BLE, Harp)."""
    monkeypatch.setattr(flow_loop, "ESTOP_PING_TIMEOUT_S", 0.05)
    release = _wedge(fl)
    s = _Stopper()
    try:
        await asyncio.wait_for(s.emergency_stop(), timeout=2.0)
        assert s.ran_on == [threading.current_thread().name]
    finally:
        release.set()
    for _ in range(100):
        if len(s.ran_on) == 2:
            break
        await asyncio.sleep(0.01)
    assert s.ran_on[1] == "glider-flow-loop"


async def test_wedged_estop_stops_the_data_recorder(fl, monkeypatch, tmp_path):
    """The fallback stop on the GUI loop could not await the flow loop's
    sampling task, so the recorder stayed "recording" and refused the next run."""
    hw = create_autospec(HardwareManager, instance=True)
    hw.devices = {}
    recorder = DataRecorder(hw, output_dir=tmp_path, sample_interval=0.01)
    await fl.run(recorder.start("wedge"))
    assert recorder.is_recording

    monkeypatch.setattr(flow_loop, "ESTOP_PING_TIMEOUT_S", 0.05)
    release = _wedge(fl)
    try:

        class _Core:
            @estop_entry
            async def emergency_stop(self) -> None:
                await recorder.stop()

        await asyncio.wait_for(_Core().emergency_stop(), timeout=2.0)
        assert not recorder.is_recording
        text = recorder.file_path.read_text(encoding="utf-8")
        assert "# End Time" in text
    finally:
        release.set()


async def test_recorder_writes_are_serialized_with_stop(tmp_path):
    """record_at_frame (GUI loop) and stop (flow loop) share one csv writer."""
    hw = create_autospec(HardwareManager, instance=True)
    hw.devices = {}
    recorder = DataRecorder(hw, output_dir=tmp_path)
    recorder.set_camera_driven(True)
    await recorder.start("lock")
    assert not recorder._write_lock.locked()
    with recorder._write_lock:
        # A writer mid-row holds the lock; stop must wait for it, not close
        # the file under it.
        stopping = asyncio.ensure_future(asyncio.to_thread(asyncio.run, recorder.stop()))
        await asyncio.sleep(0.05)
        assert not stopping.done()
        assert recorder._file is not None
    await stopping
    assert recorder._file is None


# -- the multi-camera recorder's save futures -----------------------------------
async def test_saving_futures_can_be_awaited_from_another_loop(fl):
    from glider.vision.multi_video_recorder import MultiVideoRecorder

    recorder = MultiVideoRecorder.__new__(MultiVideoRecorder)
    pending: concurrent.futures.Future = concurrent.futures.Future()
    recorder._saving = {"cam": pending}

    waiting = fl.submit(recorder._wait_for_saves())  # the core, on the flow loop
    await asyncio.sleep(0.05)
    assert not waiting.done()
    pending.set_result(None)
    await asyncio.wrap_future(waiting)


# -- graph checks --------------------------------------------------------------
class _Pass(GliderNode):
    definition = NodeDefinition(
        name="_Pass",
        category=NodeCategory.LOGIC,
        inputs=[PortDefinition("in")],
        outputs=[PortDefinition("out")],
    )

    def update_event(self) -> None:
        pass


@pytest.fixture
def engine():
    FlowEngine.register_node("_Pass", _Pass)
    FlowEngine.register_node("StartFunction", StartFunctionNode)
    FlowEngine.register_node("EndFunction", EndFunctionNode)
    eng = FlowEngine()
    yield eng
    FlowEngine._node_registry.pop("_Pass", None)


def test_unknown_port_name_is_refused_not_wired_to_port_zero(engine):
    engine.create_node("a", "_Pass")
    engine.create_node("b", "_Pass")
    with pytest.raises(ValueError, match="Output port not found"):
        engine.connect_nodes("a", "no_such_port", "b", "in")
    with pytest.raises(ValueError, match="Input port not found"):
        engine.connect_nodes("a", "out", "b", "no_such_port")
    assert engine.get_connections() == []


def test_connect_nodes_types_the_wire_by_its_ports(engine):
    engine.create_node("s", "StartFunction")
    engine.create_node("e", "EndFunction")
    assert StartFunctionNode.definition.outputs[0].port_type is PortType.EXEC
    engine.connect_nodes("s", "next", "e", "exec")
    engine.create_node("a", "_Pass")
    engine.create_node("b", "_Pass")
    engine.connect_nodes("a", "out", "b", "in")
    types = sorted(c["type"] for c in engine.get_connections())
    assert types == ["data", "exec"]


def test_data_wire_cycle_is_reported(engine):
    engine.create_node("a", "_Pass")
    engine.create_node("b", "_Pass")
    engine.connect_nodes("a", "out", "b", "in")
    assert not any("loop" in e for e in engine.validate())
    engine.connect_nodes("b", "out", "a", "in")
    assert any("Data wires form a loop" in e for e in engine.validate())
