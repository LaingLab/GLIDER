"""TelemetrixBoard end to end on a fake telemetrix-aio library.

The other Telemetrix tests swap out TelemetrixThread. These keep the real one,
with its own thread, event loop, timeouts and link-loss detection, and replace
only the TelemetrixAIO object at the bottom. The fake is built from the real
class: it answers only the coroutine methods telemetrix-aio actually has, so
calling a method the library lacks fails here as it would against an Arduino.

Unplugging is simulated the way it happens: the library's serial reader task
(``the_task``) dies, while writes keep "succeeding" silently.
"""

import asyncio
import inspect
import logging
from unittest.mock import patch

import pytest

telemetrix_aio = pytest.importorskip("telemetrix_aio.telemetrix_aio")

from glider.hal.base_board import BoardConnectionState, PinMode, PinType  # noqa: E402
from glider.hal.boards.telemetrix_board import TelemetrixBoard  # noqa: E402

REAL_TMX = telemetrix_aio.TelemetrixAIO


class FakeTelemetrixAIO:
    """Records calls; refuses anything the real TelemetrixAIO does not define."""

    instances: list["FakeTelemetrixAIO"] = []
    fail_start: Exception | None = None

    def __init__(self, *args, **kwargs):
        self.init_kwargs = kwargs
        self.calls: list[tuple] = []
        self.callbacks: dict[int, object] = {}
        self.the_task = None
        self.shutdown_flag = False
        self.loop: asyncio.AbstractEventLoop | None = None
        FakeTelemetrixAIO.instances.append(self)

    async def start_aio(self):
        if FakeTelemetrixAIO.fail_start is not None:
            raise FakeTelemetrixAIO.fail_start
        self.loop = asyncio.get_running_loop()
        # Stands in for the serial reader task, which dies with the port.
        self.the_task = self.loop.create_future()

    async def shutdown(self):
        self.shutdown_flag = True
        if self.the_task is not None and not self.the_task.done():
            self.the_task.cancel()

    def __getattr__(self, name):
        member = getattr(REAL_TMX, name)  # AttributeError if the library lacks it
        if not inspect.iscoroutinefunction(member):
            raise AttributeError(name)

        async def call(*args, **kwargs):
            self.calls.append((name, *args))
            if "callback" in kwargs:
                self.callbacks[args[0]] = kwargs["callback"]

        return call

    # -- test hooks (thread-safe: they hop onto the telemetrix thread's loop) --

    def report(self, channel: int, data: list) -> None:
        """Deliver a firmware report to the callback registered for a channel."""
        cb = self.callbacks[channel]
        asyncio.run_coroutine_threadsafe(cb(data), self.loop).result(timeout=2)

    def unplug(self) -> None:
        def _die():
            self.the_task.set_exception(OSError(6, "Device not configured"))

        self.loop.call_soon_threadsafe(_die)


@pytest.fixture
def fake_lib():
    FakeTelemetrixAIO.instances = []
    FakeTelemetrixAIO.fail_start = None
    with patch.object(telemetrix_aio, "TelemetrixAIO", FakeTelemetrixAIO):
        yield FakeTelemetrixAIO
    FakeTelemetrixAIO.fail_start = None


@pytest.fixture
async def board(fake_lib):
    b = TelemetrixBoard(port="COM9", auto_reconnect=False)
    assert await b.connect() is True
    yield b
    await b.disconnect()


def _tmx(fake_lib) -> FakeTelemetrixAIO:
    return fake_lib.instances[-1]


async def _until(predicate, timeout=2.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.01)


def test_fake_refuses_methods_the_library_lacks():
    fake = FakeTelemetrixAIO()
    with pytest.raises(AttributeError):
        fake.digital_read  # noqa: B018 - not part of telemetrix-aio
    assert inspect.iscoroutinefunction(fake.digital_write)


async def test_connect_runs_the_real_worker_thread(board, fake_lib):
    thread = board._telemetrix_thread
    assert board.is_connected
    assert thread._thread.is_alive()
    assert _tmx(fake_lib).init_kwargs["com_port"] == "COM9"

    await board.disconnect()

    assert board._telemetrix_thread is None
    assert thread._thread is None  # joined and dropped
    assert _tmx(fake_lib).shutdown_flag is True
    assert board.state == BoardConnectionState.DISCONNECTED


async def test_failed_handshake_reports_error_without_leaking_a_thread(fake_lib):
    fake_lib.fail_start = OSError("could not open port 'COM9'")
    board = TelemetrixBoard(port="COM9", auto_reconnect=False)
    errors = []
    board.register_error_callback(errors.append)

    assert await board.connect() is False

    assert board.state == BoardConnectionState.ERROR
    assert board._telemetrix_thread is None
    assert [str(e) for e in errors] == ["could not open port 'COM9'"]


async def test_digital_write_goes_through_the_library(board, fake_lib):
    await board.set_pin_mode(13, PinMode.OUTPUT)
    await board.write_digital(13, True)
    await board.write_digital(13, False)

    assert _tmx(fake_lib).calls == [
        ("set_pin_mode_digital_output", 13),
        ("digital_write", 13, 1),
        ("digital_write", 13, 0),
    ]


async def test_pwm_zero_forces_the_pin_low_then_pwm_comes_back(board, fake_lib):
    await board.set_pin_mode(5, PinMode.OUTPUT, PinType.PWM)
    tmx = _tmx(fake_lib)

    tmx.calls.clear()
    await board.write_analog(5, 0)
    assert tmx.calls == [
        ("analog_write", 5, 0),
        ("set_pin_mode_digital_output", 5),
        ("digital_write", 5, 0),
    ]

    tmx.calls.clear()
    await board.write_analog(5, 200)
    assert tmx.calls == [("set_pin_mode_analog_output", 5), ("analog_write", 5, 200)]


async def test_input_reports_reach_callbacks_and_read_digital(board, fake_lib, caplog):
    seen = []
    board.register_callback(2, lambda pin, value: seen.append((pin, value)))
    await board.set_pin_mode(2, PinMode.INPUT)
    tmx = _tmx(fake_lib)

    # telemetrix digital report: [report type, pin, value, timestamp]
    tmx.report(2, [2, 2, 1, 0.0])
    await _until(lambda: seen)
    tmx.calls.clear()

    with caplog.at_level(logging.ERROR):
        assert await board.read_digital(2) is True

    assert seen == [(2, True)]
    # Served from the reported value: no library call, no error logged
    # (it used to call a digital_read telemetrix-aio does not have).
    assert tmx.calls == []
    assert caplog.records == []


async def test_pullup_input_reads_the_wire_level(board, fake_lib):
    # Same contract as PiGPIOBoard: the level, so a button to ground on an
    # INPUT_PULLUP pin reads LOW while pressed.
    seen = []
    board.register_callback(4, lambda pin, value: seen.append(value))
    await board.set_pin_mode(4, PinMode.INPUT_PULLUP)
    tmx = _tmx(fake_lib)
    assert tmx.calls == [("set_pin_mode_digital_input_pullup", 4)]

    tmx.report(4, [2, 4, 0, 0.0])
    await _until(lambda: seen)
    assert await board.read_digital(4) is False
    tmx.report(4, [2, 4, 1, 0.0])
    await _until(lambda: len(seen) == 2)
    assert await board.read_digital(4) is True
    assert seen == [False, True]


async def test_analog_reports_land_on_the_board_pin(board, fake_lib):
    await board.set_pin_mode(15, PinMode.INPUT, PinType.ANALOG)  # A1 on an Uno
    tmx = _tmx(fake_lib)
    assert tmx.calls == [("set_pin_mode_analog_input", 1)]

    # analog report: [report type, channel, value, timestamp]
    tmx.report(1, [3, 1, 700, 0.0])

    assert await board.read_analog(15) == 700


async def test_emergency_stop_drives_outputs_low(board, fake_lib):
    await board.set_pin_mode(13, PinMode.OUTPUT)
    await board.set_pin_mode(6, PinMode.OUTPUT, PinType.PWM)
    await board.set_pin_mode(2, PinMode.INPUT)
    await board.write_digital(13, True)
    await board.write_analog(6, 255)
    tmx = _tmx(fake_lib)
    tmx.calls.clear()

    await board.emergency_stop()

    assert ("digital_write", 13, 0) in tmx.calls
    assert ("analog_write", 6, 0) in tmx.calls
    assert ("digital_write", 6, 0) in tmx.calls
    assert not any(call[1] == 2 for call in tmx.calls)  # inputs untouched


async def test_unplug_is_detected_and_writes_stop(board, fake_lib):
    await board.set_pin_mode(13, PinMode.OUTPUT)
    await board.write_digital(13, True)

    _tmx(fake_lib).unplug()
    await _until(lambda: not board.is_connected)

    assert board.state == BoardConnectionState.DISCONNECTED
    assert board._pin_values == {}  # stale once the Arduino resets
    with pytest.raises(RuntimeError, match="not connected"):
        await board.write_digital(13, True)


async def test_unplug_then_auto_reconnect_brings_the_board_back(fake_lib):
    board = TelemetrixBoard(port="COM9", auto_reconnect=True)
    board._reconnect_interval = 0.01
    states = []
    board.register_state_callback(states.append)
    try:
        assert await board.connect() is True
        first = _tmx(fake_lib)

        first.unplug()
        await _until(lambda: not board.is_connected)
        await _until(lambda: board.state == BoardConnectionState.CONNECTED, timeout=5)

        assert len(fake_lib.instances) == 2  # a fresh library object, a fresh port
        assert board.is_connected
        assert BoardConnectionState.RECONNECTING in states
    finally:
        await board.disconnect()
