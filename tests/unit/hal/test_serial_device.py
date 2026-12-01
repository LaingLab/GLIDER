"""Tests for the GenericSerialDevice HAL device type.

The device lazy-imports ``serial`` (pyserial) inside ``initialize()``. Tests
that need a working port inject a fake ``serial`` module into ``sys.modules`` so
the import resolves to a mock regardless of whether a real port exists; the
"missing library" test forces that import to fail.
"""

import asyncio
import sys
import time
from unittest.mock import MagicMock

import pytest

from glider.hal.base_device import DeviceConfig
from glider.hal.devices.serial_device import GenericSerialDevice


class _FakeBoard:
    """Minimal board stand-in exposing the bits the device touches."""

    def __init__(self):
        self.id = "fake_board"


def _make_device(settings=None, name=None):
    config = DeviceConfig(pins={}, settings=settings or {})
    return GenericSerialDevice(_FakeBoard(), config, name=name or "ser")


@pytest.fixture
def fake_serial(monkeypatch):
    """Inject a fake ``serial`` module; yield (module, mock Serial instance)."""
    module = MagicMock(name="serial")
    ser = MagicMock(name="Serial_instance")
    module.Serial.return_value = ser
    monkeypatch.setitem(sys.modules, "serial", module)
    return module, ser


async def _initialized(settings=None, *, name=None):
    device = _make_device(settings={"port": "/dev/ttyFAKE", **(settings or {})}, name=name)
    await device.initialize()
    return device


# --- Identity / configuration -------------------------------------------------


def test_device_type_is_generic_serial():
    assert _make_device().device_type == "GenericSerial"


def test_requires_no_gpio_pins():
    assert _make_device().required_pins == []


def test_settings_defaults():
    d = _make_device()
    assert d.port == ""
    assert d.baudrate == 9600
    assert d._bytesize == 8
    assert d._parity == "N"
    assert d._stopbits == 1
    assert d._terminator == "\n"
    assert d._encoding == "utf-8"
    assert d.is_streaming is False


def test_settings_parsed_from_config():
    d = _make_device(
        settings={
            "port": "COM3",
            "baudrate": 115200,
            "bytesize": 7,
            "parity": "E",
            "stopbits": 2,
            "terminator": "\r",
            "stream": True,
        }
    )
    assert d.port == "COM3"
    assert d.baudrate == 115200
    assert d._bytesize == 7
    assert d._parity == "E"
    assert d._stopbits == 2
    assert d._terminator == "\r"
    assert d.is_streaming is True


def test_actions_surface():
    assert set(_make_device().actions) == {"write", "read_line", "query", "read"}


# --- Validation ---------------------------------------------------------------


@pytest.mark.parametrize(
    "settings",
    [
        {"baudrate": 0},
        {"baudrate": -1},
        {"bytesize": 9},
        {"parity": "Z"},
        {"stopbits": 3},
        {"timeout": -0.5},
    ],
)
def test_invalid_settings_raise_valueerror(settings):
    with pytest.raises(ValueError):
        _make_device(settings=settings)


# --- Lifecycle ----------------------------------------------------------------


async def test_initialize_requires_port(fake_serial):
    device = _make_device(settings={"port": ""})
    with pytest.raises(ValueError, match="port"):
        await device.initialize()


async def test_initialize_opens_port_with_configured_params(fake_serial):
    module, _ser = fake_serial
    await _initialized(settings={"baudrate": 19200, "parity": "E", "stopbits": 2})
    module.Serial.assert_called_once()
    kwargs = module.Serial.call_args.kwargs
    assert kwargs["port"] == "/dev/ttyFAKE"
    assert kwargs["baudrate"] == 19200
    assert kwargs["parity"] == "E"
    assert kwargs["stopbits"] == 2


async def test_initialize_without_pyserial_raises_runtimeerror(monkeypatch):
    monkeypatch.setitem(sys.modules, "serial", None)
    device = _make_device(settings={"port": "/dev/ttyFAKE"})
    with pytest.raises(RuntimeError, match="pyserial"):
        await device.initialize()


async def test_shutdown_closes_port(fake_serial):
    _module, ser = fake_serial
    device = await _initialized()
    await device.shutdown()
    assert not device.is_initialized
    ser.close.assert_called_once()


async def test_shutdown_without_initialize_is_safe():
    device = _make_device()
    await device.shutdown()  # must not raise
    assert not device.is_initialized


async def test_shutdown_clears_initialized_even_if_close_raises(fake_serial):
    _module, ser = fake_serial
    ser.close.side_effect = OSError("port already gone")
    device = await _initialized()
    await device.shutdown()  # close() raising must not leave us initialized
    assert not device.is_initialized


# --- Request/response actions -------------------------------------------------


async def test_write_appends_terminator_and_flushes(fake_serial):
    _module, ser = fake_serial
    device = await _initialized()
    await device.write("MEAS?")
    ser.write.assert_called_once_with(b"MEAS?\n")
    ser.flush.assert_called_once()


async def test_write_does_not_double_terminate(fake_serial):
    _module, ser = fake_serial
    device = await _initialized()
    await device.write("ON\n")
    ser.write.assert_called_once_with(b"ON\n")


async def test_write_none_raises_valueerror(fake_serial):
    device = await _initialized()
    with pytest.raises(ValueError):
        await device.write(None)


async def test_read_line_reads_until_terminator_and_strips(fake_serial):
    _module, ser = fake_serial
    ser.read_until.return_value = b"42.5\r\n"
    device = await _initialized()
    assert await device.read_line() == "42.5"
    ser.read_until.assert_called_once_with(b"\n")


async def test_query_writes_then_reads(fake_serial):
    _module, ser = fake_serial
    ser.read_until.return_value = b"OK\n"
    device = await _initialized()
    assert await device.query("STATUS?") == "OK"
    ser.write.assert_called_once_with(b"STATUS?\n")


async def test_action_before_initialize_raises_runtimeerror():
    device = _make_device(settings={"port": "/dev/ttyFAKE"})
    with pytest.raises(RuntimeError, match="not initialized"):
        await device.write("x")


async def test_execute_action_write_zero_is_sent(fake_serial):
    _module, ser = fake_serial
    device = await _initialized()
    await device.execute_action("write", 0)  # a wired 0 must still be written
    ser.write.assert_called_once_with(b"0\n")


# --- Streaming ----------------------------------------------------------------


async def test_get_state_none_before_any_sample():
    device = _make_device(settings={"port": "/dev/ttyFAKE", "stream": True})
    assert await device.get_state() is None


async def test_get_state_returns_fresh_cached_line():
    device = _make_device(settings={"port": "/dev/ttyFAKE", "stream": True})
    device._latest = ("weight=12.3", time.perf_counter())
    assert await device.get_state() == "weight=12.3"


async def test_get_state_none_when_sample_is_stale():
    device = _make_device(settings={"port": "/dev/ttyFAKE", "stream": True})
    device._latest = ("old", time.perf_counter() - 999)
    assert await device.get_state() is None


async def test_streaming_reader_thread_starts_and_stops(fake_serial):
    _module, ser = fake_serial
    # read_until idles (returns empty after a short "timeout") so the loop keeps
    # re-checking the stop event without spinning the CPU.
    ser.read_until.side_effect = lambda *a, **k: (time.sleep(0.005) or b"")
    device = await _initialized(settings={"stream": True})
    assert device._thread is not None and device._thread.is_alive()
    await device.shutdown()
    assert device._thread is None
    ser.close.assert_called_once()


async def test_streaming_reader_caches_a_framed_line(fake_serial):
    _module, ser = fake_serial
    lines = [b"reading=7\n"]

    def _read_until(*_a, **_k):
        if lines:
            return lines.pop(0)
        time.sleep(0.005)
        return b""

    ser.read_until.side_effect = _read_until
    device = await _initialized(settings={"stream": True})
    # Give the reader thread a moment to consume the queued line.
    for _ in range(50):
        if await device.get_state() is not None:
            break
        await asyncio.sleep(0.01)
    assert await device.get_state() == "reading=7"
    await device.shutdown()


# --- apply_settings -----------------------------------------------------------


def test_apply_settings_updates_caches_and_config():
    d = _make_device(settings={"port": "COM1", "baudrate": 9600})
    d.apply_settings({"baudrate": 115200, "port": "COM7"})
    assert d.baudrate == 115200
    assert d.port == "COM7"
    assert d._config.settings["baudrate"] == 115200


def test_apply_settings_rejects_invalid_without_partial_apply():
    d = _make_device(settings={"baudrate": 9600})
    with pytest.raises(ValueError):
        d.apply_settings({"baudrate": -5})
    assert d.baudrate == 9600  # unchanged


async def test_apply_settings_while_initialized_saves_but_keeps_live_caches(fake_serial):
    # #B5: flipping stream (or any conn param) on a live device would desync the
    # reader thread from the flag, so a live edit only records to config.settings.
    device = await _initialized(settings={"stream": False, "baudrate": 9600})
    device.apply_settings({"stream": True, "baudrate": 115200})
    assert device._config.settings["baudrate"] == 115200  # saved to file
    assert device.baudrate == 9600  # live cache unchanged
    assert device.is_streaming is False  # reader-thread state not desynced


# --- review fixes -------------------------------------------------------------


async def test_read_line_raises_on_incomplete_frame(fake_serial):
    # #4: read_until returns partial bytes (no terminator) on a timeout; that
    # must raise, not be recorded as a truncated value.
    _module, ser = fake_serial
    ser.read_until.return_value = b"23.4"  # no trailing \n
    device = await _initialized()
    with pytest.raises(RuntimeError, match="incomplete read"):
        await device.read_line()


async def test_streaming_reader_discards_partial_frame(fake_serial):
    # #4: a partial frame in the reader loop is discarded, never cached.
    _module, ser = fake_serial
    ser.read_until.side_effect = [b"12.3"]  # partial, then StopIteration -> handled

    def _read_until(*_a, **_k):
        import time as _t

        _t.sleep(0.005)
        return b"12.3"  # always partial

    ser.read_until.side_effect = _read_until
    device = await _initialized(settings={"stream": True})
    for _ in range(20):
        await asyncio.sleep(0.01)
    assert await device.get_state() is None  # nothing complete was cached
    await device.shutdown()


async def test_streaming_reader_drops_tail_after_partial_frame(fake_serial):
    # B7: "2" timed out mid-line; its tail "3.14\n" must not be cached as a sample.
    _module, ser = fake_serial
    lines = [b"2", b"3.14\n", b"23.15\n"]
    consumed = []

    def _read_until(*_a, **_k):
        if lines:
            consumed.append(lines.pop(0))
            return consumed[-1]
        time.sleep(0.005)
        return b""

    ser.read_until.side_effect = _read_until
    device = await _initialized(settings={"stream": True})
    for _ in range(50):
        if await device.get_state() is not None:
            break
        await asyncio.sleep(0.01)
    assert await device.get_state() == "23.15"
    await device.shutdown()


async def test_request_response_drops_stale_input(fake_serial):
    # B7: query() flushes stale input before writing; an incomplete read flushes
    # its tail so it is not returned as the next reply.
    _module, ser = fake_serial
    ser.read_until.return_value = b"ok\n"
    device = await _initialized()
    assert await device.query("MEAS?") == "ok"
    assert ser.reset_input_buffer.call_count == 1
    ser.read_until.return_value = b"23"
    with pytest.raises(RuntimeError, match="incomplete read"):
        await device.read_line()
    assert ser.reset_input_buffer.call_count == 2


async def test_initialize_sets_write_timeout(fake_serial):
    # B2: an unbounded write would hold the port lock past shutdown's budget.
    module, _ser = fake_serial
    await _initialized()
    assert module.Serial.call_args.kwargs["write_timeout"] > 0


async def test_shutdown_cancels_blocking_read_before_taking_lock(fake_serial):
    # B2: a request/response read blocks up to the user timeout while holding
    # the port lock; shutdown must cancel it so close() runs promptly.
    _module, ser = fake_serial
    import threading

    released = threading.Event()

    def _blocking_read(*_a, **_k):
        released.wait(5)
        return b""

    ser.read_until.side_effect = _blocking_read
    ser.cancel_read.side_effect = released.set
    device = await _initialized(settings={"timeout": 60})
    read_task = asyncio.create_task(device.read_line())
    await asyncio.sleep(0.05)
    await asyncio.wait_for(device.shutdown(), timeout=2.0)
    ser.close.assert_called_once()
    with pytest.raises(RuntimeError):
        await read_task


async def test_write_comma_joins_multiple_args(fake_serial):
    # #5: node comma-split "SET,1,2" -> write("SET",1,2) must round-trip.
    _module, ser = fake_serial
    device = await _initialized()
    await device.execute_action("write", "SET", 1, 2)
    ser.write.assert_called_once_with(b"SET,1,2\n")


async def test_streaming_reader_timeout_is_clamped(fake_serial):
    # #6/C5: a huge user timeout must not become the reader's stop-latency.
    _module, ser = fake_serial
    ser.read_until.side_effect = lambda *a, **k: (__import__("time").sleep(0.005) or b"")
    device = await _initialized(settings={"stream": True, "timeout": 60.0})
    assert ser.timeout <= 1.0  # MAX_READER_TIMEOUT_S
    await device.shutdown()


async def test_action_after_shutdown_raises(fake_serial):
    # #3: write re-checks state under the port lock, so it can't use a closed port.
    _module, ser = fake_serial
    device = await _initialized()
    await device.shutdown()
    with pytest.raises(RuntimeError, match="not initialized"):
        await device.write("x")
    ser.write.assert_not_called()


# --- Serialization / registry -------------------------------------------------


def test_to_dict_round_trips_through_from_dict():
    device = _make_device(settings={"port": "COM3", "baudrate": 57600}, name="scale")
    data = device.to_dict()
    assert data["device_type"] == "GenericSerial"
    rebuilt = GenericSerialDevice.from_dict(data, _FakeBoard())
    assert rebuilt.port == "COM3"
    assert rebuilt.baudrate == 57600
    assert rebuilt.name == "scale"
    assert rebuilt.id == device.id


def test_registered_in_device_registry():
    from glider.hal.base_device import DEVICE_REGISTRY

    assert DEVICE_REGISTRY.get("GenericSerial") is GenericSerialDevice


def test_create_device_from_dict_builds_generic_serial():
    from glider.hal.base_device import create_device_from_dict

    data = {
        "id": "ser_1",
        "device_type": "GenericSerial",
        "name": "x",
        "board_id": "b",
        "config": {"pins": {}, "settings": {"port": "COM4"}},
    }
    device = create_device_from_dict(data, _FakeBoard())
    assert isinstance(device, GenericSerialDevice)
    assert device.port == "COM4"


def test_exported_from_devices_package():
    from glider.hal import devices

    assert devices.GenericSerialDevice is GenericSerialDevice


# --- a port that goes away ----------------------------------------------------


class _FakeSerialError(OSError):
    """pyserial's SerialException is an IOError (OSError) subclass."""


async def _wait_for_reader_exit(device, timeout=3.0):
    deadline = time.perf_counter() + timeout
    while device._thread is not None and device._thread.is_alive():
        assert time.perf_counter() < deadline, "reader thread never stopped"
        await asyncio.sleep(0.01)


async def test_reader_stops_once_when_the_usb_device_disconnects(fake_serial, caplog):
    # What pyserial raises on Linux, forever, after a USB serial device goes.
    _module, ser = fake_serial
    ser.read_until.side_effect = _FakeSerialError(
        "device reports readiness to read but returned no data "
        "(device disconnected or multiple access on port?)"
    )
    with caplog.at_level("DEBUG", logger="glider.hal.devices.serial_device"):
        device = await _initialized(settings={"stream": True})
        await _wait_for_reader_exit(device)
    assert ser.read_until.call_count == 1
    errors = [r for r in caplog.records if r.levelname == "ERROR"]
    assert len(errors) == 1 and "is gone" in errors[0].getMessage()
    await device.shutdown()


async def test_reader_stops_on_eio(fake_serial):
    import errno as _errno

    _module, ser = fake_serial
    ser.read_until.side_effect = OSError(_errno.EIO, "Input/output error")
    device = await _initialized(settings={"stream": True})
    await _wait_for_reader_exit(device)
    assert ser.read_until.call_count == 1
    await device.shutdown()


async def test_reader_gives_up_after_repeated_unknown_errors(fake_serial, caplog, monkeypatch):
    import glider.hal.devices.serial_device as serial_device

    monkeypatch.setattr(serial_device, "READER_GIVE_UP", 3)
    _module, ser = fake_serial
    ser.read_until.side_effect = RuntimeError("glitch")
    with caplog.at_level("DEBUG", logger="glider.hal.devices.serial_device"):
        device = await _initialized(settings={"stream": True})
        await _wait_for_reader_exit(device)
    assert ser.read_until.call_count == 3
    # One traceback, then quiet repeats, then one "gone".
    tracebacks = [r for r in caplog.records if r.exc_info]
    assert len(tracebacks) == 1
    assert sum("is gone" in r.getMessage() for r in caplog.records) == 1
    await device.shutdown()


async def test_a_glitch_between_good_lines_does_not_stop_the_reader(fake_serial, monkeypatch):
    import glider.hal.devices.serial_device as serial_device

    monkeypatch.setattr(serial_device, "READER_GIVE_UP", 2)
    _module, ser = fake_serial
    # error, line, error, line, ...: never two errors in a row.
    script = [RuntimeError("glitch"), b"a\n"] * 3

    def _read_until(*_a, **_k):
        if script:
            item = script.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        time.sleep(0.005)
        return b""

    ser.read_until.side_effect = _read_until
    device = await _initialized(settings={"stream": True})
    deadline = time.perf_counter() + 3.0
    while script:
        assert time.perf_counter() < deadline
        await asyncio.sleep(0.01)
    assert device._thread is not None and device._thread.is_alive()
    await device.shutdown()


@pytest.mark.asyncio
async def test_unplugged_port_reads_as_disconnected(fake_serial):
    """The serial board never drops, so the device has to notice its own port."""
    from glider.hal.base_board import ConnectionState

    device = await _initialized()
    present = [True]
    device._port_present = lambda: present[0]
    device._port_listed = True
    notified = []
    device.set_link_state_callback(lambda d: notified.append(d.link_state))

    assert device.owns_link
    await device.poll_link()
    assert device.link_state is ConnectionState.CONNECTED and notified == []

    present[0] = False
    await device.poll_link()
    assert notified == [ConnectionState.DISCONNECTED]


@pytest.mark.asyncio
async def test_a_replugged_port_stays_disconnected_until_reinitialized(fake_serial):
    """The handle opened before the unplug is dead; the port coming back does
    not revive it, so the link must not read Connected on it."""
    from glider.hal.base_board import ConnectionState

    device = await _initialized()
    present = [True]
    device._port_present = lambda: present[0]
    device._port_listed = True
    notified = []
    device.set_link_state_callback(lambda d: notified.append(d.link_state))

    present[0] = False
    await device.poll_link()
    present[0] = True
    await device.poll_link()
    assert device.link_state is ConnectionState.DISCONNECTED
    assert notified == [ConnectionState.DISCONNECTED]

    # Re-initializing opens a fresh handle, and only that clears it.
    await device.shutdown()
    await device.initialize()
    device._port_present = lambda: present[0]
    assert device.link_state is ConnectionState.CONNECTED
    await device.shutdown()


@pytest.mark.asyncio
async def test_unlisted_port_is_never_judged(fake_serial):
    """A pty or loop:// URL is never enumerated; absence proves nothing."""
    from glider.hal.base_board import ConnectionState

    device = await _initialized()
    device._port_listed = False
    device._port_present = lambda: False
    await device.poll_link()
    assert device.link_state is ConnectionState.CONNECTED
