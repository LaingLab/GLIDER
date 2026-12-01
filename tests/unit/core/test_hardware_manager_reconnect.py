"""Devices after a board comes back, and "Connect" on a board that never left.

A board that reconnects has reset: an Arduino reboots when its serial port
reopens, so every pin is an unconfigured input again. The devices on it did not
reset. A DigitalOutput that was ON still says ON -- the recorder logs ON while
the pin is LOW, and the next ``toggle`` sends LOW. So whatever brings the board
back has to bring its devices back with it.

The opposite mistake is just as real: re-running ``initialize()`` on devices
that are already up, which is what "Connect" on a connected board did. Not
every device's ``initialize()`` is idempotent, and every output was forced LOW
mid-run.
"""

import pytest

from glider.core.hardware_manager import HardwareManager
from glider.hal.base_board import (
    BaseBoard,
    BoardCapabilities,
    BoardConnectionState,
    PinMode,
    PinType,
)
from glider.hal.base_device import DigitalOutputDevice


class _ResettingBoard(BaseBoard):
    """A board whose pins forget everything on every connect, like an Arduino."""

    def __init__(self, port=None, auto_reconnect=False):
        super().__init__(port, auto_reconnect)
        self.modes: dict[int, PinMode] = {}
        self.values: dict[int, bool] = {}
        self.connects = 0
        self._reconnect_interval = 0.0

    @property
    def name(self) -> str:
        return "Resetting"

    @property
    def board_type(self) -> str:
        return "resetting"

    @property
    def capabilities(self) -> BoardCapabilities:
        return BoardCapabilities(name="Resetting", pins={})

    async def connect(self) -> bool:
        if self.is_connected:  # as TelemetrixBoard: already up is a no-op
            return True
        self.connects += 1
        self.modes.clear()
        self.values.clear()
        self._set_state(BoardConnectionState.CONNECTED)
        return True

    async def disconnect(self) -> None:
        self._set_state(BoardConnectionState.DISCONNECTED)

    async def set_pin_mode(self, pin, mode, pin_type=PinType.DIGITAL) -> None:
        self.modes[pin] = mode

    async def write_digital(self, pin: int, value: bool) -> None:
        if not self.is_connected:
            raise RuntimeError("Board not connected")
        self.values[pin] = value

    async def read_digital(self, pin: int) -> bool:
        return self.values.get(pin, False)

    async def write_analog(self, pin: int, value: int) -> None:
        self.values[pin] = bool(value)

    async def read_analog(self, pin: int) -> int:
        return 0

    def drop(self) -> None:
        """The cable is pulled: the link is lost, nothing is shut down."""
        self._set_state(BoardConnectionState.DISCONNECTED)


@pytest.fixture
def manager(monkeypatch):
    monkeypatch.setitem(HardwareManager._driver_registry, "resetting", _ResettingBoard)
    hm = HardwareManager()
    hm.add_board("b", "resetting", auto_reconnect=True)
    hm.add_device("led", "DigitalOutput", "b", pin=13)
    return hm


async def _running_led(manager):
    board = manager.get_board("b")
    await manager.connect_board("b")
    await manager.initialize_board_devices("b")
    led = manager.get_device("led")
    assert isinstance(led, DigitalOutputDevice)
    await led.turn_on()
    assert led.state is True and board.values[13] is True
    return board, led


async def test_auto_reconnect_reinitializes_the_boards_devices(manager):
    board, led = await _running_led(manager)

    board.drop()
    await board._attempt_reconnect()

    assert board.connects == 2
    # The reset board has its pin back as an output, driven to the safe level...
    assert board.modes[13] is PinMode.OUTPUT
    assert board.values[13] is False
    # ...and the device agrees with it, so a toggle turns it ON, not OFF.
    assert led.state is False
    assert led.is_initialized
    await led.toggle()
    assert board.values[13] is True


async def test_manual_connect_after_a_passive_drop_reinitializes_too(manager):
    board, led = await _running_led(manager)

    board.drop()
    await manager.connect_board("b")
    await manager.initialize_board_devices("b")

    assert board.modes[13] is PinMode.OUTPUT
    assert led.state is False


async def test_a_device_that_was_never_initialized_is_left_to_the_caller(manager):
    board = manager.get_board("b")
    board.drop()
    await board._attempt_reconnect()
    assert not manager.get_device("led").is_initialized
    assert board.modes == {}


async def test_connect_on_a_connected_board_does_not_reinitialize(manager, monkeypatch):
    board, led = await _running_led(manager)
    calls = []
    real = DigitalOutputDevice.initialize

    async def counting(self):
        calls.append(self.id)
        await real(self)

    monkeypatch.setattr(DigitalOutputDevice, "initialize", counting)

    await manager.connect_board("b")
    assert await manager.initialize_board_devices("b") == {}
    assert await manager.initialize_all_devices() == {"led": True}

    assert calls == []
    # Still ON: nothing forced it LOW mid-run.
    assert led.state is True and board.values[13] is True


async def test_initialize_board_devices_brings_up_the_uninitialized_ones(manager):
    await manager.connect_board("b")
    assert await manager.initialize_board_devices("b") == {"led": True}
    assert manager.get_device("led").is_initialized
