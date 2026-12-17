"""PiGPIOBoard end to end on gpiozero's mock pins (no Raspberry Pi needed).

gpiozero ships a MockFactory whose pins behave like real ones: outputs record
their state, inputs can be driven high and low (firing gpiozero's edge
callbacks), PWM pins record duty cycle and frequency, and a pin can only be
claimed by one device at a time. Running the real board on it covers the
gpiozero calls themselves, which hand-written fakes cannot.
"""

import asyncio

import pytest

gpiozero = pytest.importorskip("gpiozero")
from gpiozero.pins.mock import MockFactory, MockPWMPin  # noqa: E402

from glider.hal.base_board import PinMode, PinType  # noqa: E402
from glider.hal.boards.pi_gpio_board import PiGPIOBoard  # noqa: E402


@pytest.fixture
def pins():
    """Install a fresh PWM-capable mock pin factory for one test."""
    previous = gpiozero.Device.pin_factory
    factory = MockFactory(pin_class=MockPWMPin)
    gpiozero.Device.pin_factory = factory
    yield factory
    factory.reset()
    gpiozero.Device.pin_factory = previous


@pytest.fixture
async def board(pins):
    b = PiGPIOBoard(auto_reconnect=False)
    assert await b.connect() is True
    yield b
    await b.disconnect()


async def _drain():
    """Let call_soon_threadsafe callbacks from gpiozero edges run."""
    for _ in range(3):
        await asyncio.sleep(0)


async def test_digital_output_drives_the_pin(board, pins):
    await board.set_pin_mode(17, PinMode.OUTPUT)

    await board.write_digital(17, True)
    assert pins.pin(17).state == 1
    await board.write_digital(17, False)
    assert pins.pin(17).state == 0


async def test_input_edges_reach_board_callbacks(board, pins):
    seen = []
    board.register_callback(27, lambda pin, value: seen.append((pin, value)))
    await board.set_pin_mode(27, PinMode.INPUT)

    pins.pin(27).drive_high()
    await _drain()
    pins.pin(27).drive_low()
    await _drain()

    assert seen == [(27, 1), (27, 0)]


async def test_read_digital_reads_the_pin(board, pins):
    await board.set_pin_mode(27, PinMode.INPUT)

    pins.pin(27).drive_high()
    assert await board.read_digital(27) is True
    pins.pin(27).drive_low()
    assert await board.read_digital(27) is False


@pytest.mark.parametrize(
    "mode, pull",
    [
        (PinMode.INPUT, "down"),
        (PinMode.INPUT_PULLUP, "up"),
        (PinMode.INPUT_PULLDOWN, "down"),
    ],
)
async def test_input_modes_set_the_pull_resistor(board, pins, mode, pull):
    await board.set_pin_mode(22, mode)
    assert pins.pin(22).pull == pull


INPUT_MODES = [PinMode.INPUT, PinMode.INPUT_PULLUP, PinMode.INPUT_PULLDOWN]


@pytest.mark.parametrize("mode", INPUT_MODES)
async def test_inputs_read_the_wire_level_in_every_mode(board, pins, mode):
    # The level, as Telemetrix reports it on an Arduino -- not gpiozero's
    # active state, which is inverted for a pull-up input. A button to ground
    # on an INPUT_PULLUP pin reads LOW while pressed on both boards.
    await board.set_pin_mode(22, mode)

    pins.pin(22).drive_low()
    assert await board.read_digital(22) is False
    pins.pin(22).drive_high()
    assert await board.read_digital(22) is True


@pytest.mark.parametrize("mode", INPUT_MODES)
async def test_input_callbacks_report_the_wire_level_in_every_mode(board, pins, mode):
    seen = []
    board.register_callback(22, lambda pin, value: seen.append(value))
    await board.set_pin_mode(22, mode)
    # Start from the opposite of the first edge so both edges fire.
    pins.pin(22).drive_high()
    await _drain()
    seen.clear()

    pins.pin(22).drive_low()
    await _drain()
    pins.pin(22).drive_high()
    await _drain()

    assert seen == [0, 1]


async def test_pwm_value_maps_0_255_to_duty_cycle(board, pins):
    # base_device configures PWM pins as OUTPUT + PWM.
    await board.set_pin_mode(18, PinMode.OUTPUT, PinType.PWM)

    await board.write_analog(18, 128)
    assert pins.pin(18).state == pytest.approx(128 / 255)
    await board.write_analog(18, 255)
    assert pins.pin(18).state == pytest.approx(1.0)


@pytest.mark.parametrize(
    "angle, pulse_ms",
    [(0, 1.0), (90, 1.5), (180, 2.0)],
)
async def test_servo_angle_maps_to_pulse_width(board, pins, angle, pulse_ms):
    await board.set_pin_mode(12, PinMode.OUTPUT, PinType.SERVO)

    await board.write_servo(12, angle)

    # gpiozero's default servo: 50 Hz, 1-2 ms pulse, so duty = pulse / 20 ms.
    assert pins.pin(12).frequency == 50
    assert pins.pin(12).state == pytest.approx(pulse_ms / 20.0)


async def test_reconfiguring_a_pin_releases_the_old_device(board, pins):
    await board.set_pin_mode(17, PinMode.OUTPUT)
    # A second gpiozero device on the same pin raises GPIOPinInUse unless the
    # board closed the first one.
    await board.set_pin_mode(17, PinMode.INPUT)
    pins.pin(17).drive_high()
    assert await board.read_digital(17) is True


async def test_emergency_stop_makes_every_output_safe(board, pins):
    await board.set_pin_mode(5, PinMode.OUTPUT)
    await board.set_pin_mode(18, PinMode.OUTPUT, PinType.PWM)
    await board.set_pin_mode(12, PinMode.OUTPUT, PinType.SERVO)
    await board.write_digital(5, True)
    await board.write_analog(18, 255)
    await board.write_servo(12, 180)

    await board.emergency_stop()

    assert pins.pin(5).state == 0
    assert pins.pin(18).state == 0
    # The servo is released (no pulses), not driven to its centre position:
    # gpiozero's Servo has no off(), and value 0 means centre.
    assert board._devices[12].value is None
    assert pins.pin(12).state == 0


async def test_emergency_stop_leaves_inputs_alone(board, pins):
    await board.set_pin_mode(27, PinMode.INPUT_PULLUP)
    await board.set_pin_mode(5, PinMode.OUTPUT)
    await board.write_digital(5, True)

    await board.emergency_stop()

    assert pins.pin(5).state == 0
    assert pins.pin(27).pull == "up"
    pins.pin(27).drive_low()
    assert await board.read_digital(27) is False


async def test_disconnect_releases_every_pin(pins):
    board = PiGPIOBoard(auto_reconnect=False)
    await board.connect()
    for pin in (5, 17):
        await board.set_pin_mode(pin, PinMode.OUTPUT)
    await board.set_pin_mode(18, PinMode.OUTPUT, PinType.PWM)
    await board.set_pin_mode(27, PinMode.INPUT)

    await board.disconnect()

    # Every pin is free to claim again (GPIOPinInUse otherwise).
    for pin in (5, 17, 18, 27):
        gpiozero.DigitalOutputDevice(pin).close()
