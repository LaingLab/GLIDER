"""Pin validation and provenance for the kiosk's pin editor (LL-70)."""

from __future__ import annotations

import hashlib

import pytest

from glider.core.experiment_session import BoardConfig, DeviceConfig, ExperimentSession
from glider.core.hardware_manager import HardwareManager
from glider.gui.runner import pin_edit
from glider.hal.base_board import BaseBoard, BoardCapabilities, PinCapability, PinType
from glider.hal.mock_board import MockBoard


class _SmallBoard(MockBoard):
    """Pins 2-5 digital, 3 and 5 also PWM, 4 also analog."""

    @property
    def capabilities(self) -> BoardCapabilities:
        pins = {p: PinCapability(p, {PinType.DIGITAL}) for p in range(2, 6)}
        pins[3].supported_types.add(PinType.PWM)
        pins[5].supported_types.add(PinType.PWM)
        pins[4].supported_types.add(PinType.ANALOG)
        return BoardCapabilities(name="Small", pins=pins)


@pytest.fixture
def rig(monkeypatch):
    monkeypatch.setitem(HardwareManager._driver_registry, "small", _SmallBoard)
    manager = HardwareManager()
    session = ExperimentSession()
    session.hardware.boards.append(BoardConfig(id="b", driver_type="small"))
    manager.build_board(session.hardware.boards[0])
    for config in (
        DeviceConfig("led", "DigitalOutput", "LED", "b", {"output": 2}),
        DeviceConfig("pump", "PWMOutput", "Pump", "b", {"output": 3}),
    ):
        session.hardware.devices.append(config)
        manager.build_device(config)
    return manager, session


def test_only_pins_the_device_type_can_use_are_offered(rig):
    manager, _session = rig
    assert pin_edit.valid_pins(manager.get_device("led")) == [2, 3, 4, 5]
    assert pin_edit.valid_pins(manager.get_device("pump")) == [3, 5]
    assert pin_edit.pin_kind(manager.get_device("pump")) == "PWM"


def test_other_devices_pins_are_taken_by_name(rig):
    manager, session = rig
    owners = pin_edit.pin_owners(manager, session, manager.get_device("led"))
    assert owners == {3: "Pump"}  # its own pin 2 is not "taken"


def test_a_device_on_paper_only_still_holds_its_pin(rig):
    """One that failed to build claimed nothing in the pin manager."""
    manager, session = rig
    session.hardware.devices.append(DeviceConfig("ghost", "DigitalOutput", "Ghost", "b", {"o": 4}))
    owners = pin_edit.pin_owners(manager, session, manager.get_device("led"))
    assert owners[4] == "Ghost"


@pytest.mark.parametrize(
    ("device_id", "pins", "problem"),
    [
        ("led", {"output": 4}, None),
        ("led", {"output": 3}, "Pin 3 is already used by Pump."),
        ("led", {"output": 9}, "Pin 9 is not a digital pin on this board."),
        ("pump", {"output": 4}, "Pin 4 is not a PWM pin on this board."),
        ("pump", {"output": 5}, None),
    ],
)
def test_pins_problem(rig, device_id, pins, problem):
    manager, session = rig
    assert pin_edit.pins_problem(manager, session, manager.get_device(device_id), pins) == problem


def test_one_device_cannot_use_a_pin_twice(rig):
    manager, session = rig
    device = manager.get_device("led")
    assert "different" in pin_edit.pins_problem(manager, session, device, {"a": 4, "b": 4})


def test_a_board_without_a_pin_map_cannot_be_edited(rig):
    manager, _session = rig
    device = manager.get_device("led")
    assert pin_edit.can_edit_pins(device)

    class _NoMap(MockBoard):
        @property
        def capabilities(self) -> BoardCapabilities:
            return BoardCapabilities(name="BLE")

    assert issubclass(_NoMap, BaseBoard)
    device._board = _NoMap()
    assert not pin_edit.can_edit_pins(device)


# --- provenance ---------------------------------------------------------------


def test_the_first_edit_records_the_file_it_came_from(rig, tmp_path):
    _manager, session = rig
    path = tmp_path / "rig.glider"
    session.save(str(path))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    pin_edit.record_pin_edit(session, "led", {"output": 2}, {"output": 4})
    edits = session.metadata.kiosk_edits
    assert edits["original_path"] == str(path)
    assert edits["original_sha256"] == digest
    assert edits["pins"] == {"led": {"output": 2}}
    assert edits["edited_at"]
    assert pin_edit.original_pins(session, "led") == {"output": 2}


def test_a_second_move_keeps_the_first_original_and_hash(rig, tmp_path):
    _manager, session = rig
    path = tmp_path / "rig.glider"
    session.save(str(path))
    pin_edit.record_pin_edit(session, "led", {"output": 2}, {"output": 4})
    digest = session.metadata.kiosk_edits["original_sha256"]
    session.update_device("led", pins={"output": 4})
    session.save()  # the file changes; the record still names the original
    pin_edit.record_pin_edit(session, "led", {"output": 4}, {"output": 5})
    assert session.metadata.kiosk_edits["original_sha256"] == digest
    assert pin_edit.original_pins(session, "led") == {"output": 2}


def test_moving_back_to_the_original_clears_the_mark(rig):
    _manager, session = rig
    pin_edit.record_pin_edit(session, "led", {"output": 2}, {"output": 4})
    pin_edit.record_pin_edit(session, "led", {"output": 4}, {"output": 2})
    assert pin_edit.original_pins(session, "led") == {}
    assert session.metadata.kiosk_edits == {}


def test_the_record_survives_a_save_and_reload(rig, tmp_path):
    _manager, session = rig
    path = tmp_path / "rig.glider"
    session.save(str(path))
    pin_edit.record_pin_edit(session, "led", {"output": 2}, {"output": 4})
    session.update_device("led", pins={"output": 4})
    session.save()
    again = ExperimentSession.load(str(path))
    assert again.get_device("led").pins == {"output": 4}
    assert pin_edit.original_pins(again, "led") == {"output": 2}


def test_an_unedited_file_has_no_record(rig, tmp_path):
    _manager, session = rig
    assert "kiosk_edits" not in session.to_dict()["metadata"]
