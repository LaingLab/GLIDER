"""Which pins a device may move to on the kiosk, and what the file says moved.

UI-free, so the rules are testable without a window (LL-70). Two jobs:

- **Validation.** A pin is offered only if the device's board says it can do
  what the device needs (``BoardCapabilities.pins``), and accepted only if no
  other device on that board already claims it -- live (the board's
  ``PinManager``) or on paper (the session's device list, which also covers a
  device that failed to build and so never claimed anything).
- **Provenance.** A pin changed at the rig makes this copy of the experiment
  differ from the file it was loaded from. ``SessionMetadata.kiosk_edits``
  records where the file came from, its hash before the first change, and the
  original pin of every role that has moved, so a tile can say so after a
  reboot and anyone diffing the file can see why it changed.
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path
from typing import Any

from glider.hal.base_board import PinType

#: The pin capabilities each device type needs. A pin qualifies when it
#: supports any one of them; a type not listed here may use any board pin.
_NEEDS: dict[str, frozenset[PinType]] = {
    "DigitalOutput": frozenset({PinType.DIGITAL}),
    "DigitalInput": frozenset({PinType.DIGITAL}),
    "AnalogInput": frozenset({PinType.ANALOG}),
    "PWMOutput": frozenset({PinType.PWM}),
    # Telemetrix boards list servo-capable pins as PWM.
    "Servo": frozenset({PinType.SERVO, PinType.PWM}),
}

_TYPE_WORDS = {
    PinType.DIGITAL: "digital",
    PinType.ANALOG: "analog",
    PinType.PWM: "PWM",
    PinType.SERVO: "servo",
}


def _board_pins(device: Any) -> dict:
    board = getattr(device, "board", None)
    capabilities = getattr(board, "capabilities", None)
    pins = getattr(capabilities, "pins", None)
    return pins if isinstance(pins, dict) else {}


def can_edit_pins(device: Any) -> bool:
    """True when the device has pins and its board says which pins exist.

    I2C and BLE devices have no pins of their own, and a board that publishes
    no pin map gives nothing to validate against.
    """
    pins = getattr(device, "pins", None)
    return bool(pins) and bool(_board_pins(device))


def valid_pins(device: Any) -> list[int]:
    """The board's pins this device type can use, in order."""
    needs = _NEEDS.get(getattr(device, "device_type", ""))
    return sorted(
        pin
        for pin, capability in _board_pins(device).items()
        if needs is None or needs & set(getattr(capability, "supported_types", ()))
    )


def pin_kind(device: Any) -> str:
    """How the picker describes the pins it offers ("digital", "PWM"...)."""
    needs = _NEEDS.get(getattr(device, "device_type", ""))
    if not needs:
        return "board"
    return " or ".join(sorted(_TYPE_WORDS[t] for t in needs))


def pin_owners(manager: Any, session: Any, device: Any) -> dict[int, str]:
    """Every pin on ``device``'s board held by some *other* device -> its name."""
    owners: dict[int, str] = {}
    board = getattr(device, "board", None)
    board_id = getattr(board, "id", None)
    device_id = getattr(device, "id", None)
    if session is not None and board_id is not None:
        for config in session.hardware.devices:
            if config.board_id == board_id and config.id != device_id:
                for pin in config.pins.values():
                    owners[pin] = config.name or config.id
    pin_manager = manager.get_pin_manager(board_id) if board_id is not None else None
    if pin_manager is not None:
        for pin in pin_manager.allocated_pins:
            allocation = pin_manager.get_allocation(pin)
            if allocation is not None and allocation.device_id != device_id:
                owners[pin] = allocation.device_name
    return owners


def pins_problem(manager: Any, session: Any, device: Any, new_pins: dict[str, int]) -> str | None:
    """Why ``device`` cannot move to ``new_pins``, or None if it can."""
    if not can_edit_pins(device):
        return f"{device.name} has no pin that can be changed here."
    if len(set(new_pins.values())) != len(new_pins):
        return "Each of a device's pins must be different."
    allowed = set(valid_pins(device))
    owners = pin_owners(manager, session, device)
    for pin in new_pins.values():
        if pin not in allowed:
            return f"Pin {pin} is not a {pin_kind(device)} pin on this board."
        if pin in owners:
            return f"Pin {pin} is already used by {owners[pin]}."
    return None


# --- provenance ---------------------------------------------------------------


def _file_hash(path: str | None) -> str:
    if not path:
        return ""
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return ""


def record_pin_edit(
    session: Any, device_id: str, old_pins: dict[str, int], new_pins: dict[str, int]
) -> None:
    """Note in the session's metadata that ``device_id`` moved.

    Call it before saving: the first edit hashes the file as it was loaded.
    Each role remembers its *first* pin, so moving 12 -> 13 -> 14 reads "was
    12", and moving it back to 12 clears the mark. When nothing differs any
    more the whole record goes, and the file is plain again.
    """
    md = session.metadata
    edits = md.kiosk_edits
    if not edits:
        edits.update(
            {
                "original_path": session.file_path or "",
                "original_sha256": _file_hash(session.file_path),
                "pins": {},
            }
        )
    originals = edits.setdefault("pins", {}).setdefault(device_id, {})
    for role, pin in old_pins.items():
        originals.setdefault(role, pin)
    for role in [r for r, pin in originals.items() if new_pins.get(r) == pin]:
        del originals[role]
    if not originals:
        edits["pins"].pop(device_id, None)
    if edits["pins"]:
        edits["edited_at"] = datetime.now().isoformat(timespec="seconds")
    else:
        edits.clear()


def original_pins(session: Any, device_id: str) -> dict[str, int]:
    """The roles of ``device_id`` that moved on the kiosk -> their first pin."""
    md = getattr(session, "metadata", None) if session is not None else None
    edits = getattr(md, "kiosk_edits", None)
    if not isinstance(edits, dict):
        return {}
    moved = edits.get("pins", {}).get(device_id, {})
    return dict(moved) if isinstance(moved, dict) else {}
