"""Per-box sessions: the hardware view, box-aware recorders, and the manifest."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

from glider.core.boxes import (
    BoxHardwareView,
    BoxRecording,
    box_folder_name,
    find_subject,
)
from glider.core.event_logger import DeviceEventLogger
from glider.core.experiment_session import ExperimentSession, Subject
from glider.core.hardware_manager import HardwareManager


def _device(board, *pins):
    return SimpleNamespace(
        _board=board,
        _config=SimpleNamespace(pins={f"p{i}": p for i, p in enumerate(pins)}),
        id="uuid",
        device_type="DigitalOutput",
    )


def _hw():
    board_a = SimpleNamespace(id="arduino_a")
    board_b = SimpleNamespace(id="arduino_b")
    hw = MagicMock(spec=HardwareManager)
    hw.devices = {
        "led1": _device(board_a, 3),
        "led2": _device(board_a, 4),
        "pump": _device(board_b, 9),
    }
    hw.boards = {"arduino_a": board_a, "arduino_b": board_b}
    return hw, board_a


def test_view_shows_only_the_boxs_devices_and_their_boards():
    hw, _ = _hw()
    view = BoxHardwareView(hw, ["led1", "missing"])
    assert list(view.devices) == ["led1"]
    assert list(view.boards) == ["arduino_a"]
    # Anything else is the real manager's.
    assert view.get_device is hw.get_device


def test_box_folder_name_is_filesystem_safe():
    assert box_folder_name("Box 1") == "Box_1"
    assert box_folder_name("A/B:C") == "A_B_C"
    assert box_folder_name("   ") == "box"


def test_find_subject_by_internal_id_or_subject_id():
    session = ExperimentSession()
    ada = Subject(subject_id="M001", name="Ada")
    session.metadata.add_subject(ada)
    assert find_subject(session, "M001") is ada
    assert find_subject(session, ada.id) is ada
    assert find_subject(session, "M999") is None
    assert find_subject(session, "") is None


async def test_a_box_event_log_skips_other_boxes_pins_on_a_shared_board(tmp_path):
    hw, board_a = _hw()
    logger = DeviceEventLogger(BoxHardwareView(hw, ["led1"]), tmp_path)
    logger.set_box("Box 1", Subject(subject_id="M001"))
    logger._subscribe_all = lambda: None  # no real boards to subscribe to
    path = await logger.start("exp")
    callback = logger._on_output_change_factory(board_a)
    callback(3, None, 1)  # led1: this box
    callback(4, None, 1)  # led2: same board, another box
    await logger.stop()

    text = path.read_text(encoding="utf-8")
    assert "# Box,Box 1" in text
    assert "# Subject ID,M001" in text
    rows = [line for line in text.splitlines() if ",output_write," in line]
    assert len(rows) == 1 and ",3," in rows[0]


async def test_a_run_event_log_still_logs_unknown_pins(tmp_path):
    hw, board_a = _hw()
    logger = DeviceEventLogger(hw, tmp_path)
    logger._subscribe_all = lambda: None
    path = await logger.start("exp")
    logger._on_output_change_factory(board_a)(13, None, 1)  # no device on pin 13
    await logger.stop()
    assert ",output_write," in path.read_text(encoding="utf-8")


def test_manifest_records_the_session(tmp_path):
    started = datetime(2026, 12, 10, 9, 0, 0)
    rec = BoxRecording(
        box="Box 1",
        folder=tmp_path,
        subject=Subject(subject_id="M001"),
        camera_id="cam_1",
        video_path=tmp_path / "exp_Box_1.mp4",
        devices=["led1"],
        started_at=started,
    )
    rec.mark_ended("end")
    rec.ended_at = started + timedelta(minutes=40)
    rec.mark_ended("stopped")  # the first end wins
    path = rec.write_manifest()

    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["box"] == "Box 1"
    assert manifest["subject"]["subject_id"] == "M001"
    assert manifest["camera_id"] == "cam_1"
    assert manifest["ended_by"] == "end"
    assert manifest["duration_s"] == 2400.0
    assert manifest["files"]["video"] == "exp_Box_1.mp4"
    assert manifest["files"]["data"] is None
