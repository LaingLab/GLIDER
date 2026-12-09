"""Recording review fixes (LL-95): fps re-encode, wall-clock steps, stuck finalizing,
writer errors reaching the operator, and the tracking CSV's frame column."""

from __future__ import annotations

import asyncio
import csv
from pathlib import Path
from unittest.mock import MagicMock, create_autospec, patch

import cv2
import numpy as np
import pytest

from glider.vision.camera_manager import CameraManager, CameraSettings
from glider.vision.frame_writer import FrameWriterThread
from glider.vision.multi_camera_manager import MultiCameraManager
from glider.vision.multi_video_recorder import MultiVideoRecorder
from glider.vision.tracking_logger import TrackingDataLogger
from glider.vision.video_recorder import (
    FrameClock,
    RecordingState,
    VideoRecorder,
    fix_video_fps,
)

FRAME = np.zeros((480, 640, 3), dtype=np.uint8)


def _writer():
    writer = create_autospec(cv2.VideoWriter, instance=True)
    writer.isOpened.return_value = True
    return writer


def _camera() -> MagicMock:
    cam = create_autospec(CameraManager, instance=True)
    cam.settings = CameraSettings()
    cam.current_fps = 0.0
    return cam


async def _started(tmp_path) -> VideoRecorder:
    rec = VideoRecorder(_camera())
    rec.set_output_directory(tmp_path)
    with patch("glider.vision.video_recorder.open_video_writer", return_value=(_writer(), "avc1")):
        await rec.start("t")
    return rec


# --- fix_video_fps -----------------------------------------------------------


class _Capture:
    """A 300-frame file whose 136th frame will not decode."""

    def __init__(self, *_args):
        self.read_count = 0

    def isOpened(self):
        return True

    def get(self, prop):
        return {
            cv2.CAP_PROP_FRAME_WIDTH: 64,
            cv2.CAP_PROP_FRAME_HEIGHT: 48,
            cv2.CAP_PROP_FRAME_COUNT: 300,
        }.get(prop, 0)

    def read(self):
        if self.read_count >= 135:
            return False, None
        self.read_count += 1
        return True, np.zeros((48, 64, 3), np.uint8)

    def release(self):
        pass


def test_fps_fix_does_not_replace_the_video_with_a_shorter_copy(tmp_path):
    video = tmp_path / "run.mp4"
    video.write_bytes(b"original")

    def _open(path, codec, fps, size):
        Path(path).write_bytes(b"truncated copy")
        return _writer(), codec

    with (
        patch("glider.vision.video_recorder.cv2.VideoCapture", _Capture),
        patch("glider.vision.video_recorder.open_video_writer", side_effect=_open),
    ):
        assert fix_video_fps(video, 27.5, "avc1") is False

    assert video.read_bytes() == b"original"
    assert not video.with_suffix(".temp.mp4").exists()


# --- FrameClock --------------------------------------------------------------


def test_a_forward_wall_clock_step_is_not_frame_time():
    mono = iter(i / 30 for i in range(100))
    clock = FrameClock(monotonic=lambda: next(mono))
    wall = 1_000.0
    for i in range(60):
        if i == 30:
            wall += 3 * 24 * 3600  # NTP steps the clock three days forward
        clock.tick(wall + i / 30)
    assert clock.fps == pytest.approx(30.0)


def test_a_real_stall_still_counts():
    # The wall clock and the monotonic clock agree: frames really stopped.
    times = [i / 30 for i in range(10)] + [10.0 + i / 30 for i in range(10)]
    mono = iter(times)
    clock = FrameClock(monotonic=lambda: next(mono))
    for t in times:
        clock.tick(500.0 + t)
    assert clock.fps == pytest.approx(19 / (times[-1] - times[0]))


# --- finalizing never sticks --------------------------------------------------


async def test_a_failed_stop_leaves_the_recorder_idle(tmp_path):
    rec = await _started(tmp_path)
    thread = rec._writer_thread
    with (
        patch.object(FrameWriterThread, "stop", side_effect=RuntimeError("drain failed")),
        pytest.raises(RuntimeError),
    ):
        await rec.stop()
    assert rec.state == RecordingState.IDLE
    thread.stop()


def _multi(tmp_path):
    manager = MultiCameraManager()
    camera = create_autospec(CameraManager, instance=True)
    camera.current_fps = 0.0
    manager._cameras["cam_0"] = camera
    manager._camera_settings["cam_0"] = CameraSettings()
    manager._frame_callbacks["cam_0"] = []
    manager._primary_camera_id = "cam_0"
    rec = MultiVideoRecorder(manager)
    rec.set_output_directory(tmp_path)
    return manager, rec


async def test_a_cancelled_multi_camera_stop_does_not_refuse_every_later_start(tmp_path):
    manager, rec = _multi(tmp_path)
    with patch(
        "glider.vision.multi_video_recorder.open_video_writer",
        side_effect=lambda *a, **k: (_writer(), "avc1"),
    ):
        await rec.start("a")
        never = asyncio.get_running_loop().create_future()
        rec._saving["cam_9"] = never  # a camera still saving
        stopping = asyncio.ensure_future(rec.stop())
        await asyncio.sleep(0.05)
        stopping.cancel()
        with pytest.raises(asyncio.CancelledError):
            await stopping
        rec._saving.clear()

        assert rec.state == RecordingState.IDLE
        assert await rec.start_camera("cam_0", "b") is not None
        await rec.stop()


async def test_starting_while_finalizing_is_refused_out_loud(tmp_path):
    _manager, rec = _multi(tmp_path)
    rec._state = RecordingState.FINALIZING
    with pytest.raises(RuntimeError, match="still being saved"):
        await rec.start("b")


# --- writer errors reach someone -----------------------------------------------


async def test_a_raw_writer_error_is_reported(tmp_path):
    rec = await _started(tmp_path)
    seen = []
    rec.set_error_callback(seen.append)
    error = OSError("disk full")
    rec._on_writer_error(error)
    assert seen == [error]
    await rec.stop()


async def test_a_multi_camera_writer_error_is_reported(tmp_path):
    _manager, rec = _multi(tmp_path)
    seen = []
    rec.set_error_callback(seen.append)
    error = OSError("share dropped")
    rec._on_writer_error(error)
    assert seen == [error]


# --- the tracking CSV's frame column is the MP4 frame index --------------------


def _rows(path: Path) -> tuple[dict[str, str], list[dict[str, str]]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    meta = {}
    for line in lines:
        if line.startswith("# ") and "," in line:
            key, value = line[2:].split(",", 1)
            meta[key] = value
    start = next(i for i, line in enumerate(lines) if line.startswith("frame,"))
    body = [line for line in lines[start:] if line and not line.startswith("#")]
    return meta, list(csv.DictReader(body))


def _object():
    from glider.vision.cv_processor import TrackedObject

    return TrackedObject(
        track_id=0, class_name="mouse", bbox=(10, 10, 4, 4), confidence=0.9, centroid=(12, 12)
    )


async def test_tracking_rows_carry_the_video_frame_index(tmp_path):
    rec = await _started(tmp_path)
    # The video starts before the tracking logger: three frames already written.
    for ts in (1.0, 1.1, 1.2):
        rec._on_frame(FRAME, ts)

    tracking = TrackingDataLogger(output_dir=tmp_path)
    tracking.set_frame_index_source(rec.frame_index_of)
    await tracking.start("t")
    rec._on_frame(FRAME, 1.3)
    tracking.log_frame(1.3, [_object()])
    assert tracking.last_frame == 3

    await rec.pause()
    tracking.log_frame(1.4, [_object()])  # paused: not in the video
    assert tracking.last_frame is None
    await rec.resume()
    rec._on_frame(FRAME, 1.5)
    tracking.log_frame(1.5, [_object()])
    path = await tracking.stop()
    await rec.stop()

    meta, rows = _rows(path)
    assert meta["Frame Index"] == "video"
    assert [r["frame"] for r in rows] == ["3", "", "4"]


async def test_without_a_video_frames_are_still_counted_from_one(tmp_path):
    tracking = TrackingDataLogger(output_dir=tmp_path)
    await tracking.start("t")
    tracking.log_frame(1.0, [_object()])
    path = await tracking.stop()
    meta, rows = _rows(path)
    assert "Frame Index" not in meta
    assert [r["frame"] for r in rows] == ["1"]


async def test_a_failed_tracking_log_still_ticks_and_is_closed_by_stop(tmp_path):
    tracking = TrackingDataLogger(output_dir=tmp_path)
    errors = []
    tracking.set_writer_error_callback(errors.append)
    await tracking.start("t")
    for _ in range(tracking._MAX_CONSECUTIVE_WRITE_ERRORS):
        tracking._on_write_error(OSError("disk full"), context="test")
    assert len(errors) == 1 and not tracking.is_recording

    tracking.log_frame(2.0, [])
    assert tracking.last_frame == 1  # the device-CSV tick keeps its frame key
    assert tracking.in_session
    await tracking.stop()
    assert not tracking.in_session
