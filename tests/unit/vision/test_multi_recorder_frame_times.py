"""Each multi-camera video gets its frames' capture times beside it.

The cameras of a multi-camera run share no hardware clock, so per-frame
capture times are the only way to line their videos up afterwards. They used
to live only in memory and were lost when the run ended.
"""

from __future__ import annotations

import csv
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from glider.vision.camera_manager import CameraManager, CameraSettings
from glider.vision.multi_camera_manager import MultiCameraManager
from glider.vision.multi_video_recorder import (
    MultiVideoRecorder,
    frame_times_path,
    write_frame_times,
)

FRAME = np.zeros((480, 640, 3), dtype=np.uint8)


def _manager(*camera_ids: str) -> MultiCameraManager:
    manager = MultiCameraManager()
    for camera_id in camera_ids:
        camera = MagicMock(spec=CameraManager)
        camera.current_fps = 0.0
        manager._cameras[camera_id] = camera
        manager._camera_settings[camera_id] = CameraSettings(
            camera_index=int(camera_id.split("_")[1])
        )
        manager._frame_callbacks[camera_id] = []
        if manager._primary_camera_id is None:
            manager._primary_camera_id = camera_id
    return manager


def _rows(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_write_frame_times_layout(tmp_path):
    video = tmp_path / "run_20261209_120000_cam1.mp4"
    out = write_frame_times(video, [100.0, 100.0335, 100.0667])
    assert out == frame_times_path(video) == tmp_path / "run_20261209_120000_cam1_frames.csv"
    rows = _rows(out)
    assert [r["frame"] for r in rows] == ["0", "1", "2"]
    assert rows[1]["timestamp"] == "100.033500"
    assert rows[2]["elapsed_ms"] == "66.700"


def test_write_frame_times_never_raises(tmp_path):
    missing_dir = tmp_path / "gone" / "x.mp4"
    assert write_frame_times(missing_dir, [1.0]) is None


@pytest.fixture
def writers():
    with (
        patch(
            "glider.vision.multi_video_recorder.open_video_writer",
            side_effect=lambda path, codec, fps, res: (MagicMock(spec=cv2.VideoWriter), codec),
        ),
        patch("glider.vision.multi_video_recorder.correct_video_fps"),
    ):
        yield


async def test_every_camera_saves_its_own_frame_times(tmp_path, writers):
    manager = _manager("cam_0", "cam_1")
    rec = MultiVideoRecorder(manager)
    rec.set_output_directory(tmp_path)
    await rec.start("run")
    for i in range(5):
        manager._on_camera_frame("cam_0", FRAME, 1000.0 + i / 30)
        if i % 2 == 0:  # cam_1 runs at half the rate
            manager._on_camera_frame("cam_1", FRAME, 1000.001 + i / 30)
    await rec.stop()

    csvs = {p.name: _rows(p) for p in tmp_path.glob("*_frames.csv")}
    assert len(csvs) == 2
    primary = next(rows for name, rows in csvs.items() if "_cam" not in name)
    secondary = next(rows for name, rows in csvs.items() if "_cam1" in name)
    assert len(primary) == 5
    assert len(secondary) == 3
    assert float(secondary[1]["timestamp"]) == pytest.approx(1000.001 + 2 / 30, abs=1e-6)


async def test_a_new_run_starts_a_fresh_list(tmp_path, writers):
    manager = _manager("cam_0")
    rec = MultiVideoRecorder(manager)
    rec.set_output_directory(tmp_path)
    for run in range(2):
        await rec.start(f"run{run}")
        for i in range(3):
            manager._on_camera_frame("cam_0", FRAME, 50.0 * run + i)
        await rec.stop()
    for path in tmp_path.glob("*_frames.csv"):
        assert len(_rows(path)) == 3
