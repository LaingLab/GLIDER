"""Camera panel review fixes (LL-111, LL-112): REC label, shared cameras, failed tracking log."""

from unittest.mock import create_autospec

import numpy as np
import pytest

pytest.importorskip("PySide6")

from glider.vision.camera_manager import CameraManager, CameraSettings
from glider.vision.cv_processor import CVProcessor
from glider.vision.multi_camera_manager import MultiCameraManager
from glider.vision.multi_video_recorder import MultiVideoRecorder
from glider.vision.tracking_logger import TrackingDataLogger
from glider.vision.video_recorder import RecordingState, VideoRecorder


@pytest.fixture
def panel(qtbot):
    from glider.gui.panels.camera_panel import CameraPanel

    camera = create_autospec(CameraManager, instance=True)
    camera.enumerate_cameras.return_value = []
    camera.settings = CameraSettings()
    multi = create_autospec(MultiCameraManager, instance=True)
    p = CameraPanel(camera, CVProcessor(), multi_camera_manager=multi)
    qtbot.addWidget(p)
    p._fps_timer.stop()
    p.set_video_recorder(VideoRecorder(camera))
    p.set_multi_video_recorder(MultiVideoRecorder(multi))
    return p


def test_the_rec_label_follows_the_recorder(panel):
    panel._video_recorder._state = RecordingState.RECORDING
    panel._update_recording_lock()  # what the 1 s timer does
    assert not panel._recording_indicator.isHidden()
    panel._video_recorder._state = RecordingState.IDLE
    panel._update_recording_lock()
    assert panel._recording_indicator.isHidden()


def test_cameras_the_multi_camera_window_opened_get_a_tile_and_frames(panel):
    multi = panel._multi_cam
    multi.cameras = {"cam_0": create_autospec(CameraManager, instance=True)}
    multi.primary_camera_id = "cam_0"
    multi.camera_count = 1
    multi.add_camera.return_value = False  # "already exists"
    multi.get_camera_resolution.return_value = (640, 480)

    panel._setup_multi_cameras()

    multi.on_frame.assert_called_once_with("cam_0", panel._on_multi_camera_frame)
    assert "cam_0" in panel._multi_preview._tiles


def test_a_failed_tracking_log_still_ticks_the_device_csv(panel, tmp_path):
    import asyncio

    from glider.gui.panels.camera_panel import FrameData

    tracking = TrackingDataLogger(output_dir=tmp_path)
    asyncio.run(tracking.start("t"))
    tracking._failed = True
    tracking._recording = False
    panel.set_tracking_logger(tracking)
    ticks = []
    panel._dispatch_frame_tick = lambda frame_no, ts: ticks.append(frame_no)
    panel._preview_active = True

    panel._process_frame_on_main_thread(
        FrameData(frame=np.zeros((4, 4, 3), np.uint8), timestamp=1.0)
    )

    assert ticks == [1]
    asyncio.run(tracking.stop())
