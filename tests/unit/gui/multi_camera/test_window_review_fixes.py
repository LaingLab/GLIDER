"""Multi-Camera window review fixes (LL-111, LL-95, LL-112)."""

from __future__ import annotations

import threading
from unittest.mock import MagicMock, create_autospec

import numpy as np
import pytest

from glider.gui.multi_camera.window import MultiCameraWindow
from glider.vision.camera_manager import CameraManager, CameraSettings
from glider.vision.multi_camera_manager import MultiCameraManager
from glider.vision.multi_video_recorder import MultiVideoRecorder
from glider.vision.video_recorder import RecordingState


def _manager(count: int = 2):
    manager = MagicMock(spec=MultiCameraManager)
    ids = [f"cam_{i}" for i in range(count)]
    manager.cameras = {i: create_autospec(CameraManager, instance=True) for i in ids}
    manager.camera_count = count
    manager.primary_camera_id = ids[0]
    manager.get_camera_fps.return_value = 30.0
    manager.start_all_streaming.return_value = dict.fromkeys(ids, True)
    manager.enumerate_all_cameras.return_value = []
    manager.camera_id_from_index.side_effect = lambda i: f"cam_{i}"
    manager.get_camera_settings.side_effect = lambda cid: CameraSettings()
    manager.get_camera.side_effect = manager.cameras.get
    return manager


def _recorder(state=RecordingState.IDLE):
    rec = MagicMock(spec=MultiVideoRecorder)
    rec.is_recording = state == RecordingState.RECORDING
    rec.state = state
    rec.frames_dropped = {}
    rec.duration = 0.0
    rec.recording_camera_ids = []
    rec.saving_camera_ids = []
    rec.camera_duration.return_value = 0.0
    return rec


@pytest.fixture
def make_window(qtbot):
    def _make(manager=None, recorder=None):
        win = MultiCameraWindow(manager or _manager(), recorder=recorder or _recorder())
        qtbot.addWidget(win)
        return win

    return _make


def test_a_slow_gui_keeps_one_frame_per_camera_not_a_queue(make_window, qtbot):
    win = make_window()
    painted = []
    win._show_frame = lambda cid, frame: painted.append((cid, int(frame[0, 0, 0])))

    def capture_thread():
        for value in range(50):
            win._on_camera_frame("cam_1", np.full((4, 4, 3), value, np.uint8), 0.0)

    # The GUI thread is blocked in join(), as it is during a stall: nothing is
    # delivered until it comes back.
    thread = threading.Thread(target=capture_thread)
    thread.start()
    thread.join()
    assert len(win._latest) == 1
    qtbot.wait(50)
    assert painted == [("cam_1", 49)]  # the newest one, painted once


def test_a_closed_window_does_not_paint(make_window, qtbot):
    win = make_window()
    win.close()
    win._on_camera_frame("cam_1", np.zeros((4, 4, 3), np.uint8), 0.0)
    assert win._latest == {}


def test_a_camera_re_added_by_the_panel_is_subscribed_again(make_window):
    manager = _manager()
    win = make_window(manager)
    manager.on_frame.reset_mock()
    # The panel's Stop Preview removed every camera (and its callbacks); the
    # window is reopened and finds them re-added.
    win.connect_cameras()
    subscribed = [c.args[0] for c in manager.on_frame.call_args_list]
    assert subscribed == ["cam_0", "cam_1"]
    manager.remove_frame_callback.assert_any_call("cam_0", win._on_camera_frame)


def test_record_is_disabled_while_the_last_run_is_saving(make_window):
    win = make_window(recorder=_recorder(RecordingState.FINALIZING))
    win._refresh_controls()
    assert not win.record_button.isEnabled()


def test_a_refused_start_is_shown_not_only_logged(make_window):
    win = make_window()

    class _Done:
        def result(self):
            return None  # start_camera refused

    win._recorder_task_done(_Done(), "could not start cam_1")
    assert "could not start cam_1" in win.statusBar().currentMessage()


def test_a_recording_camera_keeps_its_stream_settings(make_window):
    manager = _manager()
    recorder = _recorder(RecordingState.RECORDING)
    recorder.recording_camera_ids = ["cam_1"]
    win = make_window(manager, recorder)
    camera = manager.cameras["cam_1"]
    camera.apply_settings.return_value = {"resolution"}

    win._apply_camera_settings("cam_1", CameraSettings(resolution=(1280, 720)))

    camera.apply_settings.assert_called_once()
    assert camera.apply_settings.call_args.kwargs == {"allow_restart": False}
    assert "resolution" in win.statusBar().currentMessage()
