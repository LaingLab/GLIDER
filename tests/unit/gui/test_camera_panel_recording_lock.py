"""LL-105: the camera panel must not tear down the camera under a recorder.

Stop Preview, the Multi-Camera box and the Live/Video switch all stop and
disconnect the live camera. Mid-recording that ended the video silently, and a
restart resumed the same file after a gap that corrupted its frame rate.
"""

from unittest.mock import create_autospec

import pytest

pytest.importorskip("PySide6")

from glider.vision.camera_manager import CameraManager
from glider.vision.cv_processor import CVProcessor
from glider.vision.multi_camera_manager import MultiCameraManager
from glider.vision.multi_video_recorder import MultiVideoRecorder
from glider.vision.video_recorder import RecordingState, VideoRecorder


@pytest.fixture
def panel(qtbot):
    from glider.gui.panels.camera_panel import CameraPanel

    camera = create_autospec(CameraManager, instance=True)
    camera.enumerate_cameras.return_value = []
    multi = create_autospec(MultiCameraManager, instance=True)
    p = CameraPanel(camera, CVProcessor(), multi_camera_manager=multi)
    qtbot.addWidget(p)
    p._fps_timer.stop()  # the lock is driven explicitly in these tests
    p.set_video_recorder(VideoRecorder(camera))
    p.set_multi_video_recorder(MultiVideoRecorder(multi))
    # A live single-camera preview feeding the recorder.
    p._preview_active = True
    p._preview_btn.setEnabled(True)
    p._preview_btn.setText("Stop Preview")
    return p


def _record(panel, state=RecordingState.RECORDING):
    panel._video_recorder._state = state


def test_stop_preview_refused_while_recording(panel):
    _record(panel)
    panel._toggle_preview()
    panel._camera.stop_streaming.assert_not_called()
    panel._camera.disconnect.assert_not_called()
    assert panel._preview_active


def test_stop_preview_refused_while_paused(panel):
    # resume() continues the same file, so a paused recorder still owns the camera.
    _record(panel, RecordingState.PAUSED)
    panel._toggle_preview()
    panel._camera.disconnect.assert_not_called()
    assert panel._preview_active


def test_multi_recorder_also_locks(panel):
    panel._multi_video_recorder._state = RecordingState.RECORDING
    panel._toggle_preview()
    panel._camera.disconnect.assert_not_called()


def test_stop_preview_still_works_when_not_recording(panel):
    panel._toggle_preview()
    panel._camera.stop_streaming.assert_called_once()
    panel._camera.disconnect.assert_called_once()
    assert not panel._preview_active


def test_multi_camera_toggle_refused_while_recording(panel):
    _record(panel)
    panel._multi_cam_cb.setChecked(True)
    assert not panel._multi_cam_cb.isChecked()
    assert not panel._multi_camera_mode
    panel._camera.stop_streaming.assert_not_called()
    panel._multi_cam.start_all_streaming.assert_not_called()


def test_video_source_switch_refused_while_recording(panel):
    _record(panel)
    panel._video_radio.setChecked(True)
    assert panel._live_radio.isChecked()
    assert not panel._video_mode
    panel._camera.disconnect.assert_not_called()


def test_controls_disabled_during_recording_and_restored_after(panel):
    widgets = panel._camera_lock_widgets()
    before = [w.isEnabled() for w in widgets]
    assert any(before)

    _record(panel)
    panel.on_experiment_state("RUNNING")
    assert not any(w.isEnabled() for w in widgets)
    assert all("Recording in progress" in w.toolTip() for w in widgets)

    # The core stops the recorders before it reports READY.
    _record(panel, RecordingState.IDLE)
    panel.on_experiment_state("READY")
    assert [w.isEnabled() for w in widgets] == before
    assert all(w.toolTip() == "" for w in widgets)
