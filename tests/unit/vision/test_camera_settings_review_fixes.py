"""Camera open/close/settings review fixes (LL-112, LL-95)."""

from __future__ import annotations

import sys
import threading
from dataclasses import replace
from unittest.mock import create_autospec, patch

import cv2
import numpy as np
import pytest

from glider.vision import camera_manager as cm
from glider.vision.camera_manager import CameraManager, CameraSettings, CameraState


def _capture(backend: str = "MSMF"):
    cap = create_autospec(cv2.VideoCapture, instance=True)
    cap.isOpened.return_value = True
    cap.getBackendName.return_value = backend
    cap.get.return_value = 0.0
    return cap


def _connected(cap) -> CameraManager:
    cam = CameraManager()
    cam._capture = cap
    cam._state = CameraState.CONNECTED
    return cam


def _set_calls(cap) -> dict[int, float]:
    return {c.args[0]: c.args[1] for c in cap.set.call_args_list}


# --- apply_settings ---------------------------------------------------------------


def test_a_new_resolution_is_refused_while_recording():
    cam = _connected(_capture())
    with patch.object(cam, "connect") as connect:
        refused = cam.apply_settings(
            replace(cam.settings, resolution=(1280, 720), fps=60, brightness=40),
            allow_restart=False,
        )
    assert refused == {"resolution", "fps"}
    connect.assert_not_called()
    assert cam.settings.resolution == (640, 480) and cam.settings.fps == 30
    assert cam.settings.brightness == 40  # image controls still apply


def test_a_new_resolution_reconnects_rather_than_setting_a_live_capture():
    cap = _capture()
    cam = _connected(cap)
    with patch.object(cam, "connect", return_value=True) as connect:
        assert cam.apply_settings(replace(cam.settings, resolution=(1280, 720))) == set()
    connect.assert_called_once()
    assert cv2.CAP_PROP_FRAME_WIDTH not in _set_calls(cap)


def test_unticking_auto_exposure_reaches_the_camera():
    cap = _capture()
    cam = _connected(cap)
    cam.apply_settings(replace(cam.settings, auto_exposure=False, exposure=-6))
    sent = _set_calls(cap)
    assert sent[cv2.CAP_PROP_AUTO_EXPOSURE] == 0.0
    assert sent[cv2.CAP_PROP_EXPOSURE] == -6


def test_v4l2_auto_exposure_uses_its_own_menu_values():
    cap = _capture("V4L2")
    cam = _connected(cap)
    cam.apply_settings(replace(cam.settings, brightness=10))
    assert _set_calls(cap)[cv2.CAP_PROP_AUTO_EXPOSURE] == 3.0  # 1 would be manual


def test_a_picamera2_camera_reconnects_to_take_new_settings():
    cam = CameraManager()
    cam._state = CameraState.STREAMING
    cam._using_picamera2 = True
    with (
        patch.object(cam, "connect", return_value=True) as connect,
        patch.object(cam, "start_streaming", return_value=True),
        patch.object(cam, "disconnect"),
    ):
        cam.apply_settings(replace(cam.settings, brightness=10))
    connect.assert_called_once()


# --- connect paths ------------------------------------------------------------------


def test_the_windows_miniscope_standard_fallback_can_succeed():
    cam = CameraManager()
    cam._settings = CameraSettings(miniscope_mode=True)
    cap = _capture()
    cap.grab.return_value = True
    cap.retrieve.return_value = (True, np.zeros((4, 4, 3), np.uint8))
    with (
        patch.object(cm.sys, "platform", "win32"),
        patch.object(cm.cv2, "VideoCapture", return_value=cap),
        patch.object(cm.time, "sleep"),
    ):
        assert cam._try_connect_with_backend(cv2.CAP_DSHOW) is True


# --- miniscope watchdog -------------------------------------------------------------


def test_the_miniscope_kick_runs_off_the_capture_thread_and_restores_controls():
    cam = CameraManager()
    cam._settings = CameraSettings(miniscope_mode=True, led_power=50, brightness=7)
    done = threading.Event()
    calls = []

    def restore(index, settings):
        calls.append(("restore", settings.brightness))
        done.set()

    with (
        patch.object(cm, "_wake_up_miniscope", side_effect=lambda i: calls.append("kick")),
        patch.object(cm, "_apply_miniscope_controls", side_effect=restore),
    ):
        cam._kick_miniscope(0.2)
        cam._kick_miniscope(0.2)  # rate-limited
        assert done.wait(2.0)
    assert calls == ["kick", ("restore", 7)]
    assert cam._miniscope_kicker is not threading.current_thread()


# --- disconnect under a stuck read ---------------------------------------------------


@pytest.mark.skipif(sys.platform == "emscripten", reason="threads")
def test_disconnect_does_not_release_a_capture_a_stuck_loop_is_reading():
    cam = CameraManager()
    cap = _capture()
    cam._capture = cap
    stuck = threading.Event()
    cam._capture_thread = threading.Thread(target=stuck.wait, daemon=True)
    cam._capture_thread.start()

    cam._release_handles()
    cap.release.assert_not_called()  # the loop is still inside grab()
    assert cam._capture is None

    stuck.set()
    cam._capture_thread.join(1.0)
    cam._release_orphaned_handles()  # what the loop does on its way out
    cap.release.assert_called_once()
