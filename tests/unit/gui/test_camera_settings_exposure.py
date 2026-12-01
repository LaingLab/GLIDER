"""Unticking Auto exposure in the camera settings dialog reaches the camera's settings."""

from __future__ import annotations

from glider.gui.dialogs.camera_settings_dialog import CameraSettingsDialog
from glider.vision.camera_manager import CameraSettings


def test_manual_exposure_is_saved_as_manual(qtbot):
    dialog = CameraSettingsDialog(camera_settings=CameraSettings())
    qtbot.addWidget(dialog)
    dialog._auto_exposure_cb.setChecked(False)
    dialog._exposure_slider.setValue(-7)
    dialog._save_settings()
    saved = dialog.get_camera_settings()
    assert saved.auto_exposure is False  # the flag CameraManager reads
    assert saved.exposure == -7


def test_auto_exposure_is_saved_as_auto(qtbot):
    dialog = CameraSettingsDialog(camera_settings=CameraSettings(auto_exposure=False, exposure=-5))
    qtbot.addWidget(dialog)
    dialog._auto_exposure_cb.setChecked(True)
    dialog._save_settings()
    assert dialog.get_camera_settings().auto_exposure is True
