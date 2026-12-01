"""LL-110: New/Open must not leave the camera arena pointing at a deleted zone editor."""

from __future__ import annotations

from unittest.mock import create_autospec

from glider.core.glider_core import GliderCore
from glider.gui.main_window import MainWindow


def test_resetting_the_experiment_page_forgets_the_zone_editor():
    window = create_autospec(MainWindow, instance=True)
    window._experiment_page = None
    window._zone_editor = object()  # the editor the page deleteLater()s

    MainWindow._reset_experiment_page(window)

    assert window._zone_editor is None


def test_a_camera_arena_after_a_reset_does_not_reach_the_old_editor():
    class _Deleted:
        def set_calibration(self, arena):
            raise RuntimeError("Internal C++ object already deleted.")

    window = create_autospec(MainWindow, instance=True)
    window._experiment_page = None
    window._camera_panel = None
    window._core = create_autospec(GliderCore, instance=True)
    window._zone_editor = _Deleted()

    MainWindow._reset_experiment_page(window)
    MainWindow._set_camera_arena(window, object())  # must not raise
