"""LL-110: Batch Pose Tracking zone size, re-gate snapshot, close prompt."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from glider.gui.pose_batch.window import PoseBatchWindow
from tests.unit.gui.pose_batch.test_window_arena import (
    OTHER_QUAD,
    _accept_arena_dialog,
    _answer_overwrite,
    _arena,
    _ready_window,
)


@pytest.fixture
def window(qtbot):
    widget = PoseBatchWindow()
    qtbot.addWidget(widget)
    return widget


def test_the_arena_dialog_opens_at_the_batch_zone_size(window, tmp_path, monkeypatch):
    """Confirming another video's arena must not reset a 15 cm centre zone to
    the dialog's 10 cm default for the whole batch."""
    videos = _ready_window(window, tmp_path, count=2)
    window._zone_cm = 15.0
    _accept_arena_dialog(monkeypatch, returning=_arena())

    window._open_arena(videos[1])

    assert window._zone_cm == 15.0


def test_a_regate_works_on_a_snapshot_of_the_arenas(window, tmp_path, monkeypatch, qtbot):
    """Copy Arena to Selected during a re-gate must not change what it gates."""
    from PySide6.QtWidgets import QMessageBox

    video = _ready_window(window, tmp_path, with_csv=True)
    window._calibrations.set_arena(video, _arena())
    _answer_overwrite(monkeypatch, QMessageBox.StandardButton.Yes)
    seen = {}

    def fake_regate(videos, calibrations, **kwargs):
        seen["set"] = calibrations
        return 0, 0

    monkeypatch.setattr("glider.gui.pose_batch.regate_worker.regate_videos", fake_regate)
    window._start_regate()
    qtbot.waitUntil(lambda: window._regate_thread is None, timeout=5000)

    assert seen["set"] is not window._calibrations
    original = seen["set"].get_arena(video)
    window._calibrations.set_arena(video, _arena(OTHER_QUAD))
    assert seen["set"].get_arena(video) is original


def test_closing_mid_batch_asks_first(window, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    prompts = _answer_overwrite(monkeypatch, QMessageBox.StandardButton.No)
    cancelled = []
    window._thread = SimpleNamespace(quit=lambda: None, wait=lambda ms: True)
    window._worker = SimpleNamespace(cancel=lambda: cancelled.append(True))
    window.show()

    window.close()

    assert prompts and not cancelled
    assert window.isVisible()
    window._thread = window._worker = None
