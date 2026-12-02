"""*Try the Demo* on the landing page (LL-47).

The button opens the demo experiment, puts the Dashboard up and hands the
bundled clip to the camera panel's rehearsal; when the rehearsal ends the run
opens in Session Review. The playback itself is covered end to end in
``tests/unit/test_demo.py``; these pin the window's half of it.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QPushButton

from glider import demo
from glider.gui.behavior.analysis_window import AnalysisWindow
from glider.gui.main_window import PAGE_LANDING, PAGE_OPERATOR
from glider.gui.shell.landing import LandingPage

pytestmark = pytest.mark.usefixtures("qtbot")


@pytest.fixture
def demo_dir(tmp_path, monkeypatch) -> Path:
    """Keep the demo out of the developer's real Documents/GLIDER."""
    import glider.first_run

    monkeypatch.setattr(glider.first_run, "default_data_dir", lambda: tmp_path / "GLIDER")
    return tmp_path / "GLIDER" / "Demo"


def test_the_landing_page_offers_the_demo(qtbot, tmp_path):
    page = LandingPage(QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    qtbot.addWidget(page)
    buttons = [b for b in page.findChildren(QPushButton) if "Demo" in b.text()]
    assert len(buttons) == 1

    with qtbot.waitSignal(page.demo_requested, timeout=1000):
        buttons[0].click()


def test_the_demo_opens_and_starts_rehearsing_the_clip(
    qtbot, main_window_factory, demo_dir, monkeypatch
):
    window = main_window_factory(desktop_mode=True)
    window.show()
    assert window._stack.currentIndex() == PAGE_LANDING
    asked: list[tuple[str, bool]] = []
    monkeypatch.setattr(
        window._camera_panel,
        "rehearse",
        lambda path, show_tracking=False: asked.append((path, show_tracking)) or True,
    )

    window._landing_page.demo_requested.emit()

    assert window._core.session.metadata.name == demo.DEMO_EXPERIMENT_NAME
    assert (demo_dir / demo.DEMO_FILE_NAME).is_file()
    assert [z.id for z in window._zone_config.zones] == [demo.ZONE_ID]
    assert window._stack.currentIndex() == PAGE_OPERATOR
    assert asked == [(str(demo.demo_video_path()), True)]
    assert window._demo_run_pending


def test_a_demo_that_cannot_track_is_not_left_pending(
    qtbot, main_window_factory, demo_dir, monkeypatch
):
    window = main_window_factory(desktop_mode=True)
    monkeypatch.setattr(window._camera_panel, "rehearse", lambda path, show_tracking=False: False)

    window._landing_page.demo_requested.emit()

    assert not window._demo_run_pending


def test_a_missing_clip_is_reported_and_nothing_opens(
    qtbot, main_window_factory, demo_dir, monkeypatch, tmp_path
):
    from PySide6.QtWidgets import QMessageBox

    window = main_window_factory(desktop_mode=True)
    warned: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warned.append(a[2]))
    monkeypatch.setattr(demo, "demo_video_path", lambda: tmp_path / "gone.mp4")

    window._landing_page.demo_requested.emit()

    assert warned and "missing" in warned[0]
    assert window._stack.currentIndex() == PAGE_LANDING
    assert not (demo_dir / demo.DEMO_FILE_NAME).exists()


def _review_spy(window, monkeypatch):
    import glider.gui.behavior.availability as availability

    monkeypatch.setattr(availability, "behavior_available", lambda: True)
    review = MagicMock(spec=AnalysisWindow)
    window._session_review_window = review
    monkeypatch.setattr(window, "_open_session_review", lambda: None)
    return review


def test_finishing_the_demo_opens_the_run_in_session_review(
    qtbot, main_window_factory, monkeypatch, tmp_path
):
    window = main_window_factory(desktop_mode=True)
    review = _review_spy(window, monkeypatch)
    run = tmp_path / "run01"
    run.mkdir()
    (run / "GLIDER_demo_20261201_120000_tracking.csv").write_text("x", encoding="utf-8")

    window._finish_demo(run)

    review.open_path.assert_called_once_with(run)
    assert (run / "GLIDER_demo_20261201_120000.mp4").is_file()


def test_the_end_of_the_rehearsal_finishes_the_demo(
    qtbot, main_window_factory, monkeypatch, tmp_path
):
    """The rehearsal's end is the demo's end: the run stops, then review opens
    on the folder captured when the run started -- by then the window has
    already forgotten its live run folder."""
    window = main_window_factory(desktop_mode=True)
    finished: list[Path | None] = []
    monkeypatch.setattr(window, "_finish_demo", finished.append)
    window._demo_run_pending = True
    window._demo_run_folder = tmp_path
    window._live_run_folder = None

    asyncio.get_event_loop().run_until_complete(window._end_rehearsal_async())

    assert finished == [tmp_path]
    assert not window._demo_run_pending


def test_an_ordinary_rehearsal_does_not_open_review(qtbot, main_window_factory, monkeypatch):
    window = main_window_factory(desktop_mode=True)
    finished: list[Path | None] = []
    monkeypatch.setattr(window, "_finish_demo", finished.append)

    asyncio.get_event_loop().run_until_complete(window._end_rehearsal_async())

    assert finished == []


def test_a_rehearsal_start_asks_the_core_to_track_without_a_camera(
    qtbot, main_window_factory, monkeypatch
):
    """The core only starts the tracking logger for a camera, or for a
    rehearsal it has been told about; the flag is down again afterwards."""
    window = main_window_factory(desktop_mode=True)
    seen: list[bool] = []

    async def _start():
        seen.append(window._core.rehearsal_feed)

    monkeypatch.setattr(window, "_start_async", _start)

    asyncio.get_event_loop().run_until_complete(window._rehearse_async("clip.mp4"))

    assert seen == [True]
    assert window._core.rehearsal_feed is False
