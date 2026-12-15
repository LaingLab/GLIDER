"""The session review window: ethogram scrubber, keypoint canvas, segments."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QSettings, Qt  # noqa: E402
from PySide6.QtGui import QColor, QKeyEvent  # noqa: E402
from PySide6.QtWidgets import QPushButton  # noqa: E402

from glider.analysis.behavior.session_view import SessionView  # noqa: E402
from glider.gui.behavior.analysis_window import (  # noqa: E402
    AnalysisWindow,
    KeypointCanvas,
    behavior_qcolor,
)
from glider.gui.review.timeline import HEADER_W, TimelineView  # noqa: E402

NAMES = ["nose", "l_ear", "r_ear", "tail_base"]


def _session(folder, *, n=300, with_poses=True, with_resolution=True):
    folder.mkdir(parents=True, exist_ok=True)
    labels = ["groom"] * 100 + ["locomote"] * 100 + ["groom"] * 100
    pd.DataFrame({"frame": range(n), "behavior": labels[:n]}).to_csv(
        folder / "ethogram_raw.csv", index=False
    )
    if with_poses:
        from glider.vision.pose.core import PoseData
        from glider.vision.pose.dlc import to_dlc_csv

        xy = np.zeros((n, len(NAMES), 2))
        xy[:, :, 0] = np.arange(n)[:, None]
        xy[:, :, 1] = 100.0
        to_dlc_csv(
            PoseData(
                xy=xy,
                confidence=np.ones((n, len(NAMES))),
                keypoint_names=NAMES,
                fps=30.0,
                metadata={"resolution": (640, 480)} if with_resolution else {},
            ),
            folder / "vDLC_exp-7.csv",
        )
    return folder / "ethogram_raw.csv"


class TestBehaviorColours:
    def test_a_behaviour_gets_a_stable_colour(self):
        assert behavior_qcolor("groom") == behavior_qcolor("groom")

    def test_different_behaviours_differ(self):
        assert behavior_qcolor("groom") != behavior_qcolor("locomote")

    def test_unscored_frames_read_as_background(self):
        from glider.gui.styles import colors

        assert behavior_qcolor("") == QColor(colors.BORDER)


class TestKeypointCanvas:
    def _canvas(self, qtbot, tmp_path, **kw):
        canvas = KeypointCanvas()
        qtbot.addWidget(canvas)
        canvas.resize(400, 300)
        canvas.set_view(SessionView.load(_session(tmp_path / "v", **kw)))
        return canvas

    def test_it_draws_a_session_with_poses(self, qtbot, tmp_path):
        canvas = self._canvas(qtbot, tmp_path)
        canvas.set_frame(150)
        assert canvas.grab().toImage().width() == 400

    def test_without_poses_it_says_why(self, qtbot, tmp_path):
        canvas = self._canvas(qtbot, tmp_path, with_poses=False)
        assert "No pose CSV" in canvas._why_blank()

    def test_without_a_resolution_it_says_why(self, qtbot, tmp_path):
        """Stretching points to their own range would redraw the arena."""
        canvas = self._canvas(qtbot, tmp_path, with_resolution=False)
        assert canvas._transform() is None
        assert "resolution" in canvas._why_blank()

    def test_the_transform_preserves_aspect_ratio(self, qtbot, tmp_path):
        canvas = self._canvas(qtbot, tmp_path)
        scale, dx, dy = canvas._transform()
        # 640x480 into 400x300 -> limited by width
        assert scale == pytest.approx(400 / 640)
        assert dy == pytest.approx((300 - 480 * scale) / 2)

    def test_the_trail_is_drawn_in_the_accent_colour(self, qtbot, tmp_path):
        """A QSS rgba() string is an invalid QColor, i.e. black on a black canvas."""
        canvas = self._canvas(qtbot, tmp_path)
        canvas.set_frame(150)
        # The fixture walks 1 px/frame along x at y=100; 640x480 into 400x300
        # scales by 0.625, so the trail is a horizontal line at y~62.
        image = canvas.grab().toImage()
        row = [image.pixelColor(x, y) for x in range(20, 80) for y in (61, 62, 63)]
        assert any(c.blue() > c.red() + 10 for c in row)

    def test_trail_settings_are_applied(self, qtbot, tmp_path):
        canvas = self._canvas(qtbot, tmp_path)
        canvas.set_trail(2.5, True)
        assert canvas._trail_s == pytest.approx(2.5)
        canvas.set_trail(2.5, False)
        assert canvas._show_trail is False


class TestAnalysisWindow:
    def _win(self, qtbot, tmp_path, **kw):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(_session(tmp_path / "v", **kw))
        return win

    def test_loading_populates_the_widgets(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        assert win._view is not None
        assert "300" in win._session_text.text()

    def test_selecting_a_window_fills_the_bout_table(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        win._bar.set_selection(100, 199)
        assert win._bouts.rowCount() == 1
        assert win._bouts.item(0, 0).text() == "locomote"

    def test_selection_still_arrives_in_frames(self, qtbot, tmp_path):
        """The swap from EthogramBar to TimelineView must not change the
        unit the tables receive. If it does, every window statistic is
        computed over the wrong range and nothing raises."""
        win = self._win(qtbot, tmp_path)
        received: list[tuple[int, int]] = []
        win._bar.selection_changed.connect(lambda a, b: received.append((a, b)))
        win._bar.set_selection(100, 199)
        assert received == [(100, 199)]
        assert win._bouts.item(0, 0).text() == "locomote"

    def test_a_span_across_behaviours_lists_both(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        win._bar.set_selection(50, 250)
        states = {win._bouts.item(r, 0).text() for r in range(win._bouts.rowCount())}
        assert states == {"groom", "locomote"}

    def test_the_summary_marks_segment_thresholds_as_comparison_only(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        win._bar.set_selection(0, 200)
        text = win._inspector.movement_tiles[0].toolTip()
        assert "comparison" in text and "unchanged" in text

    def test_an_uncalibrated_session_says_so_rather_than_reporting_pixels(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        win._bar.set_selection(0, 200)
        assert "no calibration" in win._inspector.movement_tiles[0].toolTip().lower()

    def test_zones_are_sized_in_pixels_without_a_calibration(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        assert win._zone_calibration() is None

    def test_the_session_scale_lets_zones_be_sized_in_cm(self, qtbot, tmp_path):
        from glider.gui.dialogs.zone_dialog import FrameScale

        win = self._win(qtbot, tmp_path)
        win._view.px_per_mm = 2.5
        assert win._zone_calibration() == FrameScale(pixels_per_mm=2.5)

    def test_a_drawn_arena_beats_the_plain_scale_for_zone_sizes(self, qtbot, tmp_path):
        from glider.vision.arena import ArenaCalibration

        win = self._win(qtbot, tmp_path)
        win._view.px_per_mm = 2.5
        arena = ArenaCalibration(corners=[(0, 0), (1, 0), (1, 1), (0, 1)])
        win._arenas[win._shown] = (arena, "test")
        assert win._zone_calibration() is arena

    def test_select_whole_session(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        win._select_all()
        assert win._bar.selection() == (0, 299)

    def test_scrubbing_moves_the_clock(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        win._set_frame(90)  # 3 s at 30 fps
        assert win._clock.text() == "00:00:03:00"

    def test_playback_stops_at_the_end(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        win._set_frame(298)
        win._toggle_play()
        win._advance()  # 299
        win._advance()  # would pass the end
        assert win._timer.isActive() is False
        assert "Play" in win._play.text()

    def test_the_repair_button_is_hidden_when_nothing_needs_repairing(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        assert win._fix_resolution_action.isVisible() is False

    def test_the_repair_button_appears_for_a_sidecar_without_a_resolution(self, qtbot, tmp_path):
        """Runs from before the field existed must still be viewable."""
        win = self._win(qtbot, tmp_path, with_resolution=False)
        assert win._fix_resolution_action.isVisible() is True

    def test_repairing_writes_the_resolution_and_reloads(self, qtbot, tmp_path, monkeypatch):
        win = self._win(qtbot, tmp_path, with_resolution=False)
        video = tmp_path / "v" / "v.mp4"
        video.write_bytes(b"")  # never opened; the reader is stubbed
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window.QFileDialog.getOpenFileName",
            lambda *a, **k: (str(video), ""),
        )
        monkeypatch.setattr("glider.vision.video_source.video_resolution", lambda _p: (800, 600))
        win._resolution_from_video()
        assert win._view.resolution == (800, 600)
        assert win._fix_resolution_action.isVisible() is False

    def test_an_unreadable_video_is_reported_and_changes_nothing(
        self, qtbot, tmp_path, monkeypatch
    ):
        win = self._win(qtbot, tmp_path, with_resolution=False)
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window.QFileDialog.getOpenFileName",
            lambda *a, **k: (str(tmp_path / "broken.mp4"), ""),
        )
        monkeypatch.setattr("glider.vision.video_source.video_resolution", lambda _p: None)
        warned = []
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window.QMessageBox.warning",
            lambda *a, **k: warned.append(a[-1]),
        )
        win._resolution_from_video()
        assert warned and win._view.resolution is None

    def test_cancelling_the_video_picker_changes_nothing(self, qtbot, tmp_path, monkeypatch):
        win = self._win(qtbot, tmp_path, with_resolution=False)
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window.QFileDialog.getOpenFileName",
            lambda *a, **k: ("", ""),
        )
        win._resolution_from_video()
        assert win._view.resolution is None

    def test_a_bad_file_is_reported_not_raised(self, qtbot, tmp_path, monkeypatch):
        shown = []
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window.QMessageBox.critical",
            lambda *a, **k: shown.append(a[-1]),
        )
        win = AnalysisWindow()
        qtbot.addWidget(win)
        bad = tmp_path / "nope.csv"
        bad.write_text("a,b\n1,2\n")
        win.load(bad)
        assert shown and win._view is None


class TestWhenPosesAreElsewhere:
    """Reusing tracked poses writes none into the output folder, so the
    window has to say what to do rather than just draw nothing."""

    def _session_without_poses(self, tmp_path):
        folder = tmp_path / "outputs" / "t4"
        folder.mkdir(parents=True)
        pd.DataFrame({"frame": range(30), "behavior": ["groom"] * 30}).to_csv(
            folder / "ethogram_raw.csv", index=False
        )
        return folder / "ethogram_raw.csv"

    def test_the_picker_appears_only_when_poses_are_missing(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(self._session_without_poses(tmp_path))
        assert win._pick_poses_action.isVisible() is True

        win.load(_session(tmp_path / "with_poses"))
        assert win._pick_poses_action.isVisible() is False

    def test_the_blank_canvas_points_at_the_button(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(self._session_without_poses(tmp_path))
        why = win._canvas._why_blank()
        assert "Choose pose CSV" in why
        assert "run.json" in why  # says where it looked, not just that it failed

    def test_choosing_a_csv_loads_it(self, qtbot, tmp_path, monkeypatch):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        etho = self._session_without_poses(tmp_path)
        win.load(etho)
        assert win._view.xy is None

        # A pose CSV somewhere the search would never look.
        elsewhere = tmp_path / "somewhere" / "else"
        elsewhere.mkdir(parents=True)
        from glider.vision.pose.core import PoseData
        from glider.vision.pose.dlc import to_dlc_csv

        chosen = elsewhere / "whatever.csv"
        to_dlc_csv(
            PoseData(
                xy=np.zeros((30, len(NAMES), 2)),
                confidence=np.ones((30, len(NAMES))),
                keypoint_names=NAMES,
                fps=30.0,
            ),
            chosen,
        )
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window.QFileDialog.getOpenFileName",
            lambda *a, **k: (str(chosen), ""),
        )
        win._choose_pose_csv()
        assert win._view.xy is not None
        assert win._view.pose_path == chosen
        assert win._pick_poses_action.isVisible() is False

    def test_the_summary_names_the_pose_file_that_was_used(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(_session(tmp_path / "v"))
        assert "vDLC_exp-7.csv" in win._session_text.text()

    def test_cancelling_the_picker_changes_nothing(self, qtbot, tmp_path, monkeypatch):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(self._session_without_poses(tmp_path))
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window.QFileDialog.getOpenFileName",
            lambda *a, **k: ("", ""),
        )
        win._choose_pose_csv()
        assert win._view.xy is None


def _key(win, key, modifier=Qt.KeyboardModifier.NoModifier):
    from PySide6.QtGui import QKeyEvent

    win.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, key, modifier))


class TestKeyboardScrubbing:
    """One pixel of a 45,000-frame bar is tens of frames, so a bout boundary
    cannot be found with the mouse at all."""

    def _win(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(_session(tmp_path / "v"))
        win._set_frame(150)
        return win

    def test_right_advances_exactly_one_frame(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        _key(win, Qt.Key.Key_Right)
        assert win._frame == 151

    def test_left_steps_back_one_frame(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        _key(win, Qt.Key.Key_Left)
        assert win._frame == 149

    def test_shift_steps_ten(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        _key(win, Qt.Key.Key_Right, Qt.KeyboardModifier.ShiftModifier)
        assert win._frame == 160

    def test_ctrl_steps_one_second(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        _key(win, Qt.Key.Key_Right, Qt.KeyboardModifier.ControlModifier)
        assert win._frame == 180  # 30 fps

    def test_stepping_past_the_end_holds_there(self, qtbot, tmp_path):
        """Wrapping to the start would read as a glitch."""
        win = self._win(qtbot, tmp_path)
        win._set_frame(299)
        _key(win, Qt.Key.Key_Right)
        assert win._frame == 299

    def test_stepping_before_the_start_holds_at_zero(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        win._set_frame(0)
        _key(win, Qt.Key.Key_Left)
        assert win._frame == 0

    def test_home_and_end_jump_to_the_edges(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        _key(win, Qt.Key.Key_End)
        assert win._frame == 299
        _key(win, Qt.Key.Key_Home)
        assert win._frame == 0

    def test_space_toggles_playback(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        _key(win, Qt.Key.Key_Space)
        assert win._timer.isActive() is True
        _key(win, Qt.Key.Key_Space)
        assert win._timer.isActive() is False

    def test_stepping_stops_playback(self, qtbot, tmp_path):
        """Nudging a frame while playing should leave you on that frame."""
        win = self._win(qtbot, tmp_path)
        win._toggle_play()
        _key(win, Qt.Key.Key_Right)
        assert win._timer.isActive() is False
        assert "Play" in win._play.text()

    def test_keys_are_inert_before_a_session_is_loaded(self, qtbot):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        _key(win, Qt.Key.Key_Right)  # must not raise
        assert win._frame == 0


class TestTheTimelineHasOneLane:
    """Freezing and darting are values of the behaviour, not a parallel
    track, so a second lane would draw the same frames twice."""

    def _session_with_freezing(self, tmp_path, n=300):
        folder = tmp_path / "sp"
        folder.mkdir(parents=True, exist_ok=True)
        labels = ["groom"] * n
        for i in range(100, 160):
            labels[i] = "freezing"
        pd.DataFrame(
            {
                "frame": range(n),
                "behavior": labels,
                "speed_px_frame": [0.4] * n,
                "speed_cm_s": [1.2] * n,
            }
        ).to_csv(folder / "ethogram_raw.csv", index=False)
        return folder / "ethogram_raw.csv"

    def _timeline_view(self, qtbot, tmp_path):
        view = TimelineView()
        qtbot.addWidget(view)
        view.resize(HEADER_W + 300, 120)
        view.set_view(SessionView.load(self._session_with_freezing(tmp_path)))
        return view

    def test_the_ethogram_is_one_lane(self, qtbot, tmp_path):
        view = self._timeline_view(qtbot, tmp_path)
        assert [row.kind for row in view._rows()] == ["group", "behavior"]

    def test_freezing_is_drawn_in_its_own_colour(self, qtbot, tmp_path):
        view = self._timeline_view(qtbot, tmp_path)
        y = int(view.lane_rect("ethogram").top() + 5)
        image = view.grab().toImage()
        assert image.pixelColor(int(view.x_of_frame(130)), y) != image.pixelColor(
            int(view.x_of_frame(20)), y
        )

    def test_freeze_bouts_reach_the_one_table(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(self._session_with_freezing(tmp_path))
        win._bar.set_selection(0, 299)
        states = {win._bouts.item(r, 0).text() for r in range(win._bouts.rowCount())}
        assert states == {"groom", "freezing"}


class TestVideoPlayback:
    def test_the_video_toggle_is_disabled_without_one(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(_session(tmp_path / "v"))
        assert win._video_on.isEnabled() is False

    def test_a_video_enables_the_toggle_and_is_named(self, qtbot, tmp_path):
        import cv2

        folder = tmp_path / "v"
        etho = _session(folder)
        clip = folder / "v.mp4"
        writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (64, 48))
        for i in range(300):
            writer.write(np.full((48, 64, 3), i % 255, dtype=np.uint8))
        writer.release()

        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(etho)
        assert win._view.video_path == clip
        assert win._video_on.isEnabled() is True
        assert "v.mp4" in win._session_text.text()
        # And it actually decodes.
        assert win._canvas._frame_image(10) is not None
        win._canvas._close_reader()


class TestACohortOfSessions:
    """A cohort is the unit of analysis, not a session — the question is
    almost always what thirty animals did over the same stretch."""

    def _cohort(self, tmp_path, n=4, rows=300):
        ethograms = []
        for i in range(n):
            folder = tmp_path / "outputs" / f"t{i}"
            folder.mkdir(parents=True)
            # Different behaviour per animal, same length.
            labels = (["groom"] * (50 + 20 * i) + ["locomote"] * rows)[:rows]
            for f in range(100, 100 + 30 * (i + 1)):
                labels[f] = "freezing"
            pd.DataFrame(
                {
                    "frame": range(rows),
                    "behavior": labels,
                    "speed_px_frame": [0.4] * rows,
                    "speed_cm_s": [1.2] * rows,
                }
            ).to_csv(folder / "ethogram_raw.csv", index=False)
            ethograms.append(folder / "ethogram_raw.csv")
        return ethograms

    def test_many_sessions_load_at_once(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_many(self._cohort(tmp_path))
        assert len(win._cohort) == 4
        assert win._pool.count() == 4

    def test_a_single_session_is_one_row(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(_session(tmp_path / "v"))
        assert win._pool.count() == 1

    def test_switching_session_keeps_the_window(self, qtbot, tmp_path):
        """The window is the question; changing which animal answers it must
        not silently reset it."""
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_many(self._cohort(tmp_path))
        win._bar.set_selection(100, 199)
        win._pool.select(2)
        assert win._bar.selection() == (100, 199)
        assert win._view is win._cohort[2][1]

    def test_the_same_window_is_applied_to_every_session(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_many(self._cohort(tmp_path))
        rows = win.cohort_rows(100, 199)
        assert len(rows) == 4
        assert {r["session"] for r in rows} == {"t0", "t1", "t2", "t3"}
        assert all(r["duration_s"] == pytest.approx(100 / 30.0) for r in rows)

    def test_freezing_is_reported_per_session(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_many(self._cohort(tmp_path))
        rows = {r["session"]: r for r in win.cohort_rows(0, 299)}
        # Animal i freezes for 30*(i+1) frames.
        assert rows["t0"]["freezing_s"] == pytest.approx(30 / 30.0)
        assert rows["t3"]["freezing_s"] == pytest.approx(120 / 30.0)

    def test_the_epoch_table_fills_on_selection(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_many(self._cohort(tmp_path))
        win._tables.setCurrentWidget(win._epoch)  # filled only while shown
        win._bar.set_selection(0, 299)
        assert win._epoch.session_count() == 4
        assert win._tables.tabText(1) == "Epoch table (4)"

    def test_one_unreadable_session_does_not_lose_the_rest(self, qtbot, tmp_path, monkeypatch):
        ethograms = self._cohort(tmp_path)
        bad = tmp_path / "outputs" / "broken" / "ethogram_raw.csv"
        bad.parent.mkdir(parents=True)
        bad.write_text("a,b\n1,2\n")
        warned = []
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window.QMessageBox.warning",
            lambda *a, **k: warned.append(a[-1]),
        )
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_many([*ethograms, bad])
        assert len(win._cohort) == 4
        assert warned and "broken" in warned[0]

    def test_export_writes_a_row_per_session(self, qtbot, tmp_path, monkeypatch):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_many(self._cohort(tmp_path))
        win._bar.set_selection(0, 299)
        out = tmp_path / "window_summary.csv"
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window.QFileDialog.getSaveFileName",
            lambda *a, **k: (str(out), ""),
        )
        win._export_window()
        written = pd.read_csv(out)
        assert len(written) == 4
        assert {"session", "start_frame", "end_frame", "freezing_s"} <= set(written.columns)
        assert (written["start_frame"] == 0).all()

    def test_export_is_disabled_until_a_window_is_chosen(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_many(self._cohort(tmp_path))
        assert win._export_window_action.isEnabled() is False
        win._bar.set_selection(0, 99)
        assert win._export_window_action.isEnabled() is True


class TestClearingTheRangeClearsItsNumbers:
    def test_clearing_empties_every_range_table(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(_session(tmp_path / "v"))
        win._bar.set_selection(100, 199)
        assert win._bouts.rowCount() == 1
        win._bar.clear_selection()
        assert win._bouts.rowCount() == 0
        assert win._zone_table.rowCount() == 0
        assert win._epoch.session_count() == 0
        assert win._tables.tabText(win._tables.indexOf(win._epoch)) == "Epoch table"

    def test_a_new_file_does_not_show_the_old_files_bouts(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(_session(tmp_path / "a"))
        win._bar.set_selection(100, 199)
        win.load(_session(tmp_path / "b"))
        assert win._bouts.rowCount() == 0


class TestZonesInTheWindow:
    """The spatial suite existed but could not be reached from a video-derived
    session at all — no time in zone, no entries, no heatmap."""

    def _zones(self):
        from glider.vision.zones import Zone, ZoneConfiguration, ZoneShape

        config = ZoneConfiguration()
        config.add_zone(
            Zone(
                id="centre",
                name="centre",
                shape=ZoneShape.RECTANGLE,
                vertices=[(0.25, 0.25), (0.75, 0.75)],
            )
        )
        return config

    def _win(self, qtbot, tmp_path, with_zones=True):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(_session(tmp_path / "v"))
        if with_zones:
            win._zones = self._zones()
            win._canvas.set_zones(win._zones)
        return win

    def test_the_zone_table_fills_on_selection(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        win._bar.set_selection(0, 299)
        assert win._zone_table.rowCount() >= 1
        assert "ZONES (" in win._inspector.zones_title.text()

    def test_without_zones_the_table_stays_empty(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path, with_zones=False)
        win._bar.set_selection(0, 299)
        assert win._zone_table.rowCount() == 0
        assert win._inspector.zones_title.text() == "ZONES"

    def test_zone_columns_reach_the_cohort_export(self, qtbot, tmp_path, monkeypatch):
        win = self._win(qtbot, tmp_path)
        win._bar.set_selection(0, 299)
        out = tmp_path / "window.csv"
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window.QFileDialog.getSaveFileName",
            lambda *a, **k: (str(out), ""),
        )
        win._export_window()
        written = pd.read_csv(out)
        zone_cols = [c for c in written.columns if c.startswith("zone_")]
        assert any(c.endswith("_s") for c in zone_cols)
        assert any(c.endswith("_entries") for c in zone_cols)
        assert any(c.endswith("_latency_s") for c in zone_cols)

    def test_window_summary_carries_the_panel_numbers(self, qtbot, tmp_path):
        """Everything the Selected-window panel shows should reach the CSV.

        The window-derived thresholds are not the applied ones: the panel calls
        them what this window alone would give, and they are what a reader needs
        to judge whether the loaded thresholds suited this stretch.
        """
        win = self._win(qtbot, tmp_path)
        win._bar.set_selection(0, 299)
        rows = win.cohort_rows(0, 299)

        assert rows, "no cohort rows to check"
        row = rows[0]
        for column in (
            "duration_s",
            "duration_min",
            "distance_cm",
            "mean_cm_s",
            "peak_cm_s",
            "window_freeze_threshold",
            "window_dart_threshold",
            "window_threshold_unit",
        ):
            assert column in row, f"missing column: {column}"

        assert row["duration_min"] == pytest.approx(row["duration_s"] / 60.0)
        # unit-neutral on purpose: an uncalibrated session reports px/frame
        assert row["window_threshold_unit"] in ("cm/s", "px/frame", "")

    def test_the_panel_numbers_reach_the_written_csv(self, qtbot, tmp_path, monkeypatch):
        """The dict is not the deliverable — the file on disk is."""
        win = self._win(qtbot, tmp_path)
        win._bar.set_selection(0, 299)
        out = tmp_path / "window.csv"
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window.QFileDialog.getSaveFileName",
            lambda *a, **k: (str(out), ""),
        )
        win._export_window()
        written = pd.read_csv(out)
        for column in (
            "duration_min",
            "window_freeze_threshold",
            "window_dart_threshold",
            "window_threshold_unit",
        ):
            assert column in written.columns, f"missing column: {column}"

    def test_the_heatmap_is_off_until_asked_for(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        win._bar.set_selection(0, 299)
        assert win._canvas._heatmap is None

    def test_the_heatmap_appears_for_the_selected_window(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        win._heatmap_on.setChecked(True)
        win._bar.set_selection(0, 299)
        assert win._canvas._heatmap is not None

    def test_turning_it_off_clears_the_overlay(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        win._heatmap_on.setChecked(True)
        win._bar.set_selection(0, 299)
        win._heatmap_on.setChecked(False)
        assert win._canvas._heatmap is None

    def test_has_heatmap_follows_the_drawn_overlay(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        assert win._canvas.has_heatmap() is False
        win._heatmap_on.setChecked(True)
        win._bar.set_selection(0, 299)
        assert win._canvas.has_heatmap() is True
        win._heatmap_on.setChecked(False)
        assert win._canvas.has_heatmap() is False

    def test_export_button_is_disabled_until_a_heatmap_is_drawn(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        assert win._export_heatmap_btn.isEnabled() is False
        win._heatmap_on.setChecked(True)
        win._bar.set_selection(0, 299)
        assert win._export_heatmap_btn.isEnabled() is True

    def test_turning_the_heatmap_off_disables_the_export(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        win._heatmap_on.setChecked(True)
        win._bar.set_selection(0, 299)
        win._heatmap_on.setChecked(False)
        assert win._export_heatmap_btn.isEnabled() is False
        assert win._heatmap_grid is None

    def test_a_spatial_error_leaves_the_export_disabled(self, qtbot, tmp_path, monkeypatch):
        """The checkbox stays checked on this path, so the checkbox alone is
        not a safe enable rule."""
        from glider.analysis.behavior import spatial

        win = self._win(qtbot, tmp_path)

        def _boom(*_a, **_k):
            raise spatial.SpatialError("no poses")

        win._heatmap_on.setChecked(True)
        win._bar.set_selection(0, 299)
        assert win._export_heatmap_btn.isEnabled() is True  # a real grid first

        monkeypatch.setattr(spatial, "occupancy_grid", _boom)
        win._bar.set_selection(0, 199)  # re-fire; the checkbox stays checked

        assert win._heatmap_on.isChecked() is True
        assert win._heatmap_grid is None
        assert win._export_heatmap_btn.isEnabled() is False

    def test_loading_another_session_clears_the_heatmap(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        win._heatmap_on.setChecked(True)
        win._bar.set_selection(0, 299)
        assert win._export_heatmap_btn.isEnabled() is True

        second = _session(tmp_path / "second")
        win.load(second)

        assert win._canvas.has_heatmap() is False
        assert win._heatmap_grid is None
        assert win._export_heatmap_btn.isEnabled() is False

    def test_exporting_writes_a_png_and_a_csv(self, qtbot, tmp_path, monkeypatch):
        from glider.gui.behavior import analysis_window as mod

        win = self._win(qtbot, tmp_path)
        win._heatmap_on.setChecked(True)
        win._bar.set_selection(0, 299)

        target = tmp_path / "out" / "picked.png"
        target.parent.mkdir()
        monkeypatch.setattr(mod.QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))

        win._export_heatmap()

        assert target.exists()
        csv_path = target.with_suffix(".csv")
        assert csv_path.exists()

        # The file must be the grid the overlay was drawn from, not a fresh
        # computation: same shape, same values, same orientation (rows y,
        # columns x). Recomputing at a different bin count would pass a
        # mere existence check.
        grid = win._heatmap_grid[0]
        table = pd.read_csv(csv_path, index_col=0)
        assert table.shape == (grid.shape[1], grid.shape[0])
        assert table.to_numpy().tolist() == grid.T.astype(int).tolist()

    def test_exporting_is_a_no_op_when_cancelled(self, qtbot, tmp_path, monkeypatch):
        from glider.gui.behavior import analysis_window as mod

        win = self._win(qtbot, tmp_path)
        win._heatmap_on.setChecked(True)
        win._bar.set_selection(0, 299)
        monkeypatch.setattr(mod.QFileDialog, "getSaveFileName", lambda *a, **k: ("", ""))

        win._export_heatmap()  # must not raise

    def test_the_canvas_paints_with_zones_and_heatmap(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        win._heatmap_on.setChecked(True)
        win._bar.set_selection(0, 299)
        # The canvas is laid out by the window, so pin that it paints rather
        # than what size the layout gave it.
        image = win._canvas.grab().toImage()
        assert image.width() > 0 and image.height() > 0

    def test_a_session_without_poses_does_not_break_zones(self, qtbot, tmp_path):
        folder = tmp_path / "nop"
        folder.mkdir()
        pd.DataFrame({"frame": range(60), "behavior": ["groom"] * 60}).to_csv(
            folder / "ethogram_raw.csv", index=False
        )
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(folder / "ethogram_raw.csv")
        win._zones = self._zones()
        win._heatmap_on.setChecked(True)
        win._bar.set_selection(0, 59)  # must not raise
        assert win._zone_table.rowCount() == 0


def _windowed_session(tmp_path, first=3600, n=9000):
    """An ethogram that starts partway into its video, as a windowed run does."""
    folder = tmp_path / "outputs" / "t9"
    folder.mkdir(parents=True)
    pd.DataFrame({"frame": range(first, first + n), "behavior": ["groom"] * n}).to_csv(
        folder / "ethogram_raw.csv", index=False
    )
    return folder / "ethogram_raw.csv"


class TestTheTimelineCoversTheEthogram:
    """A run that scored minutes 2-7 has no frames before 3600, and a
    timeline drawn from zero spends its first eighth showing nothing."""

    def test_the_bar_starts_where_the_ethogram_starts(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(_windowed_session(tmp_path))
        assert win._bar.frame_bounds() == (3600, 12599)

    def test_the_playhead_opens_on_the_first_scored_frame(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(_windowed_session(tmp_path))
        assert win._frame == 3600

    def _timeline_view(self, qtbot, tmp_path):
        view = TimelineView()
        qtbot.addWidget(view)
        view.resize(HEADER_W + 300, 120)
        view.set_view(SessionView.load(_windowed_session(tmp_path)))
        return view

    def test_clicking_the_far_left_lands_on_the_first_frame(self, qtbot, tmp_path):
        view = self._timeline_view(qtbot, tmp_path)
        assert view.frame_at_x(HEADER_W) == 3600
        # 9000 frames across 300 px is 30 frames per pixel.
        assert 12570 <= view.frame_at_x(HEADER_W + 299.9) <= 12599

    def test_the_scored_range_fills_the_width(self, qtbot, tmp_path):
        view = self._timeline_view(qtbot, tmp_path)
        assert view.x_of_frame(3600) == pytest.approx(HEADER_W)
        assert view.x_of_frame(12599) == pytest.approx(HEADER_W + 300.0, abs=0.5)

    def test_stepping_left_holds_at_the_first_scored_frame(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(_windowed_session(tmp_path))
        _key(win, Qt.Key.Key_Left)
        assert win._frame == 3600

    def test_playback_stops_at_the_last_scored_frame(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(_windowed_session(tmp_path))
        win._set_frame(12599)
        win._toggle_play()
        win._advance()
        assert win._timer.isActive() is False

    def test_a_whole_session_is_unaffected(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(_session(tmp_path / "v"))
        assert win._bar.frame_bounds() == (0, 299)
        assert win._frame == 0


class TestSwitchingSessionsIsCheap:
    """Recomputing thirty sessions to redraw a table that did not change made
    flicking between animals feel like the app had hung."""

    def _cohort(self, tmp_path, n=4, rows=300):
        out = []
        for i in range(n):
            folder = tmp_path / "outputs" / f"t{i}"
            folder.mkdir(parents=True)
            pd.DataFrame({"frame": range(rows), "behavior": ["groom"] * rows}).to_csv(
                folder / "ethogram_raw.csv", index=False
            )
            out.append(folder / "ethogram_raw.csv")
        return out

    def test_the_range_stats_are_computed_once_per_window(self, qtbot, tmp_path, monkeypatch):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_many(self._cohort(tmp_path))

        calls = []
        original = SessionView.segment_stats
        monkeypatch.setattr(
            SessionView,
            "segment_stats",
            lambda self, *a, **k: (calls.append(1), original(self, *a, **k))[1],
        )
        win._bar.set_selection(0, 299)
        after_first = len(calls)
        win._pool.select(2)
        win._pool.select(3)
        # Switching costs the shown session only, not the cohort again.
        assert len(calls) - after_first <= 2

    def test_changing_the_window_does_recompute(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_many(self._cohort(tmp_path))
        win._bar.set_selection(0, 299)
        first = win.cohort_rows(0, 299)
        assert win.cohort_rows(0, 299) is first  # cached
        assert win.cohort_rows(0, 199) is not first  # different window

    def test_loading_a_new_cohort_drops_the_cache(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_many(self._cohort(tmp_path, n=4))
        win._bar.set_selection(0, 299)
        win.cohort_rows(0, 299)
        win.load_many(self._cohort(tmp_path / "second", n=2))
        assert len(win.cohort_rows(0, 299)) == 2


class TestColoursAreActuallyDistinct:
    """Two behaviours in one session must never be drawn the same.

    The palette slot used to come from a hash of the name, which has no reason
    to avoid collisions and routinely put neighbouring behaviours on adjacent
    hues. Given the session's own label set, the first N palette entries are
    handed out in order instead.
    """

    def test_every_behaviour_in_a_session_gets_its_own_colour(self):
        from glider.gui.behavior.analysis_window import behavior_order, behavior_qcolor

        names = ["darting", "dig", "freezing", "grooming", "rearing", "sniffing"]
        order = behavior_order(names)
        colours = [behavior_qcolor(n, order).name() for n in order]
        assert len(set(colours)) == len(names)

    def test_the_hash_fallback_could_collide_and_the_order_fixes_it(self):
        """Not hypothetical: anagrams hash identically."""
        from glider.gui.behavior.analysis_window import behavior_qcolor

        assert behavior_qcolor("stop").name() == behavior_qcolor("post").name()
        order = ["post", "stop"]
        assert behavior_qcolor("stop", order).name() != behavior_qcolor("post", order).name()

    def test_the_order_does_not_depend_on_which_animal_came_first(self):
        from glider.gui.behavior.analysis_window import behavior_order

        assert behavior_order(["b", "a", "b"]) == behavior_order(["a", "b", "a"])

    def test_unscored_frames_are_not_given_a_behaviour_colour(self):
        from glider.gui.behavior.analysis_window import behavior_qcolor
        from glider.gui.styles import colors

        assert behavior_qcolor("", ["a"]).name() == QColor(colors.BORDER).name()

    def test_the_palette_has_no_duplicates(self):
        from glider.analysis.behavior.vocabulary import DEFAULT_PALETTE

        assert len(set(DEFAULT_PALETTE)) == len(DEFAULT_PALETTE)

    def test_the_overlay_and_the_vocabulary_cannot_drift(self):
        """One palette, converted — not two lists kept in step by hand."""
        from glider.analysis.behavior.classify.overlay import _PALETTE_BGR
        from glider.analysis.behavior.vocabulary import DEFAULT_PALETTE

        assert len(_PALETTE_BGR) == len(DEFAULT_PALETTE)
        b, g, r = _PALETTE_BGR[0]
        assert f"#{r:02x}{g:02x}{b:02x}" == DEFAULT_PALETTE[0]


class TestSteppingBetweenBoutsInTheWindow:
    """`[` and `]` move to bout boundaries, which is what review consists of."""

    def _window(self, qtbot, tmp_path):
        window = AnalysisWindow()
        qtbot.addWidget(window)
        window.load(_session(tmp_path / "t1"))
        return window

    def test_the_picker_lists_the_session_s_behaviours(self, qtbot, tmp_path):
        window = self._window(qtbot, tmp_path)
        items = [window._bout_filter.itemText(i) for i in range(window._bout_filter.count())]
        assert items == ["Any change", "groom", "locomote"]

    def test_stepping_forward_lands_on_the_next_boundary(self, qtbot, tmp_path):
        window = self._window(qtbot, tmp_path)
        window._set_frame(40)
        window._step_bout(+1)
        assert window._frame == 100  # groom -> locomote

    def test_stepping_back_lands_on_the_boundary_behind(self, qtbot, tmp_path):
        window = self._window(qtbot, tmp_path)
        window._set_frame(250)
        window._step_bout(-1)
        assert window._frame == 200

    def test_a_chosen_behaviour_skips_the_others(self, qtbot, tmp_path):
        window = self._window(qtbot, tmp_path)
        window._bout_filter.setCurrentIndex(window._bout_filter.findData("groom"))
        window._set_frame(50)
        window._step_bout(+1)
        assert window._frame == 200  # the second groom bout, not the locomote start

    def test_the_last_bout_holds_rather_than_wrapping(self, qtbot, tmp_path):
        """Wrapping to the top of the session while reviewing the end is a trap."""
        window = self._window(qtbot, tmp_path)
        window._set_frame(280)
        window._step_bout(+1)
        assert window._frame == 200

    def test_the_readout_names_the_bout_and_how_far_into_it(self, qtbot, tmp_path):
        window = self._window(qtbot, tmp_path)
        window._set_frame(115)
        text = window._bout_label.text()
        assert "locomote" in text
        assert "3.33 s" in text  # 100 frames at 30 fps
        assert "0.50 s in" in text  # 15 frames past the start

    def test_the_readout_counts_the_last_row_s_whole_stride(self, qtbot):
        """Scored every third frame, a bout of rows 30, 33 .. 57 runs to frame 60:
        1.00 s at 30 fps, not the 28 frames (0.93 s) from first to last row."""
        window = AnalysisWindow()
        qtbot.addWidget(window)
        labels = ["groom"] * 10 + ["locomote"] * 10 + ["groom"] * 10
        window._view = SessionView(labels=labels, frames=np.arange(0, 90, 3), fps=30.0)
        window._frame = 45
        text = window._describe_bout()
        assert "locomote · 1.00 s" in text
        assert "0.50 s in" in text

    def test_the_brackets_are_wired_to_the_stepper(self, qtbot, tmp_path):
        window = self._window(qtbot, tmp_path)
        window._set_frame(40)
        window.keyPressEvent(
            QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_BracketRight, Qt.KeyboardModifier(0))
        )
        assert window._frame == 100


class TestTheCohortTabShowsTheAppliedThresholds:
    """The cut-offs that produced the freezing and darting columns beside them.

    A cohort file is pooled in px/frame and only becomes cm/s through each
    video's own scale, so this is per session — and it is the only place the
    number a methods section has to quote actually appears.
    """

    def _session_with_run(self, tmp_path, name, manifest):
        import json

        path = _session(tmp_path / name)
        (path.parent / "run.json").write_text(json.dumps({"schema_version": 1, **manifest}))
        return path

    def test_the_cut_offs_appear_in_the_rows(self, qtbot, tmp_path):
        window = AnalysisWindow()
        qtbot.addWidget(window)
        window.load(
            self._session_with_run(
                tmp_path,
                "t1",
                {"freeze_threshold": 0.25, "dart_threshold": 12.0, "cm_s_per_px_frame": 2.0},
            )
        )
        row = window.cohort_rows(0, 299)[0]
        assert row["freeze_threshold_cm_s"] == pytest.approx(0.5)
        assert row["dart_threshold_cm_s"] == pytest.approx(24.0)

    def test_the_table_shows_them_in_cm_per_second(self, qtbot, tmp_path):
        window = AnalysisWindow()
        qtbot.addWidget(window)
        window.load(
            self._session_with_run(
                tmp_path,
                "t1",
                {"freeze_threshold": 0.25, "dart_threshold": 12.0, "cm_s_per_px_frame": 2.0},
            )
        )
        window._tables.setCurrentWidget(window._epoch)  # filled only while shown
        window._select_all()
        window._epoch.set_metrics(["freeze_threshold"])
        grid = window._epoch.table
        headers = [grid.horizontalHeaderItem(c).text() for c in range(grid.columnCount())]
        assert "Freeze < (cm/s)" in headers
        row = window._epoch.row_of(0)
        assert grid.item(row, headers.index("Freeze < (cm/s)")).text() == "0.50"

    def test_an_uncalibrated_run_shows_pixels_rather_than_nothing(self, qtbot, tmp_path):
        """It had real thresholds; it just never had a scale."""
        window = AnalysisWindow()
        qtbot.addWidget(window)
        window.load(
            self._session_with_run(
                tmp_path, "t1", {"freeze_threshold": 0.25, "dart_threshold": 12.0}
            )
        )
        assert window._threshold_text(window.cohort_rows(0, 299)[0], "freeze") == "0.250 px/f"

    def test_a_run_with_no_manifest_shows_a_dash(self, qtbot, tmp_path):
        window = AnalysisWindow()
        qtbot.addWidget(window)
        window.load(_session(tmp_path / "t1"))
        assert window._threshold_text(window.cohort_rows(0, 299)[0], "dart") == "—"


def _recording(folder, *, n=300, fps=30.0, states=("resting", "active"), flow_start=0):
    """A GLIDER recording directory: tracking + events, one LED on a pin.

    Written here rather than imported from ``tests/unit/analysis/conftest.py``
    — pytest runs this repository in importlib mode, which deliberately does
    not let one test module import another. Only the columns the timeline
    reads are present.
    """
    from datetime import datetime, timedelta

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    base = datetime(2026, 5, 25, 14, 0, 30)

    def stamp(frame):
        return (base + timedelta(seconds=frame / fps)).isoformat(timespec="milliseconds")

    with open(folder / "rec_tracking.csv", "w", encoding="utf-8") as f:
        f.write("# GLIDER Tracking Data\n\n")
        f.write("frame,timestamp,elapsed_ms,object_id,behavioral_state\n")
        for i in range(n):
            state = states[0] if i < n // 2 else states[1]
            f.write(f"{i},{stamp(i)},{i / fps * 1000:.1f},0,{state}\n")

    with open(folder / "rec_events.csv", "w", encoding="utf-8") as f:
        f.write("# GLIDER Device Event Log\n\n")
        f.write(
            "frame,timestamp,elapsed_ms,source,board_id,device_id,device_type,"
            "pin,pin_type,value\n"
        )
        rows = [
            (flow_start, "flow_marker", "", "", "", "", "", "start"),
            (30, "output_write", "board0", "led1", "LED", "5", "DIGITAL", "1"),
            (150, "output_write", "board0", "led1", "LED", "5", "DIGITAL", "0"),
            (n - 1, "flow_marker", "", "", "", "", "", "end"),
        ]
        for frame, source, board, device, kind, pin, pin_type, value in rows:
            f.write(
                f"{frame},{stamp(frame)},{frame / fps * 1000:.1f},{source},"
                f"{board},{device},{kind},{pin},{pin_type},{value}\n"
            )
    return folder


def _ethogram(folder, labels):
    """An ethogram CSV alone, the way an apply run writes one."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"frame": range(len(labels)), "behavior": labels}).to_csv(
        folder / "ethogram_raw.csv", index=False
    )
    return folder / "ethogram_raw.csv"


class TestFindingTheRecordingTheEthogramCameFrom:
    """The raster is only ever seen if the recording folder is found.

    An apply run writes ``<output>/<video stem>/ethogram_raw.csv``, so the
    ethogram's own folder is one level BELOW the recording, and the canonical
    layout buries it one level below that. Loading ``ethogram_csv.parent`` as
    the recording therefore found nothing in either real layout: discovery saw
    no ``# GLIDER …`` markers, ``build_timeline`` got an empty session, and no
    hardware lane was ever drawn by any GLIDER path at all.
    """

    def _lane_keys(self, window):
        timeline = window._bar._timeline
        return [] if timeline is None else [lane.key for lane in timeline.lanes]

    def test_an_apply_run_layout_finds_its_recording(self, qtbot, tmp_path):
        """Ethogram in a per-video SUBFOLDER of the recording directory.

        This is the shape that shipped broken; an ethogram dropped beside the
        CSVs proves nothing, because no GLIDER path produces that.
        """
        recording = _recording(tmp_path / "rec")
        window = AnalysisWindow()
        qtbot.addWidget(window)
        window.load(_ethogram(recording / "v", ["groom"] * 300))
        assert self._lane_keys(window) == ["led1"]

    def test_the_canonical_layout_finds_its_recording(self, qtbot, tmp_path):
        """Ethogram under ``sessions/<id>/analysis/``, CSVs at ``sessions/<id>/``."""
        session = _recording(tmp_path / "sessions" / "s1")
        window = AnalysisWindow()
        qtbot.addWidget(window)
        window.load(_ethogram(session / "analysis", ["groom"] * 300))
        assert self._lane_keys(window) == ["led1"]

    def test_the_found_lanes_are_actually_given_room_to_draw(self, qtbot, tmp_path):
        recording = _recording(tmp_path / "rec")
        window = AnalysisWindow()
        qtbot.addWidget(window)
        window.load(_ethogram(recording / "v", ["groom"] * 300))
        bar = window._bar
        bar.resize(HEADER_W + 300, bar.sizeHint().height())
        heights = [row.height for row in bar._rows() if row.kind == "hardware"]
        assert heights and min(heights) > 0

    def test_an_ethogram_with_no_recording_anywhere_still_loads(self, qtbot, tmp_path):
        """Behaviour lanes, no raster — the honest answer, not an exception."""
        window = AnalysisWindow()
        qtbot.addWidget(window)
        window.load(_ethogram(tmp_path / "loose" / "v", ["groom"] * 300))
        assert self._lane_keys(window) == []
        assert window._bar.frame_bounds() == (0, 299)

    def test_a_broken_events_csv_costs_the_raster_and_nothing_else(self, qtbot, tmp_path):
        """A KeyError out of ``build_timeline`` must not reach the GUI.

        The event log is the one artifact a plugin can write, so a missing
        column is a real failure mode — and the whole review window went down
        with it, over a lane nobody had asked for.
        """
        recording = _recording(tmp_path / "rec")
        events = recording / "rec_events.csv"
        text = events.read_text(encoding="utf-8")
        events.write_text(text.replace("board_id,", ""), encoding="utf-8")
        window = AnalysisWindow()
        qtbot.addWidget(window)
        window.load(_ethogram(recording / "v", ["groom"] * 300))
        assert self._lane_keys(window) == []

    def test_the_recording_is_parsed_once_per_cohort_not_once_per_click(
        self, qtbot, tmp_path, monkeypatch
    ):
        """Stepping through a cohort re-adopts a session on every click.

        The CSVs are megabytes and they are parsed on the GUI thread, so a
        cohort sharing one recording must read it once, not once per click.
        """
        import glider.gui.behavior.analysis_window as module

        recording = _recording(tmp_path / "rec")
        parsed = []
        real = module._recording_or_none

        def counting(folder):
            parsed.append(folder)
            return real(folder)

        monkeypatch.setattr(module, "_recording_or_none", counting)

        window = AnalysisWindow()
        qtbot.addWidget(window)
        window.load_many(
            [
                _ethogram(recording / "v1", ["groom"] * 300),
                _ethogram(recording / "v2", ["locomote"] * 300),
            ]
        )
        window._show_session(1)
        window._show_session(0)
        assert self._lane_keys(window) == ["led1"]
        assert parsed.count(recording.resolve()) == 1


class TestTheTableAgreesWithTheBar:
    """One behaviour, one colour — in the bar and in the bout table.

    The bar pools labels across every behaviour lane to build its order, so a
    session with both an ethogram and a tracking lane gives a behaviour a
    different palette slot than the ethogram's labels alone would. The table
    recomputed the ethogram-only order, and a bout then wore one colour in the
    legend and another in the stripe directly above it.
    """

    def _chip_colour(self, window, row=0):
        icon = window._bouts.item(row, 0).icon()
        return icon.pixmap(10, 10).toImage().pixelColor(5, 5)

    def test_a_bouts_chip_is_the_colour_the_bar_paints(self, qtbot, tmp_path):
        recording = _recording(tmp_path / "rec")
        window = AnalysisWindow()
        qtbot.addWidget(window)
        window.load(_ethogram(recording / "v", ["dart"] * 300))

        bar = window._bar
        bar.resize(600, bar.sizeHint().height())
        window._select_all()

        assert window._bouts.item(0, 0).text() == "dart"
        chip = self._chip_colour(window)
        # The ethogram lane is the top row; frame 150 is well inside it.
        y = int(bar.lane_rect("ethogram").top() + 5)
        painted = bar.grab().toImage().pixelColor(int(bar.x_of_frame(150)), y)
        assert painted == chip

        # And the tracking lane really is shifting the order, so the equality
        # above is not two identical computations agreeing by accident.
        assert behavior_qcolor("dart", ["dart"]) != chip

    def test_the_bout_picker_offers_the_bar_s_behaviours(self, qtbot, tmp_path):
        recording = _recording(tmp_path / "rec")
        window = AnalysisWindow()
        qtbot.addWidget(window)
        window.load(_ethogram(recording / "v", ["dart"] * 300))
        offered = [window._bout_filter.itemData(i) for i in range(window._bout_filter.count())]
        assert offered[0] is None  # "Any change"
        assert offered[1:] == window._bar.behavior_order()


class TestOpeningARecording:
    """A rig run opens without anyone having scored it."""

    def test_a_recording_folder_opens_with_its_lanes(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.open_path(_recording(tmp_path / "rec"))
        assert win._pool.count() == 1
        assert [lane.key for lane in win._bar.timeline().lanes] == ["led1"]
        assert win._view.labels[0] == "resting"

    def test_selecting_a_range_reports_the_hardware(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.open_path(_recording(tmp_path / "rec"))
        win._select_all()
        assert win._inspector.hardware.rowCount() == 1
        assert win._inspector.hardware.item(0, 1).text() == "4.0 s on"

    def test_a_folder_with_one_ethogram_opens_it(self, qtbot, tmp_path):
        ethogram = _ethogram(tmp_path / "out" / "v", ["groom"] * 300)
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.open_path(tmp_path / "out")
        assert win._ethogram_csv == ethogram

    def test_a_folder_with_nothing_says_what_it_looked_for(self, qtbot, tmp_path, monkeypatch):
        said = []
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window.QMessageBox.critical",
            lambda *a, **k: said.append(a[-1]),
        )
        (tmp_path / "empty").mkdir()
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.open_path(tmp_path / "empty")
        assert said and "no GLIDER recording" in said[0]


class TestOpeningACohortFolder:
    def _cohort(self, tmp_path):
        for sid in ("s1", "s2"):
            _ethogram(tmp_path / "sessions" / sid / "analysis", ["groom"] * 300)
        (tmp_path / "glider_project.json").write_text(
            '{"sessions": {"s1": {"group": "ChR2"}, "s2": {"group": "eYFP"}}}',
            encoding="utf-8",
        )

    def test_sessions_are_grouped_by_the_manifest(self, qtbot, tmp_path):
        self._cohort(tmp_path)
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_folder(tmp_path)
        assert win._ids == ["s1", "s2"]
        assert win._groups == ["ChR2", "eYFP"]
        assert win._pool.tree.topLevelItemCount() == 2

    def test_a_broken_manifest_warns_and_still_loads(self, qtbot, tmp_path, monkeypatch):
        self._cohort(tmp_path)
        (tmp_path / "glider_project.json").write_text("{not json", encoding="utf-8")
        warned = []
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window.QMessageBox.warning",
            lambda *a, **k: warned.append(a[-1]),
        )
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_folder(tmp_path)
        assert win._pool.count() == 2
        assert warned and "ungrouped" in warned[0]


class TestSettingGroups:
    def _cohort(self, tmp_path, manifest=None):
        for sid in ("s1", "s2", "s3"):
            _ethogram(tmp_path / "sessions" / sid / "analysis", ["groom"] * 300)
        if manifest is not None:
            (tmp_path / "glider_project.json").write_text(manifest, encoding="utf-8")

    def _open(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_folder(tmp_path)
        return win

    def test_a_folder_without_a_manifest_gets_one(self, qtbot, tmp_path):
        from glider.core.project import Project

        self._cohort(tmp_path)
        win = self._open(qtbot, tmp_path)
        win.set_groups([0, 2], "ChR2")
        assert win._groups == ["ChR2", "", "ChR2"]
        assert Project.load(tmp_path).groups() == {"ChR2": ["s1", "s3"]}
        assert win._pool.tree.topLevelItemCount() == 2  # ChR2, Ungrouped

    def test_the_rest_of_the_manifest_is_kept(self, qtbot, tmp_path):
        from glider.core.project import Project

        self._cohort(
            tmp_path,
            '{"subjects": {"m1": {"sex": "F"}}, '
            '"sessions": {"s1": {"subject": "m1", "group": "eYFP", "day": "1"}}}',
        )
        win = self._open(qtbot, tmp_path)
        win.set_groups([0], "ChR2")
        project = Project.load(tmp_path)
        record = project.record("s1")
        assert (record.group, record.subject, record.day) == ("ChR2", "m1", "1")
        assert project.subjects["m1"].sex == "F"

    def test_reopening_shows_the_groups_set(self, qtbot, tmp_path):
        self._cohort(tmp_path)
        self._open(qtbot, tmp_path).set_groups([1], "Saline")
        assert self._open(qtbot, tmp_path)._groups == ["", "Saline", ""]

    def test_removing_from_a_group(self, qtbot, tmp_path):
        from glider.core.project import Project

        self._cohort(tmp_path, '{"sessions": {"s1": {"group": "eYFP"}}}')
        win = self._open(qtbot, tmp_path)
        win.set_groups([0], "")
        assert win._groups == ["", "", ""]
        assert Project.load(tmp_path).groups() == {}

    def test_the_epoch_rows_carry_the_new_group(self, qtbot, tmp_path):
        self._cohort(tmp_path)
        win = self._open(qtbot, tmp_path)
        before = win.range_rows(0.0, 5.0)
        win.set_groups([0], "ChR2")
        after = win.range_rows(0.0, 5.0)
        assert [r["group"] for r in before] == ["", "", ""]
        assert [r["group"] for r in after] == ["ChR2", "", ""]

    def test_a_broken_manifest_is_never_saved_over(self, qtbot, tmp_path, monkeypatch):
        self._cohort(tmp_path)
        win = self._open(qtbot, tmp_path)
        (tmp_path / "glider_project.json").write_text("{not json", encoding="utf-8")
        warned = []
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window.QMessageBox.warning",
            lambda *a, **k: warned.append(a[-1]),
        )
        win.set_groups([0], "ChR2")
        assert warned and "not valid JSON" in warned[0]
        assert win._groups == ["", "", ""]
        assert (tmp_path / "glider_project.json").read_text(encoding="utf-8") == "{not json"

    def test_sessions_opened_as_files_are_grouped_for_now(self, qtbot, tmp_path):
        self._cohort(tmp_path)
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_many(sorted(tmp_path.rglob("ethogram_raw.csv")))
        win.set_groups([1], "ChR2")
        assert win._groups[1] == "ChR2"
        assert not (tmp_path / "glider_project.json").exists()
        assert "this review only" in win.statusBar().currentMessage()

    def test_the_pool_menu_reaches_the_window(self, qtbot, tmp_path):
        self._cohort(tmp_path)
        win = self._open(qtbot, tmp_path)
        win._pool.group_assigned.emit([0, 1], "ChR2")
        assert win._groups == ["ChR2", "ChR2", ""]


class TestEditingKeys:
    def _win(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(_session(tmp_path / "v"))
        return win

    def test_i_and_o_set_the_range(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        win._set_frame(50)
        _key(win, Qt.Key.Key_I)
        win._set_frame(120)
        _key(win, Qt.Key.Key_O)
        assert win._bar.selection() == (50, 120)

    def test_x_selects_the_bout_under_the_playhead(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)  # groom 0-99, locomote 100-199, groom 200-299
        win._set_frame(150)
        _key(win, Qt.Key.Key_X)
        assert win._bar.selection() == (100, 199)

    def test_z_zooms_to_the_range_and_shift_z_fits(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        win._bar.set_selection(100, 199)
        _key(win, Qt.Key.Key_Z)
        assert win._bar.viewport.span == pytest.approx(100.0)
        _key(win, Qt.Key.Key_Z, Qt.KeyboardModifier.ShiftModifier)
        assert win._bar.viewport.span == pytest.approx(300.0)

    def test_escape_clears_the_range(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        win._bar.set_selection(100, 199)
        _key(win, Qt.Key.Key_Escape)
        assert win._bar.selection() is None
        assert win._export_window_action.isEnabled() is False

    def test_l_plays_and_doubles(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        _key(win, Qt.Key.Key_L)
        assert win._timer.isActive() and win._rate == 1
        _key(win, Qt.Key.Key_L)
        assert win._rate == 2
        _key(win, Qt.Key.Key_K)
        assert not win._timer.isActive()

    def test_j_plays_backward(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        win._set_frame(150)
        _key(win, Qt.Key.Key_J)
        win._advance()
        assert win._frame == 149

    def test_cmd_a_selects_the_whole_session(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        _key(win, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
        assert win._bar.selection() == (0, 299)

    def test_the_sessions_list_does_not_take_keyboard_focus(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        assert win._pool.tree.focusPolicy() == Qt.FocusPolicy.NoFocus


class TestLoopAndFollow:
    def _win(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(_session(tmp_path / "v"))
        return win

    def test_loop_wraps_inside_the_range(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        win._bar.set_selection(100, 120)
        win._timeline_panel.loop.setChecked(True)
        win._set_frame(120)
        win._toggle_play()
        win._advance()
        assert win._frame == 100
        assert win._timer.isActive()

    def test_playback_pages_the_timeline(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        win._bar.viewport.show(0, 50)
        win._set_frame(50)
        win._toggle_play()
        win._advance()
        assert win._bar.viewport.start == pytest.approx(51.0)


class TestTheRangeMenu:
    def test_set_in_here_uses_the_cursor_frame(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(_session(tmp_path / "v"))
        menu = win._timeline_menu(120)
        texts = [a.text() for a in menu.actions() if a.text()]
        assert "Set In here\tI" in texts and "Zoom to range\tZ" in texts
        next(a for a in menu.actions() if a.text() == "Set In here\tI").trigger()
        assert win._bar.selection() == (120, 299)

    def test_range_actions_are_off_without_a_range(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(_session(tmp_path / "v"))
        menu = win._timeline_menu(120)
        zoom = next(a for a in menu.actions() if a.text() == "Zoom to range\tZ")
        assert zoom.isEnabled() is False

    def test_the_select_whole_session_item_is_offered(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(_session(tmp_path / "v"))
        from PySide6.QtGui import QKeySequence

        # ⌘A on macOS, Ctrl+A elsewhere: the platform's own text for Select All.
        native = QKeySequence(QKeySequence.StandardKey.SelectAll).toString(
            QKeySequence.SequenceFormat.NativeText
        )
        menu = win._timeline_menu(120)
        texts = [a.text() for a in menu.actions() if a.text()]
        assert f"Select whole session\t{native}" in texts
        select_all = next(
            a for a in menu.actions() if a.text() == f"Select whole session\t{native}"
        )
        assert select_all.isEnabled() is True
        select_all.trigger()
        assert win._bar.selection() == (0, 299)


class TestTheHud:
    def test_the_hud_names_the_behaviour(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(_session(tmp_path / "v"))
        win._set_frame(150)
        behavior, _chips = win._canvas._hud
        assert behavior[0].startswith("locomote")

    def test_the_hud_lists_active_outputs(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.open_path(_recording(tmp_path / "rec"))
        win._set_frame(60)  # the LED is on from frame 30 to 150
        _behavior, chips = win._canvas._hud
        assert [text for text, _colour in chips] == ["led1"]


class TestHiddenLanesAreRemembered:
    def test_a_hidden_lane_stays_hidden_on_reopen(self, qtbot, tmp_path):
        folder = _recording(tmp_path / "rec")
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.open_path(folder)
        win._bar.set_hidden({"led1"})
        again = AnalysisWindow()
        qtbot.addWidget(again)
        again.open_path(folder)
        assert again._bar.hidden() == {"led1"}

    def test_same_named_sessions_in_two_cohorts_do_not_share_hidden_lanes(self, qtbot, tmp_path):
        a = _recording(tmp_path / "cohortA" / "sessions" / "m01")
        b = _recording(tmp_path / "cohortB" / "sessions" / "m01")
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.open_path(a)
        win._bar.set_hidden({"led1"})
        other = AnalysisWindow()
        qtbot.addWidget(other)
        other.open_path(b)
        assert other._bar.hidden() == set()


def _centroid_recording(folder, frames, *, with_state=True):
    """A tracking CSV with a centroid, for the paths ``_recording`` does not reach."""
    from datetime import datetime, timedelta

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    base = datetime(2026, 5, 25, 14, 0, 30)
    state = ",behavioral_state" if with_state else ""
    with open(folder / "rec_tracking.csv", "w", encoding="utf-8") as f:
        f.write("# GLIDER Tracking Data\n\n")
        f.write(f"frame,timestamp,elapsed_ms,object_id,center_x,center_y{state}\n")
        for i, frame in enumerate(frames):
            stamp = (base + timedelta(seconds=i / 30.0)).isoformat(timespec="milliseconds")
            tail = ",rest" if with_state else ""
            f.write(f"{frame},{stamp},{i / 30.0 * 1000:.1f},0,{100 + i},200{tail}\n")
    return folder


def _said(monkeypatch, kind):
    said = []
    monkeypatch.setattr(
        f"glider.gui.behavior.analysis_window.QMessageBox.{kind}",
        lambda *a, **k: said.append(a[-1]),
    )
    return said


class TestNothingOnDiskAbortsTheWindow:
    """GLIDER installs no excepthook: an exception out of a menu action kills
    the process, and a running experiment with it."""

    def test_negative_frames_are_reported_when_opened(self, qtbot, tmp_path, monkeypatch):
        said = _said(monkeypatch, "critical")
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.open_path(_centroid_recording(tmp_path / "rec", range(-10, 0)))
        assert said and "could not be opened" in said[0]
        assert win._view is None

    def test_negative_frames_cost_one_session_of_a_cohort(self, qtbot, tmp_path, monkeypatch):
        warned = _said(monkeypatch, "warning")
        _recording(tmp_path / "good")
        _centroid_recording(tmp_path / "bad", range(-10, 0))
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_folder(tmp_path)
        assert win._ids == ["good"]
        assert warned and "bad" in warned[0]

    def test_an_unreadable_folder_is_reported(self, qtbot, tmp_path, monkeypatch):
        said = _said(monkeypatch, "critical")

        def boom(_root):
            raise PermissionError("denied")

        monkeypatch.setattr("glider.gui.behavior.analysis_window.discover_sessions", boom)
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_folder(tmp_path)
        assert said and "denied" in said[0]


class TestAFolderWithoutTracking:
    """CV off writes no tracking CSV: the folder is an offline apply run's source."""

    def test_its_one_ethogram_opens(self, qtbot, tmp_path, monkeypatch):
        said = _said(monkeypatch, "critical")
        folder = _recording(tmp_path / "rec")
        (folder / "rec_tracking.csv").unlink()
        ethogram = _ethogram(folder / "v", ["groom"] * 300)
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.open_path(folder)
        assert said == []
        assert win._ethogram_csv == ethogram

    def test_without_one_it_names_both_problems(self, qtbot, tmp_path, monkeypatch):
        said = _said(monkeypatch, "critical")
        folder = _recording(tmp_path / "rec")
        (folder / "rec_tracking.csv").unlink()
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.open_path(folder)
        assert said and "no tracking CSV" in said[0] and "ethogram_raw.csv" in said[0]


class TestReopeningReadsTheDiskAgain:
    def test_a_growing_recording_shows_its_new_rows(self, qtbot, tmp_path):
        folder = _recording(tmp_path / "rec")
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.open_path(folder)
        assert win._view.n_rows == 300
        with open(folder / "rec_tracking.csv", "a", encoding="utf-8") as f:
            for i in range(300, 400):
                f.write(f"{i},2026-05-25T14:00:40.000,{i / 30.0 * 1000:.1f},0,active\n")
        win.open_path(folder)
        assert win._view.n_rows == 400


class TestTheEpochTableFillsWhenShown:
    """Filling it costs a pass per animal; a drag must not pay that per mouse move."""

    def _cohort(self, tmp_path):
        return [_ethogram(tmp_path / f"t{i}", ["groom"] * 300) for i in range(3)]

    def test_a_hidden_tab_is_not_filled(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_many(self._cohort(tmp_path))
        win._bar.set_selection(0, 99)
        assert win._epoch.session_count() == 0

    def test_showing_the_tab_fills_it(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_many(self._cohort(tmp_path))
        win._bar.set_selection(0, 99)
        win._tables.setCurrentWidget(win._epoch)
        assert win._epoch.session_count() == 3
        assert win._tables.tabText(1) == "Epoch table (3)"

    def test_a_new_range_refills_the_shown_tab(self, qtbot, tmp_path, monkeypatch):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_many(self._cohort(tmp_path))
        win._tables.setCurrentWidget(win._epoch)
        asked = []
        real = win.range_rows
        monkeypatch.setattr(win, "range_rows", lambda s, e: asked.append((s, e)) or real(s, e))
        win._bar.set_selection(10, 20)
        assert asked == [(pytest.approx(10 / 30), pytest.approx(21 / 30))]


class TestPlaybackAtSpeed:
    def test_eight_x_lands_on_the_last_frame(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(_session(tmp_path / "v"))
        win._set_frame(295)
        win._toggle_play()
        win._rate = 8
        win._advance()
        assert win._frame == 299
        assert win._timer.isActive() is False


class TestEditKeysLeaveShortcutsAlone:
    def _win(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(_session(tmp_path / "v"))
        return win

    def test_cmd_z_does_not_zoom(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        win._bar.set_selection(100, 199)
        _key(win, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
        assert win._bar.viewport.span == pytest.approx(300.0)

    def test_an_auto_repeated_l_does_not_double_the_rate(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        _key(win, Qt.Key.Key_L)
        win.keyPressEvent(
            QKeyEvent(
                QKeyEvent.Type.KeyPress, Qt.Key.Key_L, Qt.KeyboardModifier.NoModifier, "", True
            )
        )
        assert win._rate == 1


class TestSwitchingCohortsIsAllOrNothing:
    def test_a_failed_build_keeps_the_old_cohort(self, qtbot, tmp_path, monkeypatch):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(_session(tmp_path / "a"))
        before = (list(win._cohort), list(win._ids), list(win._groups))

        def boom(*_a):
            raise RuntimeError("boom")

        monkeypatch.setattr(win, "_timeline_for", boom)
        view = SessionView.load(_session(tmp_path / "b"))
        with pytest.raises(RuntimeError):
            win._set_cohort([(tmp_path / "b" / "ethogram_raw.csv", view)])
        assert (win._cohort, win._ids, win._groups) == before


class TestARecordingIsHonestAboutItsPoses:
    def test_a_centroid_is_not_called_poses(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.open_path(_centroid_recording(tmp_path / "rec", range(1, 301)))
        assert win._session_state.text() == "Centroid only"

    def test_the_blank_canvas_does_not_offer_a_pose_csv(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.open_path(_centroid_recording(tmp_path / "rec", range(1, 301)))
        why = win._canvas._why_blank()  # no calibration, no video: no arena size
        assert "pose CSV" not in why and "Set arena size" not in why

    def test_no_behavioral_state_draws_no_behaviour_lane(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.open_path(_centroid_recording(tmp_path / "rec", range(1, 301), with_state=False))
        assert [row.key for row in win._bar._rows() if row.kind == "group"] == []


class TestTheSelectAllShortcutIsNative:
    def test_the_menu_and_the_shortcuts_list_use_the_platform_text(
        self, qtbot, tmp_path, monkeypatch
    ):
        from PySide6.QtGui import QKeySequence

        native = QKeySequence(QKeySequence.StandardKey.SelectAll).toString(
            QKeySequence.SequenceFormat.NativeText
        )
        assert native in ("⌘A", "Ctrl+A")
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(_session(tmp_path / "v"))
        texts = [a.text() for a in win._timeline_menu(0).actions()]
        assert f"Select whole session\t{native}" in texts
        shown = _said(monkeypatch, "information")
        win._show_shortcuts()
        assert f"{native}  select the whole session" in shown[0]


class TestTheVideoStaysPut:
    """Text that changes every frame must not resize the panels around the video."""

    def test_the_canvas_does_not_move_as_the_bout_text_changes(self, qtbot, tmp_path):
        labels = ["rest"] * 100 + ["grooming_bilateral_face_wash"] * 100 + ["rear"] * 9800
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.resize(1440, 900)
        win.show()
        qtbot.waitExposed(win)
        win.load(_ethogram(tmp_path / "v", labels))
        qtbot.wait(50)  # a size change reaches the splitter a few event passes later
        geometry = []
        for frame in (5, 150, 9990):
            win._set_frame(frame)
            qtbot.wait(50)
            geometry.append(win._canvas.geometry())
        assert geometry[0] == geometry[1] == geometry[2]


class TestTheTopBarMenus:
    def test_the_menu_buttons_are_one_size(self, qtbot):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win._body.setCurrentIndex(1)  # the editor's controls, as with a session open
        win.show()
        qtbot.waitExposed(win)
        buttons = (win._open_btn, win._setup_btn, win._export_menu_btn)
        assert len({(b.width(), b.height()) for b in buttons}) == 1
        assert win._tour_btn.height() == win._open_btn.height()

    def test_they_share_the_widest_width_when_a_label_outgrows_the_rest(self, qtbot):
        """A fixed min-width held only while every label fit inside it.

        True of the macOS font, not of Windows', where the same three came out
        110, 118 and 130 px. A label wider than the rest is that case anywhere.
        """
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win._export_menu_btn.setText("Export everything")
        win._even_out_menus()
        win._body.setCurrentIndex(1)
        win.show()
        qtbot.waitExposed(win)
        buttons = (win._open_btn, win._setup_btn, win._export_menu_btn)
        assert len({b.width() for b in buttons}) == 1


class TestTheRangeIsMeasuredOnEachSessionsOwnZero:
    """Current range is seconds from each animal's own flow start: the time rule.

    Animal b's rig ran a second before flow started, so "1 s to 3 s into the
    protocol" is frames 60-119 for it and 30-89 for animal a.
    """

    def _two(self, qtbot, tmp_path):
        root = tmp_path / "cohort"
        _recording(root / "a", flow_start=0)
        _recording(root / "b", flow_start=30)
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_folder(root)
        win._pool.select(win._ids.index("a"))
        return win

    def test_the_same_seconds_are_different_frames_in_each_animal(self, qtbot, tmp_path):
        win = self._two(qtbot, tmp_path)
        rows = {r["session"]: r for r in win.cohort_rows(30, 89)}
        assert (rows["a"]["start_frame"], rows["a"]["end_frame"]) == (30, 89)
        assert (rows["b"]["start_frame"], rows["b"]["end_frame"]) == (60, 119)
        assert rows["b"]["start_s"] == pytest.approx(1.0)
        assert rows["b"]["t0"] == "flow_start"

    def test_switching_animals_keeps_the_seconds_not_the_frames(self, qtbot, tmp_path):
        win = self._two(qtbot, tmp_path)
        win._bar.set_selection(30, 89)
        win._pool.select(win._ids.index("b"))
        assert win._bar.selection() == (60, 119)

    def test_the_range_stays_put_when_the_shown_animal_changes(self, qtbot, tmp_path):
        """A 15 fps animal cannot show 1.033 s; the range must not become what it can show."""
        root = tmp_path / "rates"
        _recording(root / "a", fps=30.0)
        _recording(root / "c", fps=15.0)
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_folder(root)
        win._pool.select(win._ids.index("a"))
        win._bar.set_selection(31, 89)
        before = win._current_span
        win._pool.select(win._ids.index("c"))
        assert win._current_span == before
        win._pool.select(win._ids.index("a"))
        assert win._bar.selection() == (31, 89)

    def test_a_range_survives_a_hop_through_an_animal_it_does_not_reach(self, qtbot, tmp_path):
        """A no-overlap hop clears the bar's own selection, not just the shown
        animal's -- the next switch must still restore it from `_current_span`,
        not from what the bar happened to show right before the switch."""
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_many(
            [
                _ethogram(tmp_path / "long", ["groom"] * 300),
                _ethogram(tmp_path / "short", ["groom"] * 150),
            ]
        )
        win._bar.set_selection(240, 299)
        win._pool.select(win._ids.index("short"))  # the range doesn't reach it
        assert win._bar.selection() is None
        win._pool.select(win._ids.index("long"))
        assert win._bar.selection() == (240, 299)

    def test_a_range_given_in_seconds_is_the_selection_given_in_frames(self, qtbot, tmp_path):
        win = self._two(qtbot, tmp_path)
        assert win.range_rows(1.0, 3.0) == win.cohort_rows(30, 89)

    def test_time_on_per_device_joins_the_row(self, qtbot, tmp_path):
        """The LED is on from frame 30 to 150: 1 s to 5 s after a's flow start."""
        win = self._two(qtbot, tmp_path)
        row = next(r for r in win.range_rows(0.0, 3.0) if r["session"] == "a")
        (key,) = [k for k in row if k.startswith("hw_")]
        assert row[key] == pytest.approx(2.0, abs=0.05)

    def test_a_range_past_a_short_session_is_clipped_or_outside(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_many(
            [
                _ethogram(tmp_path / "long", ["groom"] * 300),
                _ethogram(tmp_path / "short", ["groom"] * 150),
            ]
        )
        rows = {r["session"]: r for r in win.range_rows(8.0, 12.0)}
        assert (rows["long"]["start_frame"], rows["long"]["end_frame"]) == (240, 299)
        assert rows["short"].get("outside") is True

    def test_a_behaviour_one_animal_never_showed_is_zero_seconds_for_it(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_many(
            [
                _ethogram(tmp_path / "a", ["groom"] * 300),
                _ethogram(tmp_path / "b", ["rear"] * 300),
            ]
        )
        rows = {r["session"]: r for r in win.range_rows(0.0, 5.0)}
        assert rows["a"]["rear_s"] == 0.0 and rows["b"]["groom_s"] == 0.0

    def test_the_export_carries_seconds_and_no_private_columns(self, qtbot, tmp_path, monkeypatch):
        win = self._two(qtbot, tmp_path)
        win._bar.set_selection(30, 89)
        out = tmp_path / "window_summary.csv"
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window.QFileDialog.getSaveFileName",
            lambda *a, **k: (str(out), ""),
        )
        win._export_window()
        written = pd.read_csv(out)
        assert {"start_s", "end_s", "start_frame", "end_frame", "t0"} <= set(written.columns)
        assert not [c for c in written.columns if c.startswith("_")]

    def test_a_range_does_not_follow_into_an_unrelated_cohort(self, qtbot, tmp_path):
        """A range picked in one cohort must not be re-applied -- as a time
        span, or as a "Current range" epoch column -- to a different one."""
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_many([_ethogram(tmp_path / "first" / "a", ["groom"] * 300)])
        win._bar.set_selection(30, 89)
        assert win._current_span is not None

        win.load_many([_ethogram(tmp_path / "second" / "a", ["groom"] * 300)])
        assert win._current_span is None
        assert win._bar.selection() is None
        assert [e.name for e in win._epochs()] == []


class TestMarkersInTheWindow:
    """M, shift-M, up and down, the editor, and the files beside the data."""

    def _win(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        csv = _session(tmp_path / "v")
        win.load(csv)
        return win, csv.parent

    def _saved(self, folder, name="review_markers.json"):
        import json

        return json.loads((folder / name).read_text())

    def test_m_adds_a_point_marker_at_the_playhead_and_saves_it(self, qtbot, tmp_path):
        win, folder = self._win(qtbot, tmp_path)
        win._set_frame(90)
        _key(win, Qt.Key.Key_M)
        win._editor.close()
        saved = self._saved(folder)
        (marker,) = saved["markers"]
        assert marker["kind"] == "point" and marker["start_s"] == pytest.approx(3.0)
        assert saved["t0"] == "video_start"
        assert [m.start_s for m in win._bar.markers()] == [pytest.approx(3.0)]

    def test_reopening_restores_the_markers(self, qtbot, tmp_path):
        win, folder = self._win(qtbot, tmp_path)
        win._set_frame(90)
        _key(win, Qt.Key.Key_M)
        win._editor.close()
        win.load(folder / "ethogram_raw.csv")
        assert [m.start_s for m in win._bar.markers()] == [pytest.approx(3.0)]

    def test_shift_m_keeps_the_range(self, qtbot, tmp_path):
        win, _folder = self._win(qtbot, tmp_path)
        win._bar.set_selection(30, 89)
        _key(win, Qt.Key.Key_M, Qt.KeyboardModifier.ShiftModifier)
        win._editor.close()
        (marker,) = win._bar.markers()
        assert marker.kind == "range"
        assert (marker.start_s, marker.end_s) == (pytest.approx(1.0), pytest.approx(3.0))

    def test_shift_m_without_a_range_says_what_to_do(self, qtbot, tmp_path):
        win, _folder = self._win(qtbot, tmp_path)
        _key(win, Qt.Key.Key_M, Qt.KeyboardModifier.ShiftModifier)
        assert win._bar.markers() == []
        assert "In and Out" in win.statusBar().currentMessage()

    def test_the_editor_names_the_marker(self, qtbot, tmp_path):
        win, folder = self._win(qtbot, tmp_path)
        _key(win, Qt.Key.Key_M)
        win._editor.name.setText("door stuck")
        win._editor.done_btn.click()
        assert self._saved(folder)["markers"][0]["name"] == "door stuck"
        assert win._inspector.tabText(1) == "Markers (1)"

    def test_the_editor_deletes_the_marker(self, qtbot, tmp_path):
        win, folder = self._win(qtbot, tmp_path)
        _key(win, Qt.Key.Key_M)
        win._editor.delete_btn.click()
        assert self._saved(folder)["markers"] == []
        assert win._bar.markers() == []

    def test_dragging_a_marker_saves_where_it_landed(self, qtbot, tmp_path):
        win, folder = self._win(qtbot, tmp_path)
        _key(win, Qt.Key.Key_M)
        win._editor.close()
        (marker,) = win._bar.markers()
        win._bar.marker_changed.emit(marker.id, 5.0, None)
        assert self._saved(folder)["markers"][0]["start_s"] == pytest.approx(5.0)

    def test_up_and_down_step_between_markers(self, qtbot, tmp_path):
        win, _folder = self._win(qtbot, tmp_path)
        for frame in (30, 150):
            win._set_frame(frame)
            _key(win, Qt.Key.Key_M)
            win._editor.close()
        win._set_frame(0)
        _key(win, Qt.Key.Key_Down)
        assert win._frame == 30
        _key(win, Qt.Key.Key_Down)
        assert win._frame == 150
        _key(win, Qt.Key.Key_Up)
        assert win._frame == 30

    def test_going_to_a_range_marker_selects_it(self, qtbot, tmp_path):
        win, _folder = self._win(qtbot, tmp_path)
        win._bar.set_selection(30, 89)
        _key(win, Qt.Key.Key_M, Qt.KeyboardModifier.ShiftModifier)
        win._editor.close()
        win._bar.clear_selection()
        (marker,) = win._bar.markers()
        win._go_to_marker(marker.id)
        assert win._bar.selection() == (30, 89) and win._frame == 30

    def test_the_range_card_names_the_markers_the_range_is_inside(self, qtbot, tmp_path):
        win, _folder = self._win(qtbot, tmp_path)
        win._bar.set_selection(30, 89)
        _key(win, Qt.Key.Key_M, Qt.KeyboardModifier.ShiftModifier)
        win._editor.name.setText("Stim")
        win._editor.done_btn.click()
        win._bar.set_selection(40, 50)
        assert win._inspector.inside.text() == "inside Stim"

    def test_the_menu_offers_markers(self, qtbot, tmp_path):
        win, _folder = self._win(qtbot, tmp_path)
        texts = [a.text() for a in win._timeline_menu(120).actions() if a.text()]
        assert "Add marker here\tM" in texts and "Save range as marker…\t⇧M" in texts

    def test_an_unreadable_file_is_left_alone_and_turns_the_tools_off(
        self, qtbot, tmp_path, monkeypatch
    ):
        folder = tmp_path / "v"
        csv = _session(folder)
        (folder / "review_markers.json").write_text("{not json")
        warned = _said(monkeypatch, "warning")
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(csv)
        assert warned and "review_markers.json" in warned[0]
        assert not win._timeline_panel.marker_btn.isEnabled()
        _key(win, Qt.Key.Key_M)
        assert (folder / "review_markers.json").read_text() == "{not json"
        assert win._bar.markers() == []

    def test_a_failed_write_keeps_the_marker_and_says_where(self, qtbot, tmp_path, monkeypatch):
        win, _folder = self._win(qtbot, tmp_path)
        critical = _said(monkeypatch, "critical")

        def boom(*_a, **_k):
            raise OSError("read-only share")

        monkeypatch.setattr("glider.analysis.markers.save_markers", boom)
        _key(win, Qt.Key.Key_M)
        win._editor.close()
        assert critical and "review_markers.json" in critical[0]
        assert len(win._bar.markers()) == 1

    def test_a_single_session_cannot_share_a_range(self, qtbot, tmp_path):
        win, _folder = self._win(qtbot, tmp_path)
        _key(win, Qt.Key.Key_M)
        assert not win._editor.whole_cohort.isEnabled()
        win._editor.close()

    def test_a_cohort_range_is_kept_beside_the_cohort_and_shown_in_every_session(
        self, qtbot, tmp_path
    ):
        root = tmp_path / "cohort"
        _session(root / "a")
        _session(root / "b")
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_folder(root)
        win._bar.set_selection(30, 89)
        _key(win, Qt.Key.Key_M, Qt.KeyboardModifier.ShiftModifier)
        win._editor.name.setText("Stim")
        win._editor.whole_cohort.setChecked(True)
        win._editor.done_btn.click()
        assert [m["scope"] for m in self._saved(root, "cohort_markers.json")["markers"]] == [
            "cohort"
        ]
        assert self._saved(win._session_folder(win._shown))["markers"] == []
        win._pool.select(1 - win._shown)
        assert [m.name for m in win._bar.markers()] == ["Stim"]

    def test_the_markers_tab_counts_markers(self, qtbot, tmp_path):
        """Once the status bar's count; the status bar now holds messages only."""
        win, _folder = self._win(qtbot, tmp_path)
        _key(win, Qt.Key.Key_M)
        win._editor.close()
        tabs = win._inspector
        assert "Markers (1)" in [tabs.tabText(i) for i in range(tabs.count())]


class TestTimeBinExport:
    """Fixed-width bins of every session: the epoch table's maths, bins as epochs."""

    def _win(self, qtbot, tmp_path):
        # 300 frames at 30 fps: 5 s of groom, then 5 s of rear.
        paths = [
            _ethogram(tmp_path / sid / "analysis", ["groom"] * 150 + ["rear"] * 150)
            for sid in ("s1", "s2")
        ]
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_many(paths)
        return win

    def test_tidy_is_a_row_per_session_per_bin(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        frame = win.bin_frame(0.0, 10.0, 5.0, "tidy")
        assert len(frame) == 4
        assert list(frame.columns[:5]) == ["session", "group", "bin", "bin_start_s", "bin_end_s"]
        first = frame[frame["bin"] == "0-5 s"]
        second = frame[frame["bin"] == "5-10 s"]
        assert first["groom_s"].tolist() == pytest.approx([5.0, 5.0])
        assert first["rear_s"].tolist() == pytest.approx([0.0, 0.0])
        assert second["rear_s"].tolist() == pytest.approx([5.0, 5.0])

    def test_plugin_measures_become_bin_columns(self, qtbot, tmp_path, monkeypatch):
        """glider.range_metrics: a plugin's per-range values land in every bin row."""
        from glider.analysis.epochs import Metric

        class Frames:
            name = "fake"

            def metrics(self):
                return [Metric("fake_first", "First frame", 0), Metric("fake_last", "Last", 0)]

            def values(self, view, start, end):
                return {"fake_first": float(start), "fake_last": float(end)}

        monkeypatch.setattr(
            "glider.analysis.range_extensions.load_range_metric_providers", lambda: [Frames()]
        )
        win = self._win(qtbot, tmp_path)
        frame = win.bin_frame(0.0, 10.0, 5.0, "tidy")
        second = frame[frame["bin"] == "5-10 s"]
        assert second["fake_first"].tolist() == [150.0, 150.0]
        assert second["fake_last"].tolist() == [299.0, 299.0]
        book = win.bin_frame(0.0, 10.0, 5.0, "sheets")
        assert any("First frame" in name for name in book)

    def test_wide_is_a_row_per_session(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        frame = win.bin_frame(0.0, 10.0, 5.0, "wide")
        assert len(frame) == 2
        assert "5-10 s__rear_s" in frame.columns

    def test_the_whole_session_span_reaches_the_last_frame(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        assert win._cohort_span() == pytest.approx((0.0, 10.0))

    def test_export_writes_the_bins(self, qtbot, tmp_path, monkeypatch):
        win = self._win(qtbot, tmp_path)
        out = tmp_path / "bins.csv"
        monkeypatch.setattr(win, "_run_bins_dialog", lambda *a, **k: (4.0, True, "tidy"))
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window._settings",
            lambda: QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat),
        )
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window.QFileDialog.getSaveFileName",
            lambda *a, **k: (str(out), ""),
        )
        win._export_bins()
        written = pd.read_csv(out)
        # 10 s in 4 s bins: two whole and one clipped, for each of two sessions.
        assert sorted(set(written["bin"])) == ["0-4 s", "4-8 s", "8-10 s"]
        assert len(written) == 6
        # Excel reads it as UTF-8 only with the byte-order mark.
        assert out.read_bytes().startswith(b"\xef\xbb\xbf")

    def test_bouts_count_in_the_bin_they_start_in(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        # 4 s bins: the groom bout (0-5 s) crosses the 4 s edge; rear starts at 5 s.
        frame = win.bin_frame(0.0, 10.0, 4.0, "tidy")
        first = frame[frame["session"] == frame["session"].iloc[0]]
        assert first["groom_bouts"].tolist() == [1, 0, 0]
        assert first["rear_bouts"].tolist() == [0, 1, 0]

    def test_the_workbook_has_a_bouts_sheet(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        book = win.bin_frame(0.0, 10.0, 5.0, "sheets")
        assert book["Groom bouts"]["0-5 s"].tolist() == [1, 1]
        assert book["Rear bouts"]["5-10 s"].tolist() == [1, 1]
        assert book["Rear bouts"]["0-5 s"].tolist() == [0, 0]

    def test_sheets_are_a_sheet_per_measure(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        book = win.bin_frame(0.0, 10.0, 5.0, "sheets")
        assert list(book)[-2:] == ["Bins", "Measures"]
        groom = book["Groom (s)"]
        assert list(groom.columns) == ["session", "group", "0-5 s", "5-10 s"]
        assert groom["0-5 s"].tolist() == pytest.approx([5.0, 5.0])
        measures = book["Measures"].set_index("sheet")
        assert measures.loc["Groom (s)", "column"] == "groom_s"
        assert set(measures.index) == set(book) - {"Bins", "Measures"}
        assert book["Bins"]["end_s"].tolist() == [5.0, 10.0]

    def test_the_tick_writes_a_workbook(self, qtbot, tmp_path, monkeypatch):
        pytest.importorskip("openpyxl")
        win = self._win(qtbot, tmp_path)
        out = tmp_path / "bins.xlsx"
        monkeypatch.setattr(win, "_run_bins_dialog", lambda *a, **k: (5.0, True, "sheets"))
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window._settings",
            lambda: QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat),
        )
        offered = []

        def save_as(_parent, _title, default, kind):
            offered.append((Path(default).suffix, kind))
            return str(out), ""

        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window.QFileDialog.getSaveFileName", save_as
        )
        win._export_bins()
        assert offered == [(".xlsx", "Excel Workbook (*.xlsx)")]
        book = pd.read_excel(out, sheet_name=None)
        assert "Groom (s)" in book and "Rear (s)" in book
        assert book["Rear (s)"]["5-10 s"].tolist() == pytest.approx([5.0, 5.0])

    def test_cancelling_the_dialog_writes_nothing(self, qtbot, tmp_path, monkeypatch):
        win = self._win(qtbot, tmp_path)
        monkeypatch.setattr(win, "_run_bins_dialog", lambda *a, **k: None)
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window._settings",
            lambda: QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat),
        )
        asked = []
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window.QFileDialog.getSaveFileName",
            lambda *a, **k: asked.append(a) or ("", ""),
        )
        win._export_bins()
        assert asked == []


class TestKeypointDistances:
    def _win(self, qtbot, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window._settings",
            lambda: QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat),
        )
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(_session(tmp_path / "v"))
        return win

    def test_the_toggle_drives_the_canvas(self, qtbot, tmp_path, monkeypatch):
        win = self._win(qtbot, tmp_path, monkeypatch)
        assert win._canvas._show_distances is False
        win._transport.distances_on.setChecked(True)
        assert win._canvas._show_distances is True

    def test_chosen_pairs_survive_reopening(self, qtbot, tmp_path, monkeypatch):
        win = self._win(qtbot, tmp_path, monkeypatch)
        assert len(win._view.keypoint_names) >= 2
        win._set_pairs([(0, 1)])
        assert win._transport.distances_on.isChecked()
        again = AnalysisWindow()
        qtbot.addWidget(again)
        again.load(_session(tmp_path / "w"))
        assert again._canvas.pairs() == [(0, 1)]

    def test_the_menu_lists_every_pair(self, qtbot, tmp_path, monkeypatch):
        win = self._win(qtbot, tmp_path, monkeypatch)
        n = len(win._view.keypoint_names)
        checkable = [a for a in win._pairs_menu().actions() if a.isCheckable()]
        assert len(checkable) == n * (n - 1) // 2


class TestBodyPoint:
    """Heatmap and zones measured from chosen keypoints, e.g. nose and ears."""

    def _win(self, qtbot, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window._settings",
            lambda: QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat),
        )
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(_session(tmp_path / "v"))
        return win

    def test_the_default_is_the_centroid(self, qtbot, tmp_path, monkeypatch):
        win = self._win(qtbot, tmp_path, monkeypatch)
        assert win._body_point() == []
        checked = [a.text() for a in win._body_point_menu().actions() if a.isChecked()]
        assert checked == ["Centroid (all keypoints)"]

    def test_the_menu_offers_every_keypoint(self, qtbot, tmp_path, monkeypatch):
        win = self._win(qtbot, tmp_path, monkeypatch)
        texts = [a.text() for a in win._body_point_menu().actions() if a.isCheckable()]
        assert texts[1:] == list(win._view.keypoint_names)

    def test_ticking_keypoints_builds_the_set_in_keypoint_order(self, qtbot, tmp_path, monkeypatch):
        win = self._win(qtbot, tmp_path, monkeypatch)
        names = list(win._view.keypoint_names)
        win._toggle_body_point(names[1], True)
        win._toggle_body_point(names[0], True)
        assert win._body_point() == names[:2]
        win._toggle_body_point(names[0], False)
        assert win._body_point() == [names[1]]

    def test_the_choice_survives_reopening(self, qtbot, tmp_path, monkeypatch):
        win = self._win(qtbot, tmp_path, monkeypatch)
        names = list(win._view.keypoint_names)
        win._set_body_point(names[:2])
        again = AnalysisWindow()
        qtbot.addWidget(again)
        again.load(_session(tmp_path / "w"))
        assert again._body_point() == names[:2]
        assert names[0] in again._inspector.zones_title.text()

    def test_zones_and_heatmap_are_measured_from_it(self, qtbot, tmp_path, monkeypatch):
        from glider.analysis.behavior import spatial

        win = self._win(qtbot, tmp_path, monkeypatch)
        names = list(win._view.keypoint_names)
        win._zones = _centre_zone_config()
        win._set_body_point(names[:2])
        seen = []
        real_occupancy, real_grid = spatial.zone_occupancy, spatial.occupancy_grid

        def occupancy(*a, **k):
            seen.append(("zones", k["point"]))
            return real_occupancy(*a, **k)

        def grid(*a, **k):
            seen.append(("heatmap", k["point"]))
            return real_grid(*a, **k)

        monkeypatch.setattr(spatial, "zone_occupancy", occupancy)
        monkeypatch.setattr(spatial, "occupancy_grid", grid)
        win._transport.heatmap_on.setChecked(True)
        win._bar.set_selection(0, 299)
        assert ("zones", names[:2]) in seen
        assert ("heatmap", names[:2]) in seen


def _centre_zone_config():
    from glider.vision.zones import Zone, ZoneConfiguration, ZoneShape

    config = ZoneConfiguration()
    config.add_zone(
        Zone(
            id="centre",
            name="centre",
            shape=ZoneShape.RECTANGLE,
            vertices=[(0.25, 0.25), (0.75, 0.75)],
        )
    )
    return config


class TestTheEpochTableInTheWindow:
    """Cohort range markers become columns; a row is an animal; exports match."""

    def _cohort(self, qtbot, tmp_path):
        from glider.analysis import markers as mk

        root = tmp_path / "cohort"
        for sid in ("s1", "s2", "s3"):
            _ethogram(root / "sessions" / sid / "analysis", ["groom"] * 150 + ["rear"] * 150)
        (root / "glider_project.json").write_text(
            '{"sessions": {"s1": {"group": "ChR2"}, "s2": {"group": "ChR2"},'
            ' "s3": {"group": "eYFP"}}}',
            encoding="utf-8",
        )
        mk.save_markers(
            root / mk.COHORT_FILE,
            [
                mk.Marker("range", 5.0, 10.0, name="Stim", scope="cohort"),
                mk.Marker("range", 0.0, 5.0, name="Baseline", scope="cohort"),
            ],
        )
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_folder(root)
        win._tables.setCurrentWidget(win._epoch)
        return win

    def _save_to(self, monkeypatch, path):
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window.QFileDialog.getSaveFileName",
            lambda *a, **k: (str(path), ""),
        )

    def test_cohort_ranges_are_the_columns_in_time_order(self, qtbot, tmp_path):
        win = self._cohort(qtbot, tmp_path)
        assert [e.name for e in win._epoch.epochs()] == ["Baseline", "Stim"]
        assert win._epoch.session_count() == 3
        assert win._tables.tabText(1) == "Epoch table (3)"

    def test_the_current_range_joins_them(self, qtbot, tmp_path):
        win = self._cohort(qtbot, tmp_path)
        win._bar.set_selection(0, 89)
        assert [e.name for e in win._epoch.epochs()] == ["Baseline", "Stim", "Current range"]

    def test_a_click_shows_that_animal_and_a_double_click_its_timeline(self, qtbot, tmp_path):
        win = self._cohort(qtbot, tmp_path)
        win._epoch.table.cellClicked.emit(win._epoch.row_of(2), 0)
        assert win._shown == 2 and win._tables.currentWidget() is win._epoch
        win._epoch.table.cellDoubleClicked.emit(win._epoch.row_of(1), 0)
        assert win._shown == 1 and win._tables.currentIndex() == 0

    def test_the_shown_animal_is_highlighted(self, qtbot, tmp_path):
        win = self._cohort(qtbot, tmp_path)
        win._pool.select(1)
        rows = {i.row() for i in win._epoch.table.selectedIndexes()}
        assert rows == {win._epoch.row_of(1)}

    def test_a_range_saved_for_the_whole_cohort_becomes_a_column(self, qtbot, tmp_path):
        win = self._cohort(qtbot, tmp_path)
        win._tables.setCurrentIndex(0)
        win._bar.set_selection(300 - 60, 299)
        _key(win, Qt.Key.Key_M, Qt.KeyboardModifier.ShiftModifier)
        win._editor.name.setText("Post")
        win._editor.whole_cohort.setChecked(True)
        win._editor.done_btn.click()
        win._bar.clear_selection()
        win._tables.setCurrentWidget(win._epoch)
        assert [e.name for e in win._epoch.epochs()] == ["Baseline", "Stim", "Post"]

    def test_the_tidy_export(self, qtbot, tmp_path, monkeypatch):
        win = self._cohort(qtbot, tmp_path)
        out = tmp_path / "epochs_tidy.csv"
        self._save_to(monkeypatch, out)
        win._export_epochs("tidy")
        written = pd.read_csv(out)
        assert len(written) == 6
        assert set(written["range"]) == {"Baseline", "Stim"}
        assert set(written["group"]) == {"ChR2", "eYFP"}
        assert {"session", "t0", "start_s", "end_s", "freezing_pct"} <= set(written.columns)

    def test_the_wide_export(self, qtbot, tmp_path, monkeypatch):
        win = self._cohort(qtbot, tmp_path)
        out = tmp_path / "epochs_wide.csv"
        self._save_to(monkeypatch, out)
        win._export_epochs("wide")
        written = pd.read_csv(out)
        assert list(written["session"]) == ["s1", "s2", "s3"]
        assert "Stim__freezing_pct" in written.columns

    def test_the_export_menu(self, qtbot, tmp_path):
        win = self._cohort(qtbot, tmp_path)
        texts = _menu_texts(win._export_menu_btn.menu())
        assert "Epoch table, tidy (CSV)…" in texts and "Epoch table, wide (CSV)…" in texts

    def test_the_epoch_table_is_a_timeline_tab(self, qtbot, tmp_path):
        """Reached from its tab under the timeline (the Markers tab's button is gone)."""
        win = self._cohort(qtbot, tmp_path)
        tabs = win._tables
        assert tabs.tabText(tabs.indexOf(win._epoch)).startswith("Epoch table")

    def test_the_current_range_survives_a_switch_to_a_session_it_does_not_reach(
        self, qtbot, tmp_path
    ):
        """Task 4 keeps `_current_span` across a switch; a switch that clears
        the shown animal's own selection must not make the whole Current range
        column disappear -- the short session's row is just marked outside."""
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_many(
            [
                _ethogram(tmp_path / "long", ["groom"] * 300),
                _ethogram(tmp_path / "short", ["groom"] * 150),
            ]
        )
        win._tables.setCurrentWidget(win._epoch)
        win._bar.set_selection(240, 299)  # past the short session's end
        win._pool.select(win._ids.index("short"))
        assert win._bar.selection() is None  # this animal's own selection is gone
        assert [e.name for e in win._epoch.epochs()] == ["Current range"]
        (current,) = win._epoch.epochs()
        rows = {r["session"]: r for r in win.range_rows(current.start_s, current.end_s)}
        assert rows["short"].get("outside") is True

    def test_a_behaviour_absent_from_a_whole_epoch_reads_zero_not_a_dash(
        self, qtbot, tmp_path, monkeypatch
    ):
        """``rear`` only ever happens in Stim (see ``_cohort``): no session shows
        it during Baseline. That is a real 0 s measurement, not a gap -- the
        whole Baseline column must not read "-"."""
        win = self._cohort(qtbot, tmp_path)
        baseline, stim = win._epoch.epochs()
        assert baseline.name == "Baseline" and stim.name == "Stim"
        win._epoch.set_metrics(["rear_s"])
        row = win._epoch.row_of(0)
        item = win._epoch.table.item(row, 1)  # one epoch's worth of columns before Stim's
        assert item.text() == "0.00"

        out = tmp_path / "epochs_tidy.csv"
        self._save_to(monkeypatch, out)
        win._export_epochs("tidy")
        written = pd.read_csv(out)
        baseline_rear = written.loc[written["range"] == "Baseline", "rear_s"]
        assert (baseline_rear == 0.0).all()
        assert not baseline_rear.isna().any()

    def test_a_marker_named_current_range_is_renumbered(self, qtbot, tmp_path):
        """The literal Current range epoch always keeps that name; a user's
        own marker sharing it is the one that gets suffixed."""
        from glider.analysis import markers as mk

        root = tmp_path / "cohort"
        _ethogram(root / "sessions" / "s1" / "analysis", ["groom"] * 300)
        mk.save_markers(
            root / mk.COHORT_FILE,
            [mk.Marker("range", 0.0, 5.0, name="Current range", scope="cohort")],
        )
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_folder(root)
        win._bar.set_selection(0, 89)
        names = [e.name for e in win._epochs()]
        assert names == ["Current range (2)", "Current range"]
        assert len(set(names)) == 2


class TestReviewFixes:
    """Regressions from the Session Review code review (PR182-*, G*)."""

    def test_an_empty_ethogram_with_a_video_opens(self, qtbot, tmp_path):
        """G1: an aborted apply run leaves a header-only ethogram_raw.csv."""
        folder = tmp_path / "v"
        folder.mkdir()
        (folder / "ethogram_raw.csv").write_text("frame,behavior\n")
        view = SessionView(
            labels=[], frames=np.arange(0), fps=30.0, video_path=folder / "v.mp4", video_frames=90
        )
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win._set_cohort([(folder / "ethogram_raw.csv", view)])
        assert win._view is view

    def test_a_scope_move_that_cannot_be_written_keeps_the_marker_in_its_old_file(
        self, qtbot, tmp_path, monkeypatch
    ):
        """PR182-1: the old file gives a marker up only once the new one holds it."""
        import json

        from glider.analysis import markers as mk

        root = tmp_path / "cohort"
        _session(root / "a")
        _session(root / "b")
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_folder(root)
        marker = mk.Marker("range", 1.0, 2.0, name="Stim")
        assert win._save_marker(marker)
        critical = _said(monkeypatch, "critical")
        real = mk.save_markers

        def refuse_cohort(path, *a, **k):
            if Path(path).name == mk.COHORT_FILE:
                raise OSError("read-only share")
            return real(path, *a, **k)

        monkeypatch.setattr("glider.analysis.markers.save_markers", refuse_cohort)
        moved = mk.Marker("range", 1.0, 2.0, name="Stim", scope="cohort", id=marker.id)
        win._save_marker(moved, previous_scope="session")
        assert critical
        saved = json.loads((win._session_folder(win._shown) / mk.SESSION_FILE).read_text())
        assert [m["id"] for m in saved["markers"]] == [marker.id]
        assert [m.id for m in win._shown_markers()] == [marker.id]

    def test_choosing_a_pose_csv_keeps_the_cohort(self, qtbot, tmp_path, monkeypatch):
        """PR182-4: the repair used to reload one session in place of the cohort."""
        root = tmp_path / "cohort"
        _session(root / "a", with_poses=False)
        _session(root / "b")
        chosen = _session(tmp_path / "elsewhere").parent / "vDLC_exp-7.csv"
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_folder(root)
        win._pool.select(win._ids.index("a"))
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window.QFileDialog.getOpenFileName",
            lambda *a, **k: (str(chosen), ""),
        )
        win._choose_pose_csv()
        assert len(win._cohort) == 2 and win._cohort_root == root
        assert win._view.pose_path == chosen and win._ids[win._shown] == "a"

    def test_setting_the_arena_size_keeps_a_chosen_pose_csv(self, qtbot, tmp_path, monkeypatch):
        """G6: the chosen CSV is recorded nowhere, so a reload must pass it on."""
        folder = tmp_path / "outputs" / "t4"
        folder.mkdir(parents=True)
        etho = folder / "ethogram_raw.csv"
        pd.DataFrame({"frame": range(300), "behavior": ["groom"] * 300}).to_csv(etho, index=False)
        chosen = _session(tmp_path / "elsewhere", with_resolution=False).parent / "vDLC_exp-7.csv"
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(etho, pose_csv=chosen)
        video = tmp_path / "v.mp4"
        video.write_bytes(b"")
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window.QFileDialog.getOpenFileName",
            lambda *a, **k: (str(video), ""),
        )
        monkeypatch.setattr("glider.vision.video_source.video_resolution", lambda _p: (800, 600))
        win._resolution_from_video()
        assert win._view.pose_path == chosen
        assert win._view.resolution == (800, 600)

    def test_repeated_session_ids_are_made_unique(self, qtbot, tmp_path):
        """G3: run_a/m01 and run_b/m01 made the wide epoch export raise."""
        _ethogram(tmp_path / "run_a" / "m01", ["groom"] * 90)
        _ethogram(tmp_path / "run_b" / "m01", ["groom"] * 90)
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_folder(tmp_path)
        assert sorted(win._ids) == ["m01", "m01 (2)"]

    def test_switching_sessions_writes_no_settings(self, qtbot, tmp_path, monkeypatch):
        """G11: _adopt's own set_hidden echoed back into QSettings every switch."""
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_many([_session(tmp_path / "a"), _session(tmp_path / "b")])
        written = []
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window._settings",
            lambda: type(
                "S",
                (),
                {
                    "value": lambda self, *a, **k: [],
                    "setValue": lambda self, *a: written.append(a),
                },
            )(),
        )
        win._pool.select(1)
        assert written == []


class TestExperimentType:
    def test_the_selector_is_named_experiment_type(self, qtbot):
        """Once a "Protocol" box in the bar; now a Setup submenu that names the choice."""
        win = AnalysisWindow()
        qtbot.addWidget(win)
        assert win._type_menu.menuAction() in win._setup_btn.menu().actions()
        assert win._type_menu.title() == "Experiment type: None"
        win.set_experiment_type("Pup Retrieval (P4)")
        assert win._type_menu.title() == "Experiment type: Pup Retrieval (P4)"

    def test_starts_at_none_and_follows_set_experiment_type(self, qtbot):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        assert win._experiment_type == ""
        assert win._type_combo.currentText() == "None"
        with qtbot.assertNotEmitted(win.experiment_type_chosen):
            win.set_experiment_type("Pup Retrieval")
        assert win._type_combo.currentText() == "Pup Retrieval"

    def test_choosing_a_type_emits_it(self, qtbot):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        with qtbot.waitSignal(win.experiment_type_chosen) as sig:
            win._type_combo.setCurrentIndex(win._type_combo.findText("Pup Retrieval"))
        assert sig.args == ["Pup Retrieval"]
        assert win._experiment_type == "Pup Retrieval"

    def test_a_custom_type_is_shown(self, qtbot):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.set_experiment_type("Pup Retrieval (P4)")
        assert win._type_combo.currentText() == "Pup Retrieval (P4)"

    def test_the_preset_decides_what_it_unlocks(self, qtbot):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        assert not win._has_analysis("pup_retrieval")
        win.set_experiment_type("Pup Retrieval (P4)")
        assert win._has_analysis("pup_retrieval")

    def test_only_the_current_custom_type_keeps_a_row(self, qtbot):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        listed = win._type_combo.count()
        win.set_experiment_type("Pup Retrieval (P4)")
        win.set_experiment_type("Pup Retrieval (P5)")
        assert win._type_combo.count() == listed + 1
        win.set_experiment_type("Open Field")
        assert win._type_combo.count() == listed
        assert win._type_combo.currentText() == "Open Field"


def _pup_video(folder, stem="litter1_pre", n=60):
    from glider.vision.pose.pups import PupTracks, save_pups

    folder.mkdir(parents=True, exist_ok=True)
    video = folder / f"{stem}.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (64, 48))
    for i in range(n):
        writer.write(np.full((48, 64, 3), i % 255, np.uint8))
    writer.release()
    xy = np.full((2, n, 2), 20.0)
    save_pups(
        folder / f"{stem}_pups.npz",
        PupTracks(xy, [[] for _ in range(n)], np.zeros((2, n), bool), {}),
    )
    return video


def _scorable(folder, stem="litter1_pre", n=60, nose_name="nose"):
    """A pup video Session Review can score: a nose pose, a nest, trial start and scale.

    64x48 px, 15 fps; nest = the left half (x < 32 px); the nose sits at (40, 40),
    8 px = 0.8 cm outside it (px_per_mm 1.0 = 10 px/cm).
    """
    from glider.analysis.behavior.retrieval_setup import (
        NestPeriod,
        RetrievalSetup,
        save_setup,
        setup_path,
    )
    from glider.vision.pose.core import PoseData
    from glider.vision.pose.dlc import to_dlc_csv
    from glider.vision.zones import Zone, ZoneShape

    video = _pup_video(folder, stem, n)
    to_dlc_csv(
        PoseData(
            xy=np.full((n, 1, 2), 40.0),
            confidence=np.ones((n, 1)),
            keypoint_names=[nose_name],
            fps=15.0,
        ),
        folder / f"{stem}DLC_m.csv",
    )
    nest = Zone("n", "nest", ZoneShape.RECTANGLE, [(0.0, 0.0), (0.5, 1.0)])
    save_setup(
        setup_path(video),
        RetrievalSetup(trial_start_s=0.0, nests=[NestPeriod(0.0, nest)], px_per_mm=1.0),
    )
    return video


def _watch_scoring(win, monkeypatch, name="nose_to_pup_px"):
    """What the cursor and status line said each time the window called *name*."""
    from PySide6.QtWidgets import QApplication

    import glider.gui.behavior.analysis_window as module

    seen = []
    original = getattr(module, name)

    def watched(*args, **kwargs):
        cursor = QApplication.overrideCursor()
        seen.append((cursor and cursor.shape(), win.statusBar().currentMessage()))
        return original(*args, **kwargs)

    monkeypatch.setattr(module, name, watched)
    return seen


@pytest.fixture
def no_dialogs(monkeypatch):
    """A failure to read a file pops a modal box; fail the test instead of hanging on it."""

    def refuse(*args, **kwargs):
        pytest.fail(f"unexpected dialog: {args[-1]}")

    for kind in ("critical", "warning"):
        monkeypatch.setattr(f"glider.gui.behavior.analysis_window.QMessageBox.{kind}", refuse)


@pytest.mark.usefixtures("no_dialogs")
class TestOpenVideo:
    def test_a_poses_only_range_shows_no_behavior_section(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.open_path(_pup_video(tmp_path))
        win._bar.set_selection(0, 10)
        assert win._bouts.rowCount() == 0
        assert win._inspector.behavior_title.isHidden()
        assert not win._inspector.movement_title.isHidden()

    def test_open_video_loads_a_bare_video(self, qtbot, tmp_path, monkeypatch):
        video = _pup_video(tmp_path)
        win = AnalysisWindow()
        qtbot.addWidget(win)
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window.QFileDialog.getOpenFileName",
            lambda *a, **k: (str(video), ""),
        )
        win._open_video()
        assert len(win._cohort) == 1
        assert win._cohort[0][1].pups is not None

    def test_a_folder_of_pose_tracked_videos_opens_them_all(self, qtbot, tmp_path):
        """Batch Pose output: videos and their DLC CSVs, no recording, no ethogram."""
        for stem in ("rat01", "rat02"):
            _scorable(tmp_path / "batch", stem)
            (tmp_path / "batch" / f"{stem}_pups.npz").unlink()
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.open_path(tmp_path / "batch")
        assert win._ids == ["rat01", "rat02"]
        assert all(view.pose_path is not None for _, view in win._cohort)

    def test_open_path_takes_a_video_file(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.open_path(_pup_video(tmp_path))
        assert win._cohort[0][1].pups is not None

    def test_the_open_menu_has_open_video(self, qtbot):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        texts = [a.text() for a in win._open_btn.menu().actions()]
        assert texts == [
            "Open ethogram…",
            "Open video…",
            "Open recording folder…",
            "Open folder as cohort…",
        ]

    def test_a_cohort_folder_of_pup_videos_loads(self, qtbot, tmp_path):
        _pup_video(tmp_path, "litter1_pre")
        _pup_video(tmp_path, "litter1_post")
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_folder(tmp_path)
        assert sorted(win._ids) == ["litter1_post", "litter1_pre"]
        assert all(view.pups is not None for _path, view in win._cohort)

    def test_a_pup_video_in_a_recording_is_one_session_with_its_hardware(self, qtbot, tmp_path):
        from glider.analysis.cohort import session_id_for

        recording = _recording(tmp_path / "rec")
        video = _pup_video(recording, "mouse01")
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_folder(tmp_path)
        assert [path for path, _view in win._cohort] == [video.resolve()]
        assert win._ids == [session_id_for(recording)]
        assert [lane.key for lane in win._timelines[0].lanes] == ["led1"]

    def test_two_videos_in_one_folder_keep_their_own_markers(self, qtbot, tmp_path):
        _pup_video(tmp_path, "litter1_pre")
        _pup_video(tmp_path, "litter1_post")
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_folder(tmp_path)  # opens the folder as a cohort
        files = {win._marker_file(i).name for i in range(len(win._cohort))}
        assert files == {"litter1_pre.review_markers.json", "litter1_post.review_markers.json"}
        stores = {win._session_store(i) for i in range(len(win._cohort))}
        assert len(stores) == 2

    def test_an_ethogram_session_keeps_the_folder_marker_file(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(_session(tmp_path / "v"))
        assert win._marker_file(0) == (tmp_path / "v" / "review_markers.json").resolve()

    def test_choosing_poses_for_a_video_starts_in_its_folder(self, qtbot, tmp_path, monkeypatch):
        video = _pup_video(tmp_path)
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_video(video)
        started = []
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window.QFileDialog.getOpenFileName",
            lambda *a, **k: started.append(a[2]) or ("", ""),
        )
        win._choose_pose_csv()
        assert started == [str(tmp_path)]


@pytest.mark.usefixtures("no_dialogs")
class TestRetrievalTab:
    def _win(self, qtbot, video):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.set_experiment_type("Pup Retrieval")
        win.load_video(video)
        return win

    @staticmethod
    def _tab_shown(win):
        return win._inspector.isTabVisible(win._inspector.indexOf(win._inspector.retrieval))

    def test_the_tab_follows_the_experiment_type(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_video(_pup_video(tmp_path))
        assert not self._tab_shown(win)
        win.set_experiment_type("Pup Retrieval")
        assert self._tab_shown(win)
        win.set_experiment_type("Open Field")
        assert not self._tab_shown(win)

    def test_a_session_without_pups_says_so(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.set_experiment_type("Pup Retrieval")
        win.load(_session(tmp_path / "etho"))
        assert self._tab_shown(win)
        panel = win._inspector.retrieval
        assert panel.status.text() == "No pup tracks: run the pup pass in Batch Pose"
        assert panel.table.rowCount() == 0
        assert not panel.trial_button.isEnabled()

    def test_set_trial_start_saves_the_playhead_time(self, qtbot, tmp_path):
        from glider.analysis.behavior.retrieval_setup import load_setup

        win = self._win(qtbot, _pup_video(tmp_path))
        win._set_frame(30)  # 2.0 s at 15 fps
        win._set_trial_start()
        assert load_setup(tmp_path / "litter1_pre.retrieval.json").trial_start_s == 2.0
        assert "0:02" in win._inspector.retrieval.trial_label.text()

    def test_without_a_nest_it_asks_for_one(self, qtbot, tmp_path):
        win = self._win(qtbot, _pup_video(tmp_path))
        win._set_trial_start()
        assert win._inspector.retrieval.status.text() == "Draw the nest to score"

    def test_an_unreadable_setup_is_read_only_and_untouched(self, qtbot, tmp_path):
        video = _pup_video(tmp_path)
        (tmp_path / "litter1_pre.retrieval.json").write_text("{broken")
        win = self._win(qtbot, video)
        win._set_trial_start()
        assert (tmp_path / "litter1_pre.retrieval.json").read_text() == "{broken"
        panel = win._inspector.retrieval
        assert not panel.trial_button.isEnabled()
        assert "not valid JSON" in panel.status.text()

    def test_a_scorable_video_fills_the_table(self, qtbot, tmp_path):
        win = self._win(qtbot, _scorable(tmp_path))
        assert win._inspector.retrieval.table.rowCount() == 2
        assert win._inspector.retrieval.status.text() == ""

    def test_no_nose_column_is_reported(self, qtbot, tmp_path):
        # Keypoints left as the model named them ("0".."6"), never renamed in the batch.
        win = self._win(qtbot, _scorable(tmp_path, nose_name="0"))
        assert "'nose'" in win._inspector.retrieval.status.text()

    def test_the_setup_scale_reaches_the_scale_pill(self, qtbot, tmp_path):
        win = self._win(qtbot, _scorable(tmp_path))
        assert win._view.px_per_mm == 1.0
        assert win._scale_pill.text() == "1.00 px/mm"

    def test_removing_a_nest_saves_and_rescores(self, qtbot, tmp_path):
        from glider.analysis.behavior.retrieval_setup import load_setup

        win = self._win(qtbot, _scorable(tmp_path))
        win._inspector.retrieval.remove_nest.emit(0)
        assert load_setup(tmp_path / "litter1_pre.retrieval.json").nests == []
        assert win._inspector.retrieval.status.text() == "Draw the nest to score"
        assert win._inspector.retrieval.table.rowCount() == 0

    def test_jump_to_moves_the_playhead(self, qtbot, tmp_path):
        win = self._win(qtbot, _pup_video(tmp_path))
        win._inspector.retrieval.jump_to.emit(2.0)
        assert win._frame == 30

    def test_a_new_video_is_not_shown_the_last_ones_score(self, qtbot, tmp_path):
        win = self._win(qtbot, _scorable(tmp_path / "a"))
        win.load_video(_pup_video(tmp_path / "b"))
        assert win._inspector.retrieval.table.rowCount() == 0
        assert win._inspector.retrieval.status.text() == "Draw the nest to score"

    def test_retyping_the_type_does_not_rescore(self, qtbot, tmp_path, monkeypatch):
        import glider.gui.behavior.analysis_window as module

        win = self._win(qtbot, _scorable(tmp_path))
        calls = []
        original = module.score_session
        monkeypatch.setattr(
            module, "score_session", lambda *a, **k: (calls.append(1), original(*a, **k))[1]
        )
        for _ in range(3):
            win.set_experiment_type("Pup Retrieval")
        assert calls == []
        assert win._inspector.retrieval.table.rowCount() == 2


@pytest.mark.usefixtures("no_dialogs")
class TestRetrievalScoresLazily:
    """Showing a session must not block on work it cannot use yet, or touch other numbers."""

    def test_the_nose_distances_wait_for_a_scorable_setup(self, qtbot, tmp_path, monkeypatch):
        import glider.gui.behavior.analysis_window as module
        from glider.analysis.behavior.retrieval_setup import (
            RetrievalSetup,
            save_setup,
            setup_path,
        )
        from glider.vision.zones import Zone, ZoneShape

        video = _scorable(tmp_path)
        save_setup(setup_path(video), RetrievalSetup(trial_start_s=0.0, px_per_mm=1.0))
        calls = []
        original = module.nose_to_pup_px
        monkeypatch.setattr(
            module, "nose_to_pup_px", lambda *a, **k: (calls.append(1), original(*a, **k))[1]
        )
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.set_experiment_type("Pup Retrieval")
        win.load_video(video)
        assert win._inspector.retrieval.status.text() == "Draw the nest to score"
        assert calls == []

        zone = Zone("n", "nest", ZoneShape.RECTANGLE, [(0.0, 0.0), (0.5, 1.0)])
        win._state(0).setup.set_nest(0.0, zone)
        win._refresh_retrieval()
        assert win._inspector.retrieval.table.rowCount() == 2
        assert calls == [1]
        win._refresh_retrieval()
        assert calls == [1]  # kept with the session

    def test_switching_sessions_neither_rescores_nor_clears_the_cohort(
        self, qtbot, tmp_path, monkeypatch
    ):
        import glider.gui.behavior.analysis_window as module

        _scorable(tmp_path, "litter1_pre")
        _scorable(tmp_path, "litter1_post")
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.set_experiment_type("Pup Retrieval")
        win.load_folder(tmp_path)
        scored, cleared = [], []
        original = module.score_session
        monkeypatch.setattr(
            module, "score_session", lambda *a, **k: (scored.append(1), original(*a, **k))[1]
        )
        monkeypatch.setattr(win, "_invalidate_cohort_cache", lambda: cleared.append(1))
        for index in (1, 0, 1, 0):
            win._pool.select(index)
        assert win._shown == 0
        assert scored == [1]  # the first visit to the second session only
        assert cleared == []

    def test_a_video_takes_its_setup_scale_whatever_the_type(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_video(_scorable(tmp_path))
        assert win._view.px_per_mm == 1.0
        assert win._scale_pill.text() == "1.00 px/mm"

    def test_an_unreadable_setup_still_loads_the_video(self, qtbot, tmp_path):
        video = _pup_video(tmp_path)
        (tmp_path / "litter1_pre.retrieval.json").write_text("{broken")
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_video(video)
        assert len(win._cohort) == 1


@pytest.mark.usefixtures("no_dialogs")
class TestRetrievalDialogs:
    def _win(self, qtbot, tmp_path, video=None):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.set_experiment_type("Pup Retrieval")
        win.load_video(video or _pup_video(tmp_path))
        return win

    def test_redraw_from_here_adds_a_period_at_the_playhead(self, qtbot, tmp_path, monkeypatch):
        from glider.vision.zones import Zone, ZoneConfiguration, ZoneShape

        win = self._win(qtbot, tmp_path)
        drawn = iter("ab")  # each outline the dialog draws is a new zone, with its own id
        monkeypatch.setattr(
            win,
            "_run_zone_dialog",
            lambda frame, config: ZoneConfiguration(
                zones=[Zone(next(drawn), "nest", ZoneShape.RECTANGLE, [(0.1, 0.1), (0.4, 0.4)])]
            ),
        )
        win._redraw_nest()  # first: from 0:00 whatever the playhead
        win._set_frame(45)  # 3 s
        win._inspector.retrieval.redraw_nest.emit()
        state = win._retrieval_state[win._shown]
        assert [p.from_s for p in state.setup.nests] == [0.0, 3.0]

    def test_a_redrawn_nest_covers_the_frame_it_was_drawn_on(self, qtbot, tmp_path, monkeypatch):
        """1/15 s rounded up to 0.067 left that frame on the old outline (LL-109)."""
        from glider.vision.zones import Zone, ZoneConfiguration, ZoneShape

        win = self._win(qtbot, tmp_path)
        drawn = iter("ab")
        monkeypatch.setattr(
            win,
            "_run_zone_dialog",
            lambda frame, config: ZoneConfiguration(
                zones=[Zone(next(drawn), "nest", ZoneShape.RECTANGLE, [(0.1, 0.1), (0.4, 0.4)])]
            ),
        )
        win._redraw_nest()
        win._set_frame(1)
        win._inspector.retrieval.redraw_nest.emit()
        setup = win._retrieval_state[win._shown].setup
        fps = win._view.fps
        assert setup.nest_at(1 / fps).zone.id == "b"
        assert setup.nest_at(0.0).zone.id == "a"

    def test_a_cancelled_zone_dialog_changes_nothing(self, qtbot, tmp_path, monkeypatch):
        win = self._win(qtbot, tmp_path)
        monkeypatch.setattr(win, "_run_zone_dialog", lambda frame, config: None)
        win._redraw_nest()
        assert win._retrieval_state[win._shown].setup.nests == []

    def test_the_zone_dialog_edits_a_copy_of_the_nest(self, qtbot, tmp_path, monkeypatch):
        # The dialog edits its config in place; a cancelled edit must not stick.
        win = self._win(qtbot, tmp_path, _scorable(tmp_path))

        def scribble(frame, config):
            config.zones[0].vertices[0] = (0.9, 0.9)
            config.zones.clear()

        monkeypatch.setattr(win, "_run_zone_dialog", scribble)
        win._redraw_nest()
        nests = win._retrieval_state[win._shown].setup.nests
        assert len(nests) == 1 and nests[0].zone.vertices[0] == (0.0, 0.0)

    def test_the_newest_zone_drawn_becomes_the_nest(self, qtbot, tmp_path, monkeypatch):
        # The dialog only adds zones, so the old nest is still first in its list.
        from glider.vision.zones import Zone, ZoneShape

        win = self._win(qtbot, tmp_path, _scorable(tmp_path))
        new = Zone("m", "nest 2", ZoneShape.RECTANGLE, [(0.5, 0.0), (1.0, 1.0)])

        def draw(frame, config):
            config.add_zone(new)
            return config

        monkeypatch.setattr(win, "_run_zone_dialog", draw)
        win._set_frame(30)
        win._redraw_nest()
        nests = win._retrieval_state[win._shown].setup.nests
        assert [(p.from_s, p.zone.name) for p in nests] == [(0.0, "nest"), (2.0, "nest 2")]

    def test_ok_without_drawing_adds_no_period(self, qtbot, tmp_path, monkeypatch):
        # The dialog is seeded with a copy of the current nest, which keeps its id.
        win = self._win(qtbot, tmp_path, _scorable(tmp_path))
        monkeypatch.setattr(win, "_run_zone_dialog", lambda frame, config: config)
        win._set_frame(30)
        win._redraw_nest()
        assert [p.from_s for p in win._retrieval_state[win._shown].setup.nests] == [0.0]

    def test_set_scale_for_the_whole_cohort(self, qtbot, tmp_path, monkeypatch):
        from glider.analysis.behavior.retrieval_setup import load_setup

        _pup_video(tmp_path, "litter1_pre")
        _pup_video(tmp_path, "litter1_post")
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.set_experiment_type("Pup Retrieval")
        win.load_folder(tmp_path)
        assert "No calibration found" in win._session_text.text()
        monkeypatch.setattr(win, "_run_scale_dialog", lambda video: (2.0, True))
        win._set_scale()
        for stem in ("litter1_pre", "litter1_post"):
            assert load_setup(tmp_path / f"{stem}.retrieval.json").px_per_mm == 2.0
        assert [view.px_per_mm for _path, view in win._cohort] == [2.0, 2.0]
        assert win._scale_pill.text() == "2.00 px/mm"
        assert "No calibration found" not in win._session_text.text()
        assert win.statusBar().currentMessage() == "Scale set for 2 sessions"

    def test_whole_cohort_set_scale_rescores_under_a_wait_cursor(
        self, qtbot, tmp_path, monkeypatch
    ):
        """With the Epoch table showing, a new scale re-scores every session at once."""
        _scorable(tmp_path, "litter1_pre")
        _scorable(tmp_path, "litter1_post")
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.set_experiment_type("Pup Retrieval")
        win.load_folder(tmp_path)
        win._tables.setCurrentWidget(win._epoch)
        win._bar.set_selection(0, 29)
        seen = _watch_scoring(win, monkeypatch, "score_session")
        monkeypatch.setattr(win, "_run_scale_dialog", lambda video: (2.0, True))
        win._set_scale()
        assert (Qt.CursorShape.WaitCursor, "Scoring 1 session…") in seen
        assert win.statusBar().currentMessage() == "Scale set for 2 sessions"

    def test_set_scale_says_which_sessions_kept_their_scale(self, qtbot, tmp_path, monkeypatch):
        from glider.analysis.behavior.retrieval_setup import load_setup

        _pup_video(tmp_path, "litter1_pre")
        _pup_video(tmp_path, "litter1_post")
        broken = tmp_path / "litter1_post.retrieval.json"
        broken.write_bytes(b"{broken")
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.set_experiment_type("Pup Retrieval")
        win.load_folder(tmp_path)
        win._pool.select(win._ids.index("litter1_pre"))
        monkeypatch.setattr(win, "_run_scale_dialog", lambda video: (2.0, True))
        win._set_scale()
        assert load_setup(tmp_path / "litter1_pre.retrieval.json").px_per_mm == 2.0
        assert broken.read_bytes() == b"{broken"
        assert win._cohort[win._ids.index("litter1_post")][1].px_per_mm is None
        assert win.statusBar().currentMessage() == (
            "Scale set for 1 session; kept the old scale for litter1_post "
            "(its retrieval file could not be read)"
        )

    @pytest.mark.parametrize("failing", [("litter1_post",), ("litter1_post", "litter1_pre")])
    def test_set_scale_counts_only_what_it_saved(self, qtbot, tmp_path, monkeypatch, failing):
        """A failed save is not a scale set: named in the status line, one dialog for all."""
        import glider.gui.behavior.analysis_window as module

        _pup_video(tmp_path, "litter1_pre")
        _pup_video(tmp_path, "litter1_post")
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.set_experiment_type("Pup Retrieval")
        win.load_folder(tmp_path)
        real_save = module.save_setup

        def save(path, setup):
            if Path(path).name.removesuffix(".retrieval.json") in failing:
                raise OSError("disk full")
            real_save(path, setup)

        dialogs = []
        monkeypatch.setattr(module, "save_setup", save)
        monkeypatch.setattr(module.QMessageBox, "critical", lambda *a: dialogs.append(a[-1]))
        monkeypatch.setattr(win, "_run_scale_dialog", lambda video: (2.0, True))
        win._set_scale()

        ok = 2 - len(failing)
        unsaved = ", ".join(sid for sid in win._ids if sid in failing)
        assert win.statusBar().currentMessage() == (
            f"Scale set for {ok} session{'s' if ok != 1 else ''}; "
            f"could not save the scale for {unsaved}"
        )
        assert len(dialogs) == 1
        assert all(f"{sid}.retrieval.json: disk full" in dialogs[0] for sid in failing)
        for sid in failing:  # memory still agrees with the file it could not change
            index = win._ids.index(sid)
            assert win._cohort[index][1].px_per_mm is None
            assert win._state(index).setup.px_per_mm is None
            assert not (tmp_path / f"{sid}.retrieval.json").exists()

    def test_set_scale_for_one_session_rescores_it(self, qtbot, tmp_path, monkeypatch):
        from glider.analysis.behavior.retrieval_setup import load_setup

        win = self._win(qtbot, tmp_path, _scorable(tmp_path))
        before = win._retrievals[win._shown]
        monkeypatch.setattr(win, "_run_scale_dialog", lambda video: (2.0, False))
        win._inspector.retrieval.set_scale.emit()
        assert load_setup(tmp_path / "litter1_pre.retrieval.json").px_per_mm == 2.0
        assert win._view.px_per_mm == 2.0
        assert win._retrievals[win._shown] is not before
        assert "2.00 px/mm" in win._inspector.retrieval.scale_label.text()

    def test_set_scale_skips_sessions_without_pups(self, qtbot, tmp_path, monkeypatch):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.set_experiment_type("Pup Retrieval")
        win.load_many([_pup_video(tmp_path / "v"), _session(tmp_path / "etho")])
        before = win._cohort[1][1].px_per_mm
        monkeypatch.setattr(win, "_run_scale_dialog", lambda video: (2.0, True))
        win._set_scale()
        assert win._cohort[0][1].px_per_mm == 2.0
        assert win._cohort[1][1].px_per_mm == before
        assert not (tmp_path / "etho" / "ethogram_raw.retrieval.json").exists()

    def test_protocol_is_saved_at_the_cohort_root(self, qtbot, tmp_path, monkeypatch):
        from glider.analysis.behavior.retrieval_setup import RetrievalProtocol, load_protocol

        win = self._win(qtbot, tmp_path)
        monkeypatch.setattr(
            win, "_run_protocol_dialog", lambda p, k: RetrievalProtocol(cutoff_s=600.0)
        )
        win._inspector.retrieval.edit_protocol.emit()
        assert load_protocol(tmp_path).cutoff_s == 600.0
        assert "10:00" in win._inspector.retrieval.protocol_label.text()

    def test_a_new_nose_drops_the_cached_distances(self, qtbot, tmp_path, monkeypatch):
        from glider.analysis.behavior.retrieval_setup import RetrievalProtocol

        win = self._win(qtbot, tmp_path, _scorable(tmp_path))
        state = win._retrieval_state[win._shown]
        assert state.nose_pup_px is not None
        monkeypatch.setattr(
            win, "_run_protocol_dialog", lambda p, k: RetrievalProtocol(cutoff_s=600.0)
        )
        win._edit_protocol()
        assert state.nose_pup_px is not None  # same nose: the distances still hold
        monkeypatch.setattr(
            win, "_run_protocol_dialog", lambda p, k: RetrievalProtocol(nose_keypoint="snout")
        )
        win._edit_protocol()
        assert state.nose_pup_px is None
        assert "'snout'" in win._inspector.retrieval.status.text()

    def test_an_unreadable_protocol_blocks_only_the_protocol(self, qtbot, tmp_path, monkeypatch):
        from glider.analysis.behavior.retrieval_setup import load_setup

        video = _scorable(tmp_path)
        (tmp_path / "retrieval_protocol.json").write_text("{broken")
        win = self._win(qtbot, tmp_path, video)
        panel = win._inspector.retrieval
        # Not scored under default rules: the reason is the broken file.
        assert panel.table.rowCount() == 0
        assert "retrieval_protocol.json" in panel.status.text()
        assert not panel.protocol_button.isEnabled()
        assert panel.trial_button.isEnabled() and panel.scale_button.isEnabled()
        win._set_frame(30)
        win._set_trial_start()
        assert load_setup(tmp_path / "litter1_pre.retrieval.json").trial_start_s == 2.0
        monkeypatch.setattr(win, "_run_protocol_dialog", lambda p, k: pytest.fail("opened"))
        win._edit_protocol()
        assert (tmp_path / "retrieval_protocol.json").read_text() == "{broken"

    def test_an_unreadable_setup_leaves_the_protocol_editable(self, qtbot, tmp_path):
        video = _pup_video(tmp_path)
        (tmp_path / "litter1_pre.retrieval.json").write_text("{broken")
        win = self._win(qtbot, tmp_path, video)
        panel = win._inspector.retrieval
        assert panel.protocol_button.isEnabled()
        assert not panel.scale_button.isEnabled()


_NAN = float("nan")


@pytest.mark.usefixtures("no_dialogs")
class TestAMalformedSidecarNeverAbortsTheWindow:
    """A hand-edited sidecar that parses but holds nonsense: a reason, never a crash.

    These run from Qt slots and GLIDER installs no excepthook, so an exception
    escaping any of them would end the process.
    """

    @pytest.mark.parametrize(
        ("which", "content", "read_only", "reason"),
        [
            pytest.param("setup", {"trial_start_s": -1}, True, "trial_start_s", id="trial<0"),
            pytest.param("setup", {"trial_start_s": _NAN}, True, "trial_start_s", id="trial-nan"),
            pytest.param("setup", {"px_per_mm": _NAN}, True, "px_per_mm", id="scale-nan"),
            pytest.param("setup", {"px_per_mm": -2}, True, "px_per_mm", id="scale<0"),
            pytest.param(
                "setup",
                '{"version": 1, "x": ' + "[" * 10**5 + "]" * 10**5 + "}",
                True,
                "JSON",
                id="deep",
            ),
            # Valid, so still editable -- redrawing it is the fix -- but unscorable.
            pytest.param(
                "setup",
                {"nests": [{"from_s": 0, "zone": {"name": "nest", "vertices": [[2, 2], [3, 3]]}}]},
                False,
                "covers no pixels",
                id="nest-off-frame",
            ),
            pytest.param("protocol", {"cutoff_s": 0}, True, "cutoff_s", id="cutoff=0"),
            pytest.param("protocol", {"contact_cm": _NAN}, True, "contact_cm", id="contact-nan"),
        ],
    )
    def test_it_loads_with_a_reason_and_is_never_overwritten(
        self, qtbot, tmp_path, which, content, read_only, reason
    ):
        import json

        from glider.analysis.behavior.retrieval_setup import protocol_path, setup_path

        video = _scorable(tmp_path)
        path = setup_path(video) if which == "setup" else protocol_path(tmp_path)
        if isinstance(content, str):
            text = content
        else:
            base = json.loads(path.read_text()) if path.exists() else {"version": 1}
            text = json.dumps({**base, **content})
        path.write_text(text)

        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.set_experiment_type("Pup Retrieval")
        for load in (lambda: win.load_video(video), lambda: win.load_folder(tmp_path)):
            load()
            panel = win._inspector.retrieval
            assert reason in panel.status.text()
            assert panel.table.rowCount() == 0
            assert "pups_retrieved" not in win.range_rows(0.0, 3.0)[0]
            scale = win._view.px_per_mm
            assert scale is None or scale > 0  # never NaN or negative
            win._set_frame(30)
            win._set_trial_start()  # a no-op on a read-only file
            if read_only:
                assert path.read_text() == text


@pytest.mark.usefixtures("no_dialogs")
class TestRetrievalOnTheVideo:
    """The score drawn over the video and named in the HUD, under a pup-retrieval preset only."""

    def _win(self, qtbot, video, experiment_type="Pup Retrieval"):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.set_experiment_type(experiment_type)
        win.load_video(video)
        return win

    def test_the_hud_gives_the_nose_distance(self, qtbot, tmp_path):
        win = self._win(qtbot, _scorable(tmp_path))
        win._set_frame(10)
        texts = [text for text, _ in win._hud_chips()]
        assert "nose 0.8 cm from nest" in texts

    @pytest.mark.parametrize("cm", [-0.4, 0.0])
    def test_the_hud_says_when_the_nose_is_in_the_nest(self, qtbot, tmp_path, cm):
        win = self._win(qtbot, _scorable(tmp_path))
        win._retrievals[0].nose_nest_cm[10] = cm  # signed: 0 or below is inside
        win._set_frame(10)
        texts = [text for text, _ in win._hud_chips()]
        assert "nose in nest" in texts
        assert not any("cm from nest" in text for text in texts)

    def test_no_nose_chip_without_the_preset(self, qtbot, tmp_path):
        win = self._win(qtbot, _scorable(tmp_path), experiment_type="")
        win._set_frame(10)
        assert not any(text.startswith("nose") for text, _ in win._hud_chips())

    def test_a_carried_pup_is_named_and_bolded(self, qtbot, tmp_path):
        from glider.gui.styles import colors

        win = self._win(qtbot, _scorable(tmp_path))
        win._retrievals[0].pups["pup_1"].carried[10] = True
        win._set_frame(10)
        assert ("pup_1 carried", QColor(colors.CARRY)) in win._hud_chips()
        table = win._inspector.retrieval.table
        assert [table.item(row, 0).font().bold() for row in range(2)] == [False, True]

    def test_the_overlay_and_its_toggle_follow_the_preset(self, qtbot, tmp_path):
        win = self._win(qtbot, _scorable(tmp_path), experiment_type="")
        assert not win._transport.pups_on.isVisible()
        assert win._canvas._pups is None
        win.set_experiment_type("Pup Retrieval")
        assert win._transport.pups_on.isVisible()
        assert win._canvas._pups is win._view.pups
        assert win._canvas._retrieval is win._retrievals[0]
        assert win._canvas._nest_at(0).name == "nest"
        win.set_experiment_type("Open Field")
        assert not win._transport.pups_on.isVisible()
        assert win._canvas._pups is None

    def test_the_nest_nose_line_and_a_hidden_pup_are_drawn(self, qtbot, tmp_path):
        win = self._win(qtbot, _scorable(tmp_path))
        win._retrievals[0].hidden[1, 10] = True  # pup_1 in her mouth
        win._canvas.resize(640, 480)
        win._set_frame(10)
        drawn = win._canvas.grab().toImage()
        win._transport.pups_on.setChecked(False)
        assert win._canvas.grab().toImage() != drawn

    def test_a_session_without_pups_has_no_overlay(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.set_experiment_type("Pup Retrieval")
        win.load(_session(tmp_path / "etho"))
        assert not win._transport.pups_on.isVisible()
        assert win._canvas._pups is None

    def test_retyping_the_type_does_not_republish(self, qtbot, tmp_path, monkeypatch):
        win = self._win(qtbot, _scorable(tmp_path))
        calls = []
        monkeypatch.setattr(win._canvas, "set_retrieval", lambda *a: calls.append(a))
        for _ in range(3):
            win.set_experiment_type("Pup Retrieval")
        assert calls == []

    def test_a_scored_session_puts_its_pups_on_the_timeline(self, qtbot, tmp_path):
        from glider.analysis.behavior.retrieval_setup import RetrievalProtocol, save_protocol

        save_protocol(tmp_path, RetrievalProtocol(cutoff_s=2.0))  # 30 of 60 frames
        win = self._win(qtbot, _scorable(tmp_path))
        lanes = win._bar._retrieval
        assert [name for name, _codes in lanes.pups] == ["pup_0", "pup_1"]
        assert lanes.distance is win._retrievals[0].nose_nest_cm
        # In video frames, as the pup lanes are (LL-109).
        assert [(f, label) for f, label, _ in lanes.flags] == [
            (0, "Trial start"),
            (0, "Nest 1"),
            (30, "Cutoff"),
        ]
        assert win._bar.lane_rect("nose_nest") is not None

    def test_no_pup_lanes_without_the_preset(self, qtbot, tmp_path):
        win = self._win(qtbot, _scorable(tmp_path), experiment_type="")
        assert win._bar._retrieval is None
        win.set_experiment_type("Pup Retrieval")
        assert win._bar._retrieval is not None
        win.set_experiment_type("")
        assert win._bar._retrieval is None


@pytest.mark.usefixtures("no_dialogs")
class TestRetrievalExports:
    def _scored(self, qtbot, tmp_path, *, second_scorable=True):
        """A cohort of two pup videos; the second is unscored unless asked."""
        _scorable(tmp_path, "litter1_pre")
        (_scorable if second_scorable else _pup_video)(tmp_path, "litter1_post")
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.set_experiment_type("Pup Retrieval")
        win.load_folder(tmp_path)
        return win

    def _export_to(self, win, tmp_path, monkeypatch, method):
        out = tmp_path / "exports"
        out.mkdir(exist_ok=True)
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window.QFileDialog.getExistingDirectory",
            lambda *a, **k: str(out),
        )
        getattr(win, method)()
        return out

    def test_the_retrieval_exports_show_only_under_the_preset(self, qtbot):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        actions = (win._export_retrieval_action, win._export_nest_action)
        assert [a.isVisible() for a in actions] == [False, False]
        win.set_experiment_type("Pup Retrieval")
        assert [a.isVisible() for a in actions] == [True, True]
        win.set_experiment_type("")
        assert [a.isVisible() for a in actions] == [False, False]

    def test_retrieval_tables_have_one_row_per_pup_and_per_session(
        self, qtbot, tmp_path, monkeypatch
    ):
        win = self._scored(qtbot, tmp_path)
        out = self._export_to(win, tmp_path, monkeypatch, "_export_retrieval")
        pups = pd.read_csv(out / "retrieval.csv")
        litter = pd.read_csv(out / "retrieval_litter.csv")
        assert len(litter) == 2
        assert len(pups) == 2 * 2  # two sessions x two pups
        assert {"session_id", "pup", "retrieval_latency_s", "cutoff_s"} <= set(pups.columns)

    def test_unscored_sessions_are_listed_as_skipped(self, qtbot, tmp_path, monkeypatch):
        win = self._scored(qtbot, tmp_path, second_scorable=False)
        out = self._export_to(win, tmp_path, monkeypatch, "_export_retrieval")
        assert list(pd.read_csv(out / "retrieval_litter.csv")["session_id"]) == ["litter1_pre"]
        assert "skipped litter1_post" in win.statusBar().currentMessage()

    def test_nest_distance_per_frame_writes_one_file_per_session(
        self, qtbot, tmp_path, monkeypatch
    ):
        win = self._scored(qtbot, tmp_path)
        out = self._export_to(win, tmp_path, monkeypatch, "_export_nest_distance")
        frame = pd.read_csv(out / "litter1_pre_nest_distance.csv")
        assert list(frame.columns) == [
            "frame",
            "time_s",
            "animal",
            "x_px",
            "y_px",
            "dist_edge_cm",
            "in_nest",
            "nose_dist_cm",
            "carried",
            "hidden",
        ]
        assert (out / "litter1_post_nest_distance.csv").exists()

    def test_same_named_videos_do_not_overwrite_one_file(self, qtbot, tmp_path, monkeypatch):
        """Repeats, a stem that looks like a suffixed repeat, and a case-only twin."""
        videos = {"run_a": ("m01", 60), "run_b": ("m01", 45), "run_c": ("m01 (2)", 50)}
        videos["run_d"] = ("M01", 40)  # one file with m01 on APFS / NTFS
        for run, (stem, n) in videos.items():
            _scorable(tmp_path / run, stem, n)
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.set_experiment_type("Pup Retrieval")
        win.load_folder(tmp_path)
        out = self._export_to(win, tmp_path, monkeypatch, "_export_nest_distance")
        names = [p.name for p in out.iterdir()]
        assert len({n.casefold() for n in names}) == len(names) == len(videos)
        lengths = sorted(pd.read_csv(out / n)["frame"].max() + 1 for n in names)
        assert lengths == sorted(n for _stem, n in videos.values())  # each session once
        first = win._cohort[0][0]
        kept = pd.read_csv(out / f"{first.stem}_nest_distance.csv")
        assert kept["frame"].max() + 1 == videos[first.parent.name][1]

    def test_exporting_scores_the_cohort_under_a_wait_cursor(self, qtbot, tmp_path, monkeypatch):
        from PySide6.QtWidgets import QApplication

        win = self._scored(qtbot, tmp_path)  # the shown session is scored; the other is not
        seen = _watch_scoring(win, monkeypatch)
        self._export_to(win, tmp_path, monkeypatch, "_export_retrieval")
        assert seen == [(Qt.CursorShape.WaitCursor, "Scoring 1 session…")]
        assert QApplication.overrideCursor() is None
        assert win.statusBar().currentMessage().startswith("Wrote retrieval.csv")

    def test_cohort_rows_score_under_a_wait_cursor(self, qtbot, tmp_path, monkeypatch):
        from PySide6.QtWidgets import QApplication

        win = self._scored(qtbot, tmp_path)
        seen = _watch_scoring(win, monkeypatch)
        win.range_rows(0.0, 3.0)
        win.range_rows(0.0, 2.0)  # every session already scored: no cursor
        assert seen == [(Qt.CursorShape.WaitCursor, "Scoring 1 session…")]
        assert QApplication.overrideCursor() is None
        assert win.statusBar().currentMessage() == ""

    def test_range_rows_carry_the_retrieval_keys(self, qtbot, tmp_path):
        win = self._scored(qtbot, tmp_path)
        row = win.range_rows(0.0, 3.0)[0]
        assert {"pups_retrieved", "dam_in_nest_frac", "nose_nest_mean_cm"} <= set(row)

    def test_the_retrieval_keys_come_and_go_with_the_preset(self, qtbot, tmp_path):
        win = self._scored(qtbot, tmp_path)
        win.set_experiment_type("")
        assert "pups_retrieved" not in win.range_rows(0.0, 3.0)[0]
        win.set_experiment_type("Pup Retrieval")
        assert "pups_retrieved" in win.range_rows(0.0, 3.0)[0]


class TestArenaGrid:
    """The drawn arena, its N x N grid and the share of cells entered."""

    def _win(self, qtbot, tmp_path, *, with_arena=True):
        import json

        from glider.vision.arena import ArenaCalibration

        csv = _session(tmp_path / "v")
        if with_arena:
            arena = ArenaCalibration(corners=[(0, 0), (1, 0), (1, 1), (0, 1)])
            (tmp_path / "v" / "v_arena.json").write_text(json.dumps(arena.to_dict()))
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(csv)
        return win

    def test_a_saved_arena_is_shown(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        assert win._canvas._arena is not None
        assert win._canvas._grid_n == 3  # the default grid

    def test_the_range_reports_the_cells_entered(self, qtbot, tmp_path):
        # The fixture walks x = 0..299 at y = 100 on a 640x480 frame: on a 3x3
        # grid that is the top row's first two cells.
        win = self._win(qtbot, tmp_path)
        win._bar.set_selection(0, 299)
        assert win._inspector.cells_visited.text() == "2 / 9"
        assert win._inspector.explored_pct.text() == "22"
        assert win._canvas._visited.sum() == 2

    def test_changing_the_grid_recounts(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        win._bar.set_selection(0, 299)
        win._inspector.grid_n.setValue(2)
        assert win._inspector.cells_visited.text() == "1 / 4"
        assert win._canvas._grid_n == 2

    def test_grid_off_draws_no_grid(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        win._bar.set_selection(0, 299)
        win._inspector.grid_n.setValue(1)
        assert win._inspector.grid_n.text() == "Off"
        assert win._canvas._grid_n == 0
        assert win._inspector.cells_visited.text() == "—"

    def test_without_an_arena_it_says_how_to_get_one(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path, with_arena=False)
        win._bar.set_selection(0, 299)
        assert win._inspector.exploration.isHidden()
        assert not win._inspector.arena_prompt.isHidden()

    def test_the_arena_prompt_draws_one(self, qtbot, tmp_path, monkeypatch):
        win = self._win(qtbot, tmp_path, with_arena=False)
        drawn = []
        monkeypatch.setattr(win, "_draw_arena", lambda: drawn.append(True))
        win._inspector.draw_arena_btn.click()
        assert drawn == [True]

    def test_with_an_arena_exploration_shows(self, qtbot, tmp_path):
        win = self._win(qtbot, tmp_path)
        assert not win._inspector.exploration.isHidden()
        assert win._inspector.arena_prompt.isHidden()

    def test_exploration_reaches_the_cohort_rows_and_epoch_metrics(self, qtbot, tmp_path):
        from glider.analysis.epochs import metric_catalog

        win = self._win(qtbot, tmp_path)
        rows = win.cohort_rows(0, 299)
        assert rows[0]["cells_entered"] == 2
        assert rows[0]["explored_percent"] == pytest.approx(200 / 9)
        assert "explored_percent" in [m.key for m in metric_catalog(rows)]

    def test_time_bins_accumulate_exploration_from_the_first_bin(self, qtbot, tmp_path):
        # 10 s at 30 fps; the walk is in cell 0 to frame 212, then cell 1. On its
        # own the last 2.5 s bin sees only cell 1; summed from the start it is 2.
        win = self._win(qtbot, tmp_path)
        frame = win.bin_frame(0.0, 10.0, 2.5, "tidy")
        assert frame["cells_entered_cumulative"].tolist() == [1, 1, 2, 2]
        assert frame["explored_percent_cumulative"].tolist() == pytest.approx(
            [100 / 9, 100 / 9, 200 / 9, 200 / 9]
        )
        assert "explored_percent" not in frame
        assert win.range_rows(7.5, 10.0)[0]["cells_entered"] == 1  # the epoch table is per range
        sheets = win.bin_frame(0.0, 10.0, 2.5, "sheets")
        assert "Explored %, cumulative" in sheets

    def test_an_arena_drawn_after_the_session_reaches_plugin_panels(
        self, qtbot, tmp_path, monkeypatch
    ):
        """Plugin panels get the arena in their session context; the 3-D lift
        takes its px/cm from it. Drawn after the session was shown, it never
        reached them: the panel kept the context it was given with none."""
        from glider.gui.review.extensions import ReviewContext
        from glider.vision.arena import ArenaCalibration

        class _Panel:
            title, placement = "Side", "side"

            def __init__(self):
                from PySide6.QtWidgets import QLabel

                self._w = QLabel("p")
                self.contexts: list[ReviewContext | None] = []

            def widget(self):
                return self._w

            def set_session(self, context):
                self.contexts.append(context)

            def set_frame(self, frame):
                pass

        panel = _Panel()
        monkeypatch.setattr("glider.gui.review.extensions.load_review_panels", lambda: [panel])
        win = self._win(qtbot, tmp_path, with_arena=False)
        win._panels.set_active(panel, True)  # as View ▸ Side does; replays the session
        assert panel.contexts and panel.contexts[-1].arena is None
        arena = ArenaCalibration(corners=[(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)])
        win._adopt_arena(arena, title="Draw arena")
        assert panel.contexts[-1].arena == arena

    def test_an_arena_set_here_is_saved_beside_the_session(self, qtbot, tmp_path):
        from glider.analysis.behavior.exploration import read_arena
        from glider.vision.arena import ArenaCalibration

        win = self._win(qtbot, tmp_path, with_arena=False)
        arena = ArenaCalibration(corners=[(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)])
        win._adopt_arena(arena, title="Draw arena")
        assert read_arena(tmp_path / "v" / "v_arena.json") == arena
        assert win._canvas._arena == arena

    def test_the_canvas_draws_the_grid_on_the_floor(self, qtbot, tmp_path):
        from glider.vision.arena import ArenaCalibration

        canvas = KeypointCanvas()
        qtbot.addWidget(canvas)
        canvas.resize(400, 300)
        canvas.set_view(SessionView.load(_session(tmp_path / "v")))
        canvas.set_arena(ArenaCalibration(corners=[(0, 0), (1, 0), (1, 1), (0, 1)]))
        canvas.set_show_video(False)

        def green_on_first_line():
            # 640x480 fills 400x300 exactly, so a 3x3 grid's first vertical
            # line sits at x = 133; the poses walk y ~ 62, well above.
            image = canvas.grab().toImage()
            column = [image.pixelColor(x, y) for x in (132, 133, 134) for y in range(150, 290)]
            return any(c.green() > c.red() + 60 for c in column)

        canvas.set_grid(0)
        assert not green_on_first_line()
        canvas.set_grid(3)
        assert green_on_first_line()
        canvas.set_show_arena(False)
        assert not green_on_first_line()


class TestTheEmptyState:
    """Nothing open: one card that says what to do, not the editor's controls."""

    def test_empty_state_until_a_session_opens(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        assert win._body.currentIndex() == 0
        assert win._body.currentWidget() is win._empty
        win.load(_session(tmp_path / "v"))
        assert win._body.currentIndex() == 1

    def test_empty_card_buttons_open(self, qtbot, tmp_path, monkeypatch):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        buttons = {b.text(): b for b in win._empty.findChildren(QPushButton)}
        assert list(buttons) == ["Open Recording…", "Open File…", "Open Cohort Folder…"]
        assert buttons["Open Recording…"].property("role") == "primary"
        calls = []
        for name in ("_open_recording", "_open", "_open_folder"):
            monkeypatch.setattr(win, name, lambda n=name: calls.append(n))
        for button in buttons.values():
            button.click()
        assert calls == ["_open_recording", "_open", "_open_folder"]

    def test_a_drop_on_the_empty_card_opens_it(self, qtbot, tmp_path):
        from PySide6.QtCore import QMimeData, QPointF, QUrl
        from PySide6.QtGui import QDropEvent

        win = AnalysisWindow()
        qtbot.addWidget(win)
        assert win._empty.acceptDrops()
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(_session(tmp_path / "v")))])
        event = QDropEvent(
            QPointF(5, 5),
            Qt.DropAction.CopyAction,
            mime,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        win._empty.dropEvent(event)
        assert win._pool.count() == 1
        assert win._body.currentIndex() == 1

    def test_pool_shows_from_two_sessions(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        one = _session(tmp_path / "a")
        win.load(one)
        assert win._pool.isHidden()
        win.load_many([one, _session(tmp_path / "b")])
        assert not win._pool.isHidden()
        win.load(one)
        assert win._pool.isHidden()

    def test_the_view_menu_still_hides_a_cohorts_pool(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_many([_session(tmp_path / "a"), _session(tmp_path / "b")])
        win._view_actions["sessions"].setChecked(False)
        assert win._pool.isHidden()
        win._view_actions["sessions"].setChecked(True)
        assert not win._pool.isHidden()

    def test_the_tour_gives_the_empty_card_back(self, qtbot):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        pages = []
        win._body.currentChanged.connect(pages.append)
        win.start_tour()
        tour = win._tour
        for _ in range(len(tour._steps)):
            tour._next()
        assert 1 in pages  # it brought the editor forward to point at it
        assert win._body.currentIndex() == 0

    def test_the_first_show_tour_gives_the_empty_card_back(self, qtbot, tmp_path, monkeypatch):
        from glider.gui.onboarding import tour as tour_module

        offered = []

        def offer(host, steps, complete_key, **_):
            # A first show, whatever this machine's settings say.
            settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
            tour = tour_module.Tour(host, steps=steps, settings=settings)
            tour.start()
            offered.append(tour)
            return tour

        monkeypatch.setattr(tour_module, "offer_tour_once", offer)
        win = AnalysisWindow()
        qtbot.addWidget(win)
        pages = []
        win._body.currentChanged.connect(pages.append)
        win.show()
        tour = offered[0]
        for _ in range(len(tour._steps) - 1):
            tour._next()
        assert 1 in pages
        tour._finish()  # Skip or Esc mid-tour
        assert win._body.currentIndex() == 0


def _menu_texts(menu):
    return [a.text() for a in menu.actions() if not a.isSeparator()]


class TestTheTopBar:
    """Open ▾ · session + pills · Setup ▾ · View ▾ · Export ▾ · ?: one place for each job."""

    def test_setup_menu_holds_analysis_setup(self, qtbot, tmp_path):
        from PySide6.QtWidgets import QLabel

        win = AnalysisWindow()
        qtbot.addWidget(win)
        menu = win._setup_btn.menu()
        assert _menu_texts(menu) == [
            "Experiment type: None",
            "Arena",
            "Zones",
            "Scale…",
            "Choose pose CSV…",
            "Set arena size from video…",
        ]
        by_text = {a.text(): a for a in menu.actions()}
        assert _menu_texts(by_text["Arena"].menu()) == ["Draw arena…", "Load arena…"]
        assert _menu_texts(by_text["Zones"].menu()) == [
            "Draw zones…",
            "Load zones…",
            "Clear zones",
        ]
        types = _menu_texts(by_text["Experiment type: None"].menu())
        assert types[0] == "None" and "Pup Retrieval" in types
        # The old Protocol box is gone from the bar.
        assert win._type_combo.isHidden()
        assert not [lab for lab in win.findChildren(QLabel) if lab.text() == "Protocol"]
        # The fixes show only when they apply, as the Session tab's buttons do.
        win.load(_session(tmp_path / "v", with_resolution=False))
        assert not win._pick_poses_action.isVisible()
        assert win._fix_resolution_action.isVisible()

    def test_export_menu_is_the_one_export_place(self, qtbot):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        assert _menu_texts(win._export_menu_btn.menu()) == [
            "This range (CSV)…",
            "Markers (CSV)…",
            "Epoch table, tidy (CSV)…",
            "Epoch table, wide (CSV)…",
            "Time bins (CSV)…",
            "Heatmap (PNG + CSV)…",
            "Current frame (PNG)…",
            "Retrieval tables (CSV)…",
            "Nest distance per frame (CSV)…",
            "Object distance per frame (CSV)…",
        ]
        inspector_buttons = [b.text() for b in win._inspector.findChildren(QPushButton)]
        assert not [t for t in inspector_buttons if "Export" in t or "Epoch" in t]

    def test_experiment_type_reveals_retrieval(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_video(_pup_video(tmp_path))
        inspector = win._inspector
        assert not inspector.isTabVisible(inspector.indexOf(inspector.retrieval))
        types = win._type_menu
        [pick] = [a for a in types.actions() if a.text() == "Pup Retrieval"]
        with qtbot.waitSignal(win.experiment_type_chosen) as sig:
            pick.trigger()
        assert sig.args == ["Pup Retrieval"]
        assert inspector.isTabVisible(inspector.indexOf(inspector.retrieval))
        assert win._export_retrieval_action.isVisible()
        assert win._export_nest_action.isVisible()
        assert types.title() == "Experiment type: Pup Retrieval"
        types.aboutToShow.emit()
        assert [a.text() for a in types.actions() if a.isChecked()] == ["Pup Retrieval"]

    def test_the_pup_retrieval_type_says_what_it_shows(self, qtbot):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        [pick] = [a for a in win._type_menu.actions() if a.text() == "Pup Retrieval"]
        assert pick.toolTip() == "Shows retrieval scoring"

    def test_an_unclickable_pill_keeps_a_tooltip_set_elsewhere(self, qtbot):
        from glider.gui.behavior.analysis_window import _ClickablePill

        pill = _ClickablePill("x")
        qtbot.addWidget(pill)
        pill.setToolTip("set elsewhere")
        pill.set_clickable(False)
        assert pill.toolTip() == "set elsewhere"

    def test_uncalibrated_pill_opens_scale(self, qtbot, tmp_path, monkeypatch):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        calls = []
        monkeypatch.setattr(win, "_set_scale", lambda: calls.append("pill"))
        [scale] = [a for a in win._setup_btn.menu().actions() if a.text() == "Scale…"]
        # An ethogram has no setup to keep a scale in: nothing to click.
        win.load(_session(tmp_path / "etho"))
        assert win._scale_pill.text() == "Uncalibrated"
        assert not scale.isEnabled()
        qtbot.mouseClick(win._scale_pill, Qt.MouseButton.LeftButton)
        assert calls == []
        win.load_video(_pup_video(tmp_path / "pups"))
        assert win._scale_pill.text() == "Uncalibrated · Set scale…"
        qtbot.mouseClick(win._scale_pill, Qt.MouseButton.LeftButton)
        scale.trigger()
        assert calls == ["pill", "pill"]

    def test_session_controls_wait_for_a_session(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        needs_a_session = (
            win._setup_btn,
            win._view_btn,
            win._export_menu_btn,
            win._session_info,
        )
        assert all(w.isHidden() for w in needs_a_session)
        assert not win._open_btn.isHidden() and not win._tour_btn.isHidden()
        win.load(_session(tmp_path / "v"))
        assert not any(w.isHidden() for w in needs_a_session)

    def test_view_menu_sets_trail_length(self, qtbot, monkeypatch):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window.QInputDialog.getDouble",
            lambda *a, **k: (7.5, True),
        )
        [trail] = [a for a in win._view_btn.menu().actions() if a.text() == "Trail length…"]
        trail.trigger()
        assert win._trail_s.value() == pytest.approx(7.5)

    def test_the_status_bar_holds_messages_only(self, qtbot):
        from PySide6.QtWidgets import QLabel

        win = AnalysisWindow()
        qtbot.addWidget(win)
        assert win.statusBar().findChildren(QLabel) == []

    def test_tour_targets_point_at_the_new_menus(self, qtbot):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        targets = win.tour_targets()
        assert targets["zones"] is win._setup_btn
        assert targets["export"] is win._export_menu_btn


class TestRareToolsInMenus:
    """Overlays ▾ on the viewer, ⋯ on the timeline: the everyday controls stay out."""

    def _win(self, qtbot, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window._settings",
            lambda: QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat),
        )
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(_session(tmp_path / "v"))
        return win

    def test_overlay_options_in_menu(self, qtbot, tmp_path, monkeypatch):
        """The pairs and body-point choices that were right-click only."""
        win = self._win(qtbot, tmp_path, monkeypatch)
        t = win._transport
        by_text = {a.text(): a for a in t.overlays_menu.actions()}
        pairs, point = by_text["Distance pairs"].menu(), by_text["Measured from"].menu()
        pairs.aboutToShow.emit()
        n = len(win._view.keypoint_names)
        assert len([a for a in pairs.actions() if a.isCheckable()]) == n * (n - 1) // 2
        point.aboutToShow.emit()
        texts = [a.text() for a in point.actions() if a.isCheckable()]
        assert texts == ["Centroid (all keypoints)", *win._view.keypoint_names]
        # Picking from the menu does what the right-click menu did.
        [all_pairs] = [a for a in pairs.actions() if a.text() == "All pairs"]
        all_pairs.trigger()
        assert t.distances_on.isChecked()
        assert len(win._canvas.pairs()) == n * (n - 1) // 2
        # Opening it twice does not pile the entries up.
        point.aboutToShow.emit()
        assert len([a for a in point.actions() if a.isCheckable()]) == n + 1

    def test_heatmap_from_the_overlays_menu(self, qtbot, tmp_path, monkeypatch):
        win = self._win(qtbot, tmp_path, monkeypatch)
        [heatmap] = [a for a in win._transport.overlays_menu.actions() if a.text() == "Heatmap"]
        heatmap.trigger()
        assert win._heatmap_on.isChecked()

    def test_range_marker_from_the_more_menu(self, qtbot, tmp_path, monkeypatch):
        win = self._win(qtbot, tmp_path, monkeypatch)
        panel = win._timeline_panel
        assert panel.range_marker_btn in panel.more_menu.actions()
        panel.range_marker_btn.trigger()  # no In/Out yet: it says how to set one
        assert "Set In and Out" in win.statusBar().currentMessage()

    def test_the_timeline_toolbar_fits_at_1400(self, qtbot, tmp_path, monkeypatch):
        from glider.gui.styles import get_desktop_stylesheet

        win = self._win(qtbot, tmp_path, monkeypatch)
        win.setStyleSheet(get_desktop_stylesheet())  # padding counts: measure it styled
        win.resize(1400, 900)
        win.show()
        qtbot.waitExposed(win)
        corner = win._timeline_panel.cornerWidget(Qt.Corner.TopRightCorner)
        assert corner.sizeHint().width() <= 900
        assert corner.width() >= corner.sizeHint().width(), "the toolbar is clipped"

    def test_behavior_in_range_keeps_the_answer_in_view(self, qtbot, tmp_path, monkeypatch):
        """Total and share fit the inspector; mean and median ride in the tooltip."""
        win = self._win(qtbot, tmp_path, monkeypatch)
        win._bar.set_selection(10, 250)
        table = win._bouts
        assert table.rowCount() > 0
        assert [table.isColumnHidden(c) for c in range(6)] == [False] * 4 + [True] * 2
        assert table.item(0, 0).toolTip().startswith("Mean bout ")


class TestDeclutterTooltips:
    def test_long_path_is_elided_with_full_path_in_tooltip(self, qtbot, tmp_path):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.resize(500, 400)
        win.show()
        long = tmp_path / ("d" * 40) / ("e" * 40) / ("f" * 40) / "ethogram.csv"
        win._path_label.setText(str(long))
        win._path_label.setToolTip(str(long))
        win._path_label.resize(120, 20)
        assert "…" in win._path_label.text()
        assert win._path_label.text() != str(long)
        assert win._path_label.toolTip() == str(long)

    def test_scale_and_sessions_list_explain_themselves(self, qtbot):
        win = AnalysisWindow()
        qtbot.addWidget(win)
        menu = win._setup_btn.menu()
        [scale] = [a for a in menu.actions() if a.text() == "Scale…"]
        assert scale.toolTip() == "Measures a pup video's scale"
        assert menu.toolTipsVisible()
        sessions = win._view_actions["sessions"]
        assert "two or more" in sessions.toolTip()
        assert win._view_btn.menu().toolTipsVisible()


class TestObjectDistance:
    """A grid a detection model tracked beside the mouse, measured from the nose."""

    @staticmethod
    def _video(tmp_path, n=30):
        from glider.vision.pose.core import PoseData
        from glider.vision.pose.dlc import to_dlc_csv

        folder = tmp_path / "v"
        folder.mkdir()
        video = folder / "rec.avi"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (64, 48))
        for _ in range(n):
            writer.write(np.zeros((48, 64, 3), np.uint8))
        writer.release()
        # The nose at x = 10 for the first half, then on the grid at x = 40.
        xy = np.full((n, len(NAMES), 2), 24.0)
        xy[:, 0, 0] = np.where(np.arange(n) < n // 2, 10.0, 40.0)
        to_dlc_csv(PoseData(xy, np.ones((n, len(NAMES))), NAMES, 15.0), folder / "recDLC_m.csv")
        grid = np.tile([[45.0, 24.0]], (n, 1))[:, None, :]
        to_dlc_csv(
            PoseData(
                grid,
                np.ones((n, 1)),
                ["centroid"],
                15.0,
                metadata={"tracked_point": {"task": "detect", "from": "box centre"}},
            ),
            folder / "recDLC_grid.csv",
        )
        np.savez_compressed(
            folder / "recDLC_grid_boxes.npz", xyxy=np.tile([30.0, 14.0, 60.0, 34.0], (n, 1))
        )
        return video

    def _win(self, qtbot, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window._settings",
            lambda: QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat),
        )
        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load_video(self._video(tmp_path))
        return win

    def test_the_overlay_and_its_menu_appear_with_an_object(self, qtbot, tmp_path, monkeypatch):
        win = self._win(qtbot, tmp_path, monkeypatch)
        t = win._transport
        assert t.object_distance_on.isVisible() and t.object_menu.menuAction().isVisible()
        menu = win._object_distance_menu()
        checked = [a.text() for a in menu.actions() if a.isChecked()]
        # The nose by default, to the nearest edge.
        assert checked == ["nose", "Nearest edge of the box"]
        ((name, _start, _end, px),) = win._canvas.object_distance_at(0)
        assert name == "grid" and px == 20.0

    def test_the_range_columns_follow_the_chosen_point(self, qtbot, tmp_path, monkeypatch):
        win = self._win(qtbot, tmp_path, monkeypatch)
        row = win.range_rows(0.0, 2.0)[0]
        assert row["obj_grid_on_frac"] == pytest.approx(0.5)
        assert row["obj_grid_edge_min_px"] == 0.0
        win._set_object_point("tail_base")  # at x = 24: 6 px short of the grid
        row = win.range_rows(0.0, 2.0)[0]
        assert row["obj_grid_on_frac"] == 0.0
        assert row["obj_grid_edge_mean_px"] == pytest.approx(6.0)

    def test_the_per_frame_export(self, qtbot, tmp_path, monkeypatch):
        win = self._win(qtbot, tmp_path, monkeypatch)
        out = tmp_path / "out"
        out.mkdir()
        monkeypatch.setattr(
            "glider.gui.behavior.analysis_window.QFileDialog.getExistingDirectory",
            lambda *a, **k: str(out),
        )
        win._export_object_distance()
        written = pd.read_csv(out / "rec_object_distance.csv")
        assert list(written.columns) == [
            "frame",
            "time_s",
            "grid_centre_px",
            "grid_edge_px",
            "grid_inside",
        ]
        assert written["grid_inside"].sum() == 15
