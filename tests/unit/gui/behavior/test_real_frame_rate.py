"""LL-49 in the GUI: show the recording's real frame rate, or say it is a guess.

Each of these sat on a hardcoded 30 fps: the Train tab's window hint, the
Apply tab's cadence hint, the annotator's playback and trim pad, the clip
player, and the analysis viewer's times. A 60 fps recording now reads as 60,
and a recording with no rate gets a visible warning, not just a log line.

Videos are tiny MJPG files written here, on the main thread (#284).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("PySide6")
cv2 = pytest.importorskip("cv2")

NAMES = ["nose", "l_ear", "r_ear", "tail_base"]


def _video(path, *, fps=60.0, n=90, value=80):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (32, 24))
    for _ in range(n):
        writer.write(np.full((24, 32, 3), value, dtype=np.uint8))
    writer.release()
    return path


def _pose_csv(path, *, n=120, fps=30.0, sidecar=True):
    from glider.vision.pose.core import PoseData
    from glider.vision.pose.dlc import meta_path, to_dlc_csv

    path.parent.mkdir(parents=True, exist_ok=True)
    xy = np.zeros((n, len(NAMES), 2))
    xy[:, :, 0] = np.arange(n)[:, None]
    to_dlc_csv(
        PoseData(xy=xy, confidence=np.ones((n, len(NAMES))), keypoint_names=NAMES, fps=fps),
        path,
    )
    if not sidecar:
        meta_path(path).unlink()
    return path


# ----------------------------------------------------------------------------
# Train tab


class TestTrainWindowHint:
    def _tab(self, qtbot, sessions):
        from glider.gui.behavior.window import TrainTab

        tab = TrainTab()
        qtbot.addWidget(tab)
        tab._sessions.extend(sessions)
        tab._refresh_counts()
        tab._window_spin.setValue(30)
        return tab

    def test_a_60_fps_cohort_reads_30_frames_as_half_a_second(self, qtbot, tmp_path):
        pose = _pose_csv(tmp_path / "a.csv", fps=60.0)
        tab = self._tab(qtbot, [(pose, tmp_path / "a_annotations.csv")])
        hint = tab._window_hint.text()
        assert "0.5 s at 60 fps" in hint
        assert "⚠" not in hint

    def test_no_recorded_rate_is_flagged_not_stated(self, qtbot, tmp_path):
        pose = _pose_csv(tmp_path / "a.csv", sidecar=False)
        tab = self._tab(qtbot, [(pose, tmp_path / "a_annotations.csv")])
        hint = tab._window_hint.text()
        assert hint.startswith("⚠") and "assumed" in hint

    def test_the_forced_rate_drives_the_hint(self, qtbot, tmp_path):
        pose = _pose_csv(tmp_path / "a.csv", sidecar=False)
        tab = self._tab(qtbot, [(pose, tmp_path / "a_annotations.csv")])
        tab._fps_spin.setValue(15.6)
        assert tab._window_hint.text() == f"{30 / 15.6:g} s at 15.6 fps"


# ----------------------------------------------------------------------------
# Apply tab


class TestApplyCadenceHint:
    def _tab(self, qtbot, videos):
        from glider.gui.behavior.window import ApplyTab

        tab = ApplyTab()
        qtbot.addWidget(tab)
        tab._videos.extend(videos)
        tab._refresh_blocker()
        tab._predict_every.setValue(3)
        return tab

    def test_a_60_fps_video_is_20_predictions_a_second(self, qtbot, tmp_path):
        tab = self._tab(qtbot, [_video(tmp_path / "a.avi")])
        assert "20.0 predictions/s at 60 fps" in tab._cadence_hint.text()

    def test_a_video_with_no_rate_is_flagged(self, qtbot, tmp_path):
        bogus = tmp_path / "not_a_video.avi"
        bogus.write_bytes(b"nope")
        tab = self._tab(qtbot, [bogus])
        assert tab._cadence_hint.text().startswith("⚠")


# ----------------------------------------------------------------------------
# Annotator


class TestAnnotatorRate:
    def _window(self, qtbot, tmp_path, *, fps=None, fps_note=None, sidecar=False):
        from glider.analysis.behavior.annotations import AnnotationStore
        from glider.gui.behavior.annotator.capture_cache import VideoCaptureCache
        from glider.gui.behavior.annotator.main_window import AnnotatorWindow
        from glider.gui.behavior.annotator.sampler import ProposedClip

        video = _video(tmp_path / "a.avi", n=200)
        pose = _pose_csv(tmp_path / "a.csv", n=200, fps=60.0, sidecar=sidecar)
        ann = tmp_path / "a_annotations.csv"
        AnnotationStore().save_csv(ann)
        w = AnnotatorWindow(
            clips=[ProposedClip(0, 100, 90, 150, 0.7, str(video))],
            videos_meta={video: ann},
            fps=fps,
            fps_note=fps_note,
            capture_cache=VideoCaptureCache(max_open=1),
            pose_csvs={video: pose},
        )
        qtbot.addWidget(w)
        return w

    def test_with_no_rate_given_it_reads_the_videos(self, qtbot, tmp_path):
        w = self._window(qtbot, tmp_path)
        assert w.fps == pytest.approx(60.0)
        assert w.fps_note is None
        assert not w.fps_warning.isVisibleTo(w)

    def test_clips_play_at_the_videos_own_rate(self, qtbot, tmp_path):
        """A session rate of 30 must not play a 60 fps video at half speed."""
        w = self._window(qtbot, tmp_path, fps=30.0)
        w._refresh_clip()
        assert w.clip._fps == pytest.approx(60.0)
        # 60 frames of a 60 fps video is one second, not two.
        w.trim_bar.set_bounds(90, 150)
        assert "1000 ms" in w.caption_label.text()

    def test_a_guessed_rate_stays_on_screen(self, qtbot, tmp_path):
        note = "No frame rate is recorded for a.avi; times assume 30 fps"
        w = self._window(qtbot, tmp_path, fps=30.0, fps_note=note)
        assert w.fps_warning.isVisibleTo(w)
        assert note in w.fps_warning.text()

    def test_the_clip_player_defaults_to_the_header_rate(self, qtbot, tmp_path):
        from glider.gui.behavior.annotator.clip_player import ClipPlayer

        player = ClipPlayer()
        qtbot.addWidget(player)
        assert player.set_clip(_video(tmp_path / "a.avi"), 0, 30)
        assert player._fps == pytest.approx(60.0)
        player.release()


# ----------------------------------------------------------------------------
# Analysis viewer


class TestAnalysisFpsPill:
    def _ethogram(self, folder, n=60):
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"frame": range(n), "behavior": ["groom"] * n}).to_csv(
            folder / "ethogram_raw.csv", index=False
        )
        return folder / "ethogram_raw.csv"

    def _window(self, qtbot, etho):
        from glider.gui.behavior.analysis_window import AnalysisWindow

        win = AnalysisWindow()
        qtbot.addWidget(win)
        win.load(etho)
        return win

    def test_an_assumed_rate_shows_a_warning_pill(self, qtbot, tmp_path):
        win = self._window(qtbot, self._ethogram(tmp_path / "out"))
        assert win._fps_pill.isVisibleTo(win)
        assert "Assumed 30 fps" in win._fps_pill.text()
        assert "30 fps" in win._fps_pill.toolTip()

    def test_a_recorded_rate_shows_no_pill(self, qtbot, tmp_path):
        etho = self._ethogram(tmp_path / "out")
        _pose_csv(etho.parent / "vDLC_exp-7.csv", n=60, fps=60.0)
        win = self._window(qtbot, etho)
        assert win._view.fps == pytest.approx(60.0)
        assert not win._fps_pill.isVisibleTo(win)
