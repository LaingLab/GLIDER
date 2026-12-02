"""LL-49: every place that needs a frame rate reads the recording's own.

Lab sessions run at 15.6, 30 and 60 fps. These pin that a 60 fps recording is
read as 60 everywhere a 30 fps fallback used to sit, and that when nothing
records a rate the guess is flagged for the user rather than made silently.

The videos are real, tiny MJPG files written on the test (main) thread: an
OpenCV open from a worker QThread aborted the process in CI (#284).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from glider.analysis.frame_rate import (
    ASSUMED_FPS,
    recorded_fps,
    session_frame_rate,
    video_header_fps,
)

NAMES = ["nose", "l_ear", "r_ear", "tail_base"]


def _video(path, *, fps=60.0, n=20, size=(32, 24)):
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for i in range(n):
        writer.write(np.full((size[1], size[0], 3), i * 7 % 255, dtype=np.uint8))
    writer.release()
    return path


def _pose_csv(path, *, n=200, fps=30.0, sidecar=True, step=1.0):
    """A pose CSV whose animal moves ``step`` px along x every frame."""
    from glider.vision.pose.core import PoseData
    from glider.vision.pose.dlc import meta_path, to_dlc_csv

    path.parent.mkdir(parents=True, exist_ok=True)
    xy = np.zeros((n, len(NAMES), 2))
    xy[:, :, 0] = (np.arange(n) * step)[:, None]
    to_dlc_csv(
        PoseData(xy=xy, confidence=np.ones((n, len(NAMES))), keypoint_names=NAMES, fps=fps),
        path,
    )
    if not sidecar:
        meta_path(path).unlink()
    return path


# ----------------------------------------------------------------------------
# Where a rate comes from


class TestReadingTheRate:
    def test_a_60_fps_video_header_reads_as_60(self, tmp_path):
        assert video_header_fps(_video(tmp_path / "a.avi")) == pytest.approx(60.0)

    def test_the_video_source_says_its_rate_is_real(self, tmp_path):
        from glider.vision.video_source import VideoFileSource

        source = VideoFileSource()
        assert source.load(_video(tmp_path / "a.avi"))
        try:
            assert source.fps == pytest.approx(60.0)
            assert source.fps_known
        finally:
            source.release()

    def test_the_sidecar_outranks_the_video(self, tmp_path):
        csv = _pose_csv(tmp_path / "a.csv", fps=15.6)
        assert recorded_fps(csv, _video(tmp_path / "a.avi")) == pytest.approx(15.6)

    def test_without_a_sidecar_the_video_header_is_used(self, tmp_path):
        csv = _pose_csv(tmp_path / "a.csv", sidecar=False)
        assert recorded_fps(csv, _video(tmp_path / "a.avi")) == pytest.approx(60.0)

    def test_nothing_recorded_is_none_not_30(self, tmp_path):
        assert recorded_fps(_pose_csv(tmp_path / "a.csv", sidecar=False), None) is None


class TestSessionFrameRate:
    def test_a_60_fps_session_is_60_with_nothing_to_warn(self, tmp_path):
        video = _video(tmp_path / "a.avi")
        csv = _pose_csv(tmp_path / "a.csv", sidecar=False)
        rate = session_frame_rate([(video, csv)])
        assert rate.fps == pytest.approx(60.0)
        assert rate.note is None and not rate.assumed

    def test_no_rate_anywhere_is_assumed_and_says_so(self, tmp_path):
        csv = _pose_csv(tmp_path / "a.csv", sidecar=False)
        rate = session_frame_rate([(tmp_path / "missing.avi", csv)])
        assert rate.fps == ASSUMED_FPS
        assert rate.assumed and "30 fps" in rate.note

    def test_disagreeing_sessions_are_named(self, tmp_path):
        a = (_video(tmp_path / "a.avi", fps=60.0), _pose_csv(tmp_path / "a.csv", sidecar=False))
        b = (tmp_path / "b.avi", _pose_csv(tmp_path / "b.csv", fps=15.6))
        rate = session_frame_rate([a, b])
        assert rate.assumed
        assert "15.6" in rate.note and "60" in rate.note

    def test_one_silent_session_takes_the_others_rate_and_says_so(self, tmp_path):
        a = (_video(tmp_path / "a.avi", fps=60.0), _pose_csv(tmp_path / "a.csv", sidecar=False))
        b = (tmp_path / "b.avi", _pose_csv(tmp_path / "b.csv", sidecar=False))
        rate = session_frame_rate([a, b])
        assert rate.fps == pytest.approx(60.0)
        assert "b.avi" in rate.note


# ----------------------------------------------------------------------------
# The analysis viewer


class TestSessionViewRate:
    def _ethogram(self, folder, n=20):
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"frame": range(n), "behavior": ["groom"] * n}).to_csv(
            folder / "ethogram_raw.csv", index=False
        )
        return folder / "ethogram_raw.csv"

    def test_a_60_fps_video_sets_the_rate_when_nothing_else_does(self, tmp_path):
        from glider.analysis.behavior.session_view import SessionView

        etho = self._ethogram(tmp_path / "out")
        view = SessionView.load(etho, video=_video(tmp_path / "t.avi", n=20))
        assert view.fps == pytest.approx(60.0)
        assert not view.fps_assumed and view.fps_note is None
        # One second is 60 frames, not 30.
        assert view.span_s(0, 60) == pytest.approx(1.0)

    def test_run_json_still_outranks_the_video(self, tmp_path):
        from glider.analysis.behavior.session_view import SessionView

        etho = self._ethogram(tmp_path / "out")
        (etho.parent / "run.json").write_text(json.dumps({"fps": 15.6}))
        view = SessionView.load(etho, video=_video(tmp_path / "t.avi"))
        assert view.fps == pytest.approx(15.6)
        assert not view.fps_assumed

    def test_nothing_recorded_is_flagged_for_the_viewer(self, tmp_path):
        from glider.analysis.behavior.session_view import SessionView

        view = SessionView.load(self._ethogram(tmp_path / "out"))
        assert view.fps == ASSUMED_FPS
        assert view.fps_assumed
        assert "30 fps" in view.fps_note

    def test_a_bare_60_fps_video_opens_at_60(self, tmp_path):
        from glider.analysis.behavior.session_view import SessionView

        view = SessionView.from_video(_video(tmp_path / "t.avi"))
        assert view.fps == pytest.approx(60.0)
        assert not view.fps_assumed


# ----------------------------------------------------------------------------
# Cohort thresholds


class TestCohortRate:
    def test_a_60_fps_session_converts_at_60(self, tmp_path):
        """1 px/frame at 60 fps and 4 px/mm is 1.5 cm/s; at the old 30 fps
        fallback it was 0.75, so every cut-off was half its true value."""
        from glider.analysis.behavior.cohort_speed import (
            CM_PER_S,
            compute_cohort_thresholds,
            pose_csv_rates,
        )

        video = _video(tmp_path / "s1.avi")
        csv = _pose_csv(tmp_path / "s1DLC_m.csv", sidecar=False, step=1.0)
        rates = pose_csv_rates([csv])  # read here, on the test's main thread
        assert rates[csv] == pytest.approx(60.0)

        cohort = compute_cohort_thresholds([csv], px_per_mm=4.0, rates=rates)
        assert cohort.unit == CM_PER_S
        assert cohort.dart == pytest.approx(1.5, rel=0.05)
        assert cohort.n_unknown_fps == 0
        assert video.exists()

    def test_no_rate_pools_in_pixels_rather_than_guessing(self, tmp_path):
        from glider.analysis.behavior.cohort_speed import (
            PX_PER_FRAME,
            CohortSpeedThresholds,
            compute_cohort_thresholds,
        )

        csv = _pose_csv(tmp_path / "s1DLC_m.csv", sidecar=False)
        cohort = compute_cohort_thresholds([csv], px_per_mm=4.0)
        assert cohort.unit == PX_PER_FRAME
        assert cohort.n_unknown_fps == 1
        assert cohort.n_uncalibrated == 0  # it had a scale; the rate was missing
        # And the count survives the file, for the label that explains it.
        cohort.save(tmp_path / "c.json")
        assert CohortSpeedThresholds.load(tmp_path / "c.json").n_unknown_fps == 1


# ----------------------------------------------------------------------------
# Live identity


class TestCVProcessorRate:
    def _processor(self):
        from glider.vision.cv_processor import CVProcessor, CVSettings

        settings = CVSettings()
        settings.animals = [{"name": "a"}, {"name": "b"}]
        settings.identity_relabel_s = 0.5
        return CVProcessor(settings)

    def test_the_relabel_delay_is_counted_at_the_sources_rate(self):
        cv = self._processor()
        cv.set_frame_rate(60.0)
        identity = cv._get_identity()
        assert identity.fps == pytest.approx(60.0)
        assert identity.relabel_frames == 30  # 0.5 s at 60 fps, not 15
        assert not cv.frame_rate_assumed

    def test_a_rate_set_later_updates_the_assigner_in_place(self):
        cv = self._processor()
        identity = cv._get_identity()
        assert cv.frame_rate_assumed and identity.fps == ASSUMED_FPS
        cv.set_frame_rate(60.0)
        assert cv._identity is identity
        assert identity.fps == pytest.approx(60.0) and identity.relabel_frames == 30

    def test_the_video_runner_hands_over_the_videos_rate(self, tmp_path):
        from glider.vision.cv_processor import CVProcessor
        from glider.vision.video_tracking_runner import VideoTrackingConfig, VideoTrackingRunner

        cv = self._processor()
        config = VideoTrackingConfig(
            source_path=_video(tmp_path / "t.avi", n=3),
            output_dir=tmp_path / "out",
            write_annotated=False,
        )
        assert isinstance(cv, CVProcessor)
        VideoTrackingRunner(config, cv_processor=cv).run()
        assert cv.frame_rate == pytest.approx(60.0)
