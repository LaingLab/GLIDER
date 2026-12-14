"""Loading an analyzed session and asking questions about a window of it."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from glider.analysis import Session  # noqa: E402
from glider.analysis.behavior.session_view import (
    SessionView,
    SessionViewError,
    find_session_poses,
)

NAMES = ["nose", "l_ear", "r_ear", "tail_base"]


def _write_session(folder, *, n=300, fps=30.0, with_poses=True, with_meta=True):
    """An apply-run output folder: ethogram, poses, sidecar."""
    folder.mkdir(parents=True, exist_ok=True)
    labels = ["groom"] * 100 + ["locomote"] * 100 + ["groom"] * 100
    pd.DataFrame({"frame": range(n), "behavior": labels[:n]}).to_csv(
        folder / "ethogram_raw.csv", index=False
    )
    if with_poses:
        from glider.vision.pose.core import PoseData
        from glider.vision.pose.dlc import to_dlc_csv

        # Travels 1 px per frame along x, so distance is exactly known.
        xy = np.zeros((n, len(NAMES), 2))
        xy[:, :, 0] = np.arange(n)[:, None]
        to_dlc_csv(
            PoseData(
                xy=xy,
                confidence=np.ones((n, len(NAMES))),
                keypoint_names=NAMES,
                fps=fps,
                metadata={"resolution": (640, 480)} if with_meta else {},
            ),
            folder / "vDLC_exp-7.csv",
        )
    return folder / "ethogram_raw.csv"


class TestLoading:
    def test_loads_labels_and_frames(self, tmp_path):
        etho = _write_session(tmp_path / "v")
        view = SessionView.load(etho)
        assert view.n_rows == 300
        assert view.labels[0] == "groom"
        assert view.labels[150] == "locomote"

    def test_finds_the_poses_beside_the_ethogram(self, tmp_path):
        view = SessionView.load(_write_session(tmp_path / "v"))
        assert view.xy is not None
        assert view.keypoint_names == NAMES

    def test_reads_the_resolution_from_the_sidecar(self, tmp_path):
        view = SessionView.load(_write_session(tmp_path / "v"))
        assert view.resolution == (640, 480)

    def test_it_remembers_which_pose_csv_it_read(self, tmp_path):
        """Repairing a sidecar later needs to know which one to write to."""
        view = SessionView.load(_write_session(tmp_path / "v"))
        assert view.pose_path == tmp_path / "v" / "vDLC_exp-7.csv"

    def test_a_session_without_poses_still_loads(self, tmp_path):
        """Behaviour statistics must not depend on the poses surviving."""
        view = SessionView.load(_write_session(tmp_path / "v", with_poses=False))
        assert view.n_rows == 300
        assert view.xy is None
        assert view.resolution is None
        assert view.pose_path is None

    def test_fps_falls_back_to_the_manifest_when_there_are_no_poses(self, tmp_path):
        """run.json records the fps a run classified at; without poses it is
        the only place that number survives -- the hardcoded 30 default
        otherwise silently mislabels every frame of a session recorded at a
        different rate."""
        import json

        folder = tmp_path / "v"
        path = _write_session(folder, with_poses=False)
        (folder / "run.json").write_text(json.dumps({"schema_version": 1, "fps": 15.5868}))
        view = SessionView.load(path)
        assert view.fps == pytest.approx(15.5868)

    def test_poses_still_win_over_the_manifest_fps(self, tmp_path):
        """A reachable pose CSV is measured directly; it outranks the manifest."""
        import json

        folder = tmp_path / "v"
        path = _write_session(folder, fps=24.0)  # the poses were recorded at 24 fps
        (folder / "run.json").write_text(json.dumps({"schema_version": 1, "fps": 15.5868}))
        view = SessionView.load(path)
        assert view.fps == pytest.approx(24.0)

    def test_a_missing_resolution_is_none_not_guessed(self, tmp_path):
        view = SessionView.load(_write_session(tmp_path / "v", with_meta=False))
        # Inferring it from the coordinate range would shrink the arena to
        # wherever the animal happened to go.
        assert view.resolution is None

    def test_a_non_ethogram_csv_is_refused(self, tmp_path):
        path = tmp_path / "not_an_ethogram.csv"
        pd.DataFrame({"a": [1]}).to_csv(path, index=False)
        with pytest.raises(SessionViewError, match="behavior"):
            SessionView.load(path)

    def test_an_unreadable_file_is_refused(self, tmp_path):
        with pytest.raises(SessionViewError):
            SessionView.load(tmp_path / "absent.csv")


class TestScrubbing:
    def test_the_label_at_a_frame(self, tmp_path):
        view = SessionView.load(_write_session(tmp_path / "v"))
        assert view.label_at(0) == "groom"
        assert view.label_at(150) == "locomote"
        assert view.label_at(250) == "groom"

    def test_a_frame_past_the_end_has_no_label(self, tmp_path):
        view = SessionView.load(_write_session(tmp_path / "v"))
        # Past the last row's stride there is no label, not the last one (G5).
        assert view.label_at(99999) == ""
        assert view.label_at(-5) == ""

    def test_the_centroid_averages_the_keypoints(self, tmp_path):
        view = SessionView.load(_write_session(tmp_path / "v"))
        centre = view.centroid()
        assert centre.shape == (300, 2)
        assert centre[10][0] == pytest.approx(10.0)

    def test_the_trail_covers_the_requested_seconds(self, tmp_path):
        view = SessionView.load(_write_session(tmp_path / "v"))
        trail = view.trail(200, seconds=2.0)  # 2 s at 30 fps = 60 frames
        assert len(trail) == 60
        assert trail[-1][0] == pytest.approx(200.0)

    def test_the_trail_is_clipped_at_the_start(self, tmp_path):
        view = SessionView.load(_write_session(tmp_path / "v"))
        assert len(view.trail(10, seconds=5.0)) == 11

    def test_no_poses_means_no_trail(self, tmp_path):
        view = SessionView.load(_write_session(tmp_path / "v", with_poses=False))
        assert view.trail(50) is None


class TestSegmentStats:
    def _view(self, tmp_path, px_per_mm=None):
        view = SessionView.load(_write_session(tmp_path / "v"))
        view.px_per_mm = px_per_mm
        return view

    def test_bouts_cover_only_the_selected_window(self, tmp_path):
        view = self._view(tmp_path)
        stats = view.segment_stats(100, 199)  # the locomote block
        assert set(stats.bouts["state"]) == {"locomote"}
        assert stats.duration_s == pytest.approx(100 / 30.0)

    def test_a_window_spanning_two_behaviours_reports_both(self, tmp_path):
        view = self._view(tmp_path)
        stats = view.segment_stats(50, 249)
        assert set(stats.bouts["state"]) == {"groom", "locomote"}

    def test_distance_uses_the_calibration(self, tmp_path):
        # 1 px/frame for 100 frames at 4 px/mm = 100/4/10 = 2.5 cm.
        view = self._view(tmp_path, px_per_mm=4.0)
        stats = view.segment_stats(0, 100)
        assert stats.distance_cm == pytest.approx(2.5, rel=1e-6)

    def test_speed_is_reported_in_centimetres_per_second(self, tmp_path):
        # 1 px/frame at 4 px/mm and 30 fps = 0.75 cm/s.
        view = self._view(tmp_path, px_per_mm=4.0)
        stats = view.segment_stats(0, 100)
        assert stats.mean_speed_cm_s == pytest.approx(0.75, rel=1e-6)
        assert stats.peak_speed_cm_s == pytest.approx(0.75, rel=1e-6)

    def test_no_calibration_means_no_distance_rather_than_pixels(self, tmp_path):
        """Reporting a pixel count as if it were a distance would be worse."""
        view = self._view(tmp_path)
        stats = view.segment_stats(0, 100)
        assert stats.distance_cm is None
        assert stats.mean_speed_cm_s is None

    def test_window_thresholds_are_reported_with_their_unit(self, tmp_path):
        view = self._view(tmp_path, px_per_mm=4.0)
        stats = view.segment_stats(0, 200)
        assert stats.threshold_unit == "cm/s"
        assert stats.freeze_threshold <= stats.dart_threshold

    def test_window_thresholds_fall_back_to_pixels_uncalibrated(self, tmp_path):
        view = self._view(tmp_path)
        stats = view.segment_stats(0, 200)
        assert stats.threshold_unit == "px/frame"

    def test_a_reversed_selection_is_accepted(self, tmp_path):
        view = self._view(tmp_path)
        assert view.segment_stats(200, 100).start_frame == 100

    def test_the_loaded_labels_are_never_recomputed(self, tmp_path):
        """Segment thresholds are informational; the ethogram is the record."""
        view = self._view(tmp_path, px_per_mm=4.0)
        before = list(view.labels)
        view.segment_stats(0, 150)
        assert view.labels == before


class TestBoutTableUnits:
    """The columns are named `_s`; compute_bouts speaks milliseconds."""

    def _view(self, tmp_path, labels):
        folder = tmp_path / "v"
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"frame": range(len(labels)), "behavior": labels}).to_csv(
            folder / "ethogram_raw.csv", index=False
        )
        return SessionView.load(folder / "ethogram_raw.csv")

    def test_durations_are_seconds_not_milliseconds(self, tmp_path):
        # 90 frames at 30 fps is 3 s, not 3000.
        view = self._view(tmp_path, ["groom"] * 90 + ["locomote"] * 90)
        bouts = view.segment_stats(0, 179).bouts.set_index("state")
        assert bouts.loc["groom", "total_s"] == pytest.approx(3.0)
        assert bouts.loc["groom", "mean_s"] == pytest.approx(3.0)
        assert bouts.loc["groom", "median_s"] == pytest.approx(3.0)

    def test_the_totals_add_up_to_the_window(self, tmp_path):
        view = self._view(tmp_path, ["groom"] * 90 + ["locomote"] * 90)
        stats = view.segment_stats(0, 179)
        assert stats.bouts["total_s"].sum() == pytest.approx(stats.duration_s)
        assert stats.bouts["fraction"].sum() == pytest.approx(1.0)

    def test_unscored_frames_get_no_bout_row(self, tmp_path):
        view = self._view(tmp_path, ["groom"] * 30 + [""] * 30 + ["groom"] * 30)
        bouts = view.segment_stats(0, 89).bouts
        assert list(bouts["state"]) == ["groom"]
        # Not bridged: two separate grooming bouts either side of the gap.
        assert int(bouts.iloc[0]["n_bouts"]) == 2
        # The gap still counts against the fraction of the window.
        assert bouts.iloc[0]["fraction"] == pytest.approx(2 / 3)

    def test_an_entirely_unscored_window_yields_an_empty_table(self, tmp_path):
        view = self._view(tmp_path, [""] * 60)
        bouts = view.segment_stats(0, 59).bouts
        assert bouts.empty
        assert list(bouts.columns) == [
            "state",
            "n_bouts",
            "total_s",
            "fraction",
            "mean_s",
            "median_s",
        ]


class TestFindingThePoses:
    """Reusing already-tracked poses copies nothing into the output folder,
    so looking only beside the ethogram finds nothing at all."""

    def _layout(self, tmp_path, *, poses_where="videos", manifest=None):
        """videos/<stem>DLC_exp-7.csv + videos/outputs/<stem>/ethogram_raw.csv"""
        import json

        videos = tmp_path / "videos"
        out = videos / "outputs" / "t4_d2"
        out.mkdir(parents=True)
        pd.DataFrame({"frame": range(30), "behavior": ["groom"] * 30}).to_csv(
            out / "ethogram_raw.csv", index=False
        )
        target = {"videos": videos, "output": out, "elsewhere": tmp_path / "far"}[poses_where]
        target.mkdir(parents=True, exist_ok=True)
        name = "t4_d2DLC_exp-7.csv" if poses_where != "output" else "t4_d2DLC_exp-7.csv"
        pose_csv = _write_pose_csv(target / name)
        if manifest is not None:
            (out / "run.json").write_text(json.dumps(manifest(pose_csv)))
        return out / "ethogram_raw.csv", pose_csv

    def test_poses_beside_the_ethogram_are_still_found(self, tmp_path):
        etho, pose_csv = self._layout(tmp_path, poses_where="output")
        assert find_session_poses(etho) == pose_csv

    def test_poses_left_with_the_videos_are_found_by_searching_up(self, tmp_path):
        etho, pose_csv = self._layout(tmp_path, poses_where="videos")
        assert find_session_poses(etho) == pose_csv

    def test_the_manifest_path_wins(self, tmp_path):
        etho, pose_csv = self._layout(
            tmp_path, poses_where="elsewhere", manifest=lambda p: {"pose_csv": str(p)}
        )
        assert find_session_poses(etho) == pose_csv

    def test_a_stale_manifest_path_falls_back_to_searching(self, tmp_path):
        etho, pose_csv = self._layout(
            tmp_path,
            poses_where="videos",
            manifest=lambda _p: {"pose_csv": str(tmp_path / "gone" / "x.csv")},
        )
        assert find_session_poses(etho) == pose_csv

    def test_another_animals_poses_are_never_picked_up(self, tmp_path):
        """The search is anchored on the output folder's name."""
        etho, _ = self._layout(tmp_path, poses_where="elsewhere")
        _write_pose_csv(tmp_path / "videos" / "t9_d2DLC_exp-7.csv")
        assert find_session_poses(etho) is None

    def test_the_view_loads_poses_found_upward(self, tmp_path):
        etho, pose_csv = self._layout(tmp_path, poses_where="videos")
        view = SessionView.load(etho)
        assert view.xy is not None
        assert view.pose_path == pose_csv

    def test_an_explicit_pose_csv_overrides_discovery(self, tmp_path):
        etho, _ = self._layout(tmp_path, poses_where="videos")
        chosen = _write_pose_csv(tmp_path / "hand_picked.csv")
        view = SessionView.load(etho, pose_csv=chosen)
        assert view.pose_path == chosen


def _write_pose_csv(path, n=30):
    from glider.vision.pose.core import PoseData
    from glider.vision.pose.dlc import to_dlc_csv

    path.parent.mkdir(parents=True, exist_ok=True)
    to_dlc_csv(
        PoseData(
            xy=np.zeros((n, len(NAMES), 2)),
            confidence=np.ones((n, len(NAMES))),
            keypoint_names=NAMES,
            fps=30.0,
        ),
        path,
    )
    return path


def _clip(path, n=40, size=(64, 48), fps=30.0):
    """A tiny real video, so frame counts and decoding are not simulated."""
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for i in range(n):
        frame = np.full((size[1], size[0], 3), i * 3 % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


class TestFindingTheVideo:
    def _session(self, tmp_path, rows=40):
        out = tmp_path / "videos" / "outputs" / "t8"
        out.mkdir(parents=True)
        pd.DataFrame({"frame": range(rows), "behavior": ["groom"] * rows}).to_csv(
            out / "ethogram_raw.csv", index=False
        )
        return out / "ethogram_raw.csv"

    def test_the_source_video_beside_the_videos_is_found(self, tmp_path):
        etho = self._session(tmp_path)
        clip = _clip(tmp_path / "videos" / "t8.mp4")
        view = SessionView.load(etho)
        assert view.video_path == clip
        assert view.video_frames == 40

    def test_the_source_video_is_preferred_over_the_annotated_one(self, tmp_path):
        """annotated.mp4 is written from a queue that drops frames, so its
        indices cannot be trusted when a frame-aligned original exists."""
        etho = self._session(tmp_path)
        source = _clip(tmp_path / "videos" / "t8.mp4")
        _clip(etho.parent / "annotated.mp4", n=31)
        assert SessionView.load(etho).video_path == source

    def test_the_annotated_video_is_used_when_there_is_nothing_else(self, tmp_path):
        etho = self._session(tmp_path)
        annotated = _clip(etho.parent / "annotated.mp4")
        assert SessionView.load(etho).video_path == annotated

    def test_a_full_length_video_reads_as_aligned(self, tmp_path):
        etho = self._session(tmp_path)
        _clip(tmp_path / "videos" / "t8.mp4", n=40)
        assert SessionView.load(etho).video_is_aligned is True

    def test_a_video_missing_many_frames_is_not_trusted(self, tmp_path):
        """Dropped frames shift every later index by an unknown amount."""
        etho = self._session(tmp_path)
        _clip(etho.parent / "annotated.mp4", n=25)
        view = SessionView.load(etho)
        assert view.video_path is not None
        assert view.video_is_aligned is False

    def test_a_couple_of_missing_tail_frames_is_still_aligned(self, tmp_path):
        etho = self._session(tmp_path)
        _clip(etho.parent / "annotated.mp4", n=38)
        assert SessionView.load(etho).video_is_aligned is True

    def test_the_video_supplies_a_resolution_the_sidecar_lacks(self, tmp_path):
        etho = self._session(tmp_path)
        _clip(tmp_path / "videos" / "t8.mp4", size=(64, 48))
        assert SessionView.load(etho).resolution == (64, 48)

    def test_no_video_is_not_an_error(self, tmp_path):
        view = SessionView.load(self._session(tmp_path))
        assert view.video_path is None
        assert view.video_is_aligned is False


class TestFreezingIsAnOrdinaryLabel:
    """One column, one behaviour per frame. Freezing and darting arrive in
    `behavior` already, so nothing here treats them specially."""

    def _session(self, tmp_path, *, with_speed=True, n=120):
        out = tmp_path / "out" / "t2"
        out.mkdir(parents=True)
        labels = ["groom"] * n
        if with_speed:
            for i in range(30, 60):
                labels[i] = "freezing"
            for i in range(70, 76):
                labels[i] = "darting"
        columns = {"frame": range(n), "behavior": labels}
        if with_speed:
            columns["speed_px_frame"] = [0.5] * n
            columns["speed_cm_s"] = [1.5] * n
        pd.DataFrame(columns).to_csv(out / "ethogram_raw.csv", index=False)
        return out / "ethogram_raw.csv"

    def test_freezing_is_a_behaviour_like_any_other(self, tmp_path):
        view = SessionView.load(self._session(tmp_path))
        assert view.labels[45] == "freezing"
        assert view.labels[72] == "darting"
        assert view.labels[0] == "groom"

    def test_its_bouts_are_in_the_one_table(self, tmp_path):
        view = SessionView.load(self._session(tmp_path))
        bouts = view.segment_stats(0, 119).bouts.set_index("state")
        assert int(bouts.loc["freezing", "n_bouts"]) == 1
        assert bouts.loc["freezing", "total_s"] == pytest.approx(30 / 30.0)

    def test_the_fractions_still_cover_the_window_exactly_once(self, tmp_path):
        """Nothing is double-counted, because there is only one scoring."""
        view = SessionView.load(self._session(tmp_path))
        assert view.segment_stats(0, 119).bouts["fraction"].sum() == pytest.approx(1.0)

    def test_there_is_no_second_label_track(self, tmp_path):
        view = SessionView.load(self._session(tmp_path))
        assert not hasattr(view, "speed_labels")
        assert not hasattr(view, "postural_labels")

    def test_the_measured_speed_is_still_loaded(self, tmp_path):
        """The numbers stay — distance and velocity are computed from them."""
        view = SessionView.load(self._session(tmp_path))
        assert view.speed_cm_s is not None
        assert view.segment_stats(0, 119).mean_speed_cm_s == pytest.approx(1.5)

    def test_without_the_speed_columns_there_is_no_distance(self, tmp_path):
        view = SessionView.load(self._session(tmp_path, with_speed=False))
        assert view.speed_cm_s is None
        assert view.segment_stats(0, 119).mean_speed_cm_s is None


class TestSteppingBetweenBouts:
    """Frame-by-frame is not how anyone finds a behaviour.

    A five-minute session holds nine thousand scored rows; the frames worth
    stopping on are the handful where a bout begins, and both the keyboard and
    the timeline are hopeless at reaching them any other way.
    """

    def _view(self, tmp_path, labels, first=0):
        folder = tmp_path / "s"
        folder.mkdir(parents=True, exist_ok=True)
        frames = list(range(first, first + len(labels)))
        pd.DataFrame({"frame": frames, "behavior": labels}).to_csv(
            folder / "ethogram_raw.csv", index=False
        )
        return SessionView.load(folder / "ethogram_raw.csv")

    def test_every_change_of_label_starts_a_bout(self, tmp_path):
        view = self._view(tmp_path, ["a", "a", "b", "b", "b", "a"])
        assert view.bout_starts().tolist() == [0, 2, 5]

    def test_the_first_row_opens_a_bout(self, tmp_path):
        """For a windowed session it is the only record of what was happening."""
        view = self._view(tmp_path, ["a", "a", "b"], first=3600)
        assert view.bout_starts().tolist() == [3600, 3602]

    def test_one_behaviour_gives_only_its_own_starts(self, tmp_path):
        view = self._view(tmp_path, ["a", "b", "b", "a", "a", "b"])
        assert view.bout_starts("b").tolist() == [1, 5]

    def test_a_behaviour_that_opens_the_session_counts(self, tmp_path):
        view = self._view(tmp_path, ["b", "b", "a", "b"])
        assert view.bout_starts("b").tolist() == [0, 3]

    def test_a_behaviour_never_scored_has_no_starts(self, tmp_path):
        view = self._view(tmp_path, ["a", "a"])
        assert view.bout_starts("z").size == 0

    def test_unscored_stretches_are_bouts_too(self, tmp_path):
        """Where the scoring stopped is exactly what a reviewer looks for."""
        view = self._view(tmp_path, ["a", "", "", "a"])
        assert view.bout_starts().tolist() == [0, 1, 3]

    def test_the_bout_under_a_frame_is_its_whole_run(self, tmp_path):
        view = self._view(tmp_path, ["a", "b", "b", "b", "a"])
        assert view.bout_at(2) == (1, 3, "b")

    def test_a_frame_outside_the_ethogram_is_in_no_bout(self, tmp_path):
        view = self._view(tmp_path, ["a", "b"], first=100)
        assert view.bout_at(50) is None

    def test_an_empty_session_steps_nowhere(self, tmp_path):
        folder = tmp_path / "e"
        folder.mkdir()
        pd.DataFrame({"frame": [], "behavior": []}).to_csv(folder / "ethogram_raw.csv", index=False)
        view = SessionView.load(folder / "ethogram_raw.csv")
        assert view.bout_starts().size == 0
        assert view.bout_at(0) is None


class TestTheThresholdsThatProducedTheLabels:
    """Recovered from run.json, because nothing else records them.

    The ethogram carries the labels and the speed but not the line drawn
    between them, so "what counted as freezing here" otherwise means opening a
    JSON file by hand — and the answer is in px/frame, which is not a unit
    anyone can quote.
    """

    def _session(self, tmp_path, manifest):
        import json

        folder = tmp_path / "s"
        path = _write_session(folder)
        (folder / "run.json").write_text(json.dumps({"schema_version": 1, **manifest}))
        return SessionView.load(path)

    def test_the_applied_cut_offs_come_back_in_both_units(self, tmp_path):
        view = self._session(
            tmp_path,
            {"freeze_threshold": 0.25, "dart_threshold": 12.0, "cm_s_per_px_frame": 2.0},
        )
        assert view.applied_freeze_px == pytest.approx(0.25)
        assert view.applied_freeze_cm_s == pytest.approx(0.5)
        assert view.applied_dart_cm_s == pytest.approx(24.0)

    def test_without_a_scale_the_pixels_survive_and_the_cm_do_not(self, tmp_path):
        """An uncalibrated run has real thresholds; it has no cm/s."""
        view = self._session(tmp_path, {"freeze_threshold": 0.25, "dart_threshold": 12.0})
        assert view.applied_freeze_px == pytest.approx(0.25)
        assert view.applied_freeze_cm_s is None

    def test_a_disabled_side_reads_as_absent_not_as_a_number(self, tmp_path):
        """A run that scored freezing only has no darting cut-off to show."""
        view = self._session(
            tmp_path,
            {"freeze_threshold": 0.25, "dart_threshold": None, "cm_s_per_px_frame": 2.0},
        )
        assert view.applied_dart_px is None
        assert view.applied_dart_cm_s is None

    def test_an_infinity_from_an_older_run_reads_the_same_way(self, tmp_path):
        view = self._session(
            tmp_path,
            {"freeze_threshold": 0.25, "dart_threshold": float("inf")},
        )
        assert view.applied_dart_px is None

    def test_a_session_with_no_manifest_simply_has_none(self, tmp_path):
        view = SessionView.load(_write_session(tmp_path / "s"))
        assert view.applied_freeze_px is None
        assert view.applied_dart_cm_s is None


def _recording(folder, rows, *, calibrated=True, fps=30.0, video_frames=False):
    """A GLIDER tracking CSV. rows: (frame, object_id, state, cx, cy, distance_mm).

    Written here rather than imported: pytest runs in importlib mode, which does
    not let one test module import another.
    """
    from datetime import datetime, timedelta

    folder.mkdir(parents=True, exist_ok=True)
    base = datetime(2026, 5, 25, 14, 0, 30)
    with open(folder / "rec_tracking.csv", "w", encoding="utf-8") as f:
        f.write("# GLIDER Tracking Data\n")
        if calibrated:
            f.write("# Pixels/mm,4.0000\n# Calibration Resolution,640x480\n")
        if video_frames:
            f.write("# Frame Index,video\n")
        f.write("\n")
        f.write(
            "frame,timestamp,elapsed_ms,object_id,center_x,center_y,"
            "distance_px,distance_mm,behavioral_state\n"
        )
        for frame, obj, state, cx, cy, dmm in rows:
            stamp = (base + timedelta(seconds=frame / fps)).isoformat(timespec="milliseconds")
            px = dmm if not calibrated else dmm * 4
            f.write(
                f"{frame},{stamp},{frame / fps * 1000:.1f},{obj},{cx},{cy},{px},{dmm},{state}\n"
            )
    return folder


def _keypoints(folder, rows, *, names=("0", "1", "2")):
    """The live keypoints CSV beside rec_tracking.csv, as TrackingDataLogger writes it.

    rows: (frame, object_id, [(x, y) or None per keypoint]); None is an
    undetected keypoint, which the logger writes as blank x/y.
    """
    with open(folder / "rec_keypoints.csv", "w", encoding="utf-8") as f:
        f.write("frame,timestamp,elapsed_ms,flow_elapsed_ms,object_id,keypoint,x,y,confidence\n")
        for frame, obj, points in rows:
            for name, point in zip(names, points, strict=True):
                x, y = ("", "") if point is None else point
                f.write(f"{frame},t,{frame * 33.3:.1f},,{obj},{name},{x},{y},0.9\n")
    return folder


def _walk(n, *, start=1, obj=0, state="walk"):
    return [(f, obj, state, 100.0 + f, 200.0, 0.5) for f in range(start, start + n)]


def _open(folder):
    return SessionView.from_recording(Session.load(folder))


class TestFromRecording:
    @staticmethod
    def _offline_poses(folder, n=40):
        """Poses tracked from rec.mp4 after the run; video frame i sits at x = i."""
        from glider.vision.pose.core import PoseData
        from glider.vision.pose.dlc import to_dlc_csv

        _clip(folder / "rec.mp4", n=n)
        xy = np.zeros((n, len(NAMES), 2))
        xy[:, :, 0] = np.arange(n)[:, None]
        # A downloaded model keeps the browser's " (1)" in its name.
        path = folder / "recDLC_mmv2 (1).csv"
        to_dlc_csv(PoseData(xy, np.ones((n, len(NAMES))), NAMES, 30.0), path)
        return path

    def test_poses_tracked_from_the_video_afterwards_are_the_pose(self, tmp_path):
        # A rig that logged only heartbeats: no live detections, no centre.
        folder = _recording(tmp_path / "r", [(f, -1, "", "", "", "") for f in (1, 900)])
        pose_csv = self._offline_poses(folder)
        view = _open(folder)
        assert view.keypoint_names == list(NAMES)
        assert view.pose_path == pose_csv
        # Tracking frame 1 is video frame 0.
        assert view.first_video_frame == 1
        assert view.xy[1, 0, 0] == 0.0 and view.xy[40, 0, 0] == 39.0
        assert np.isnan(view.xy[0]).all()

    def test_offline_poses_outrank_the_live_keypoints(self, tmp_path):
        folder = _recording(tmp_path / "r", _walk(5))
        _keypoints(folder, [(f, 0, [(1.0, 1.0)] * 3) for f in range(1, 6)])
        self._offline_poses(folder)
        assert _open(folder).keypoint_names == list(NAMES)

    def test_labels_and_frames_come_from_tracking(self, tmp_path):
        rows = _walk(10, state="rest") + _walk(10, start=11, state="walk")
        view = _open(_recording(tmp_path / "r", rows))
        assert list(view.frames[:2]) == [1, 2]
        assert view.labels[0] == "rest" and view.labels[-1] == "walk"
        assert view.fps == pytest.approx(30.0, rel=0.01)

    def test_the_logger_counts_frames_from_one(self, tmp_path):
        assert _open(_recording(tmp_path / "r", _walk(10))).first_video_frame == 1

    def test_a_zero_based_csv_is_taken_at_its_word(self, tmp_path):
        assert _open(_recording(tmp_path / "r", _walk(10, start=0))).first_video_frame == 0

    def test_the_centroid_is_a_one_keypoint_pose(self, tmp_path):
        view = _open(_recording(tmp_path / "r", _walk(10)))
        assert view.xy.shape == (11, 1, 2)
        assert np.isnan(view.xy[0]).all()
        assert view.xy[1, 0].tolist() == [101.0, 200.0]
        assert view.keypoint_names == ["centroid"]

    def test_the_live_keypoints_are_the_pose(self, tmp_path):
        """A rig that ran a pose model logged its keypoints beside the tracking
        CSV; Session Review used to ignore them and say no poses were found."""
        folder = _recording(tmp_path / "r", _walk(3))
        _keypoints(
            folder, [(f, 0, [(10.0 + f, 20.0), (30.0, 40.0), (50.0, 60.0)]) for f in (1, 2, 3)]
        )
        view = _open(folder)
        assert view.keypoint_names == ["0", "1", "2"]
        assert view.xy.shape == (4, 3, 2)
        assert view.xy[2, 0].tolist() == [12.0, 20.0]
        assert view.pose_path == folder / "rec_keypoints.csv"
        assert view.body_axis == (0, 2)

    def test_bodypart_names_are_kept_in_logged_order(self, tmp_path):
        folder = _recording(tmp_path / "r", _walk(2))
        names = ("nose", "neck", "tail_base")
        _keypoints(folder, [(f, 0, [(1.0, 1.0)] * 3) for f in (1, 2)], names=names)
        assert _open(folder).keypoint_names == list(names)

    def test_an_undetected_keypoint_is_a_gap(self, tmp_path):
        folder = _recording(tmp_path / "r", _walk(2))
        _keypoints(folder, [(1, 0, [(1.0, 2.0), None, (5.0, 6.0)]), (2, 0, [(1.0, 2.0)] * 3)])
        view = _open(folder)
        assert np.isnan(view.xy[1, 1]).all()
        assert view.xy[1, 2].tolist() == [5.0, 6.0]

    def test_only_the_subjects_keypoints_are_kept(self, tmp_path):
        """Two animals in one frame: the keypoints follow the object the
        tracking rows chose, never a mix of both."""
        rows = _walk(3, obj=1, state="b") + _walk(3, obj=0, state="a")
        folder = _recording(tmp_path / "r", rows)
        _keypoints(
            folder,
            [(f, 0, [(1.0, 1.0)] * 3) for f in (1, 2, 3)]
            + [(f, 1, [(99.0, 99.0)] * 3) for f in (1, 2, 3)],
        )
        view = _open(folder)
        assert set(view.labels) == {"a"}
        assert view.xy[2, 0].tolist() == [1.0, 1.0]

    def test_an_unreadable_keypoints_file_falls_back_to_the_centroid(self, tmp_path):
        folder = _recording(tmp_path / "r", _walk(3))
        (folder / "rec_keypoints.csv").write_text("not,a,keypoints,file\n", encoding="utf-8")
        view = _open(folder)
        assert view.keypoint_names == ["centroid"]
        assert view.pose_path is None

    def test_keypoints_with_no_coordinates_fall_back_to_the_centroid(self, tmp_path):
        folder = _recording(tmp_path / "r", _walk(2))
        _keypoints(folder, [(f, 0, [None, None, None]) for f in (1, 2)])
        assert _open(folder).keypoint_names == ["centroid"]

    def test_a_dropped_frame_is_nan_not_shifted(self, tmp_path):
        rows = [r for r in _walk(10) if r[0] != 5]
        view = _open(_recording(tmp_path / "r", rows))
        assert np.isnan(view.xy[5]).all()
        assert view.xy[6, 0, 0] == 106.0

    def test_scale_comes_from_the_calibration_header(self, tmp_path):
        view = _open(_recording(tmp_path / "r", _walk(10)))
        assert view.px_per_mm == pytest.approx(4.0)
        # 0.5 mm per frame at 30 fps is 1.5 cm/s.
        assert np.nanmean(view.speed_cm_s) == pytest.approx(1.5, rel=1e-3)

    def test_fps_comes_from_the_frame_span_not_rounded_timestamps(self, tmp_path):
        view = _open(_recording(tmp_path / "r", _walk(300)))
        assert view.fps == pytest.approx(30.0, rel=1e-3)

    def test_a_row_every_third_frame_is_not_three_times_the_speed(self, tmp_path):
        """'Process every 3 frames': each row's distance covers three frames."""
        # 1.5 mm per row, rows three frames apart: 0.5 mm a frame, 1.5 cm/s.
        # The logger's first row for an animal has no distance.
        rows = [(f, 0, "walk", 100.0 + f, 200.0, 1.5 if f > 1 else 0.0) for f in range(1, 91, 3)]
        view = _open(_recording(tmp_path / "r", rows))
        assert np.nanmean(view.speed_cm_s[1:]) == pytest.approx(1.5, rel=1e-3)
        # 29 steps of 1.5 mm.
        assert view.segment_stats(1, 88).distance_cm == pytest.approx(4.35, rel=0.01)

    def test_video_indexed_frames_are_the_videos_own(self, tmp_path):
        # The video started before tracking: the first row is video frame 5.
        view = _open(_recording(tmp_path / "r", _walk(10, start=5), video_frames=True))
        assert view.first_video_frame == 0

    def test_scale_follows_the_viewing_resolution(self):
        from glider.analysis.behavior.session_view import _recording_scale

        meta = {"Pixels/mm": "4.0000", "Calibration Resolution": "640x480"}
        assert _recording_scale(meta, (1280, 960)) == pytest.approx(8.0)
        assert _recording_scale(meta, None) == pytest.approx(4.0)
        assert _recording_scale({}, (640, 480)) is None

    def test_an_uncalibrated_recording_claims_no_scale(self, tmp_path):
        """Uncalibrated, the logger writes distance_mm == distance_px, so
        their ratio would claim 1.00 px/mm for every uncalibrated run."""
        view = _open(_recording(tmp_path / "r", _walk(10), calibrated=False))
        assert view.px_per_mm is None
        assert view.speed_cm_s is None

    def test_segment_stats_reports_travel_in_cm(self, tmp_path):
        view = _open(_recording(tmp_path / "r", _walk(30)))
        assert view.segment_stats(1, 30).distance_cm == pytest.approx(1.5, rel=0.05)

    def test_multi_object_opens_the_first_real_subject(self, tmp_path):
        heartbeat = [(1, -1, "", "", "", 0.0)]
        rows = heartbeat + _walk(10, obj=1, state="b") + _walk(10, obj=0, state="a")
        view = _open(_recording(tmp_path / "r", rows))
        assert set(view.labels) == {"a"}

    @pytest.mark.parametrize("start", [-10, -5, -3])
    def test_negative_frames_are_refused_with_a_reason(self, tmp_path, start):
        """-10..-1 raised IndexError, -5..-3 ValueError; -3..6 silently wrapped."""
        with pytest.raises(SessionViewError, match="negative frame"):
            _open(_recording(tmp_path / "r", _walk(10, start=start)))

    def test_a_new_tracker_id_is_still_the_same_animal(self, tmp_path):
        """The tracker re-issues an id after ~50 missed frames; one animal is 0, 1, 2..."""
        rows = _walk(10, obj=0, state="a") + _walk(10, start=11, obj=1, state="b")
        view = _open(_recording(tmp_path / "r", rows))
        assert len(view.labels) == 20
        assert view.labels[0] == "a" and view.labels[-1] == "b"
        assert np.isfinite(view.xy[5]).all() and np.isfinite(view.xy[15]).all()

    def test_no_tracking_is_refused_with_a_reason(self, tmp_path):
        folder = tmp_path / "r"
        folder.mkdir()
        with pytest.raises(SessionViewError, match="no tracking"):
            _open(folder)

    def test_alignment_counts_from_the_first_video_frame(self):
        view = SessionView(
            labels=["a"] * 10,
            frames=np.arange(1, 11),
            fps=30.0,
            video_frames=10,
            first_video_frame=1,
        )
        assert view.video_is_aligned


class TestFromVideo:
    """A bare video: no GLIDER folder, no ethogram."""

    def _video_with_pups(self, folder, n=40):
        from glider.vision.pose.pups import PupTracks, save_pups

        video = _clip(folder / "litter1_pre.avi", n=n)
        xy = np.full((2, n, 2), 10.0)
        save_pups(
            folder / "litter1_pre_pups.npz",
            PupTracks(xy, [[] for _ in range(n)], np.zeros((2, n), bool), {"fps": 30.0}),
        )
        return video

    def test_a_bare_video_opens_with_its_pups_and_no_labels(self, tmp_path):
        video = self._video_with_pups(tmp_path)
        view = SessionView.from_video(video)
        assert view.video_path == video and view.video_frames == 40
        assert len(view.labels) == 40 and not view.has_labels
        assert view.pups is not None and view.pups.n_pups == 2
        assert view.xy is None  # no pose CSV beside it; pups never go into xy
        assert view.resolution == (64, 48)

    def test_its_own_pose_csv_is_found_and_another_videos_is_not(self, tmp_path):
        video = self._video_with_pups(tmp_path)
        _write_pose_csv(tmp_path / "litter1_postDLC_exp.csv", n=40)  # a sibling video's poses
        assert SessionView.from_video(video).xy is None
        _write_pose_csv(tmp_path / "litter1_preDLC_exp.csv", n=40)
        view = SessionView.from_video(video)
        assert view.xy.shape == (40, 4, 2) and view.keypoint_names == NAMES

    def test_an_unreadable_video_raises(self, tmp_path):
        bad = tmp_path / "x.avi"
        bad.write_bytes(b"nope")
        with pytest.raises(SessionViewError):
            SessionView.from_video(bad)

    def test_an_ethogram_session_still_has_labels(self, tmp_path):
        assert SessionView.load(_write_session(tmp_path / "s")).has_labels

    def test_a_damaged_pups_file_costs_the_pups_not_the_session(self, tmp_path):
        video = self._video_with_pups(tmp_path)
        (tmp_path / "litter1_pre_pups.npz").write_bytes(b"not a zip")
        view = SessionView.from_video(video)
        assert view.pups is None and view.video_path == video

    def test_the_scale_is_read_from_a_run_manifest_beside_the_video(self, tmp_path):
        import json

        video = self._video_with_pups(tmp_path)
        (tmp_path / "run.json").write_text(json.dumps({"px_per_mm": 2.5}), encoding="utf-8")
        assert SessionView.from_video(video).px_per_mm == pytest.approx(2.5)

    def test_a_video_with_no_calibration_has_no_scale(self, tmp_path):
        assert SessionView.from_video(self._video_with_pups(tmp_path)).px_per_mm is None

    def test_video_suffixes(self):
        from glider.analysis.behavior.session_view import is_video

        assert all(is_video(f"a{s}") for s in (".mp4", ".AVI", ".mov", ".mkv"))
        assert not is_video("a.csv") and not is_video("a")


class TestBoutOnsets:
    # groom 0-3, rear 4-5, groom 6-8, unscored 9, groom 10-11
    LABELS = ["groom"] * 4 + ["rear"] * 2 + ["groom"] * 3 + ["unscored"] + ["groom"] * 2

    def _view(self):
        from glider.analysis.ethogram import UNSCORED

        labels = [UNSCORED if lab == "unscored" else lab for lab in self.LABELS]
        return SessionView(labels=labels, frames=np.arange(len(labels)), fps=1.0)

    def test_every_bout_that_starts_in_the_range(self):
        assert self._view().bout_onsets(0, 11) == {"groom": 3, "rear": 1}

    def test_a_bout_under_way_at_the_start_is_not_counted(self):
        # Frame 2 is the middle of the first groom bout.
        assert self._view().bout_onsets(2, 5) == {"rear": 1}

    def test_adjacent_ranges_sum_to_the_whole(self):
        view = self._view()
        whole = view.bout_onsets(0, 11)
        parts = [view.bout_onsets(a, b) for a, b in ((0, 2), (3, 6), (7, 11))]
        for state, n in whole.items():
            assert sum(p.get(state, 0) for p in parts) == n

    def test_unscored_frames_are_not_a_behaviour(self):
        assert "unscored" not in self._view().bout_onsets(0, 11)


class TestObjectTracks:
    """A shock grid tracked by a detection model, drawn beside the mouse."""

    @staticmethod
    def _grid(folder, n=40, *, boxes=True):
        from glider.vision.pose.core import PoseData
        from glider.vision.pose.dlc import to_dlc_csv

        xy = np.zeros((n, 1, 2))
        xy[:, 0, 0] = 300.0 + np.arange(n)
        xy[:, 0, 1] = 200.0
        xy[7] = np.nan  # the gate blanked it
        path = folder / "recDLC_grid_bbox_train19.csv"
        to_dlc_csv(
            PoseData(
                xy,
                np.ones((n, 1)),
                ["centroid"],
                30.0,
                metadata={"tracked_point": {"task": "detect", "from": "box centre"}},
            ),
            path,
        )
        if boxes:
            xyxy = np.stack(
                [xy[:, 0, 0] - 50, xy[:, 0, 1] - 20, xy[:, 0, 0] + 50, xy[:, 0, 1] + 20], axis=1
            )
            xyxy[7] = (1, 2, 3, 4)  # the model saw it; the CSV no longer does
            np.savez_compressed(folder / "recDLC_grid_bbox_train19_boxes.npz", xyxy=xyxy)
        return path

    def test_a_recording_draws_the_grid_beside_the_mouse(self, tmp_path):
        folder = _recording(tmp_path / "r", [(f, -1, "", "", "", "") for f in (1, 900)])
        mouse = TestFromRecording._offline_poses(folder)
        self._grid(folder)
        view = _open(folder)
        # The grid is newer, and still not the animal.
        assert view.pose_path == mouse
        assert [o.name for o in view.objects] == ["grid_bbox_train19"]
        grid = view.objects[0]
        # Shifted like the poses: tracking frame 1 is video frame 0.
        point, box = grid.at(1)
        assert point.tolist() == [300.0, 200.0]
        assert box.tolist() == [250.0, 180.0, 350.0, 220.0]
        assert grid.at(0) == (None, None)
        # A point the gate blanked takes its box with it.
        assert grid.at(8) == (None, None)

    def test_without_boxes_the_point_is_still_there(self, tmp_path):
        folder = _recording(tmp_path / "r", _walk(5))
        TestFromRecording._offline_poses(folder)
        self._grid(folder, boxes=False)
        point, box = _open(folder).objects[0].at(3)
        assert point is not None and box is None

    def test_a_bare_video_finds_its_objects(self, tmp_path):
        folder = tmp_path / "v"
        _clip(folder / "rec.mp4", n=40)
        self._grid(folder)
        view = SessionView.from_video(folder / "rec.mp4")
        # Nothing else was tracked, so the grid is the pose, not an object too.
        assert view.pose_path == folder / "recDLC_grid_bbox_train19.csv"
        assert view.objects == []

    def test_a_session_with_none_has_none(self, tmp_path):
        assert _open(_recording(tmp_path / "r", _walk(5))).objects == []
