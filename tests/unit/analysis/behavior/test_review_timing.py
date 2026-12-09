"""Session Review timing: real frame times, range anchors, alignment (LL-109)."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pytest

from glider.analysis import Session
from glider.analysis.behavior.session_view import SessionView
from glider.analysis.behavior.spatial import zone_occupancy
from glider.vision.zones import Zone, ZoneConfiguration, ZoneShape


def _rate_change_view() -> SessionView:
    """5 min at 30 fps, then 5 min at 15 fps, the animal freezing throughout."""
    first = np.arange(9000, dtype=float)
    second = np.arange(9000, 13500, dtype=float)
    frames = np.concatenate([first, second])
    ms = np.concatenate([first / 30.0 * 1000.0, 300_000.0 + (second - 9000) / 15.0 * 1000.0])
    return SessionView(
        labels=["freezing"] * len(frames),
        frames=frames.astype(int),
        fps=len(frames) / 600.0,  # the session's average rate
        frame_times=(frames, ms),
    )


@pytest.mark.parametrize(
    ("start", "end"),
    [(60 * 30, 260 * 30 - 1), (9000 + 60 * 15, 9000 + 260 * 15 - 1)],
    ids=["30fps", "15fps"],
)
def test_a_200_s_epoch_is_200_s_whatever_the_camera_rate(start, end):
    stats = _rate_change_view().segment_stats(start, end)
    assert stats.duration_s == pytest.approx(200.0)
    freezing = stats.bouts.set_index("state").loc["freezing", "total_s"]
    assert freezing == pytest.approx(200.0)


def test_without_frame_times_the_average_rate_still_applies():
    view = SessionView(labels=["a"] * 300, frames=np.arange(300), fps=30.0)
    assert view.segment_stats(0, 299).duration_s == pytest.approx(10.0)


def _recording(folder, rows, *, fps=30.0):
    """rows: (frame, object_id, state, cx, cy, distance_mm), calibrated at 4 px/mm."""
    folder.mkdir(parents=True, exist_ok=True)
    base = datetime(2026, 5, 25, 14, 0, 30)
    with open(folder / "rec_tracking.csv", "w", encoding="utf-8") as f:
        f.write("# GLIDER Tracking Data\n# Pixels/mm,4.0000\n# Calibration Resolution,640x480\n\n")
        f.write(
            "frame,timestamp,elapsed_ms,object_id,center_x,center_y,"
            "distance_px,distance_mm,behavioral_state\n"
        )
        for frame, obj, state, cx, cy, dmm in rows:
            stamp = (base + timedelta(seconds=frame / fps)).isoformat(timespec="milliseconds")
            f.write(
                f"{frame},{stamp},{frame / fps * 1000:.1f},{obj},{cx},{cy},"
                f"{dmm * 4},{dmm},{state}\n"
            )
    return folder


def _walk(frames, obj=0):
    return [(f, obj, "walk", 100.0 + f, 200.0, 0.5) for f in frames]


def test_speed_after_a_tracking_gap_is_over_the_real_interval(tmp_path):
    rows = _walk(range(1, 11)) + _walk(range(21, 31))
    view = SessionView.from_recording(Session.load(_recording(tmp_path / "r", rows)))
    # 0.5 mm in one 30 fps frame is 1.5 cm/s ...
    assert view.speed_cm_s[1] == pytest.approx(1.5, rel=1e-2)  # elapsed_ms is to 0.1 ms
    # ... and 0.5 mm since frame 10, eleven frames back, is not.
    assert view.speed_cm_s[10] == pytest.approx(0.05 / (11 / 30.0), rel=1e-2)
    stats = view.segment_stats(1, 30)
    assert stats.distance_cm == pytest.approx(20 * 0.05)


def test_untracked_last_frames_do_not_misalign_the_video(tmp_path):
    rows = _walk(range(1, 11))
    # The logger's heartbeat: no animal, but frame 100 was recorded.
    rows.append((100, -1, "", "", "", ""))
    view = SessionView.from_recording(Session.load(_recording(tmp_path / "r", rows)))
    view.video_frames = 100
    assert view.video_is_aligned


def _centre_zone():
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


def test_zone_latency_counts_from_the_range_start_not_the_first_tracked_row():
    fps = 10.0
    n = 2000  # a 200 s epoch
    xs = np.where(np.arange(n) < 250, 10.0, 320.0)  # enters the centre at 25 s
    xy = np.zeros((n, 1, 2))
    xy[:, 0, 0] = xs
    xy[:, 0, 1] = 240.0
    tracked = np.arange(200, n)  # nothing tracked for the first 20 s
    view = SessionView(
        labels=["walk"] * len(tracked),
        frames=tracked,
        fps=fps,
        xy=xy,
        keypoint_names=["centroid"],
        resolution=(640, 480),
    )
    row = zone_occupancy(view, _centre_zone(), start_frame=0, end_frame=n - 1)
    row = row.set_index("zone").loc["centre"]
    assert row["latency_s"] == pytest.approx(25.0)
    assert row["fraction"] == pytest.approx(0.875)


def test_zone_occupancy_without_a_window_keeps_its_old_anchor():
    view = SessionView(
        labels=["walk"] * 10,
        frames=np.arange(5, 15),
        fps=10.0,
        xy=np.full((15, 1, 2), 320.0),
        keypoint_names=["centroid"],
        resolution=(640, 480),
    )
    view.xy[:, 0, 1] = 240.0
    row = zone_occupancy(view, _centre_zone()).set_index("zone").loc["centre"]
    assert row["latency_s"] == pytest.approx(0.0)
    assert row["fraction"] == pytest.approx(1.0)
