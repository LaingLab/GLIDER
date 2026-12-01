"""One animal across the tracks a tracker gave it, and tracking gaps (LL-81, LL-94)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from glider.analysis import Session
from glider.analysis._io import select_object
from glider.analysis.ethogram import compute_intervals, compute_state_transitions
from glider.analysis.kinematics import extract_cumulative_distance
from glider.analysis.trajectory import compute_zone_dwell, compute_zone_transitions

from .conftest import RecordingSpec, write_synthetic_recording


def _rows(frames, ids, states=None, zones=None, step_mm=1.0):
    """Per-frame tracking rows at 10 fps, with each track's running distance."""
    frames = list(frames)
    ids = list(ids)
    cumulative, seen = [], {}
    for oid in ids:
        seen[oid] = seen[oid] + step_mm if oid in seen else 0.0
        cumulative.append(seen[oid])
    return pd.DataFrame(
        {
            "frame": frames,
            "flow_elapsed_ms": [100.0 * f for f in frames],
            "object_id": ids,
            "behavioral_state": states or ["rest"] * len(frames),
            "zone_ids": zones or ["z"] * len(frames),
            "cumulative_mm": cumulative,
            "velocity_px_frame": [1.0] * len(frames),
            "center_x": [float(f) for f in frames],
            "center_y": [0.0] * len(frames),
        }
    )


# -- select_object ----------------------------------------------------------


def test_none_joins_a_reidentified_animal_in_frame_order():
    t = _rows([3, 4, 1, 2], [1, 1, 0, 0])
    joined = select_object(t, None)
    assert joined["frame"].tolist() == [1, 2, 3, 4]


def test_none_leaves_out_motion_and_heartbeat_rows():
    t = _rows([1, 2, 3], [-1, 0, 0])
    assert select_object(t, None)["frame"].tolist() == [2, 3]


def test_none_refuses_two_objects_in_one_frame():
    t = _rows([1, 1, 2], [0, 1, 0])
    with pytest.raises(ValueError, match=r"1 frame\(s\).*pass object_id.*\[0, 1\]"):
        select_object(t, None)


def test_explicit_object_id_is_one_track_as_before():
    t = _rows([1, 2, 3], [0, 1, 0])
    assert select_object(t, 1)["frame"].tolist() == [2]


# -- analysis functions ------------------------------------------------------


def test_cumulative_distance_runs_on_across_tracks():
    # 10 frames on track 0 (9 mm), then 10 on track 1 (9 mm).
    t = _rows(range(1, 21), [0] * 10 + [1] * 10)
    joined = extract_cumulative_distance(t, object_id=None)
    assert joined["cumulative_mm"].iloc[-1] == pytest.approx(18.0)
    # Track 0 alone is unchanged.
    assert extract_cumulative_distance(t, object_id=0)["cumulative_mm"].iloc[-1] == 9.0


def test_ethogram_covers_every_fragment():
    t = _rows(range(1, 21), [0] * 10 + [1] * 10)
    intervals = compute_intervals(t, object_id=None)
    assert len(intervals) == 1
    assert intervals["duration_ms"].iloc[0] == pytest.approx(2000.0)
    assert intervals["object_id"].isna().all()


def test_tracking_gap_is_not_charged_to_the_state_before_it():
    # 10 s resting at 10 fps, a 20 s gap, then 1 s active.
    frames = list(range(0, 100)) + list(range(300, 310))
    states = ["rest"] * 100 + ["active"] * 10
    zones = ["z"] * 100 + [""] * 10
    t = _rows(frames, [0] * 100 + [1] * 10, states=states, zones=zones)
    intervals = compute_intervals(t, object_id=None, gap_periods=5)
    totals = intervals.groupby("state")["duration_ms"].sum()
    assert totals["rest"] == pytest.approx(10_000.0)
    assert totals["active"] == pytest.approx(1_000.0)
    dwell = compute_zone_dwell(t, object_id=None, gap_periods=5).set_index("zone")
    assert dwell.loc["z", "total_ms"] == pytest.approx(10_000.0)
    # And neither side of the gap is a transition.
    assert compute_state_transitions(intervals).empty
    assert compute_zone_transitions(t, object_id=None, gap_periods=5).empty


def test_gap_splits_a_run_of_one_state():
    frames = list(range(0, 10)) + list(range(100, 110))
    t = _rows(frames, [0] * 20)
    intervals = compute_intervals(t, gap_periods=5)
    assert intervals["duration_ms"].tolist() == [1000.0, 1000.0]
    # Without gap_periods every pause is bridged, as before.
    assert compute_intervals(t)["duration_ms"].tolist() == [11_000.0]


def test_short_drop_is_still_bridged():
    frames = [0, 1, 2, 4, 5]  # one frame lost
    t = _rows(frames, [0] * 5)
    assert compute_intervals(t, gap_periods=5)["duration_ms"].tolist() == [600.0]


# -- Session / MCP over a recording on disk ----------------------------------


def _reidentify(recording, cuts=(60, 90)):
    """Rewrite the tracking CSV as one animal the tracker re-identified.

    Frames at or after each cut get the next track id, and every track counts
    its own distance from zero, as TrackingDataLogger does.
    """
    csv = next(recording.glob("*_tracking.csv"))
    lines = csv.read_text(encoding="utf-8").splitlines(keepends=True)
    header = next(i for i, line in enumerate(lines) if line.startswith("frame,"))
    cols = lines[header].rstrip("\n").split(",")
    i_obj, i_dist, i_cum = (cols.index(c) for c in ("object_id", "distance_mm", "cumulative_mm"))
    running: dict[int, float] = {}
    for i in range(header + 1, len(lines)):
        if not lines[i].strip() or lines[i].startswith("#"):
            continue
        cells = lines[i].rstrip("\n").split(",")
        oid = sum(int(cells[0]) >= cut for cut in cuts)
        step = 2.0 if oid in running else 0.0
        running[oid] = running.get(oid, 0.0) + step
        cells[i_obj], cells[i_dist], cells[i_cum] = str(oid), f"{step:.2f}", f"{running[oid]:.2f}"
        lines[i] = ",".join(cells) + "\n"
    csv.write_text("".join(lines), encoding="utf-8")
    return recording


@pytest.fixture
def reidentified(tmp_path):
    return _reidentify(write_synthetic_recording(tmp_path / "rec", RecordingSpec()))


def test_session_trajectory_with_none_covers_the_whole_run(reidentified):
    s = Session.load(reidentified)
    assert len(s.trajectory(object_id=None)) == 120
    assert len(s.trajectory(object_id=0)) < 120


def test_mcp_tools_default_to_the_whole_animal(reidentified):
    pytest.importorskip("mcp")
    from glider.mcp import analysis

    path = str(reidentified)
    kin = analysis.kinematics(path)
    s = Session.load(reidentified)
    flow = s.tracking.dropna(subset=["flow_elapsed_ms"])
    pre_flow = s.tracking[s.tracking["flow_elapsed_ms"].isna()]
    # Three fragments, each counted from its own start: every step between
    # consecutive flow rows but the two between fragments, plus track 0's
    # pre-flow run and its step into the flow (cumulative_mm is absolute).
    expected = 2.0 * (len(flow) - 1 - 2) + 2.0 * (len(pre_flow) - 1) + 2.0
    assert kin["total_distance"] == pytest.approx(expected)
    assert analysis.kinematics(path, object_id=0)["total_distance"] < kin["total_distance"]

    positions = analysis.trajectory(path, kind="positions")
    assert positions["total_rows"] == 120

    summary = analysis.session_summary(path)
    assert summary["object_ids"] == [0, 1, 2]
    assert summary["state_time_per_track"] is None
    assert {r["object_id"] for r in summary["state_time"]} == {None}
    etho = analysis.ethogram(path)
    total_s = sum(t["total_ms"] for t in etho["state_totals"]) / 1000
    assert total_s == pytest.approx(sum(r["seconds"] for r in summary["state_time"]))
    assert total_s == pytest.approx(4.0, abs=0.05)


def test_mcp_plot_defaults_to_the_whole_animal(reidentified, tmp_path):
    pytest.importorskip("mcp")
    from glider.mcp import analysis

    for kind in ("ethogram", "trajectory", "velocity"):
        out = analysis.plot(str(reidentified), kind, str(tmp_path / f"{kind}.png"))
        assert out.exists()


def test_mcp_two_animals_needs_an_object_id(recording_factory):
    pytest.importorskip("mcp")
    from glider.mcp import analysis

    path = str(recording_factory(RecordingSpec(n_objects=2)))
    with pytest.raises(ValueError, match="pass object_id"):
        analysis.kinematics(path)
    assert analysis.kinematics(path, object_id=1)["max_speed"] > 0
    summary = analysis.session_summary(path)
    assert "pass object_id" in summary["state_time_per_track"]
    assert {r["object_id"] for r in summary["state_time"]} == {0, 1}


def test_mcp_find_recordings_refuses_a_drive_root(tmp_path):
    pytest.importorskip("mcp")
    from glider.mcp import analysis

    with pytest.raises(ValueError, match="whole drive"):
        analysis.find_recordings(tmp_path.anchor)


def test_join_keeps_single_track_distance_unchanged():
    from glider.analysis.kinematics import _join_track_distances

    cum = np.array([5.0, 6.0, 7.0])
    assert _join_track_distances(np.array([0, 0, 0]), cum).tolist() == [5.0, 6.0, 7.0]
