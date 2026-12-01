"""export_actions: deriving the four-row DLC CSV from per-animal files.

Qt-free -- these exercise the same walk-over-videos idiom as
``arena_actions.regate_videos`` (see ``test_window_arena.py``), just with no
window or qtbot needed.
"""

from __future__ import annotations

import numpy as np

from glider.gui.pose_batch.export_actions import export_sessions, export_target, exportable
from glider.vision.pose.core import PoseData
from glider.vision.pose.dlc import from_dlc_csv, to_dlc_csv

NAMES = ["snout", "tail"]


def _pose(fill, n_frames=5, keypoints=NAMES, fps=30.0):
    return PoseData(
        xy=np.full((n_frames, len(keypoints), 2), float(fill)),
        confidence=np.full((n_frames, len(keypoints)), 0.9),
        keypoint_names=list(keypoints),
        fps=fps,
        source="yolo_test",
    )


def _video(tmp_path, name="session01.mp4"):
    path = tmp_path / name
    path.write_bytes(b"")
    return path


def _write_animals(video, poses, *, model="exp-7"):
    """Per-animal CSVs where ``find_pose_csvs`` looks for them."""
    animal_dir = video.parent / f"{video.stem}DLC_{model}_animals"
    for slot, pose in enumerate(poses):
        to_dlc_csv(pose, animal_dir / f"animal{slot}.csv")
    return animal_dir


def test_two_animals_export_a_four_row_file_matching_the_per_animal_coords(tmp_path):
    video = _video(tmp_path)
    poses = [_pose(1), _pose(2)]
    animal_dir = _write_animals(video, poses)

    exported, skipped = export_sessions([video], on_log=lambda m: None)

    assert (exported, skipped) == (1, 0)
    target = export_target([animal_dir / "animal0.csv"])
    assert target.name == "session01DLC_exp-7_all_animals.csv"
    assert target.exists()

    for slot, pose in enumerate(poses):
        back = from_dlc_csv(target, individual=slot)
        assert np.allclose(back.xy, pose.xy)
        assert back.keypoint_names == pose.keypoint_names


def test_the_export_does_not_make_the_session_look_single_animal(tmp_path):
    """Regression (LL-104): the export reclaimed the primary pose CSV's name,
    so ``find_pose_csv`` -- which returns ``None`` for a multi-animal session
    -- handed back the four-row file instead, and Annotate treated the video
    as single-animal (and refused the whole folder on reading it)."""
    from glider.vision.pose.batch import find_pose_csv, find_pose_csvs

    video = _video(tmp_path)
    _write_animals(video, [_pose(1), _pose(2)])
    assert find_pose_csv(video) is None  # guard: multi-animal before the export

    export_sessions([video], on_log=lambda m: None)

    assert find_pose_csv(video) is None
    assert len(find_pose_csvs(video)) == 2


def test_the_cohort_collector_does_not_pool_the_export(tmp_path):
    """The other discovery path: the four-row file is no one animal's pose."""
    from glider.gui.behavior.window import _unique_pose_csvs

    video = _video(tmp_path)
    _write_animals(video, [_pose(1), _pose(2)])

    export_sessions([video], on_log=lambda m: None)

    assert _unique_pose_csvs(tmp_path) == []


def test_export_logs_what_it_wrote(tmp_path):
    video = _video(tmp_path)
    _write_animals(video, [_pose(1), _pose(2)])

    logged = []
    export_sessions([video], on_log=logged.append)

    assert len(logged) == 1
    assert video.name in logged[0]
    assert "wrote" in logged[0]


def test_a_single_animal_session_reports_nothing_to_export(tmp_path):
    video = _video(tmp_path)
    # An untracked video: no _animals directory, nothing to combine.
    video.parent.mkdir(parents=True, exist_ok=True)

    logged = []
    exported, skipped = export_sessions([video], on_log=logged.append)

    assert (exported, skipped) == (0, 1)
    assert "nothing to export" in logged[0]
    assert not list(video.parent.glob("*DLC_*.csv"))


def test_exportable_excludes_single_animal_sessions(tmp_path):
    multi = _video(tmp_path, "multi.mp4")
    _write_animals(multi, [_pose(1), _pose(2)])
    untracked = _video(tmp_path, "untracked.mp4")

    assert exportable([multi, untracked]) == [multi]


def test_disagreeing_per_animal_files_are_reported_not_raised(tmp_path):
    """Different frame counts -- PoseTracks refuses; this must surface that
    in English, not as a bare traceback, and must not write a bad file."""
    video = _video(tmp_path)
    animal_dir = _write_animals(video, [_pose(1, n_frames=5), _pose(2, n_frames=7)])

    logged = []
    exported, skipped = export_sessions([video], on_log=logged.append)

    assert (exported, skipped) == (0, 1)
    assert video.name in logged[0]
    assert "n_frames" in logged[0]  # PoseTracks' own message, carried through
    target = export_target([animal_dir / "animal0.csv"])
    assert not target.exists()


def test_one_bad_session_does_not_end_the_pass(tmp_path):
    """The whole point of a batch walk is that it finishes."""
    good = _video(tmp_path, "good.mp4")
    _write_animals(good, [_pose(1), _pose(2)])
    bad = _video(tmp_path, "bad.mp4")
    _write_animals(bad, [_pose(1, n_frames=5), _pose(2, n_frames=7)])

    exported, skipped = export_sessions([bad, good], on_log=lambda m: None)

    assert (exported, skipped) == (1, 1)


def test_progress_is_reported_per_video(tmp_path):
    good = _video(tmp_path, "good.mp4")
    _write_animals(good, [_pose(1), _pose(2)])
    untracked = _video(tmp_path, "untracked.mp4")

    seen = []
    export_sessions([good, untracked], on_progress=lambda i, n: seen.append((i, n)))

    assert seen == [(1, 2), (2, 2)]
