"""Objects tracked beside the animal: a detection model's boxes, kept and found.

A shock grid tracked with a detection model after the mouse's pose model was
the newest CSV beside the video, so newest-wins handed every reader the grid
as the animal's pose. These cover the boxes being written, a point track
never outranking keypoints, and the object tracks being found on their own.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pytest

from glider.vision.pose import batch
from glider.vision.pose.core import BOXES_METADATA_KEY, PoseData
from glider.vision.pose.dlc import to_dlc_csv

from .conftest import FakeTensor


class _Boxes:
    """Detections as ``(cx, cy, w, h, conf)``, with the corners YOLO also gives."""

    def __init__(self, rows):
        rows = np.asarray(rows, dtype=float).reshape(-1, 5)
        self.xywh = FakeTensor(rows[:, :4])
        cx, cy, w, h = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
        self.xyxy = FakeTensor(np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1))
        self.conf = FakeTensor(rows[:, 4])
        self.id = None


class _Detection:
    def __init__(self, rows):
        self.keypoints = None
        self.masks = None
        self.boxes = _Boxes(rows)


def _yolo(task, frames):
    class _FakeYOLO:
        def __init__(self, path):
            self.task = task

        def to(self, device):
            return self

        def predict(self, **kwargs):
            yield from frames

    return _FakeYOLO


def _grid_frames(n=10, *, missing=()):
    return [_Detection([] if i in missing else [(200 + i, 300, 120, 40, 0.9)]) for i in range(n)]


def _video(tmp_path) -> Path:
    path = tmp_path / "v.mp4"
    path.write_bytes(b"")
    return path


# --------------------------------------------------------------------------
# the boxes, written beside the CSV
# --------------------------------------------------------------------------


def test_a_detection_run_writes_its_boxes_beside_the_csv(stub_ultralytics, tmp_path):
    stub_ultralytics.YOLO = _yolo("detect", _grid_frames(missing={4}))
    video = _video(tmp_path).resolve()
    model = tmp_path / "grid_bbox_train19.pt"
    result = batch.run_batch([video], model, [], model_task="detect")
    assert result.completed == [video]

    npz = batch.boxes_output_path(video, model)
    assert npz.name == "vDLC_grid_bbox_train19_boxes.npz"
    assert npz == batch.boxes_for_csv(batch.dlc_output_path(video, model))
    with np.load(npz) as data:
        boxes = data["xyxy"]
    assert boxes.shape == (10, 4)
    assert np.allclose(boxes[2], (142, 280, 262, 320))
    assert np.isnan(boxes[4]).all()
    # The array went to the .npz, not into the sidecar's JSON.
    sidecar = json.loads(batch.dlc_output_path(video, model).with_suffix(".meta.json").read_text())
    assert BOXES_METADATA_KEY not in sidecar


def test_a_pose_run_leaves_no_boxes(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "glider.vision.pose.device.resolve_device", lambda d, require_gpu=False: "cpu"
    )
    video = _video(tmp_path).resolve()
    model = tmp_path / "exp.pt"
    # A file a point model once left under this name must not outlive it.
    stale = batch.boxes_output_path(video, model)
    np.savez_compressed(stale, xyxy=np.zeros((3, 4)))

    def infer(**kwargs):
        return PoseData(np.zeros((3, 2, 2)), np.ones((3, 2)), ["a", "b"])

    batch.run_batch([video], model, ["a", "b"], infer=infer, overwrite=True)
    assert not stale.exists()


# --------------------------------------------------------------------------
# which CSV is the animal
# --------------------------------------------------------------------------


def _csv(path: Path, *, point: bool, age_s: float = 0.0) -> Path:
    names = ["centroid"] if point else ["nose", "tail_base"]
    pose = PoseData(
        np.zeros((5, len(names), 2)),
        np.ones((5, len(names))),
        names,
        metadata={"tracked_point": {"task": "detect", "from": "box centre"}} if point else {},
    )
    to_dlc_csv(pose, path)
    stamp = time.time() - age_s
    os.utime(path, (stamp, stamp))
    return path


def test_a_newer_point_track_does_not_take_the_animals_place(tmp_path):
    mouse = _csv(tmp_path / "vDLC_train-2-7.csv", point=False, age_s=100)
    _csv(tmp_path / "vDLC_grid_bbox_train19.csv", point=True)
    assert batch.find_pose_csv(tmp_path / "v.mp4") == mouse


def test_newest_still_wins_among_keypoint_tracks(tmp_path):
    _csv(tmp_path / "vDLC_train-20.csv", point=False, age_s=200)
    newer = _csv(tmp_path / "vDLC_train-2-7.csv", point=False, age_s=100)
    _csv(tmp_path / "vDLC_grid_bbox_train19.csv", point=True)
    assert batch.find_pose_csv(tmp_path / "v.mp4") == newer


def test_an_animal_tracked_only_as_a_point_is_still_found(tmp_path):
    seg = _csv(tmp_path / "vDLC_mouse-seg.csv", point=True)
    assert batch.find_pose_csv(tmp_path / "v.mp4") == seg


def test_is_point_track_reads_the_sidecar(tmp_path):
    assert batch.is_point_track(_csv(tmp_path / "vDLC_grid.csv", point=True))
    assert not batch.is_point_track(_csv(tmp_path / "vDLC_mouse.csv", point=False))
    bare = tmp_path / "vDLC_old.csv"
    bare.write_text("x")
    assert not batch.is_point_track(bare)  # no sidecar: keypoints, as ever


# --------------------------------------------------------------------------
# finding the objects
# --------------------------------------------------------------------------


def test_object_tracks_are_the_point_tracks_but_the_animals(tmp_path):
    _csv(tmp_path / "vDLC_train-2-7.csv", point=False)
    grid = _csv(tmp_path / "vDLC_grid.csv", point=True, age_s=50)
    lever = _csv(tmp_path / "vDLC_lever.csv", point=True)
    _csv(tmp_path / "vDLC_grid_raw.csv", point=True)  # the companion, never data
    _csv(tmp_path / "otherDLC_grid.csv", point=True)  # another video's
    assert batch.find_object_tracks(tmp_path / "v.mp4") == [grid, lever]
    assert batch.find_object_tracks(tmp_path / "v.mp4", exclude=grid) == [lever]


def test_no_folder_no_objects(tmp_path):
    assert batch.find_object_tracks(tmp_path / "gone" / "v.mp4") == []


@pytest.mark.parametrize("boxes", [None, np.zeros((2, 4))])
def test_write_boxes_is_best_effort(tmp_path, boxes):
    target = tmp_path / "missing_dir" / "x_boxes.npz"
    batch._write_boxes(target, boxes)  # an unwritable place warns, never raises
    assert not target.exists()
