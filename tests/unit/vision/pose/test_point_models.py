"""Segmentation and detection models as the main tracker (LL-113).

A YOLO segmentation model read exactly like a pose model whose keypoint count
could not be read, and a batch run with made-up bodypart names finished
"successfully" with a CSV of nothing but NaN. These cover the task being
recorded, the one point (mask centroid or box centre) being tracked, and the
batch and arena gate accepting one-point output.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from glider.vision.pose import batch, core
from glider.vision.pose.core import PoseData, as_point_result, infer_video
from glider.vision.pose.spec import (
    CENTROID,
    PoseModelError,
    PoseModelMeta,
    point_keypoint_names,
    read_pose_model_meta,
    unsupported_task_reason,
)

from .conftest import FakeTensor


class FakeBoxes:
    """Detections as ``(cx, cy, w, h, conf[, track id])``."""

    def __init__(self, rows, ids=None):
        rows = np.asarray(rows, dtype=float).reshape(-1, 5)
        self.xywh = FakeTensor(rows[:, :4])
        self.conf = FakeTensor(rows[:, 4])
        self.id = None if ids is None else FakeTensor(np.asarray(ids, dtype=float))


class FakeMasks:
    def __init__(self, outlines):
        self.xy = [np.asarray(o, dtype=float).reshape(-1, 2) for o in outlines]


class FakeSegResult:
    """One frame of a segmentation (or, with ``outlines=None``, detection) model.

    ``keypoints`` is None, as it is on every real segmentation result: that is
    what the frame loop used to read, and why every row came out NaN.
    """

    def __init__(self, rows, outlines=None, ids=None):
        self.keypoints = None
        self.boxes = FakeBoxes(rows, ids)
        self.masks = None if outlines is None else FakeMasks(outlines)


def _square(x0, y0, side):
    return [(x0, y0), (x0 + side, y0), (x0 + side, y0 + side), (x0, y0 + side)]


# --------------------------------------------------------------------------
# the task, read from the checkpoint
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("yaml", "task", "n_keypoints"),
    [
        ("yolo11n-seg.yaml", "segment", 0),
        ("yolo11n.yaml", "detect", 0),
        ("yolo11n-pose.yaml", "pose", 17),
    ],
)
def test_the_task_is_read_off_a_real_checkpoint(tmp_path, yaml, task, n_keypoints):
    ultralytics = pytest.importorskip("ultralytics")
    path = tmp_path / "best.pt"
    ultralytics.YOLO(yaml).save(str(path))  # untrained, built from its yaml: no download

    meta = read_pose_model_meta(path)

    assert meta.task == task
    assert meta.n_keypoints == n_keypoints
    assert meta.tracks_centroid is (task != "pose")


def test_a_checkpoint_with_a_keypoint_head_and_no_task_is_pose(tmp_path, monkeypatch):
    pt = tmp_path / "best.pt"
    pt.write_bytes(b"stub")
    monkeypatch.setattr("glider.vision.pose.spec._read_yolo_header", lambda p: (7, None))
    assert read_pose_model_meta(pt).task == "pose"


def test_dlc_and_sleap_models_are_pose():
    assert PoseModelMeta(kind="dlc", n_keypoints=3).task == "pose"
    assert PoseModelMeta(kind="sleap", n_keypoints=3).tracks_centroid is False


@pytest.mark.parametrize("task", ["pose", "segment", "detect", None])
def test_supported_tasks_are_not_refused(task):
    assert unsupported_task_reason("m.pt", task) is None


@pytest.mark.parametrize(("task", "word"), [("classify", "classification"), ("obb", "OBB")])
def test_other_tasks_are_refused_by_name(task, word):
    reason = unsupported_task_reason("m.pt", task)
    assert word in reason
    assert "pose, segmentation or detection" in reason


def test_point_names_default_to_centroid_and_refuse_a_skeleton():
    assert point_keypoint_names([], "m.pt", "segment") == [CENTROID]
    assert point_keypoint_names(["body"], "m.pt", "segment") == ["body"]
    with pytest.raises(PoseModelError, match="one point"):
        point_keypoint_names(["nose", "tail"], "m.pt", "segment")


# --------------------------------------------------------------------------
# one point per detection
# --------------------------------------------------------------------------


def test_the_point_is_the_mask_centroid_not_the_box_centre():
    # The mask fills only the box's left half, so the two must differ.
    result = FakeSegResult([(200, 150, 200, 100, 0.9)], outlines=[_square(100, 100, 100)])
    point = as_point_result(result)
    assert np.allclose(point.keypoints.xy.cpu().numpy()[0, 0], (150, 150))
    assert np.allclose(point.keypoints.conf.cpu().numpy(), [[0.9]])


def test_an_empty_mask_falls_back_to_the_box_centre():
    result = FakeSegResult(
        [(200, 150, 200, 100, 0.9), (450, 350, 100, 100, 0.6)],
        outlines=[_square(100, 100, 100), np.zeros((0, 2))],
    )
    xy = as_point_result(result).keypoints.xy.cpu().numpy()
    assert np.allclose(xy[1, 0], (450, 350))


def test_a_detection_model_uses_the_box_centre():
    xy = as_point_result(FakeSegResult([(200, 150, 200, 100, 0.9)])).keypoints.xy
    assert np.allclose(xy.cpu().numpy()[0, 0], (200, 150))


def test_a_frame_with_no_detections_has_no_point():
    assert as_point_result(FakeSegResult(np.zeros((0, 5)))).keypoints is None


def test_a_real_ultralytics_mask_gives_its_pixel_centroid():
    torch = pytest.importorskip("torch")
    results = pytest.importorskip("ultralytics.engine.results")
    boxes = torch.tensor([[100.0, 100.0, 300.0, 200.0, 0.9, 0.0]])
    masks = torch.zeros((1, 480, 640))
    masks[0, 100:200, 100:150] = 1  # the left quarter of the box
    result = results.Results(
        np.zeros((480, 640, 3), np.uint8), path="f", names={0: "mouse"}, boxes=boxes, masks=masks
    )
    xy = as_point_result(result).keypoints.xy.cpu().numpy()[0, 0]
    assert np.allclose(xy, (124.5, 149.5), atol=1.0)


def test_extract_keypoints_reads_a_segmentation_result():
    from glider.analysis.behavior.classify.pose_extract import extract_keypoints

    result = FakeSegResult([(200, 150, 200, 100, 0.9)], outlines=[_square(100, 100, 100)])
    xy, conf = extract_keypoints(result, 0.25, 1)
    assert np.allclose(xy[0], (150, 150))
    assert conf[0] == pytest.approx(0.9)


# --------------------------------------------------------------------------
# infer_video / infer_video_tracks
# --------------------------------------------------------------------------


def _yolo(task, frames):
    class _FakeYOLO:
        def __init__(self, path):
            self.task = task

        def to(self, device):
            return self

        def predict(self, **kwargs):
            yield from frames

    return _FakeYOLO


def _moving_frames(n=30):
    return [
        FakeSegResult([(100 + i, 100, 40, 20, 0.8)], outlines=[_square(80 + i, 90, 20)])
        for i in range(n)
    ]


def _infer(tmp_path, names=(), **kwargs):
    return infer_video(
        tmp_path / "seg.pt",
        tmp_path / "video.mp4",
        list(names),
        progress=False,
        echo_device=False,
        **kwargs,
    )


def test_a_segmentation_model_tracks_its_centroid(stub_ultralytics, tmp_path):
    stub_ultralytics.YOLO = _yolo("segment", _moving_frames())
    pose = _infer(tmp_path, task="segment")
    assert pose.keypoint_names == [CENTROID]
    assert np.isfinite(pose.xy).all()
    assert np.allclose(pose.xy[5, 0], (95, 100))
    assert np.allclose(pose.confidence, 0.8)
    assert pose.metadata["tracked_point"]["task"] == "segment"
    # One point has no span, so the size pass is off rather than inert.
    assert "body_size" not in pose.metadata


def test_a_detection_model_tracks_its_box_centre(stub_ultralytics, tmp_path):
    frames = [FakeSegResult([(100 + i, 100, 40, 20, 0.7)]) for i in range(10)]
    stub_ultralytics.YOLO = _yolo("detect", frames)
    pose = _infer(tmp_path, names=[CENTROID])  # task read off the checkpoint
    assert np.allclose(pose.xy[3, 0], (103, 100))


def test_a_classifier_is_refused_by_infer_video(stub_ultralytics, tmp_path):
    stub_ultralytics.YOLO = _yolo("classify", [])
    with pytest.raises(PoseModelError, match="classification"):
        _infer(tmp_path, names=["a"])


def test_a_pose_model_still_needs_names(stub_ultralytics, tmp_path):
    stub_ultralytics.YOLO = _yolo("pose", [])
    with pytest.raises(PoseModelError, match="body-part names"):
        _infer(tmp_path)


def test_two_animals_from_a_segmentation_model(monkeypatch):
    class Spec:
        kind = "yolo"

    frames = [
        FakeSegResult(
            [(100, 100, 20, 20, 0.9), (400, 300, 20, 20, 0.8)],
            outlines=[_square(90, 90, 20), _square(390, 290, 20)],
            ids=[1, 2],
        )
        for _ in range(20)
    ]
    monkeypatch.setattr(core, "_track_stream", lambda *a, **k: iter(frames))
    monkeypatch.setattr("glider.vision.pose.spec.identify_pose_model", lambda p: Spec())
    monkeypatch.setattr(
        "glider.vision.pose.device.resolve_device", lambda d, require_gpu=False: "cpu"
    )
    monkeypatch.setattr("glider.vision.video_source.video_resolution", lambda p: (640, 480))

    tracks = core.infer_video_tracks(
        "seg.pt",
        "video.mp4",
        [],
        n_animals=2,
        fps=30.0,
        progress=False,
        echo_device=False,
        task="segment",
    )
    assert tracks.keypoint_names == [CENTROID]
    centres = sorted(tuple(tracks[s].xy[0, 0]) for s in tracks)
    assert np.allclose(centres, [(100, 100), (400, 300)])
    assert tracks[0].metadata["tracked_point"]["task"] == "segment"


# --------------------------------------------------------------------------
# run_batch
# --------------------------------------------------------------------------


@pytest.fixture
def stub_device(monkeypatch):
    import glider.vision.pose.device as device_mod

    monkeypatch.setattr(device_mod, "resolve_device", lambda d, require_gpu=False: "cpu")


def _video(tmp_path) -> Path:
    path = tmp_path / "v.mp4"
    path.write_bytes(b"")
    return path


def test_a_short_segmentation_run_writes_real_centroids(stub_ultralytics, tmp_path):
    """The bug end to end: no names in, a CSV of tracked centroids out."""
    from glider.vision.pose.dlc import from_dlc_csv

    stub_ultralytics.YOLO = _yolo("segment", _moving_frames())
    video = _video(tmp_path)
    result = batch.run_batch([video], tmp_path / "seg.pt", [], model_task="segment")

    assert result.completed == [video.resolve()]
    csv = batch.dlc_output_path(video.resolve(), tmp_path / "seg.pt")
    pose = from_dlc_csv(csv)
    assert pose.keypoint_names == [CENTROID]
    assert np.isfinite(pose.xy).all()
    sidecar = json.loads(csv.with_suffix(".meta.json").read_text())
    assert sidecar["tracked_point"]["task"] == "segment"


def test_run_batch_reads_the_task_when_no_names_are_given(stub_ultralytics, tmp_path, monkeypatch):
    stub_ultralytics.YOLO = _yolo("segment", _moving_frames(5))
    # run_batch imports it from spec at call time, so it is patched there.
    monkeypatch.setattr(
        "glider.vision.pose.spec.read_pose_model_meta",
        lambda p: PoseModelMeta(kind="yolo", n_keypoints=0, task="segment"),
    )
    result = batch.run_batch([_video(tmp_path)], tmp_path / "seg.pt", [])
    assert len(result.completed) == 1


def test_run_batch_still_refuses_a_pose_model_with_no_names(stub_device, tmp_path):
    with pytest.raises(ValueError, match="must not be empty"):
        batch.run_batch([_video(tmp_path)], tmp_path / "pose.pt", [], model_task="pose")


def test_run_batch_still_refuses_no_names_when_the_model_cannot_be_read(stub_device, tmp_path):
    with pytest.raises(ValueError, match="must not be empty"):
        batch.run_batch([_video(tmp_path)], tmp_path / "nope.pt", [])


def test_run_batch_refuses_a_classifier_before_any_video(stub_device, tmp_path):
    calls = []
    with pytest.raises(ValueError, match="classification"):
        batch.run_batch(
            [_video(tmp_path)],
            tmp_path / "cls.pt",
            [],
            model_task="classify",
            infer=lambda **k: calls.append(k),
        )
    assert calls == []


def _one_point(n=10) -> PoseData:
    return PoseData(
        xy=np.full((n, 1, 2), 50.0),
        confidence=np.full((n, 1), 0.9),
        keypoint_names=[CENTROID],
    )


def test_run_batch_hands_inference_the_task_and_scores_zones_from_the_centroid(
    stub_device, tmp_path, monkeypatch
):
    seen = {}

    def infer(**kwargs):
        seen.update(kwargs)
        return _one_point()

    scored = {}
    monkeypatch.setattr(
        batch,
        "_score_zones",
        lambda video, pose, zones, keypoint: scored.setdefault("kp", keypoint),
    )
    batch.run_batch([_video(tmp_path)], tmp_path / "seg.pt", [], model_task="segment", infer=infer)
    assert seen["task"] == "segment"
    assert seen["keypoint_names"] == [CENTROID]
    assert seen["min_body_fraction"] is None
    # The window's default is body_center, which a one-point model never has.
    assert scored["kp"] == CENTROID


def test_a_pose_run_calls_inference_exactly_as_before(stub_device, tmp_path):
    seen = {}

    def infer(**kwargs):
        seen.update(kwargs)
        return PoseData(
            xy=np.zeros((3, 2, 2)), confidence=np.ones((3, 2)), keypoint_names=["a", "b"]
        )

    batch.run_batch([_video(tmp_path)], tmp_path / "pose.pt", ["a", "b"], infer=infer)
    assert "task" not in seen
    assert seen["min_body_fraction"] == core.DEFAULT_MIN_BODY_FRACTION


def test_multi_animal_hands_tracking_the_task(stub_device, tmp_path):
    from glider.vision.pose.tracks import PoseTracks

    seen = {}

    def infer_tracks(**kwargs):
        seen.update(kwargs)
        return PoseTracks(tracks={0: _one_point(), 1: _one_point()}, fps=30.0)

    video = _video(tmp_path)
    result = batch.run_batch(
        [video],
        tmp_path / "seg.pt",
        [],
        model_task="segment",
        n_animals=2,
        infer_tracks=infer_tracks,
    )
    assert result.completed == [video.resolve()]
    assert seen["task"] == "segment"
    assert seen["keypoint_names"] == [CENTROID]
    out = batch.animals_dir(batch.dlc_output_path(video.resolve(), tmp_path / "seg.pt"))
    assert sorted(p.name for p in out.glob("animal*.csv")) == ["animal0.csv", "animal1.csv"]


# --------------------------------------------------------------------------
# the arena gate and the size gate on one point
# --------------------------------------------------------------------------


def _arena():
    from glider.vision.arena import ArenaCalibration

    return ArenaCalibration(
        corners=[(0, 0), (1, 0), (1, 1), (0, 1)], frame_size=(600, 600), width_cm=60, height_cm=60
    )


def _walk(n=60) -> PoseData:
    """One point walking slowly across a 60 cm arena (10 px = 1 cm)."""
    xy = np.zeros((n, 1, 2))
    xy[:, 0, 0] = 100 + np.arange(n) * 2.0  # 0.2 cm a frame: 6 cm/s at 30 fps
    xy[:, 0, 1] = 300
    return PoseData(
        xy=xy,
        confidence=np.full((n, 1), 0.9),
        keypoint_names=[CENTROID],
        metadata={"resolution": (600, 600)},
    )


def test_the_arena_gate_keeps_a_one_point_track_inside_the_arena():
    from glider.vision.arena_gate import ArenaGateSettings, gate_to_arena

    gated, report = gate_to_arena(_walk(), _arena(), settings=ArenaGateSettings())
    assert report.frames_blanked == 0
    assert report.keypoints_jumped == 0
    assert np.isfinite(gated.xy).all()


def test_the_arena_gate_still_blanks_a_one_point_teleport():
    from glider.vision.arena_gate import ArenaGateSettings, gate_to_arena

    pose = _walk()
    pose.xy[30, 0] = (550, 50)  # one frame across the arena: ~55 cm in 1/30 s
    gated, report = gate_to_arena(pose, _arena(), settings=ArenaGateSettings())
    assert report.keypoints_jumped == 1
    assert np.isnan(gated.xy[30]).all()
    assert np.isfinite(np.delete(gated.xy, 30, axis=0)).all()


def test_the_size_gate_never_blanks_a_one_point_track():
    # Why run_batch turns it off for these models: one point has no span.
    from glider.vision.pose.body_size import gate_body_size

    gated, report = gate_body_size(_walk())
    assert report.frames_blanked == 0
    assert report.reference_span_px is None
