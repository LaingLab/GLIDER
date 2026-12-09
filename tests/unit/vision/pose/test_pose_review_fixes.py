"""Batch pose review fixes (LL-112, LL-95)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from glider.vision.pose import batch, pups
from glider.vision.pose.body_size import gate_body_size
from glider.vision.pose.core import PoseData, _mask_unplaced, _note_shortfall
from glider.vision.pose.dlc import from_dlc_csv, meta_path, to_dlc_csv

NAMES = ["a", "b"]


def _pose(n_frames: int = 3, metadata: dict | None = None) -> PoseData:
    return PoseData(
        xy=np.full((n_frames, len(NAMES), 2), 5.0),
        confidence=np.ones((n_frames, len(NAMES))),
        keypoint_names=NAMES,
        metadata=dict(metadata or {}),
    )


@pytest.fixture(autouse=True)
def stub_device(monkeypatch):
    import glider.vision.pose.device as device_mod

    monkeypatch.setattr(device_mod, "resolve_device", lambda d, require_gpu=False: "cpu")


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


# --- resume after a retrain -------------------------------------------------------


def test_resume_says_when_the_output_came_from_a_different_model(tmp_path):
    video = _touch(tmp_path / "v.mp4")
    first = _touch(tmp_path / "train6" / "weights" / "best.pt")
    second = tmp_path / "train7" / "weights" / "best.pt"
    second.parent.mkdir(parents=True)
    second.write_bytes(b"retrained, bigger")
    batch.run_batch([video], first, NAMES, infer=lambda **k: _pose(), min_body_fraction=None)

    events = []
    result = batch.run_batch(
        [video], second, NAMES, infer=lambda **k: _pose(), on_event=events.append
    )

    assert result.skipped == [video.resolve()]
    (skipped,) = [e for e in events if e.kind == batch.EventKind.SKIPPED]
    assert "different model" in skipped.message and "train6" in skipped.message


def test_the_sidecar_names_the_model(tmp_path):
    video = _touch(tmp_path / "v.mp4")
    model = _touch(tmp_path / "best.pt")
    batch.run_batch([video], model, NAMES, infer=lambda **k: _pose(), min_body_fraction=None)
    meta = json.loads(meta_path(batch.dlc_output_path(video, model)).read_text())
    assert meta["model"]["path"] == str(model.resolve())


# --- atomic pose CSVs -------------------------------------------------------------


def test_a_failed_write_leaves_the_previous_csv_whole(tmp_path):
    path = tmp_path / "vDLC_best.csv"
    to_dlc_csv(_pose(200), path)
    before = path.read_bytes()

    with (
        patch("glider.core.fileio.os.replace", side_effect=OSError("disk full")),
        pytest.raises(OSError),
    ):
        to_dlc_csv(_pose(10), path)

    assert path.read_bytes() == before
    assert from_dlc_csv(path).n_frames == 200
    assert [p.name for p in tmp_path.iterdir() if p.suffix == ".tmp"] == []


def test_the_csv_bytes_are_what_pandas_writes(tmp_path):
    path = to_dlc_csv(_pose(), tmp_path / "x.csv")
    expected = tmp_path / "y.csv"
    from glider.vision.pose.dlc import _build_dataframe

    _build_dataframe(_pose()).to_csv(expected)
    assert path.read_bytes() == expected.read_bytes()


# --- body-size gate -----------------------------------------------------------------


def test_a_frame_with_only_the_head_placed_is_not_blanked():
    names = ["nose", "ear_l", "ear_r", "neck", "body", "hips", "tail"]
    n = 40
    xy = np.zeros((n, len(names), 2))
    xy[:, :, 0] = np.arange(len(names)) * 20.0 + 1  # 120 px long
    xy[:, :, 1] = 100.0
    head_only = slice(30, 40)
    xy[head_only, 3:] = np.nan  # body occluded: nose and ears only, 40 px apart
    pose = PoseData(xy=xy, confidence=np.ones((n, len(names))), keypoint_names=names)

    gated, report = gate_body_size(pose)

    assert report.frames_blanked == 0
    assert np.isfinite(gated.xy[head_only, :3]).all()


# --- pups -------------------------------------------------------------------------


def test_a_video_with_no_pups_is_saved_as_no_pups_not_failed(tmp_path):
    video = _touch(tmp_path / "control.mp4")
    with (
        patch.object(pups, "segment_video", return_value=([[], [], []], (64, 48))),
        patch("glider.vision.pose.core._video_fps", return_value=30.0),
        patch("glider.vision.pose.device.resolve_device", return_value="cpu"),
    ):
        out = pups.track_video_pups(
            tmp_path / "pups.pt", video, litter_size=4, load_model=lambda p: object()
        )
    saved = pups.load_pups(out)
    assert saved.n_pups == 4 and saved.n_frames == 3
    assert np.isnan(saved.xy).all()


# --- glob characters in a video name ------------------------------------------------


def test_a_stem_with_glob_characters_finds_its_own_pose(tmp_path):
    video = _touch(tmp_path / "m[1].mp4")
    own = _touch(tmp_path / "m[1]DLC_best.csv")
    _touch(tmp_path / "m1DLC_best.csv")  # another video's
    assert batch.find_pose_csv(video) == own


# --- "Fail if no GPU" with a CPU-only model -------------------------------------------


def test_require_gpu_is_refused_for_a_model_that_runs_on_the_cpu(tmp_path):
    video = _touch(tmp_path / "v.mp4")
    spec = SimpleNamespace(kind="dlc")
    with (
        patch("glider.vision.pose.spec.identify_pose_model", return_value=spec),
        pytest.raises(RuntimeError, match="CPU"),
    ):
        batch.run_batch(
            [video], tmp_path / "dlc", NAMES, infer=lambda **k: _pose(), require_gpu=True
        )


# --- short decodes ------------------------------------------------------------------


def test_a_video_that_stops_decoding_early_is_reported(tmp_path):
    meta: dict = {}
    _note_shortfall(meta, 135, 300, tmp_path / "v.mp4")
    assert meta["decode_warning"] == "decoding stopped at frame 135 of 300"
    ok: dict = {}
    _note_shortfall(ok, 299, 300, tmp_path / "v.mp4")
    assert ok == {}


def test_the_batch_reports_a_short_decode(tmp_path):
    video = _touch(tmp_path / "v.mp4")
    events = []
    batch.run_batch(
        [video],
        tmp_path / "best.pt",
        NAMES,
        infer=lambda **k: _pose(metadata={"decode_warning": "decoding stopped at frame 3 of 9"}),
        on_event=events.append,
        min_body_fraction=None,
    )
    (wrote,) = [e for e in events if e.kind == batch.EventKind.WROTE]
    assert "decoding stopped" in wrote.message


# --- YOLO keypoints the model did not place -------------------------------------------


def test_unplaced_yolo_keypoints_are_nan_not_zero():
    xy = np.array([[10.0, 20.0], [0.0, 0.0], [30.0, 40.0]])
    cf = np.array([0.9, 0.4, 0.1])
    out = _mask_unplaced(xy, cf, conf=0.25)
    assert np.isfinite(out[0]).all()
    assert np.isnan(out[1]).all()  # Ultralytics' (0, 0) placeholder
    assert np.isnan(out[2]).all()  # below the threshold


# --- classic SLEAP on grayscale video ---------------------------------------------------


def test_a_one_channel_graph_is_fed_grayscale(tmp_path):
    from glider.vision.pose.backend import OnnxPoseBackend
    from glider.vision.pose.spec import PoseModelSpec

    spec = PoseModelSpec(
        kind="sleap",
        model_path=tmp_path / "model.onnx",
        root=tmp_path,
        keypoint_names=["a"],
        input_layout="NHWC",
        color_mode="rgb",  # what training_config.json said
    )
    session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="x", shape=[1, 64, 64, 1])])
    assert OnnxPoseBackend(session, spec).spec.color_mode == "gray"


def test_multi_animal_slots_are_staged_then_renamed(tmp_path):
    # Nothing named like a slot exists until every slot is fully written.
    from glider.vision.pose.tracks import PoseTracks

    tracks = PoseTracks(tracks={0: _pose(), 1: _pose()}, fps=30.0)
    seen = []
    real_replace = os.replace

    def spy(src, dst):
        seen.append(sorted(p.name for p in Path(dst).parent.glob("animal*.csv")))
        real_replace(src, dst)

    with patch("glider.vision.pose.batch.os.replace", side_effect=spy):
        batch._process_multi(
            video=_touch(tmp_path / "v.mp4"),
            model_path=tmp_path / "best.pt",
            names=NAMES,
            primary=tmp_path / "vDLC_best.csv",
            infer_tracks=lambda **k: tracks,
            conf=0.25,
            device=None,
            require_gpu=False,
            progress_cb=None,
            cancel_cb=None,
            arena=None,
            gate=None,
            filtering=None,
            zones=None,
            zone_keypoint="a",
            n_animals=2,
            max_travel_px_per_frame=40.0,
            min_fragment_frames=5,
            identity_min_separation_px=60.0,
        )
    assert seen[0] == []  # the first rename happens with both slots already staged
