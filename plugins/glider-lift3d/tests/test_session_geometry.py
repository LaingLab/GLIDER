"""LL-97: the saved surface grid, spine coordinates, sidecar format, and gaps."""

from __future__ import annotations

import json

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from test_arch_and_review import TEN, _session, bump_depth, mouse_10kp  # noqa: E402
from test_lift3d import EXP16_KEYPOINTS, dark_segment, frame_with_mouse, make_lift  # noqa: E402

from glider_lift3d import Lift3D, Lift3DConfig  # noqa: E402
from glider_lift3d.session import (  # noqa: E402
    FORMAT_VERSION,
    GRID,
    SidecarPaths,
    compute_session,
    downsample,
    load_session,
    to_grid_coords,
)
from glider_lift3d.surface import CROP_PX  # noqa: E402


def test_the_grid_covers_the_whole_crop():
    """Truncating 320 px to 48 blocks of 6 dropped the last 32 px: a mouse in
    the bottom-right of the crop was missing from the saved surface."""
    height = np.full((CROP_PX, CROP_PX), np.nan, np.float32)
    height[-20:, -20:] = 2.0

    out = downsample(height)

    assert out.shape == (GRID, GRID)
    assert out[-1, -1] == pytest.approx(2.0)


def test_spine_points_land_on_the_cell_they_lie_in():
    """Cell i is centered on index i for the profile sampler; the crop's center
    pixel must map to the middle of the grid, not half a cell beside it."""
    edges = np.round(np.linspace(0, CROP_PX, GRID + 1)).astype(int)
    for cell in (0, 10, GRID - 1):
        center_px = (edges[cell] + edges[cell + 1] - 1) / 2
        g = to_grid_coords(np.array([[center_px, center_px]]))[0]
        assert g == pytest.approx([cell, cell], abs=0.06)


def test_sidecars_record_their_format_and_producer(tmp_path):
    video, pose_csv = _session(tmp_path)
    cfg = Lift3DConfig(ppc=10.0)
    compute_session(
        video, pose_csv, cfg, lift=Lift3D(TEN, cfg, segment=dark_segment, depth=bump_depth)
    )
    meta = load_session(pose_csv).meta
    assert meta["format"] == FORMAT_VERSION
    assert meta["producer"]["plugin"] == "glider-lift3d"


def test_an_older_format_is_not_read_as_this_one(tmp_path):
    video, pose_csv = _session(tmp_path)
    cfg = Lift3DConfig(ppc=10.0)
    compute_session(
        video, pose_csv, cfg, lift=Lift3D(TEN, cfg, segment=dark_segment, depth=bump_depth)
    )
    meta_path = SidecarPaths.for_pose(pose_csv).meta
    meta = json.loads(meta_path.read_text())
    meta["format"] = 1
    meta_path.write_text(json.dumps(meta))

    assert load_session(pose_csv) is None
    assert meta_path.exists()  # left for a recompute to replace, not deleted


def test_a_long_run_without_keypoints_resets_the_motion_history():
    lift = make_lift()
    resets = []
    lift.reset = lambda: resets.append(True)
    xy = mouse_10kp()[: len(EXP16_KEYPOINTS)]
    frame = frame_with_mouse(xy)
    missing = np.full_like(xy, np.nan)

    lift.process(frame, xy, frame_idx=0)
    for i in range(1, 100):  # over three seconds at 30 fps with no mouse
        assert lift.process(frame, missing, frame_idx=i) is None
    lift.process(frame, xy, frame_idx=100)

    assert resets, "the lift continued from motion history three seconds old"


def test_the_odd_dropped_frame_still_does_not_reset():
    lift = make_lift()
    resets = []
    lift.reset = lambda: resets.append(True)
    xy = mouse_10kp()[: len(EXP16_KEYPOINTS)]
    frame = frame_with_mouse(xy)

    lift.process(frame, xy, frame_idx=0)
    lift.process(frame, np.full_like(xy, np.nan), frame_idx=1)
    lift.process(frame, xy, frame_idx=3)

    assert not resets
