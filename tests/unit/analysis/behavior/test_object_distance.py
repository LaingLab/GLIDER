"""Distance from a body point to an object a detection model tracked."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from glider.analysis.behavior.object_distance import (
    ObjectDistanceMetrics,
    distance_to_box,
    distance_to_point,
    nearest_on_box,
    object_distance_frame,
    object_distances,
)
from glider.analysis.behavior.session_view import ObjectTrack, SessionView

NAMES = ["nose", "body_center", "tail_base"]
BOX = (100.0, 100.0, 200.0, 150.0)  # x1, y1, x2, y2


def _view(nose_x, *, px_per_mm=None, boxes=True) -> SessionView:
    """The nose walks along y = 125 at *nose_x*; a grid box sits still at BOX."""
    n = len(nose_x)
    xy = np.zeros((n, len(NAMES), 2))
    xy[:, 0, 0] = nose_x
    xy[:, 0, 1] = 125.0
    xy[:, 1:, :] = (400.0, 400.0)
    center = np.tile([150.0, 125.0], (n, 1))
    grid = ObjectTrack(
        name="grid",
        path=Path("vDLC_grid.csv"),
        xy=center,
        boxes=np.tile(BOX, (n, 1)) if boxes else None,
    )
    return SessionView(
        labels=[""] * n,
        frames=np.arange(n),
        fps=10.0,
        xy=xy,
        keypoint_names=NAMES,
        px_per_mm=px_per_mm,
        objects=[grid],
    )


def test_nearest_on_box_clamps_outside_and_keeps_inside():
    points = np.array([[50.0, 125.0], [150.0, 125.0], [250.0, 200.0]])
    boxes = np.tile(BOX, (3, 1))
    assert nearest_on_box(points, boxes).tolist() == [[100, 125], [150, 125], [200, 150]]


def test_edge_distance_is_zero_inside_and_euclidean_outside():
    points = np.array([[50.0, 125.0], [150.0, 125.0], [203.0, 154.0]])
    d = distance_to_box(points, np.tile(BOX, (3, 1)))
    assert d.tolist() == pytest.approx([50.0, 0.0, 5.0])


def test_corners_in_any_order_are_the_same_box():
    flipped = np.array([[200.0, 150.0, 100.0, 100.0]])
    assert distance_to_box(np.array([[50.0, 125.0]]), flipped)[0] == pytest.approx(50.0)


def test_missing_is_nan_not_zero():
    points = np.array([[np.nan, np.nan]])
    assert np.isnan(distance_to_box(points, np.array([BOX]))).all()
    assert np.isnan(distance_to_point(points, np.array([[1.0, 1.0]]))).all()


def test_object_distances_in_cm_with_a_scale():
    view = _view([50.0, 150.0], px_per_mm=2.0)
    d = object_distances(view, view.objects[0], "nose")
    # 50 px from the edge at 2 px/mm is 25 mm.
    assert d["edge"].tolist() == pytest.approx([2.5, 0.0])
    assert d["center"].tolist() == pytest.approx([5.0, 0.0])
    assert d["inside"].tolist() == [False, True]


def test_without_boxes_there_is_only_the_center():
    view = _view([50.0, 150.0], boxes=False)
    d = object_distances(view, view.objects[0], "nose")
    assert set(d) == {"center"}


def test_range_metrics_name_the_point_and_the_unit():
    view = _view([50.0, 150.0, 150.0, 250.0])
    provider = ObjectDistanceMetrics(lambda v: "nose")
    values = provider.values(view, 1, 3)  # frames 1..3 inclusive
    assert values["obj_grid_edge_mean_px"] == pytest.approx(50.0 / 3)
    assert values["obj_grid_edge_min_px"] == 0.0
    assert values["obj_grid_center_mean_px"] == pytest.approx((0 + 0 + 100) / 3)
    assert values["obj_grid_on_frac"] == pytest.approx(2 / 3)
    labels = {m.key: m.label for m in provider.metrics()}
    assert labels["obj_grid_edge_mean_px"] == "nose to grid edge (px)"


def test_range_metrics_follow_a_new_point():
    view = _view([50.0, 150.0])
    point = ["nose"]
    provider = ObjectDistanceMetrics(lambda v: point[0])
    provider.values(view, 0, 1)
    point[0] = "tail_base"
    values = provider.values(view, 0, 1)
    assert values["obj_grid_on_frac"] == 0.0
    assert {m.label for m in provider.metrics()} >= {"tail_base to grid edge (px)"}


def test_a_session_without_objects_gives_nothing():
    view = _view([50.0])
    view.objects = []
    assert ObjectDistanceMetrics(lambda v: "nose").values(view, 0, 0) == {}


def test_the_per_frame_table():
    frame = object_distance_frame(_view([50.0, 150.0], px_per_mm=2.0), "nose")
    assert list(frame.columns) == [
        "frame",
        "time_s",
        "grid_center_cm",
        "grid_edge_cm",
        "grid_inside",
    ]
    assert frame["time_s"].tolist() == pytest.approx([0.0, 0.1])
    assert frame["grid_edge_cm"].tolist() == pytest.approx([2.5, 0.0])
    assert frame["grid_inside"].tolist() == [False, True]
    assert frame.attrs["measured_from"] == "nose"
