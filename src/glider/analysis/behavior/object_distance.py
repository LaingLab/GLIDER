"""How far the animal is from an object a detection model tracked. Qt-free.

An object (:class:`~glider.analysis.behavior.session_view.ObjectTrack`) is a
point per frame -- the detection's box center -- and, where the batch kept it,
the box. Distance is measured from one body point of the animal (a keypoint,
several averaged, or the centroid: :func:`~glider.analysis.behavior.spatial.position_track`)
to either:

``center``
    the object's tracked point;
``edge``
    the nearest point of its box, 0 while the body point is inside the box.
    "Inside" is what ``on_frac`` counts: the animal standing on a shock grid.

Pixels, or centimeters where the session has a scale. Frames where either the
animal's point or the object is missing are NaN, never 0: an untracked frame is
not a frame spent touching the object.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from glider.analysis.epochs import Metric

__all__ = [
    "TARGETS",
    "ObjectDistanceMetrics",
    "distance_to_box",
    "distance_to_point",
    "nearest_on_box",
    "object_distance_frame",
    "object_distances",
]

#: What the distance is measured to: the object's point, or its box's nearest edge.
TARGETS = ("center", "edge")

_MM_PER_CM = 10.0


def distance_to_point(points: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Euclidean distance per frame between ``(n, 2)`` arrays; NaN where either is."""
    points, targets = np.asarray(points, float), np.asarray(targets, float)
    return np.hypot(*(points - targets).T)


def nearest_on_box(points: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """The point of each ``x1, y1, x2, y2`` box nearest each point, ``(n, 2)``.

    A point inside its box is its own nearest point. Corners may come in any
    order: the box is normalized first.
    """
    points, boxes = np.asarray(points, float), np.asarray(boxes, float)
    lo = np.minimum(boxes[:, :2], boxes[:, 2:])
    hi = np.maximum(boxes[:, :2], boxes[:, 2:])
    return np.clip(points, lo, hi)


def distance_to_box(points: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Distance from each point to its box's nearest edge; 0 inside, NaN if either is missing."""
    return distance_to_point(points, nearest_on_box(points, boxes))


def _scale(view) -> tuple[float, str]:
    """Pixels-to-unit factor and the unit's name: cm with a scale, px without."""
    px_per_mm = getattr(view, "px_per_mm", None)
    if px_per_mm:
        return 1.0 / (float(px_per_mm) * _MM_PER_CM), "cm"
    return 1.0, "px"


def _aligned(view, track, point) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """The animal's point, the object's point and its boxes, over the same frames."""
    from glider.analysis.behavior.spatial import position_track

    body = position_track(view, point)
    n = min(len(body), len(track.xy))
    boxes = None if track.boxes is None else track.boxes[:n]
    return body[:n], track.xy[:n], boxes


def object_distances(view, track, point) -> dict[str, np.ndarray]:
    """Per-frame distances from *point* of the animal to *track*, in the session's unit.

    ``center`` always; ``edge`` and ``inside`` (bool) only where the track has
    boxes. Every array is as long as the shorter of the two tracks.
    """
    body, center, boxes = _aligned(view, track, point)
    factor, _unit = _scale(view)
    out = {"center": distance_to_point(body, center) * factor}
    if boxes is not None:
        edge = distance_to_box(body, boxes)
        out["edge"] = edge * factor
        out["inside"] = np.isfinite(edge) & (edge == 0)
    return out


def object_distance_frame(view, point) -> pd.DataFrame:
    """Every frame's distance to every object, for a per-frame CSV.

    Columns: ``frame``, ``time_s`` (the session's own clock), then per object
    ``<name>_center_<unit>``, and where it has boxes ``<name>_edge_<unit>`` and
    ``<name>_inside``. Frames are the session's, like the ethogram's.
    """
    from glider.analysis.behavior.spatial import describe_point

    _factor, unit = _scale(view)
    columns: dict[str, Any] = {}
    n = 0
    for track in view.objects:
        d = object_distances(view, track, point)
        n = max(n, len(d["center"]))
        name = _column_name(track.name)
        columns[f"{name}_center_{unit}"] = d["center"]
        if "edge" in d:
            columns[f"{name}_edge_{unit}"] = d["edge"]
            columns[f"{name}_inside"] = d["inside"]
    frames = np.arange(n)
    frame = pd.DataFrame({"frame": frames, "time_s": view.ms_of_frames(frames) / 1000.0})
    for key, values in columns.items():
        padded = np.full(n, np.nan) if values.dtype != bool else np.zeros(n, dtype=bool)
        padded[: len(values)] = values
        frame[key] = padded
    frame.attrs["measured_from"] = describe_point(point)
    return frame


def _column_name(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name).strip("_") or "object"


def _mean(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else float("nan")


def _min(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(finite.min()) if finite.size else float("nan")


class ObjectDistanceMetrics:
    """Range measures to each tracked object, for the Epoch table and exports.

    A :class:`~glider.analysis.range_extensions.RangeMetricProvider`, built in
    rather than a plugin. ``point_for(view)`` names the body point to measure
    from -- the reviewer's choice, which can change -- so the window owns it
    and this only reads it.

    Keys are ``obj_<name>_<measure>_<unit>``: the unit is in the key because
    one cohort can mix scaled and unscaled sessions, and a column must not
    hold centimeters for one animal and pixels for the next.
    """

    name = "objects"

    def __init__(self, point_for):
        self._point_for = point_for
        self._seen: dict[str, Metric] = {}

    def metrics(self) -> list[Metric]:
        return list(self._seen.values())

    def values(self, view, start_frame: int, end_frame: int) -> dict[str, float]:
        objects = getattr(view, "objects", None)
        if not objects or getattr(view, "xy", None) is None:
            return {}
        from glider.analysis.behavior.spatial import SpatialError, describe_point

        point = self._point_for(view)
        _factor, unit = _scale(view)
        source = describe_point(point)
        out: dict[str, float] = {}
        for track in objects:
            try:
                d = object_distances(view, track, point)
            except SpatialError:
                continue
            window = slice(max(0, start_frame), end_frame + 1)
            name = _column_name(track.name)
            self._add(
                out,
                f"obj_{name}_center_mean_{unit}",
                d["center"][window],
                _mean,
                f"{source} to {track.name} center ({unit})",
            )
            if "edge" in d:
                self._add(
                    out,
                    f"obj_{name}_edge_mean_{unit}",
                    d["edge"][window],
                    _mean,
                    f"{source} to {track.name} edge ({unit})",
                )
                self._add(
                    out,
                    f"obj_{name}_edge_min_{unit}",
                    d["edge"][window],
                    _min,
                    f"{source} to {track.name} edge, closest ({unit})",
                )
                inside = d["inside"][window]
                seen = np.isfinite(d["edge"][window])
                out[f"obj_{name}_on_frac"] = (
                    float(inside[seen].mean()) if seen.any() else float("nan")
                )
                self._seen[f"obj_{name}_on_frac"] = Metric(
                    f"obj_{name}_on_frac", f"{source} on {track.name} (fraction)", 2
                )
        return out

    def _add(self, out, key, values, reduce, label) -> None:
        out[key] = reduce(values)
        # Replaced, not kept: the label names the body point, which the
        # reviewer can change between two calls.
        self._seen[key] = Metric(key, label, 1)
