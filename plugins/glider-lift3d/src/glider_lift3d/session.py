"""Per-session 3-D lift, computed once and saved beside the pose CSV for review.

Scrubbing a session cannot re-run three models per frame, so the lift is run over the
whole session once (GPU, roughly real time) and saved in a folder beside the pose CSV,
``<pose stem>.lift3d/``:

* ``frames.csv``   per frame: rear weight, body length, back-arch eccentricity (surface
  and depth-only), spine length, arch peak
* ``surface.npy``  ``(n_frames, GRID, GRID)`` float16 height map of the 20 cm crop
  around the mouse (NaN off the mouse), for the 3-D view
* ``spine.npy``    ``(n_frames, 5, 2)`` float32 neck .. tail base in grid coordinates
  (NaN without a neck keypoint), for the arch overlay
* ``meta.json``    what produced them (scale, models, keypoints)

A folder, not files named after the pose CSV: GLIDER finds a video's poses by the
pattern ``<video>DLC_*.csv``, which a ``<pose stem>.lift3d.csv`` matches -- and, being
newest, wins, so the session then opened with no poses. Version-1 sidecars written that
way are moved into the folder when found.

Files are written under temporary names and renamed at the end, so an interrupted run
never looks finished.
"""

from __future__ import annotations

import csv
import json
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .curvature import back_arch
from .pipeline import Lift3D, Lift3DConfig
from .surface import CROP_CM, CROP_PX

logger = logging.getLogger(__name__)

GRID = 48  # surface cells per side: 4.2 mm each over the 20 cm crop
#: 2: the grid covers the whole 320 px crop (version 1 covered its top-left 288 px
#: while claiming 20 cm, so its cells were 3.75 mm, not 4.2) and spine points are in
#: cell-center coordinates. Older sidecars are not read: their geometry differs.
FORMAT_VERSION = 2
COLUMNS = [
    "frame",
    "t_s",
    "rear_weight",
    "body_ratio",
    "body_length_cm",
    "spine_length_cm",
    "ecc_surface",
    "ecc_depth",
    "arch_peak",
    "used_depth",
]


@dataclass(frozen=True)
class SidecarPaths:
    table: Path
    surface: Path
    spine: Path
    meta: Path

    @classmethod
    def for_pose(cls, pose_csv: str | Path) -> SidecarPaths:
        folder = Path(f"{Path(pose_csv).with_suffix('')}.lift3d")
        return cls(
            table=folder / "frames.csv",
            surface=folder / "surface.npy",
            spine=folder / "spine.npy",
            meta=folder / "meta.json",
        )

    @classmethod
    def legacy(cls, pose_csv: str | Path) -> SidecarPaths:
        """Version 1: flat files beside the pose CSV (they hid the poses; see above)."""
        base = Path(pose_csv).with_suffix("")
        return cls(
            table=Path(f"{base}.lift3d.csv"),
            surface=Path(f"{base}.lift3d_surface.npy"),
            spine=Path(f"{base}.lift3d_spine.npy"),
            meta=Path(f"{base}.lift3d.json"),
        )

    @property
    def folder(self) -> Path:
        return self.table.parent

    def all(self) -> tuple[Path, ...]:
        return self.table, self.surface, self.spine, self.meta

    def exist(self) -> bool:
        return all(p.exists() for p in self.all())


def migrate_legacy(pose_csv: str | Path) -> bool:
    """Move version-1 flat sidecars into the folder. True if anything moved."""
    old, new = SidecarPaths.legacy(pose_csv), SidecarPaths.for_pose(pose_csv)
    present = [(o, n) for o, n in zip(old.all(), new.all(), strict=True) if o.exists()]
    if not present:
        return False
    new.folder.mkdir(exist_ok=True)
    for o, n in present:
        os.replace(o, n)
    return True


def downsample(height: np.ndarray, grid: int = GRID) -> np.ndarray:
    """Block-mean a CROP_PX height map to ``grid`` cells (NaN where a cell is off the mouse).

    The bins span the whole map. ``CROP_PX`` is not a multiple of ``GRID``, so they are
    6 or 7 px wide; truncating to equal integer blocks instead dropped the last 32 px
    and shrank every cell, so the grid no longer matched ``crop_cm``.
    """
    size = height.shape[0]
    edges = np.round(np.linspace(0, size, grid + 1)).astype(int)
    valid = np.isfinite(height)
    filled = np.where(valid, height, 0.0)

    def block_sum(a: np.ndarray) -> np.ndarray:
        return np.add.reduceat(np.add.reduceat(a, edges[:-1], axis=0), edges[:-1], axis=1)

    total = block_sum(filled)
    count = block_sum(valid.astype(np.int64))
    widths = np.diff(edges)
    area = widths[:, None] * widths[None, :]
    out = np.full((grid, grid), np.nan, np.float32)
    keep = count >= area // 3  # a cell mostly off the mouse is floor
    out[keep] = total[keep] / count[keep]
    return out


def to_grid_coords(points_px: np.ndarray, grid: int = GRID) -> np.ndarray:
    """Crop pixel coordinates to grid coordinates where cell ``i`` is centered on ``i``.

    The surface panel and :func:`curvature.spine_profile` treat a cell index as the
    cell's center. Pixel ``u`` (centered on ``u``) lies at ``u + 0.5`` in edge
    coordinates, and cell ``i`` spans ``[i, i + 1)`` cells; a plain ``u * grid / px``
    puts every spine point about half a cell off the surface it is drawn on.
    """
    return (np.asarray(points_px, float) + 0.5) * (grid / CROP_PX) - 0.5


def _producer() -> dict:
    """What wrote a sidecar, so a cached lift can be traced to the code that made it."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        plugin_version = version("glider-lift3d")
    except PackageNotFoundError:
        plugin_version = None
    return {"plugin": "glider-lift3d", "version": plugin_version, "format": FORMAT_VERSION}


def _model_name(path) -> str | None:
    return None if path is None else Path(path).name


def _fmt(v, nd=4):
    return "" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"


def compute_session(
    video: str | Path,
    pose_csv: str | Path,
    config: Lift3DConfig,
    *,
    progress: Callable[[int, int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    lift: Lift3D | None = None,
    individual: str | int | None = None,
) -> SidecarPaths | None:
    """Lift every frame of a session and write its sidecars. None if stopped early."""
    import cv2

    from glider.vision.pose.dlc import from_dlc_csv

    pose = from_dlc_csv(pose_csv, individual=individual)
    migrate_legacy(pose_csv)
    paths = SidecarPaths.for_pose(pose_csv)
    paths.folder.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"could not open video {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or pose.fps or config.fps
    config.fps = fps
    n = pose.n_frames
    lift = lift or Lift3D(pose.keypoint_names, config)
    crop_ppc = CROP_PX / CROP_CM

    tmp = {p: p.with_name(p.name + ".partial") for p in paths.all()}
    surface = np.lib.format.open_memmap(
        tmp[paths.surface], mode="w+", dtype=np.float16, shape=(n, GRID, GRID)
    )
    spine = np.lib.format.open_memmap(
        tmp[paths.spine], mode="w+", dtype=np.float32, shape=(n, 5, 2)
    )
    surface[:] = np.nan
    spine[:] = np.nan
    finished = False
    has_neck = lift.roles.neck is not None
    try:
        with open(tmp[paths.table], "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(COLUMNS)
            for i in range(n):
                if should_stop is not None and should_stop():
                    return None
                ok, frame = cap.read()
                if not ok:
                    break
                r = lift.process(frame, pose.xy[i], frame_idx=i)
                if r is None:
                    w.writerow([i, f"{i / fps:.4f}"] + [""] * (len(COLUMNS) - 2))
                else:
                    arch = back_arch(r, crop_ppc)
                    surface[i] = downsample(r.height).astype(np.float16)
                    if r.spine_c is not None and len(r.spine_c) == 5:
                        spine[i] = to_grid_coords(r.spine_c)
                    w.writerow(
                        [
                            i,
                            f"{i / fps:.4f}",
                            _fmt(r.rear_weight),
                            _fmt(r.body_ratio),
                            _fmt(r.body_length_cm, 3),
                            _fmt(arch["spine_length_cm"], 3),
                            _fmt(arch["ecc_surface"]),
                            _fmt(arch["ecc_depth"]),
                            _fmt(arch["arch_peak"], 3),
                            int(r.used_depth),
                        ]
                    )
                if progress is not None:
                    progress(i + 1, n)
        surface.flush()
        spine.flush()
        meta = {
            "format": FORMAT_VERSION,
            "producer": _producer(),
            "video": str(video),
            "pose_csv": str(pose_csv),
            "fps": fps,
            "n_frames": n,
            "ppc": config.ppc,
            "grid": GRID,
            "crop_cm": CROP_CM,
            "keypoint_names": list(pose.keypoint_names),
            "has_neck": has_neck,
            "used_mask_model": lift.segment is not None,
            "used_depth": lift.depth is not None,
            "mask_model": _model_name(config.mask_model) if lift.segment is not None else None,
            "depth_model": _model_name(config.depth_model) if lift.depth is not None else None,
        }
        tmp[paths.meta].write_text(json.dumps(meta, indent=2), encoding="utf-8")
        finished = True
    finally:
        cap.release()
        lift.close()
        del surface, spine  # Windows cannot rename a file that is still mapped
        for final, partial in tmp.items():
            if finished:
                os.replace(partial, final)
            else:
                partial.unlink(missing_ok=True)
        if not finished and not any(paths.folder.iterdir()):
            paths.folder.rmdir()
    return paths


@dataclass
class LiftSession:
    """A session's saved lift, read for review."""

    table: object  # pandas.DataFrame indexed by frame
    surface: np.ndarray  # memory-mapped (n, GRID, GRID)
    spine: np.ndarray  # memory-mapped (n, 5, 2)
    meta: dict

    @property
    def n_frames(self) -> int:
        return len(self.surface)

    @property
    def cell_cm(self) -> float:
        return float(self.meta.get("crop_cm", CROP_CM)) / int(self.meta.get("grid", GRID))


def load_session(pose_csv: str | Path) -> LiftSession | None:
    """The saved lift for this pose CSV, or None if it has not been computed."""
    import pandas as pd

    migrate_legacy(pose_csv)
    paths = SidecarPaths.for_pose(pose_csv)
    if not paths.exist():
        return None
    meta = json.loads(paths.meta.read_text(encoding="utf-8"))
    if meta.get("format") != FORMAT_VERSION:
        # Another grid geometry: drawn and sampled as this one it is quietly wrong.
        # Left on disk; computing the session again replaces it.
        logger.info(
            "Ignoring the saved 3-D lift for %s: format %s, this plugin reads %s",
            Path(pose_csv).name,
            meta.get("format"),
            FORMAT_VERSION,
        )
        return None
    table = pd.read_csv(paths.table).set_index("frame")
    return LiftSession(
        table=table,
        surface=np.load(paths.surface, mmap_mode="r"),
        spine=np.load(paths.spine, mmap_mode="r"),
        meta=meta,
    )
