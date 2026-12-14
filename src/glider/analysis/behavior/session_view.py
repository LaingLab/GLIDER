"""One analyzed session, and statistics over any window of it.

An apply run leaves several files beside each other — the ethogram, the poses,
the pose sidecar, the rig's calibration. Separately each is a fragment; taken
together they describe a session well enough to scrub through, select a window
of, and ask questions about. This gathers them.

Qt-free on purpose: the loading, the slicing and every statistic are testable
without a display, and the window on top only draws.

Poses are the fallback that makes this useful at all. Annotated video is
expensive and usually not kept, but the pose CSV is small and almost always
survives — so a session can be replayed as moving keypoints long after the
pixels are gone.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from glider.analysis.ethogram import UNSCORED
from glider.analysis.frame_rate import ASSUMED_FPS, assumed_fps_note

if TYPE_CHECKING:
    from glider.vision.pose.pups import PupTracks

logger = logging.getLogger(__name__)

__all__ = [
    "SegmentStats",
    "SessionView",
    "SessionViewError",
    "VIDEO_SUFFIXES",
    "find_session_poses",
    "find_session_video",
    "is_video",
]

#: What counts as a bare video when a file is opened as a session.
VIDEO_SUFFIXES = frozenset({".mp4", ".avi", ".mov", ".mkv"})


def is_video(path: Path | str) -> bool:
    return Path(path).suffix.lower() in VIDEO_SUFFIXES


class SessionViewError(ValueError):
    """A session's files could not be loaded."""


#: How far up from the ethogram to look for the poses. An apply run writes
#: ``<output>/<video stem>/ethogram_raw.csv`` while the poses usually stay
#: with the videos, which is commonly the grandparent of that folder.
_SEARCH_LEVELS = 3

#: Frames by which a video may fall short of the session and still be treated
#: as frame-aligned. A couple of trailing frames go missing whenever a writer
#: closes before the last ones arrive; more than that is dropped frames, which
#: shift everything after them.
_ALIGNMENT_SLACK = 5

_MM_PER_CM = 10.0


def _finite(value) -> float | None:
    """A real number, or None for a missing/disabled/unusable one.

    A threshold for a behaviour a run did not score is recorded as an infinity
    (older runs) or as null (newer ones); both mean the same thing here.
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _numeric_column(frame: pd.DataFrame, name: str, length: int) -> np.ndarray | None:
    """A float column from an ethogram, or None if it isn't there.

    Blank cells are NaN, not zero: the writer leaves a cell empty when the
    value was unknown (a dropout frame, or no pixel scale), and reading that
    as a real 0.0 would put a motionless animal in every distance total.
    """
    if name not in frame.columns:
        return None
    values = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
    if values.size != length:
        return None
    return None if np.isnan(values).all() else values


def _calibration_resolution(metadata: dict) -> tuple[int, int] | None:
    """``(w, h)`` from a ``640x480`` calibration header, or None."""
    width, _, height = str(metadata.get("Calibration Resolution", "")).lower().partition("x")
    try:
        size = int(width), int(height)
    except ValueError:
        return None
    return size if all(v > 0 for v in size) else None


def _recording_scale(metadata: dict, resolution: tuple[int, int] | None) -> float | None:
    """Pixels per mm for a recording, at the resolution it is viewed in.

    From the tracking CSV's ``# Pixels/mm`` header, which the logger writes only
    when the rig was calibrated, scaled the way ``Calibration.pixels_to_mm``
    scaled it while recording. Never from ``distance_px / distance_mm``:
    uncalibrated, the logger writes the same number into both, and that ratio
    would claim 1.00 px/mm for every uncalibrated run.
    """
    scale = _finite(metadata.get("Pixels/mm"))
    if not scale or scale <= 0:
        return None
    calibrated = _calibration_resolution(metadata)
    if calibrated and resolution and resolution[0] > 0:
        scale *= resolution[0] / calibrated[0]
    return scale


def _subject_rows(tracking: pd.DataFrame) -> pd.DataFrame:
    """One tracked animal's rows, one per frame, in frame order.

    Ids only mean different animals when two of them are tracked in the same
    frame. The live tracker issues a new ``object_id`` after a detection loss
    (about 50 missed frames), so one animal is ids 0, 1, 2... over a session;
    with no frame holding two ids, every row with an id >= 0 is that animal.
    Otherwise it is the lowest id >= 0 that has any behaviour state -- the
    object behind ``build_timeline``'s first tracking lane. The logger's ``-1``
    heartbeat rows never count.
    """
    rows = tracking
    if "object_id" in rows.columns:
        ids = pd.to_numeric(rows["object_id"], errors="coerce")
        real = ids >= 0
        frames = pd.to_numeric(rows["frame"], errors="coerce")
        pairs = pd.DataFrame({"frame": frames, "id": ids})[real].dropna().drop_duplicates()
        if not pairs["frame"].duplicated().any():
            if real.any():
                rows = rows[real]
        else:
            if "behavioral_state" in rows.columns:
                scored = rows["behavioral_state"].astype("string").fillna("").str.len() > 0
            else:
                scored = pd.Series(True, index=rows.index)
            candidates = sorted(ids[real & scored].unique()) or sorted(ids[real].unique())
            rows = rows[ids == candidates[0]]
    rows = rows.assign(frame=pd.to_numeric(rows["frame"], errors="coerce")).dropna(subset=["frame"])
    return rows.drop_duplicates(subset="frame").sort_values("frame")


def _first_video_frame(metadata: dict, frames: pd.Series) -> int:
    """The tracking ``frame`` value of video frame 0.

    A logger that numbered rows by the video's own frame index says so in a
    ``# Frame Index: video`` header, and its frames are the video's. Older
    files counted frames from 1 (or 0) from whenever the logger started.
    """
    if str(metadata.get("Frame Index", "")).strip().lower() == "video":
        return 0
    return 1 if len(frames) and frames.min() >= 1 else 0


def _tracking_fps(tracking: pd.DataFrame) -> float | None:
    """Frames per second from the tracking CSV's own frame and elapsed_ms columns.

    Not Session.frame_rate: that takes the median of millisecond-rounded
    timestamps, so a 30 fps rig reads as 30.30 fps and every per-second number
    drifts by a percent. The frame span over the elapsed span is exact.
    """
    if not {"frame", "elapsed_ms"}.issubset(tracking.columns):
        return None
    pairs = tracking[["frame", "elapsed_ms"]].apply(pd.to_numeric, errors="coerce").dropna()
    pairs = pairs.drop_duplicates(subset="frame").sort_values("frame")
    if len(pairs) < 2:
        return None
    frames = float(pairs["frame"].iloc[-1] - pairs["frame"].iloc[0])
    elapsed = float(pairs["elapsed_ms"].iloc[-1] - pairs["elapsed_ms"].iloc[0])
    return frames / elapsed * 1000.0 if frames > 0 and elapsed > 0 else None


def _tracking_times(tracking: pd.DataFrame) -> tuple[np.ndarray, np.ndarray] | None:
    """``(frames, elapsed_ms)`` from every tracking row, rising, or None.

    Every row, not only the subject's: a frame the animal was not tracked in
    still happened at its time. A clock step back sets aside only the rows
    that stepped back, as :func:`glider.analysis.timeline.build_frame_map` does.
    """
    if not {"frame", "elapsed_ms"}.issubset(tracking.columns):
        return None
    pairs = tracking[["frame", "elapsed_ms"]].apply(pd.to_numeric, errors="coerce").dropna()
    pairs = pairs.drop_duplicates(subset="frame").sort_values("frame")
    frames = pairs["frame"].to_numpy(dtype=float)
    ms = pairs["elapsed_ms"].to_numpy(dtype=float)
    rising = ms > np.maximum.accumulate(np.concatenate([[-np.inf], ms[:-1]]))
    frames, ms = frames[rising], ms[rising]
    return (frames, ms) if len(frames) >= 2 else None


def _find_upward(start: Path, name: str) -> Path | None:
    """``name`` in *start* or a few folders above it, or None.

    Outputs are written into a subfolder per video, so the rig-level files an
    apply run used — the master calibration in particular — normally sit a
    level or two up rather than beside the ethogram.
    """
    folder = start
    for _ in range(_SEARCH_LEVELS + 1):
        candidate = folder / name
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            return None
        if folder == folder.parent:
            break
        folder = folder.parent
    return None


def _recorded_or_moved(recorded: str, folder: Path, what: str) -> Path | None:
    """The file ``run.json`` recorded, or the same file where it moved to.

    The manifest holds absolute paths, and a project adoption
    (``core/adopt.py``) moves the video and pose CSV into ``sessions/<id>/``
    without rewriting it -- the outputs themselves are never edited. The file
    keeps its name, and it lands in the session folder above the run's own,
    so it is looked for by name a few folders up. A name, not a stem: the
    search can only ever find this file, never another animal's.
    """
    path = Path(recorded)
    try:
        if path.is_file():
            return path
    except OSError:
        pass  # unreachable path counts as missing
    # The manifest may have been written on another OS; take the last
    # component either way.
    name = recorded.replace("\\", "/").rsplit("/", 1)[-1]
    found = _find_upward(folder, name) if name else None
    if found is not None:
        logger.info("the %s recorded in run.json has moved; using %s", what, found)
    else:
        logger.info("the %s recorded in run.json is unreachable: %s", what, recorded)
    return found


def find_session_video(ethogram_csv: Path | str, pose_path: Path | None = None) -> Path | None:
    """A video whose frame *n* is this session's frame *n*, if one exists.

    The source video is preferred over the run's own ``annotated.mp4``, which
    is not safe to scrub by index: the annotated file is written from the
    display queue, and that queue drops frames under back-pressure without
    padding the output. A run that dropped nine frames of forty-five thousand
    yields a video whose every later frame is nine early — a drift nothing on
    screen would reveal. The annotated file is still offered as a fallback,
    and :func:`video_is_aligned` is what decides whether to believe it.
    """
    ethogram_csv = Path(ethogram_csv)
    folder = ethogram_csv.parent

    from glider.analysis.behavior.classify import read_run_manifest

    recorded = (read_run_manifest(folder) or {}).get("video")
    if recorded:
        found = _recorded_or_moved(str(recorded), folder, "video")
        if found is not None:
            return found

    stem = folder.name
    roots = [pose_path.parent] if pose_path is not None else []
    roots += [folder, folder.parent, folder.parent.parent]
    for root in roots:
        for suffix in (".mp4", ".avi", ".mov", ".mkv"):
            candidate = root / f"{stem}{suffix}"
            try:
                if candidate.is_file():
                    return candidate
            except OSError:
                continue

    annotated = folder / "annotated.mp4"
    try:
        return annotated if annotated.is_file() else None
    except OSError:
        return None


def find_session_poses(ethogram_csv: Path | str) -> Path | None:
    """The pose CSV belonging to an apply run's ethogram, if it can be found.

    Resolution order, most trustworthy first:

    1. The path recorded in ``run.json`` beside the ethogram. Reusing already
       tracked poses copies nothing into the output folder — the CSV is tens
       of megabytes — so the recorded path is the only thing that knows where
       they went.
    2. A pose CSV sitting beside the ethogram, which is what a run that did
       its own tracking leaves.
    3. A pose CSV named for this session, in the folders above. The output
       folder is named after the video, so the search is anchored on that
       stem: it can find ``videos/t4.csv`` from ``videos/out/t4/`` but can
       never pick up a different animal's poses.
    """
    ethogram_csv = Path(ethogram_csv)
    folder = ethogram_csv.parent

    from glider.analysis.behavior.classify import read_run_manifest

    manifest = read_run_manifest(folder) or {}
    recorded = manifest.get("pose_csv")
    if recorded:
        found = _recorded_or_moved(str(recorded), folder, "pose CSV")
        if found is not None:
            return found

    beside = sorted(folder.glob("*DLC_*.csv"))
    if beside:
        return beside[0]

    # The output folder carries the video's name; so does the pose CSV.
    from glider.vision.pose.batch import find_pose_csv

    stem = folder.name
    parent = folder.parent
    for _ in range(_SEARCH_LEVELS):
        if not parent or parent == parent.parent:
            break
        try:
            found = find_pose_csv(parent / f"{stem}.mp4", parent)
        except OSError:
            found = None
        if found is not None:
            logger.info("found %s for %s by searching upward", found.name, ethogram_csv)
            return found
        parent = parent.parent
    return None


@dataclass
class SegmentStats:
    """What a chosen window of a session contains."""

    start_frame: int
    end_frame: int
    fps: float
    duration_s: float
    bouts: pd.DataFrame  # state, n_bouts, total_s, fraction, mean_s, median_s
    distance_cm: float | None
    mean_speed_cm_s: float | None
    peak_speed_cm_s: float | None
    freeze_threshold: float | None  # this window's own percentile
    dart_threshold: float | None
    threshold_unit: str = ""


@dataclass
class ObjectTrack:
    """An object a detection or segmentation model followed: a point per
    frame, and the box around it where the batch kept one.

    Both are indexed by session frame (already shifted, like ``xy``) and NaN
    where the object was not seen. A box is NaN wherever its point is, so a
    point blanked by the arena gate never leaves its box drawn behind.
    """

    name: str
    path: Path
    xy: np.ndarray  # (n_frames, 2)
    boxes: np.ndarray | None = None  # (n_frames, 4) x1, y1, x2, y2

    @classmethod
    def load(cls, csv_path: Path | str, *, offset: int = 0) -> ObjectTrack | None:
        """Read a point-track CSV and its ``_boxes.npz``; None if unusable."""
        from glider.vision.pose.batch import boxes_for_csv
        from glider.vision.pose.dlc import from_dlc_csv

        csv_path = Path(csv_path)
        try:
            pose = from_dlc_csv(csv_path)
        except Exception as e:  # noqa: BLE001 - objects are optional
            logger.info("object track %s is not usable: %s", csv_path.name, e)
            return None
        if pose.xy is None or not len(pose.xy) or not np.isfinite(pose.xy).any():
            return None
        n = offset + len(pose.xy)
        xy = np.full((n, 2), np.nan)
        xy[offset:] = pose.xy[:, 0, :]
        boxes = None
        npz = boxes_for_csv(csv_path)
        if npz.is_file():
            try:
                with np.load(npz) as data:
                    raw = np.asarray(data["xyxy"], dtype=float)
            except (OSError, KeyError, ValueError) as e:
                logger.info("boxes in %s are not usable: %s", npz.name, e)
            else:
                if raw.ndim == 2 and raw.shape[1] == 4:
                    boxes = np.full((n, 4), np.nan)
                    m = min(len(raw), len(pose.xy))
                    boxes[offset : offset + m] = raw[:m]
                    boxes[~np.isfinite(xy).all(axis=1)] = np.nan
        return cls(name=_object_name(csv_path), path=csv_path, xy=xy, boxes=boxes)

    def at(self, frame: int) -> tuple[np.ndarray | None, np.ndarray | None]:
        """``(point, box)`` on *frame*, each None where there is none."""
        if not 0 <= frame < len(self.xy) or not np.isfinite(self.xy[frame]).all():
            return None, None
        box = None
        if self.boxes is not None and np.isfinite(self.boxes[frame]).all():
            box = self.boxes[frame]
        return self.xy[frame], box


def _object_name(csv_path: Path) -> str:
    """The model's name, from ``<video>DLC_<model>.csv``: what the reviewer
    called the object when they trained it (``grid_bbox_train19``)."""
    stem = csv_path.stem
    return stem.split("DLC_", 1)[1] if "DLC_" in stem else stem


@dataclass
class SessionView:
    """Everything loadable about one analyzed session."""

    labels: list[str]  # behavior per ethogram row
    frames: np.ndarray  # the frame index each row describes
    fps: float
    xy: np.ndarray | None = None  # (n_frames, k, 2) poses, if a CSV was found
    # True while ``fps`` is ASSUMED_FPS because nothing the session carries
    # (run.json, the pose sidecar, the tracking times, the video header)
    # recorded a rate. The viewer must say so; see ``fps_note``.
    fps_assumed: bool = False
    keypoint_names: list[str] = field(default_factory=list)
    resolution: tuple[int, int] | None = None
    px_per_mm: float | None = None
    body_axis: tuple[int, int] = (0, -1)
    source: Path | None = None
    pose_path: Path | None = None  # which CSV the poses came from
    video_path: Path | None = None  # a video to scrub alongside, if one exists
    video_frames: int = 0  # its length, for the alignment check
    # The session frame that is video frame 0. The tracking logger numbers
    # frames from 1 while a video decodes from 0, so for a live recording this
    # is 1; an apply-run ethogram is already 0-based.
    first_video_frame: int = 0
    # The measured speed behind the labels. Not a second scoring: `labels`
    # already has freezing and darting folded in, and these are what distance
    # and velocity are computed from.
    speed_px: np.ndarray | None = None
    speed_cm_s: np.ndarray | None = None
    # The freeze/dart cut-offs the apply run actually used, recovered from the
    # run.json it wrote. Deliberately not the same thing as
    # ``SegmentStats.freeze_threshold``, which is recomputed from whatever
    # window is on screen and is only ever shown for comparison: these are the
    # numbers that produced the labels, and they are the ones a methods section
    # has to quote. In px/frame as applied, plus cm/s where the run knew its
    # own scale — a cohort file is written in whichever unit it was pooled in,
    # so the conversion only exists per video.
    applied_freeze_px: float | None = None
    applied_dart_px: float | None = None
    applied_freeze_cm_s: float | None = None
    applied_dart_cm_s: float | None = None
    # The pups a bare video's batch pass found. Kept apart from ``xy`` on
    # purpose: ``centroid()`` averages every keypoint, so a pup there would
    # drag the adult's centre toward the litter.
    pups: PupTracks | None = None
    # Objects a detection or segmentation model followed through the video (a
    # shock grid, a lever), drawn over the animal. Apart from ``xy`` for the
    # same reason as the pups: they are not the animal.
    objects: list[ObjectTrack] = field(default_factory=list)
    # When each frame really happened, ``(frames, ms)`` rising, where the
    # session knows: a live recording's tracking, or the frame map of the
    # recording an ethogram was paired with. Without it a frame is 1 / fps
    # long. With one session-wide fps instead, an epoch in a stretch where the
    # camera ran at half rate reported twice its seconds and half its speed.
    frame_times: tuple[np.ndarray, np.ndarray] | None = None
    # The last frame the tracking logged at all, tracked or not; None for an
    # ethogram (every frame has a row).
    last_logged_frame: int | None = None

    def ms_of_frames(self, frames) -> np.ndarray:
        """Milliseconds at each frame, on the session's own clock.

        Only differences mean anything: without :attr:`frame_times` this is
        ``frames / fps``. Outside the known frames it carries on at ``fps``
        rather than clamping, so a span past the ends is not squashed to 0.
        """
        frames = np.asarray(frames, dtype=float)
        period = 1000.0 / self.fps if self.fps else 0.0
        if self.frame_times is None:
            return frames * period
        known_f, known_ms = self.frame_times
        out = np.interp(frames, known_f, known_ms)
        out = np.where(frames < known_f[0], known_ms[0] - (known_f[0] - frames) * period, out)
        return np.where(frames > known_f[-1], known_ms[-1] + (frames - known_f[-1]) * period, out)

    def span_s(self, start_frame: int, stop_frame: int) -> float:
        """Seconds from the start of ``start_frame`` to the start of ``stop_frame``."""
        a, b = self.ms_of_frames([start_frame, stop_frame])
        return float(b - a) / 1000.0

    @property
    def has_labels(self) -> bool:
        """False for a video opened without an ethogram: it has no behaviour lane."""
        return any(label != UNSCORED for label in self.labels)

    # ------------------------------------------------------------------
    # loading
    # ------------------------------------------------------------------

    @classmethod
    def load(
        cls,
        ethogram_csv: Path | str,
        *,
        pose_csv: Path | str | None = None,
        calibration_master: Path | str | None = None,
        video: Path | str | None = None,
    ) -> SessionView:
        """Load an ethogram and whatever else sits with it.

        Only the ethogram is required. A missing pose CSV costs the keypoint
        view but not the behaviour statistics; a missing calibration costs the
        real-world units but not the rest.
        """
        ethogram_csv = Path(ethogram_csv)
        try:
            etho = pd.read_csv(ethogram_csv)
        except (OSError, ValueError) as e:
            raise SessionViewError(f"cannot read {ethogram_csv.name}: {e}") from e
        if "behavior" not in etho.columns:
            raise SessionViewError(
                f"{ethogram_csv.name} has no 'behavior' column; is it an ethogram?"
            )

        labels = [("" if pd.isna(v) else str(v)) for v in etho["behavior"]]
        frames = (
            etho["frame"].to_numpy(dtype=int) if "frame" in etho.columns else np.arange(len(labels))
        )

        speed_px = _numeric_column(etho, "speed_px_frame", len(labels))
        speed_cm_s = _numeric_column(etho, "speed_cm_s", len(labels))

        # The run recorded the fps it actually classified at. Without that,
        # a session whose poses never survived (or a video that is offline)
        # silently reads every frame at the hardcoded default -- wrong for
        # any rig that was not 30 fps. A reachable pose CSV still outranks
        # this below, in `_load_poses`, the way it already outranks the
        # plain default.
        from glider.analysis.behavior.classify import read_run_manifest

        manifest_fps = _finite((read_run_manifest(ethogram_csv.parent) or {}).get("fps"))
        known = bool(manifest_fps and manifest_fps > 0)
        view = cls(
            labels=labels,
            frames=frames,
            fps=manifest_fps if known else ASSUMED_FPS,
            fps_assumed=not known,
            source=ethogram_csv,
            speed_px=speed_px,
            speed_cm_s=speed_cm_s,
        )
        view._load_poses(ethogram_csv, pose_csv)
        view._load_scale(calibration_master, video, ethogram_csv)
        view._load_applied_thresholds(ethogram_csv)
        view._load_video(ethogram_csv, video)
        if view.video_path is not None:
            view._load_object_tracks(view.video_path)
        return view

    @classmethod
    def from_recording(cls, session) -> SessionView:
        """A live recording as a view, so a rig run opens without an ethogram.

        The tracking CSV already carries what the viewer and the range stats
        need: a behaviour per frame (``behavioral_state``), a position and, on
        a calibrated rig, the distance moved (``distance_mm``). The pose is the
        keypoints the rig's pose model logged live beside it, when it ran one;
        otherwise the tracked centre (``center_x``/``center_y``) stands in as a
        one-keypoint pose.
        """
        tracking = session.tracking
        if tracking.empty or "frame" not in tracking.columns:
            raise SessionViewError(
                f"{Path(session.directory).name} has no tracking CSV, so there is no "
                "frame-by-frame record to review"
            )
        every_frame = pd.to_numeric(tracking["frame"], errors="coerce").dropna()
        rows = _subject_rows(tracking)
        frames = rows["frame"].to_numpy(dtype=int)
        if len(frames) and frames.min() < 0:
            # The logger counts from 0 or 1. Positions are indexed by frame, so
            # a negative one would raise, or silently land at the far end.
            raise SessionViewError(
                f"{Path(session.directory).name}'s tracking CSV has negative frame "
                f"numbers (from {frames.min()}), so its frames cannot be placed"
            )
        if "behavioral_state" in rows.columns:
            labels = [("" if pd.isna(v) else str(v)) for v in rows["behavioral_state"]]
        else:
            labels = [""] * len(frames)

        rate = _tracking_fps(tracking) or session.frame_rate
        view = cls(
            labels=labels,
            frames=frames,
            fps=float(rate or ASSUMED_FPS),
            fps_assumed=not rate,
            source=Path(session.directory),
            first_video_frame=_first_video_frame(session.metadata, every_frame),
            frame_times=_tracking_times(tracking),
            last_logged_frame=int(every_frame.max()) if len(every_frame) else None,
        )
        from glider.analysis._io import keypoints_beside

        # A pose model run over the raw video afterwards covers every frame, so
        # it outranks what the rig managed live (every Nth frame, or nothing at
        # all on a rig that only logged heartbeats).
        if session.raw_video_path is not None:
            view._load_recording_poses(Path(session.raw_video_path))
        keypoints_csv = keypoints_beside(getattr(session, "tracking_path", None))
        if view.xy is None and keypoints_csv is not None:
            view._load_live_keypoints(keypoints_csv, rows)
        if view.xy is None:
            view._load_centroid(rows)
        video = session.raw_video_path or session.annotated_video_path
        if video is not None:
            view._load_video(Path(session.directory), video)
        if session.raw_video_path is not None:
            view._load_object_tracks(Path(session.raw_video_path))
        if view.resolution is None:
            view.resolution = _calibration_resolution(session.metadata)
        view.px_per_mm = _recording_scale(session.metadata, view.resolution)
        if view.px_per_mm and "distance_mm" in rows.columns:
            distance = pd.to_numeric(rows["distance_mm"], errors="coerce").to_numpy(dtype=float)
            # Each row's distance is since that animal's previous row, which
            # is N frames back with "process every N frames" or after a
            # detection gap, and those frames may have come at a changing
            # camera rate: speed is the distance over the real time since the
            # row before (_row_seconds). Taking it as one nominal frame's step
            # gave N times the true speed and distance.
            view.speed_cm_s = distance / view._row_seconds() / _MM_PER_CM
        return view

    @classmethod
    def from_video(cls, video: Path | str, *, pose_csv: Path | str | None = None) -> SessionView:
        """A bare video: its own pose CSV and ``_pups.npz`` if the batch made them.

        Only *this* video's pose CSV is looked for (``find_pose_csv``): the
        ethogram search would take any ``*DLC_*.csv`` in the folder, and a
        retrieval folder holds several videos' poses side by side.
        """
        from glider.vision.pose.batch import find_pose_csv
        from glider.vision.pose.pups import load_pups, pups_path
        from glider.vision.video_source import VideoFileSource

        video = Path(video)
        source = VideoFileSource()
        try:
            if not source.load(video):
                raise SessionViewError(f"{video.name} could not be opened as a video")
            n, fps = int(source.frame_count), float(source.fps)
            fps_known = source.fps_known
        finally:
            source.release()
        view = cls(
            labels=[UNSCORED] * n,
            frames=np.arange(n),
            fps=fps,
            fps_assumed=not fps_known,
            source=video,
        )
        poses = pose_csv if pose_csv is not None else find_pose_csv(video)
        if poses is not None:
            view._load_poses(video, poses)
        view._load_scale(None, video, video)
        view._load_video(video, video)
        view._load_object_tracks(video)
        if pups_path(video).is_file():
            try:
                view.pups = load_pups(pups_path(video))
            except ValueError as e:
                logger.warning("pups not loaded: %s", e)
        return view

    def _load_recording_poses(self, video: Path) -> None:
        """A pose CSV tracked offline from a recording's raw video, if any.

        The CSV is indexed by video frame and a recording view by tracking
        frame, which is ``first_video_frame`` ahead, so the poses shift by that
        much. The rate stays the tracking CSV's: it is the rig's measurement,
        where the pose sidecar only repeats the video header.
        """
        from glider.vision.pose.batch import find_pose_csv
        from glider.vision.pose.dlc import from_dlc_csv, resolution_for_csv

        try:
            pose_csv = find_pose_csv(video)
        except OSError:
            return
        if pose_csv is None:
            return
        try:
            pose = from_dlc_csv(pose_csv)
        except Exception as e:  # noqa: BLE001 - poses are optional
            logger.info("poses in %s are not usable: %s", pose_csv.name, e)
            return
        if pose.xy is None or not len(pose.xy) or not np.isfinite(pose.xy).any():
            return
        offset = max(0, int(self.first_video_frame))
        xy = np.full((offset + len(pose.xy), *pose.xy.shape[1:]), np.nan)
        xy[offset:] = pose.xy
        self.xy = xy
        self.keypoint_names = list(pose.keypoint_names)
        self.pose_path = pose_csv
        self.resolution = resolution_for_csv(pose_csv)
        if self.keypoint_names:
            self.body_axis = (0, len(self.keypoint_names) - 1)

    def _load_object_tracks(self, video: Path) -> None:
        """Every point track beside *video* but the animal's own, as objects.

        Indexed by video frame, so shifted by ``first_video_frame`` like the
        offline poses. A track that cannot be read is skipped, not fatal: an
        object is context for the animal, not the data under review.
        """
        from glider.vision.pose.batch import find_object_tracks

        try:
            paths = find_object_tracks(video, exclude=self.pose_path)
        except OSError:
            return
        offset = max(0, int(self.first_video_frame))
        for path in paths:
            track = ObjectTrack.load(path, offset=offset)
            if track is not None:
                self.objects.append(track)

    def _load_live_keypoints(self, csv_path: Path, rows: pd.DataFrame) -> None:
        """The pose model's keypoints, as the rig logged them live, by frame.

        The CSV is long -- one row per (frame, object_id, keypoint) -- with an
        undetected keypoint written as blank x/y, which reads as NaN. Only the
        subject's rows are kept: the (frame, object_id) pairs _subject_rows
        chose from the tracking CSV, so a second animal never mixes in.
        Keypoints keep the labels the logger wrote, in its order: the
        operator's bodypart names, or the model's indices when none were set.
        Leaves ``xy`` unset when nothing usable is there, so the caller falls
        back to the tracked centre.
        """
        try:
            kp = pd.read_csv(csv_path)
        except (OSError, ValueError) as e:  # pandas' parse errors are ValueErrors
            logger.info("live keypoints in %s are not readable: %s", csv_path.name, e)
            return
        if kp.empty or not {"frame", "keypoint", "x", "y"}.issubset(kp.columns):
            return
        if not len(self.frames):
            return
        kp = kp.assign(frame=pd.to_numeric(kp["frame"], errors="coerce"))
        kp = kp.dropna(subset=["frame"])
        if "object_id" in kp.columns and "object_id" in rows.columns:
            subject = pd.DataFrame(
                {
                    "frame": pd.to_numeric(rows["frame"], errors="coerce"),
                    "object_id": pd.to_numeric(rows["object_id"], errors="coerce"),
                }
            ).dropna()
            kp = kp.assign(object_id=pd.to_numeric(kp["object_id"], errors="coerce"))
            kp = kp.dropna(subset=["object_id"]).astype({"frame": "int64", "object_id": "int64"})
            kp = kp.merge(subject.astype("int64"), on=["frame", "object_id"], how="inner")
        n = int(self.frames.max()) + 1
        frame = kp["frame"].to_numpy(dtype="int64")
        kp = kp[(frame >= 0) & (frame < n)]
        if kp.empty:
            return
        labels = kp["keypoint"].astype(str)
        names = list(dict.fromkeys(labels))
        index = labels.map({name: i for i, name in enumerate(names)}).to_numpy(dtype="int64")
        xy = np.full((n, len(names), 2), np.nan)
        rows_at = kp["frame"].to_numpy(dtype="int64")
        xy[rows_at, index, 0] = pd.to_numeric(kp["x"], errors="coerce").to_numpy(float)
        xy[rows_at, index, 1] = pd.to_numeric(kp["y"], errors="coerce").to_numpy(float)
        if not np.isfinite(xy).any():
            return
        self.xy = xy
        self.keypoint_names = names
        self.body_axis = (0, len(names) - 1)
        self.pose_path = Path(csv_path)

    def _load_centroid(self, rows: pd.DataFrame) -> None:
        """The tracked centre as a one-keypoint pose, indexed by frame."""
        if not {"center_x", "center_y"}.issubset(rows.columns) or not len(self.frames):
            return
        xy = np.full((int(self.frames.max()) + 1, 1, 2), np.nan)
        xy[self.frames, 0, 0] = pd.to_numeric(rows["center_x"], errors="coerce").to_numpy(float)
        xy[self.frames, 0, 1] = pd.to_numeric(rows["center_y"], errors="coerce").to_numpy(float)
        if np.isfinite(xy).any():
            self.xy = xy
            self.keypoint_names = ["centroid"]
            self.body_axis = (0, 0)

    def _load_applied_thresholds(self, ethogram_csv: Path) -> None:
        """Recover the cut-offs this run scored with, from its manifest.

        Nothing else records them. The ethogram carries the labels and the
        speed, but not the line that was drawn between them — so without this
        the only honest answer to "what counted as freezing here" is to go and
        read a JSON file by hand.
        """
        from glider.analysis.behavior.classify import read_run_manifest

        manifest = read_run_manifest(ethogram_csv.parent) or {}
        self.applied_freeze_px = _finite(manifest.get("freeze_threshold"))
        self.applied_dart_px = _finite(manifest.get("dart_threshold"))
        # Recorded by the run that applied them; falls back to this session's
        # own scale, which is the same arithmetic the run did.
        factor = _finite(manifest.get("cm_s_per_px_frame"))
        if factor is None and self.px_per_mm and self.fps:
            factor = self.fps / self.px_per_mm / _MM_PER_CM
        if factor:
            if self.applied_freeze_px is not None:
                self.applied_freeze_cm_s = self.applied_freeze_px * factor
            if self.applied_dart_px is not None:
                self.applied_dart_cm_s = self.applied_dart_px * factor

    def _load_video(self, ethogram_csv: Path, video: Path | str | None) -> None:
        """Find a video to scrub alongside the ethogram, and measure it."""
        from glider.vision.video_source import VideoFileSource

        path = (
            Path(video) if video is not None else find_session_video(ethogram_csv, self.pose_path)
        )
        if path is None:
            return
        source = VideoFileSource()
        if not source.load(path):
            logger.info("found %s but could not open it", path)
            return
        try:
            self.video_path = path
            self.video_frames = int(source.frame_count)
            # Nothing else recorded a rate, but the video's header does: that
            # is a measurement, where the stand-in is not.
            if self.fps_assumed and source.fps_known:
                self.fps = float(source.fps)
                self.fps_assumed = False
            # The video is the authority on its own size; a pose sidecar that
            # never recorded one no longer costs the arena.
            if self.resolution is None and all(source.resolution):
                self.resolution = source.resolution
        finally:
            source.release()

    @property
    def fps_note(self) -> str | None:
        """What to tell the user about the rate, or None when it was recorded."""
        if not self.fps_assumed:
            return None
        name = self.source.name if self.source is not None else "this session"
        return assumed_fps_note(name)

    @property
    def video_is_aligned(self) -> bool:
        """Whether video frame *n* is this session's frame *n*.

        A run's ``annotated.mp4`` is written from a queue that drops frames
        under load, so it can be shorter than the session by an unknown amount
        — and every frame after the first drop is then offset. Short by a hair
        is normal (the last frames arrive after the writer closes); short by
        more means the indices no longer line up and the viewer must say so
        rather than show a confidently wrong frame.
        """
        if not self.video_frames or self.n_rows == 0:
            return False
        # The last frame logged, not the last one the animal was tracked in:
        # a recording stopped after the animal was lost is still aligned.
        last = self.last_logged_frame if self.last_logged_frame is not None else self.frames[-1]
        expected = int(last) - self.first_video_frame + 1
        return abs(self.video_frames - expected) <= _ALIGNMENT_SLACK

    def _load_poses(self, ethogram_csv: Path, pose_csv: Path | str | None) -> None:
        from glider.vision.pose.dlc import fps_for_csv, from_dlc_csv, resolution_for_csv

        if pose_csv is None:
            pose_csv = find_session_poses(ethogram_csv)
        if pose_csv is None:
            return
        try:
            pose = from_dlc_csv(Path(pose_csv))
        except Exception as e:  # noqa: BLE001 - poses are optional
            logger.info("no usable poses beside %s: %s", ethogram_csv.name, e)
            return
        self.xy = pose.xy
        self.keypoint_names = list(pose.keypoint_names)
        # Only a RECORDED pose rate may override the one already known (e.g.
        # from run.json); from_dlc_csv fills a missing sidecar with 30 fps,
        # which is an assumption, not a measurement.
        recorded_fps = fps_for_csv(Path(pose_csv))
        if recorded_fps:
            self.fps = float(recorded_fps)
            self.fps_assumed = False
        self.pose_path = Path(pose_csv)
        self.resolution = resolution_for_csv(self.pose_path)
        if self.keypoint_names:
            self.body_axis = (0, len(self.keypoint_names) - 1)

    def _load_scale(self, calibration_master, video, ethogram_csv: Path) -> None:
        from glider.analysis.behavior.classify import read_run_manifest
        from glider.analysis.behavior.units import load_px_per_mm

        if calibration_master is None:
            # The run recorded the scale it actually used, which beats
            # re-deriving one and beats searching for the file.
            recorded = (read_run_manifest(ethogram_csv.parent) or {}).get("px_per_mm")
            if recorded:
                self.px_per_mm = float(recorded)
                return
            calibration_master = _find_upward(ethogram_csv.parent, "pose_calibration.json")
        if calibration_master is None:
            return
        # The ethogram lives in <output>/<video stem>/, so the folder names the
        # session — but the video itself is almost never in there. Look where
        # the session's other files actually turned up: beside its poses, then
        # beside the calibration that covers it. Handing the lookup a path
        # inside the output folder finds nothing and silently costs the
        # real-world units.
        stem = ethogram_csv.parent.name
        candidates = [video] if video is not None else []
        if self.pose_path is not None:
            candidates.append(self.pose_path.parent / f"{stem}.mp4")
        candidates.append(Path(calibration_master).parent / f"{stem}.mp4")
        candidates.append(ethogram_csv.parent / f"{stem}.mp4")

        for target in candidates:
            scale = load_px_per_mm(calibration_master, target)
            if scale:
                self.px_per_mm = float(scale)
                return

    # ------------------------------------------------------------------
    # geometry
    # ------------------------------------------------------------------

    @property
    def n_rows(self) -> int:
        return len(self.labels)

    @property
    def duration_s(self) -> float:
        # Rows are emitted every `stride` frames, so the span comes from the
        # frame indices, not the row count (which is 1/stride of the frames).
        if not self.fps or self.n_rows == 0:
            return 0.0
        first = int(self.frames[0])
        return self.span_s(first, int(self.frames[-1]) + self._row_stride())

    def centroid(self) -> np.ndarray | None:
        """Per-frame body centre, or None without poses.

        The mean of the tracked points rather than any single keypoint: a
        dropped nose should nudge the centre, not teleport it.
        """
        if self.xy is None:
            return None
        import warnings

        with warnings.catch_warnings():
            # A fully dropped frame is an all-NaN slice; NaN is the right
            # answer for it, so the warning is noise on every session with
            # any dropout at all.
            warnings.filterwarnings("ignore", r"Mean of empty slice", RuntimeWarning)
            return np.nanmean(self.xy, axis=1)

    def _row_at(self, frame: int) -> int | None:
        """Index of the row covering *frame*, or None outside the ethogram.

        The last row covers one stride past its own frame and no further, so
        a windowed ethogram does not hold its final label over the rest of a
        longer timeline.
        """
        if self.n_rows == 0 or frame >= int(self.frames[-1]) + self._row_stride():
            return None
        idx = int(np.searchsorted(self.frames, frame, side="right")) - 1
        return idx if 0 <= idx < self.n_rows else None

    def label_at(self, frame: int) -> str:
        """The behaviour covering *frame*, or '' beyond the ethogram."""
        idx = self._row_at(frame)
        return "" if idx is None else self.labels[idx]

    def bout_starts(self, behavior: str | None = None) -> np.ndarray:
        """Frames at which a bout begins.

        Scrubbing a 45,000-frame session a frame at a time to find where a
        behaviour started is not review, it is searching — and dragging the
        timeline cannot help, because one pixel there is tens of frames. These
        are the only frames worth landing on: the first frame of every run.

        With ``behavior``, only that behaviour's runs; without, every change of
        label, including into and out of unscored stretches.
        """
        if self.n_rows == 0:
            return np.empty(0, dtype=int)
        labels = np.asarray(self.labels, dtype=object)
        if behavior is None:
            changed = labels[1:] != labels[:-1]
        else:
            is_it = labels == behavior
            changed = is_it[1:] & ~is_it[:-1]
        starts = np.flatnonzero(changed) + 1
        # Row zero opens a run too, and for a windowed session it is the only
        # evidence of what the animal was doing when the window opened.
        if behavior is None or labels[0] == behavior:
            starts = np.concatenate([[0], starts])
        return self.frames[starts].astype(int)

    def bout_at(self, frame: int) -> tuple[int, int, str] | None:
        """``(first_frame, last_frame, behavior)`` of the run covering *frame*.

        None past either end of the ethogram. What it is for: saying how far
        through a bout the playhead is, which a frame number alone cannot.
        """
        idx = self._row_at(frame)
        if idx is None:
            return None
        label = self.labels[idx]
        start = idx
        while start > 0 and self.labels[start - 1] == label:
            start -= 1
        end = idx
        while end + 1 < self.n_rows and self.labels[end + 1] == label:
            end += 1
        return int(self.frames[start]), int(self.frames[end]), label

    def trail(self, frame: int, seconds: float = 5.0) -> np.ndarray | None:
        """Centroid positions over the *seconds* leading up to *frame*."""
        centre = self.centroid()
        if centre is None:
            return None
        span = max(1, int(round(seconds * self.fps)))
        lo = max(0, frame - span + 1)
        segment = centre[lo : frame + 1]
        return segment[~np.isnan(segment).any(axis=1)]

    # ------------------------------------------------------------------
    # segments
    # ------------------------------------------------------------------

    def segment_stats(
        self, start_frame: int, end_frame: int, *, freeze_pct: float = 10.0, dart_pct: float = 99.5
    ) -> SegmentStats:
        """Behaviour and locomotion over ``[start_frame, end_frame]``.

        The thresholds returned are what this window *alone* would have
        produced. They are informational: the labels are whatever the run that
        wrote the ethogram decided, and are not recomputed here.
        """
        from glider.analysis.ethogram import compute_bouts, compute_intervals

        start_frame, end_frame = sorted((int(start_frame), int(end_frame)))
        rows = np.where((self.frames >= start_frame) & (self.frames <= end_frame))[0]
        labels = [self.labels[i] for i in rows]
        duration = self.span_s(start_frame, end_frame + 1) if self.fps else 0.0

        bouts = self._bout_table(labels, compute_intervals, compute_bouts, frames=self.frames[rows])
        distance, mean_speed, peak_speed = self._locomotion(start_frame, end_frame)
        freeze, dart, unit = self._window_thresholds(start_frame, end_frame, freeze_pct, dart_pct)
        return SegmentStats(
            start_frame=start_frame,
            end_frame=end_frame,
            fps=self.fps,
            duration_s=duration,
            bouts=bouts,
            distance_cm=distance,
            mean_speed_cm_s=mean_speed,
            peak_speed_cm_s=peak_speed,
            freeze_threshold=freeze,
            dart_threshold=dart,
            threshold_unit=unit,
        )

    def bout_onsets(self, start_frame: int, end_frame: int) -> dict[str, int]:
        """Bouts of each behaviour that *start* in ``[start_frame, end_frame]``.

        Not :meth:`segment_stats`' ``n_bouts``, which counts every bout the
        window touches: one crossing a bin edge would count in both bins, and
        the bins would add up to more bouts than the session had. Counted by
        onset, a bout already under way at ``start_frame`` belongs to the bin
        before, and the bins sum to the whole.
        """
        start_frame, end_frame = sorted((int(start_frame), int(end_frame)))
        rows = np.where((self.frames >= start_frame) & (self.frames <= end_frame))[0]
        counts: dict[str, int] = {}
        if not len(rows):
            return counts
        previous = self.labels[rows[0] - 1] if rows[0] > 0 else None
        for i in rows:
            label = self.labels[i]
            if label != previous and label and label != UNSCORED:
                counts[label] = counts.get(label, 0) + 1
            previous = label
        return counts

    def _bout_table(self, labels, compute_intervals, compute_bouts, *, frames) -> pd.DataFrame:
        """Per-state bout tally for a label run, reusing the ethogram primitives.

        *frames* is each label's frame index, so durations are in real time.
        """
        if not labels:
            return pd.DataFrame(
                columns=["state", "n_bouts", "total_s", "fraction", "mean_s", "median_s"]
            )
        # The rows are emitted at the classifier's cadence, not per frame, so
        # timestamps come from the frame indices rather than the row count --
        # at the time each frame really happened, where the session knows it.
        elapsed_ms = self.ms_of_frames(frames)
        tracking = pd.DataFrame(
            {"object_id": 0, "behavioral_state": labels, "flow_elapsed_ms": elapsed_ms}
        )
        intervals = compute_intervals(tracking)
        durations = compute_bouts(intervals)
        # The window, not the sum of scored bouts, so a session with dropout
        # reports fractions that still add up to its real duration.
        window_ms = sum(float(s.sum()) for s in durations.values()) or 1.0
        rows = []
        for state, series in durations.items():
            if state == UNSCORED:
                # Not a behavior: it is the classifier declining to answer.
                continue
            # compute_bouts speaks milliseconds; these columns are seconds.
            rows.append(
                {
                    "state": state,
                    "n_bouts": int(len(series)),
                    "total_s": float(series.sum()) / 1000.0,
                    "fraction": float(series.sum()) / window_ms,
                    "mean_s": float(series.mean()) / 1000.0 if len(series) else 0.0,
                    "median_s": float(series.median()) / 1000.0 if len(series) else 0.0,
                }
            )
        if not rows:
            return pd.DataFrame(
                columns=["state", "n_bouts", "total_s", "fraction", "mean_s", "median_s"]
            )
        return pd.DataFrame(rows).sort_values("total_s", ascending=False, ignore_index=True)

    def _locomotion(self, start_frame: int, end_frame: int):
        """``(distance_cm, mean_cm_s, peak_cm_s)`` — None without a calibration.

        Prefers the speed the run itself recorded. That column is the signal
        the freeze/dart thresholds were actually applied to — smoothed exactly
        as the detector smooths it — so deriving a second, subtly different
        speed here would let the reported mean disagree with the freezing the
        same window is showing. Falls back to the centroid track for ethograms
        written before the column existed.
        """
        recorded = self._recorded_speed(start_frame, end_frame)
        if recorded is not None:
            return recorded

        centre = self.centroid()
        if centre is None or not self.px_per_mm or self.px_per_mm <= 0:
            return None, None, None
        track = centre[start_frame : end_frame + 1]
        track = track[~np.isnan(track).any(axis=1)]
        if len(track) < 2:
            return None, None, None
        steps_px = np.linalg.norm(np.diff(track, axis=0), axis=1)
        # px -> mm -> cm
        steps_cm = steps_px / self.px_per_mm / 10.0
        speeds = steps_cm * self.fps
        return float(steps_cm.sum()), float(speeds.mean()), float(speeds.max())

    def _recorded_speed(self, start_frame: int, end_frame: int):
        """Locomotion from the ethogram's own ``speed_cm_s``, or None."""
        if self.speed_cm_s is None:
            return None
        rows = np.where((self.frames >= start_frame) & (self.frames <= end_frame))[0]
        if rows.size == 0:
            return None
        speeds = self.speed_cm_s[rows]
        seconds = self._row_seconds()[rows]
        keep = np.isfinite(speeds) & np.isfinite(seconds)
        speeds, seconds = speeds[keep], seconds[keep]
        if speeds.size == 0 or not seconds.sum() > 0:
            return None
        # cm/s sampled per row; each row covers its own stretch of the session
        # (one row-period at a steady rate), so the distance and the mean are
        # weighted by it.
        distance = float((speeds * seconds).sum())
        return distance, distance / float(seconds.sum()), float(speeds.max())

    def _row_seconds(self) -> np.ndarray:
        """How long each row covers: the time since the row before it.

        The first row, with nothing before it, gets one row-period.
        """
        nominal = self._row_stride() / self.fps if self.fps else 0.0
        if self.n_rows == 0:
            return np.zeros(0)
        # ms_of_frames is frames / fps without frame times, so a row after a
        # gap of N frames covers N frames either way.
        ms = self.ms_of_frames(self.frames)
        return np.concatenate([[nominal], np.maximum(np.diff(ms), 0.0) / 1000.0])

    def _row_stride(self) -> int:
        """Frames between consecutive ethogram rows (the classifier cadence)."""
        if self.n_rows < 2:
            return 1
        stride = int(np.median(np.diff(self.frames)))
        return max(1, stride)

    def _window_thresholds(self, start_frame, end_frame, freeze_pct, dart_pct):
        """What this window alone would have chosen as freeze/dart cut-offs.

        Prefers the speed the run recorded, for the same reason
        :meth:`_locomotion` does — it is the signal the real thresholds were
        applied to — and because re-deriving it is a per-frame Python loop
        that dominated everything else here: on a thirty-session cohort it
        was a second per session, so selecting a window took half a minute
        for a number the cohort table does not even display.
        """
        rows = np.where((self.frames >= start_frame) & (self.frames <= end_frame))[0]
        if self.speed_cm_s is not None and rows.size:
            recorded = self.speed_cm_s[rows]
            recorded = recorded[np.isfinite(recorded)]
            if recorded.size:
                return (
                    float(np.percentile(recorded, freeze_pct)),
                    float(np.percentile(recorded, dart_pct)),
                    "cm/s",
                )
        if self.speed_px is not None and rows.size:
            recorded = self.speed_px[rows]
            recorded = recorded[np.isfinite(recorded)]
            if recorded.size:
                scale = (
                    self.fps / self.px_per_mm / 10.0
                    if (self.px_per_mm and self.px_per_mm > 0 and self.fps)
                    else 1.0
                )
                unit = "cm/s" if scale != 1.0 else "px/frame"
                return (
                    float(np.percentile(recorded, freeze_pct) * scale),
                    float(np.percentile(recorded, dart_pct) * scale),
                    unit,
                )

        if self.xy is None:
            return None, None, ""
        from glider.analysis.behavior.classify.speed_state import CausalSpeed

        window = self.xy[start_frame : end_frame + 1]
        if len(window) < 3:
            return None, None, ""
        causal = CausalSpeed()
        speeds = np.asarray([causal.push(frame) for frame in window], dtype=np.float64)
        speeds = speeds[1:][np.isfinite(speeds[1:])]
        if speeds.size == 0:
            return None, None, ""
        if self.px_per_mm and self.px_per_mm > 0 and self.fps:
            speeds = speeds * self.fps / self.px_per_mm / 10.0
            unit = "cm/s"
        else:
            unit = "px/frame"
        return (
            float(np.percentile(speeds, freeze_pct)),
            float(np.percentile(speeds, dart_pct)),
            unit,
        )
