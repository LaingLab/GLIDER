"""
Artifact discovery + CSV parsing for GLIDER recordings.

A recording directory contains one or more of:

  - ``<name>_<ts>.csv``           — DataRecorder output (sensor traces)
  - ``<name>_<ts>_tracking.csv``  — TrackingDataLogger output (per-frame CV)
  - ``<name>_<ts>_events.csv``    — DeviceEventLogger output (pin edges +
                                    output writes + flow_marker rows)
  - ``<name>_<ts>.mp4``           — raw video
  - ``<name>_annotated_<ts>.mp4`` — annotated video (tracking overlays), as
                                    VideoRecorder names it; a renamed
                                    ``<name>_<ts>_annotated.mp4`` counts too
  - ``<name>_<ts>_keypoints.csv`` — the pose model's keypoints, logged live
                                    beside the tracking CSV (no header marker)

Discovery is via the ``# GLIDER ...`` header marker on row 1 of each
CSV rather than filename suffix, so renamed/copied files still classify
correctly. The actual markers are:

  - ``# GLIDER Tracking Data``       → tracking
  - ``# GLIDER Experiment Data``     → data
  - ``# GLIDER Device Event Log``    → events

CSVs that don't start with a recognized marker are ignored.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

ArtifactType = Literal["tracking", "data", "events"]

# First-row marker → artifact type. Keep this in lock-step with the
# strings written by event_logger / data_recorder / tracking_logger.
_HEADER_MARKERS: dict[str, ArtifactType] = {
    "# GLIDER Tracking Data": "tracking",
    "# GLIDER Experiment Data": "data",
    "# GLIDER Device Event Log": "events",
}


@dataclass
class Artifacts:
    """Paths to the files comprising a recording. Any may be None if
    that artifact wasn't written for the session."""

    directory: Path
    tracking: Path | None = None
    data: Path | None = None
    events: Path | None = None
    video: Path | None = None
    annotated_video: Path | None = None


# VideoRecorder names the overlay video ``<name>_annotated_<YYYYMMDD>_<HHMMSS>``:
# the timestamp comes after the marker, so a plain ``endswith`` never sees it.
_ANNOTATED_STAMPED = re.compile(r"_annotated(?=_\d{8}_\d{6}$)")


def is_annotated_video(path: Path) -> bool:
    """Whether a video is the tracking-overlay copy rather than the raw recording."""
    stem = Path(path).stem
    return stem.endswith("_annotated") or _ANNOTATED_STAMPED.search(stem) is not None


def raw_video_stem(path: Path) -> str:
    """A video's stem with any annotated marker removed: the recording's own name."""
    return _ANNOTATED_STAMPED.sub("", Path(path).stem).removesuffix("_annotated")


def keypoints_beside(tracking_csv: Path | None) -> Path | None:
    """The live keypoints CSV written beside a tracking CSV, if there is one.

    Same rule TrackingDataLogger._keypoints_path writes by: ``<base>_tracking.csv``
    sits beside ``<base>_keypoints.csv``. Keyed on the tracking CSV rather than
    the video because the two loggers stamp their names separately, a second
    apart as often as not.
    """
    if tracking_csv is None:
        return None
    name = Path(tracking_csv).name
    suffix = "_tracking.csv"
    base = name[: -len(suffix)] if name.endswith(suffix) else Path(tracking_csv).stem
    candidate = Path(tracking_csv).with_name(f"{base}_keypoints.csv")
    return candidate if candidate.is_file() else None


def discover(directory: Path) -> Artifacts:
    """Scan a directory and classify each CSV by its header marker.

    Videos are matched by extension and the ``_annotated`` suffix on
    the stem. If multiple files of the same type are present (e.g.,
    two recordings in the same directory), the most recently modified
    one wins — most users will keep a clean directory per recording.

    Args:
        directory: Path to a recording directory.

    Returns:
        Artifacts dataclass with each field populated to the path found
        (or None if absent).
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(f"Not a directory: {directory}")

    art = Artifacts(directory=directory)

    # CSV classification by header marker. Track latest mtime per type
    # so the newest recording wins if multiple are present.
    csv_mtimes: dict[ArtifactType, float] = {}
    for csv_path in sorted(directory.glob("*.csv")):
        # Regular files only: opening a FIFO (or a device) named *.csv blocks
        # forever, and the MCP server holds its one lock while it waits.
        if not csv_path.is_file():
            continue
        kind = _classify_csv(csv_path)
        if kind is None:
            continue
        mtime = csv_path.stat().st_mtime
        if kind not in csv_mtimes or mtime > csv_mtimes[kind]:
            csv_mtimes[kind] = mtime
            setattr(art, kind, csv_path)

    # Video discovery by stem suffix.
    raw: list[Path] = []
    for mp4_path in sorted(directory.glob("*.mp4")):
        if not mp4_path.is_file():
            continue
        if is_annotated_video(mp4_path):
            if (
                art.annotated_video is None
                or mp4_path.stat().st_mtime > art.annotated_video.stat().st_mtime
            ):
                art.annotated_video = mp4_path
        else:
            raw.append(mp4_path)
    # A multi-camera run writes the primary camera's video beside the others,
    # and the tracking is the primary's. The newest file is just whichever
    # writer closed last, so secondaries are set aside first.
    primaries = [p for p in raw if not is_secondary_camera_video(p, raw)] or raw
    for mp4_path in primaries:
        if art.video is None or mp4_path.stat().st_mtime > art.video.stat().st_mtime:
            art.video = mp4_path

    return art


_TAKE = re.compile(r"_take\d+$")


def is_secondary_camera_video(path: Path, videos: list[Path]) -> bool:
    """Whether a raw video is a secondary camera of another video in *videos*.

    MultiVideoRecorder names the primary ``<exp>_<ts>.mp4`` and every other
    camera ``<exp>_<ts>_cam<N>.mp4`` or ``<exp>_<ts>_<label>.mp4``: the
    primary's stem plus a suffix. The label is the operator's, so the rule is
    that prefix rather than a pattern. ``_take<N>`` is a restart of the same
    camera, not another camera.
    """
    stem = Path(path).stem
    if _TAKE.search(stem):
        return False
    return any(
        stem.startswith(Path(other).stem + "_") for other in videos if Path(other) != Path(path)
    )


def select_object(tracking: pd.DataFrame, object_id: int | None) -> pd.DataFrame:
    """The tracking rows of one animal.

    An explicit ``object_id`` is one tracker track, as before. ``None`` means
    "the one animal, whatever track IDs the tracker gave it": a single animal
    the tracker re-identified mid-run is logged as track 0, then 1, then 2,
    and analysing track 0 alone covers only the first fragment. Every real
    track (motion-only and heartbeat rows are ``-1``) is joined in frame
    order. Gaps between fragments are left as gaps: nothing is interpolated.

    Raises:
        ValueError: with ``None``, when any frame holds more than one tracked
            object. That is two animals, or two boxes on one, and which row
            is "the animal" is not something to guess; the caller has to
            pass an ``object_id``.
    """
    if tracking.empty or "object_id" not in tracking.columns:
        return tracking
    if object_id is not None:
        return tracking[tracking["object_id"] == object_id]
    ids = pd.to_numeric(tracking["object_id"], errors="coerce")
    rows = tracking[ids >= 0]
    if rows["object_id"].nunique() <= 1:
        return rows
    # A frame number when the table has one, else the time it was logged at.
    key = next((c for c in ("frame", "elapsed_ms", "flow_elapsed_ms") if c in rows.columns), None)
    if key is None:
        raise ValueError(
            "several object_ids are tracked and the rows carry no frame or time to join "
            f"them by; pass object_id (tracked: {_tracked_ids(rows)})"
        )
    shared = rows[key].duplicated(keep=False) & rows[key].notna()
    if shared.any():
        n_frames = int(rows.loc[shared, key].nunique())
        raise ValueError(
            f"{n_frames} frame(s) hold more than one tracked object, so these tracks are "
            "not one re-identified animal (two animals, or two boxes on one); "
            f"pass object_id to choose one (tracked: {_tracked_ids(rows)})"
        )
    return rows.sort_values(key, kind="stable")


def _tracked_ids(rows: pd.DataFrame) -> list[int]:
    return sorted(
        int(x) for x in pd.to_numeric(rows["object_id"], errors="coerce").dropna().unique()
    )


def _classify_csv(path: Path) -> ArtifactType | None:
    """Identify a CSV by reading its first non-empty line and matching
    against the known ``# GLIDER ...`` headers. Returns None for files
    that aren't GLIDER outputs (e.g., a user's notes.csv in the same
    directory).
    """
    try:
        # utf-8-sig and the trailing commas: a CSV re-saved by Excel gains a
        # byte-order mark and pads every row out to the widest one.
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                stripped = line.rstrip("\r\n").rstrip(",").strip()
                if not stripped:
                    continue
                return _HEADER_MARKERS.get(stripped)
    except (OSError, UnicodeDecodeError):  # a lab's own cp1252 notes.csv is not ours
        return None
    return None


def parse_csv(path: Path) -> tuple[dict[str, str], pd.DataFrame]:
    """Parse a GLIDER CSV into (metadata, data).

    The metadata dict is built from the ``# Key, Value`` header rows
    (single-cell rows like ``# Active Subject`` become keys with empty
    string values). The data frame is parsed from the column-header row
    onward, with all ``#``-prefixed rows and blank rows skipped — so
    the same call handles the inline ``# Boards`` / ``# Devices``
    sections in data CSVs and the trailing ``# End Time`` footer.

    Args:
        path: Path to a GLIDER CSV.

    Returns:
        (metadata, dataframe). For an empty CSV the dataframe will have
        zero rows but the columns inferred from the header row.
    """
    metadata = _parse_metadata_header(path)
    # Skip WHOLE lines that start with '#'. pandas' comment="#" also cuts
    # every field at an inline '#', truncating e.g. a note or zone name.
    # Excel's re-save pads blank rows out to ",,,,"; they are blank rows still.
    with open(path, encoding="utf-8-sig", newline="") as f:
        text = "".join(
            line for line in f if not line.lstrip().startswith("#") and line.strip().strip(",")
        )
    df = pd.read_csv(
        io.StringIO(text),
        skip_blank_lines=True,
        # Keep zone_ids, behavioral_state etc. as strings rather than
        # letting pandas guess (it sometimes parses zone IDs as int).
        dtype=(
            {"behavioral_state": "string", "zone_ids": "string"}
            if "tracking" in path.name
            else None
        ),
    )
    return metadata, df


def _parse_metadata_header(path: Path) -> dict[str, str]:
    """Walk the top-of-file comment block and pull out key/value pairs.

    Stops at the first non-``#``, non-blank line — that's the column
    header row, and everything after it is data. Header rows like
    ``# Active Subject`` (single cell) are recorded with an empty
    string value.
    """
    metadata: dict[str, str] = {}
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            # Trailing commas: Excel pads every row out to the widest one.
            stripped = line.rstrip("\r\n").rstrip(",")
            if not stripped.strip():
                continue
            if not stripped.startswith("#"):
                break
            # Split on first comma to separate "# Key" from "Value".
            parts = stripped.split(",", 1)
            key = parts[0].lstrip("#").strip()
            value = parts[1].strip() if len(parts) > 1 else ""
            if key:
                metadata[key] = value
    return metadata
