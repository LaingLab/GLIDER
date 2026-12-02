"""A recording's real frame rate, and saying so when it has to be guessed.

Lab sessions are filmed at 15.6, 30 and 60 fps, so a silent 30 fps fallback
turns every duration, window and speed of a 60 fps session into half (or
double) its true value. Everything here either reads the rate the recording
carries -- the pose CSV's ``.meta.json`` sidecar, then the video's own header
-- or returns :data:`ASSUMED_FPS` together with a sentence the caller must put
in front of the user.

Reading a video header opens it with OpenCV, which aborted the process
intermittently from a worker QThread (#284). Call these on the GUI (or main)
thread and hand the number to any worker.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

#: The stand-in rate when nothing records one. Never silent: whoever falls
#: back to it also shows :func:`assumed_fps_note` (or a note of its own).
ASSUMED_FPS = 30.0


def assumed_fps_note(what: str = "this recording") -> str:
    """The user-facing sentence for a rate that is a guess."""
    return (
        f"No frame rate is recorded for {what}; times assume {ASSUMED_FPS:g} fps "
        "and are wrong if it was filmed at another rate."
    )


def video_header_fps(video: Path | str | None) -> float | None:
    """The rate in ``video``'s container header, or None. GUI thread only."""
    if video is None or not Path(video).is_file():
        return None
    from glider.analysis.behavior.classify import _video_fps

    return _video_fps(video)


def recorded_fps(
    pose_csv: Path | str | None = None, video: Path | str | None = None
) -> float | None:
    """The rate a session recorded: its pose sidecar first, then its video.

    None when neither says, which callers must treat as unknown rather than
    as 30. Opens the video only when the sidecar has no rate; GUI thread only.
    """
    if pose_csv is not None:
        from glider.vision.pose.dlc import fps_for_csv

        rate = fps_for_csv(Path(pose_csv))
        if rate and rate > 0:
            return float(rate)
    return video_header_fps(video)


@dataclass(frozen=True)
class FrameRate:
    """One rate to work at, and why the user should doubt it (if they should)."""

    fps: float
    #: A sentence for the user; None when every session recorded this rate.
    note: str | None = None

    @property
    def assumed(self) -> bool:
        return self.note is not None


def session_frame_rate(sessions: Iterable[tuple[Path | str, Path | str]]) -> FrameRate:
    """The one rate a set of ``(video, pose_csv)`` sessions is worked at.

    Each session's own recorded rate (sidecar, else video header). When they
    agree that is the answer, with no note. When some say nothing, or they
    disagree, the most common recorded rate is used and the note says so; when
    none says anything, :data:`ASSUMED_FPS` with a note. GUI thread only.
    """
    known: dict[str, float] = {}
    unknown: list[str] = []
    for video, pose_csv in sessions:
        rate = recorded_fps(pose_csv, video)
        name = Path(video).name
        if rate is None:
            unknown.append(name)
        else:
            known[name] = round(float(rate), 3)

    if not known:
        what = f"{unknown[0]}" if len(unknown) == 1 else f"any of these {len(unknown)} sessions"
        return FrameRate(ASSUMED_FPS, assumed_fps_note(what))

    counts = Counter(known.values())
    fps, _n = counts.most_common(1)[0]
    notes = []
    if len(counts) > 1:
        rates = ", ".join(f"{r:g}" for r in sorted(counts))
        notes.append(
            f"These sessions were recorded at different frame rates ({rates} fps); "
            f"clip lengths use {fps:g} fps."
        )
    if unknown:
        listed = ", ".join(unknown[:3]) + (" …" if len(unknown) > 3 else "")
        notes.append(
            f"{len(unknown)} session(s) record no frame rate ({listed}); "
            f"they are assumed to be {fps:g} fps."
        )
    return FrameRate(float(fps), " ".join(notes) or None)
