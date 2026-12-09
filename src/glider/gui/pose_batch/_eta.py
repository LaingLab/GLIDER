"""Time-left estimates for the Batch Pose progress bars.

Private to this package for now: a shared ``glider.gui.widgets.eta`` is being
written alongside it, and the two are to be unified when both have landed.

Qt-free, and the clock is injectable, so the arithmetic is testable without
waiting on real inference.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable

#: Seconds of a video before its estimate is shown. The first frames include
#: loading the model onto the device, so an estimate from them alone reads
#: hours for a video that takes minutes.
_SETTLE_S = 3.0


def format_eta(seconds: float | None) -> str:
    """``"about 4 min left"`` and the like; ``""`` when there is no estimate."""
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return ""
    if seconds < 60:
        return "less than a minute left"
    minutes = math.ceil(seconds / 60)
    if minutes < 90:
        return f"about {minutes} min left"
    hours, minutes = divmod(minutes, 60)
    return f"about {hours} h {minutes} min left" if minutes else f"about {hours} h left"


class EtaTracker:
    """Wall-clock time per frame, for the current video and for the batch.

    Both estimates come from frames actually processed: the video's from its
    own frames, so a slower video is not flattered by a faster one before it,
    and the batch's from every frame so far, with videos not yet started
    assumed as long as the average one seen.
    """

    def __init__(self, clock: Callable[[], float] = time.perf_counter) -> None:
        self._clock = clock
        self.start_batch(0)

    def start_batch(self, total_videos: int) -> None:
        self._total_videos = total_videos
        self._index = -1
        self._done_s = 0.0  # processing time of finished videos
        self._done_frames = 0
        self._lengths: dict[int, int] = {}  # frame count of each video seen
        self._video_start: float | None = None
        self._frames = 0
        self._frames_total = 0

    def start_video(self, index: int) -> None:
        """A new video began; the previous one's frames join the batch rate."""
        self._bank()
        self._index = index
        self._video_start = self._clock()
        self._frames = 0
        self._frames_total = 0

    def frames(self, done: int, total: int) -> None:
        if self._video_start is None:
            return
        if done < self._frames:
            # A second pass over the same video (its pups) restarts the count:
            # bank the first, so neither pass's rate is mixed into the other.
            self._bank()
            self._video_start = self._clock()
        self._frames = done
        self._frames_total = total
        if total:
            self._lengths[self._index] = max(total, self._lengths.get(self._index, 0))

    def _bank(self) -> None:
        if self._video_start is not None and self._frames:
            self._done_s += self._clock() - self._video_start
            self._done_frames += self._frames
        self._video_start = None
        self._frames = 0

    def _elapsed(self) -> float:
        return 0.0 if self._video_start is None else self._clock() - self._video_start

    def video_seconds_left(self) -> float | None:
        elapsed = self._elapsed()
        if not self._frames or not self._frames_total or elapsed < _SETTLE_S:
            return None
        return elapsed / self._frames * max(self._frames_total - self._frames, 0)

    def batch_seconds_left(self) -> float | None:
        current = self.video_seconds_left()
        if current is None:
            return None
        frames = self._done_frames + self._frames
        per_frame = (self._done_s + self._elapsed()) / frames
        typical = sum(self._lengths.values()) / len(self._lengths)
        still_to_start = max(self._total_videos - self._index - 1, 0)
        return current + per_frame * typical * still_to_start
