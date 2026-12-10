"""Time-left estimates for long jobs: "about 9 min left".

Used by the Animal Annotator's training (per epoch) and frame extraction (per
sampled frame), and meant for any other count-based job, such as Batch Pose.

:class:`EtaTracker` times completed steps with :func:`time.perf_counter`, not
:func:`time.monotonic`: on Windows the latter ticks every 15.6 ms, which is
fine for epochs but not for fast steps, and there is no reason to have two
clocks. It says nothing until at least one step has finished since it
started watching: before that there is no rate to go on, and a guess from
start-up time (loading weights, caching the dataset) would be wildly off.

Qt-free, so it can be tested without a display.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable

__all__ = ["EtaTracker", "format_eta"]


def format_eta(seconds: float | None) -> str:
    """``seconds`` left as plain words, or "" when there is no estimate.

    Rounded to what is worth reading: "less than a minute left", "about 9 min
    left", "about 2 h 15 min left". Precision past that would be false -- the
    estimate is an average and the next step can be slower.
    """
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return ""
    if seconds < 60:
        return "less than a minute left"
    minutes = round(seconds / 60)
    if minutes < 90:
        return f"about {minutes} min left"
    hours, minutes = divmod(minutes, 60)
    if minutes == 0:
        return f"about {hours} h left"
    return f"about {hours} h {minutes} min left"


class EtaTracker:
    """Estimates time left from wall-clock time per completed step.

    Call :meth:`update` with ``(done, total)`` whenever progress is reported;
    repeated reports of the same ``done`` are fine (a training log repeats
    its epoch line on every batch). Call :meth:`reset` when a new job, or a
    new phase with its own count, starts.

    Args:
        clock: Seconds as a float; :func:`time.perf_counter` unless a test
            supplies its own.
    """

    def __init__(self, clock: Callable[[], float] = time.perf_counter):
        self._clock = clock
        self.reset()

    def reset(self) -> None:
        #: ``(done, time)`` when the tracker first saw progress.
        self._start: tuple[int, float] | None = None
        #: ``(done, time)`` when ``done`` last went up.
        self._last: tuple[int, float] | None = None

    def update(self, done: int, total: int) -> float | None:
        """Seconds left, or None until a step has completed since watching began."""
        now = self._clock()
        if self._last is None or done < self._last[0]:
            # First report, or the count went backwards (a new phase): start over.
            self._start = self._last = (done, now)
            return None
        if done > self._last[0]:
            self._last = (done, now)
        start_done, start_time = self._start
        last_done, last_time = self._last
        if last_done <= start_done:
            return None
        per_step = (last_time - start_time) / (last_done - start_done)
        # Time already spent on the step in progress counts against the estimate,
        # so the number keeps falling between steps instead of sitting still.
        return max(0.0, (total - last_done) * per_step - (now - last_time))

    def text(self, done: int, total: int) -> str:
        """:meth:`update`, formatted: "about 9 min left", or "" with no estimate yet."""
        return format_eta(self.update(done, total))
