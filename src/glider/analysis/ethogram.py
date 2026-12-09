"""
Ethogram primitives — reduce per-frame behavioral_state into intervals.

The tracking CSV already labels each frame with a ``behavioral_state``
string (whatever the CV pipeline emits — typically ``"resting"``,
``"active"``, ``"locomotion"``, ``"unknown"``, etc.). For analysis we
want *intervals*: contiguous runs of the same state collapsed to a
``(start_ms, end_ms, duration_ms)`` tuple, ready for plotting as a
strip chart or computing bout statistics.

This module is intentionally minimal — the heavy lifting is delegated
to pandas/numpy. Higher-level stats (bout distributions, transition
matrices, dwell time per state) are layered on top in subsequent
phases.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from glider.analysis._io import select_object

#: A pause longer than this many sample periods is a tracking gap, not a slow
#: frame. Short drops (a frame or two lost to CV load) are still bridged; a
#: real loss of the animal is not charged to the state it was last seen in.
TRACKING_GAP_PERIODS = 5.0

# Empty-interval template so callers don't special-case "no tracking".
_EMPTY_INTERVALS = pd.DataFrame(columns=["object_id", "state", "start_ms", "end_ms", "duration_ms"])


def compute_intervals(
    tracking: pd.DataFrame,
    *,
    object_id: int | None = 0,
    state_col: str = "behavioral_state",
    time_col: str = "flow_elapsed_ms",
    include_pre_flow: bool = False,
    gap_periods: float | None = None,
) -> pd.DataFrame:
    """Run-length encode behavioral states into intervals.

    Filters to one object (most experiments have a single subject), drops
    pre-flow frames by default (frames captured during setup, before the
    flow anchor was set, have empty ``flow_elapsed_ms``), and collapses
    consecutive frames sharing the same state into one row.

    Args:
        tracking: Tracking DataFrame (as loaded by ``Session.tracking``).
        object_id: Which tracked object to ethogram. ``None`` is the one
            animal across every track the tracker gave it (see
            ``select_object``); it raises when two objects share a frame.
        state_col: Column to RLE. Defaults to ``behavioral_state``.
        time_col: Time axis for ``start_ms``/``end_ms``. Defaults to
            ``flow_elapsed_ms`` (analyst-friendly — t=0 at flow start);
            use ``elapsed_ms`` for session-relative time.
        include_pre_flow: When True, also include frames captured before
            ``set_flow_anchor`` was called. Their ``flow_elapsed_ms`` is
            NaN, so if ``time_col="flow_elapsed_ms"`` you'll get NaN
            start/end. Mostly useful for diagnostics, not analysis.
        gap_periods: When set, a pause between samples longer than this many
            median sample periods ends the run there: the state is not
            charged with the time the animal was not tracked, and the gap
            stays a gap (the intervals around it are not contiguous). None
            bridges every pause, as before.

    Returns:
        DataFrame with columns ``object_id, state, start_ms, end_ms,
        duration_ms``. One row per contiguous run. Empty DataFrame if
        the requested object isn't present.
    """
    if tracking.empty or state_col not in tracking.columns:
        return _EMPTY_INTERVALS.copy()

    obj_df = select_object(tracking, object_id)
    if obj_df.empty:
        return _EMPTY_INTERVALS.copy()

    if not include_pre_flow and time_col == "flow_elapsed_ms":
        obj_df = obj_df.dropna(subset=["flow_elapsed_ms"])
        if obj_df.empty:
            return _EMPTY_INTERVALS.copy()

    # Sort by time so RLE is meaningful even if upstream wrote out-of-order
    # (it doesn't, but be defensive — analysts sometimes merge files).
    obj_df = obj_df.sort_values(time_col).reset_index(drop=True)

    states = obj_df[state_col].astype("string").fillna("unknown").to_numpy()
    times = obj_df[time_col].to_numpy()

    period = float(np.median(np.diff(times))) if len(times) > 1 else 0.0
    if gap_periods is not None and period > 0:
        gap = np.diff(times) > gap_periods * period
    else:
        gap = np.zeros(max(len(times) - 1, 0), dtype=bool)

    # Run-length encode: find indices where state changes, or tracking broke.
    change_points = np.flatnonzero((states[1:] != states[:-1]) | gap) + 1
    boundaries = np.concatenate([[0], change_points, [len(states)]])

    # ``end_ms`` is the moment the run *ended*, not the timestamp of its last
    # sample — i.e. intervals are half-open [start, end). Using the last
    # sample's own timestamp would charge a run of n samples only n-1 sample
    # periods, so every bout came out exactly one frame short, a single-sample
    # bout came out as 0 ms, and the durations summed to less than the
    # session. For every run but the final one that end is the next run's
    # start, which needs no assumption about the sampling rate; only the last
    # one needs a period, taken as the median gap so jitter cannot skew it.
    # A run that a tracking gap ends is given that one period too.
    rows = []
    for i in range(len(boundaries) - 1):
        start_idx = boundaries[i]
        next_idx = boundaries[i + 1]
        start_ms = times[start_idx]
        if next_idx < len(times) and not gap[next_idx - 1]:
            end_ms = times[next_idx]
        else:
            end_ms = times[next_idx - 1] + period
        rows.append(
            {
                "object_id": object_id,
                "state": states[start_idx],
                "start_ms": float(start_ms),
                "end_ms": float(end_ms),
                "duration_ms": float(end_ms - start_ms),
            }
        )

    return pd.DataFrame(rows, columns=["object_id", "state", "start_ms", "end_ms", "duration_ms"])


def compute_bouts(
    intervals: pd.DataFrame, *, state: str | None = None
) -> pd.Series | dict[str, pd.Series]:
    """Extract bout durations from interval-form data.

    A "bout" is one contiguous run of a single state — i.e., exactly one
    interval row. The histogram of bout durations per state is a standard
    ethology summary (gives you the mean/SD/distribution of how long the
    subject typically stays in each state before transitioning out).

    Args:
        intervals: Output of ``compute_intervals``.
        state: If specified, return only durations for this state as a
            Series. If None, return a dict ``{state: Series}`` covering
            every state present.

    Returns:
        ``Series`` of durations (ms) for the requested state, or a dict
        of one such Series per state.
    """
    if state is not None:
        sub = intervals[intervals["state"] == state]
        return sub["duration_ms"].reset_index(drop=True)

    return {
        s: group["duration_ms"].reset_index(drop=True) for s, group in intervals.groupby("state")
    }


#: The state a classifier emits when it declines to score a frame. It is the
#: absence of a label, not a behavior, so bout and transition statistics have
#: to exclude it — otherwise "how long does grooming last" is answered partly
#: by how often tracking dropped out.
UNSCORED = ""


def scored_only(intervals: pd.DataFrame, *, unscored: str = UNSCORED) -> pd.DataFrame:
    """Intervals with unscored gaps removed.

    Note this does NOT bridge across a gap: ``groom, unscored, groom`` stays
    two grooming bouts. Merging them would assert that the behavior continued
    through frames the classifier explicitly refused to label.
    """
    if intervals.empty or "state" not in intervals.columns:
        return intervals
    return intervals[intervals["state"] != unscored].reset_index(drop=True)


def compute_state_transitions(
    intervals: pd.DataFrame, *, unscored: str | None = UNSCORED
) -> pd.DataFrame:
    """Count transitions between consecutive states.

    For an interval sequence ``[resting, active, resting, locomotion]``
    the result is one row each for ``(resting → active)``, ``(active →
    resting)``, ``(resting → locomotion)``. Repeated transitions
    aggregate into the ``count`` column.

    ``unscored`` names the non-label a classifier emits for frames it would
    not score; transitions into or out of it are dropped, because neither
    end is a behavior. They are dropped rather than bridged: what happened
    across an unscored gap is exactly what is unknown. Pass ``None`` to keep
    every pair, which is what a hand-scored ethogram wants.

    Returns:
        DataFrame with columns ``from_state, to_state, count``. Empty
        for sequences with fewer than two intervals.
    """
    if len(intervals) < 2:
        return pd.DataFrame(columns=["from_state", "to_state", "count"])

    from_states = intervals["state"].iloc[:-1].reset_index(drop=True)
    to_states = intervals["state"].iloc[1:].reset_index(drop=True)
    pairs = pd.DataFrame({"from_state": from_states, "to_state": to_states})
    # Across a tracking gap the intervals do not meet, and what the animal did
    # in between is unknown: no transition is counted there either.
    pairs = pairs[_contiguous(intervals)]
    if unscored is not None:
        pairs = pairs[(pairs["from_state"] != unscored) & (pairs["to_state"] != unscored)]
    if pairs.empty:
        return pd.DataFrame(columns=["from_state", "to_state", "count"])
    return pairs.groupby(["from_state", "to_state"]).size().reset_index(name="count")


def _contiguous(intervals: pd.DataFrame) -> np.ndarray:
    """For each consecutive pair of intervals, whether the first ends where the
    second starts. Always true for intervals with no time columns."""
    n = max(len(intervals) - 1, 0)
    if not {"start_ms", "end_ms"} <= set(intervals.columns):
        return np.ones(n, dtype=bool)
    end = intervals["end_ms"].to_numpy(dtype=float)[:-1]
    start = intervals["start_ms"].to_numpy(dtype=float)[1:]
    return np.isclose(end, start) | np.isnan(end) | np.isnan(start)
