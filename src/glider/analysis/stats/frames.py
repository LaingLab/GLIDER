"""From the epoch table's tidy frame to the cells a test compares.

Two shapes: *between* (one epoch, the animals split by group) and *within*
(the same animals across epochs, as an animals x epochs matrix). Every animal
that cannot contribute is named with the reason, never silently dropped: a
reviewer reading "n = 7" when the cohort has 8 needs to know which one and why.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "PARTIAL_SLACK_S",
    "UNGROUPED",
    "Dropped",
    "between_cells",
    "clipped",
    "within_matrix",
]

#: The group of an animal with none in ``glider_project.json``.
UNGROUPED = "Ungrouped"

#: Seconds a range may fall short of the widest session's and still count as
#: full. ``start_s`` / ``end_s`` come from frame timestamps, so a full range's
#: edges land within about a frame of nominal, jitter included. The tidy frame
#: carries no frame rate, so allow 1.5 frame intervals at 15 fps, the slowest
#: rate the lab records; a session that ended mid-range is short by far more.
PARTIAL_SLACK_S = 1.5 / 15.0


@dataclass(frozen=True)
class Dropped:
    """An animal left out of a test, and why."""

    session: str
    reason: str


def _missing(value) -> bool:
    try:
        return value is None or math.isnan(float(value))
    except (TypeError, ValueError):
        return True


def _group(value) -> str:
    return UNGROUPED if value is None or str(value) in ("", "nan") else str(value)


def clipped(tidy: pd.DataFrame) -> pd.Series:
    """Why each row's range was cut short for its session, or ``""`` when full.

    An epoch is one span applied to every session, and a session that ended
    (or began filming) inside it is measured over less: its ``start_s`` /
    ``end_s`` say so. A total such as distance, time in a zone or entries then
    reads as a smaller value, and a latency past the cut is not there at all,
    so the row is not comparable with full ones. The widest session's span is
    taken as the range's full one.
    """
    reasons = pd.Series("", index=tidy.index, dtype=object)
    if tidy.empty or not {"start_s", "end_s", "range"} <= set(tidy.columns):
        return reasons
    width = pd.to_numeric(tidy["end_s"], errors="coerce") - pd.to_numeric(
        tidy["start_s"], errors="coerce"
    )
    full = width.groupby(tidy["range"]).transform("max")
    short = (width < full - PARTIAL_SLACK_S).fillna(False)
    for i in tidy.index[short]:
        reasons[i] = f"{tidy.at[i, 'range']} clipped: {width[i]:.1f} of {full[i]:.1f} s recorded"
    return reasons


def between_cells(
    tidy: pd.DataFrame,
    metric: str,
    epoch: str | None = None,
    *,
    include_partial: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, list[str]], list[Dropped]]:
    """The metric per group within one epoch.

    Returns ``(values, sessions, dropped)``: each group's values and the
    sessions they came from, in frame order, groups sorted by name with
    Ungrouped last. ``epoch`` None takes the frame as a single epoch.
    A session whose epoch was clipped (see :func:`clipped`) is dropped, and
    named, unless ``include_partial``.
    """
    tidy = tidy.reset_index(drop=True)
    cut = clipped(tidy)
    rows = tidy if epoch is None else tidy[tidy["range"] == epoch]
    values: dict[str, list[float]] = {}
    sessions: dict[str, list[str]] = {}
    dropped = []
    for i, row in rows.iterrows():
        value = row.get(metric)
        if _missing(value):
            where = f" in {epoch}" if epoch is not None else ""
            dropped.append(Dropped(str(row["session"]), f"no {metric}{where}"))
            continue
        if cut[i] and not include_partial:
            dropped.append(Dropped(str(row["session"]), cut[i]))
            continue
        group = _group(row.get("group"))
        values.setdefault(group, []).append(float(value))
        sessions.setdefault(group, []).append(str(row["session"]))
    order = sorted(values, key=lambda g: (g == UNGROUPED, g))
    return (
        {g: np.asarray(values[g], dtype=float) for g in order},
        {g: sessions[g] for g in order},
        dropped,
    )


def within_matrix(
    tidy: pd.DataFrame,
    metric: str,
    epochs: list[str],
    group: str | None = None,
    *,
    include_partial: bool = False,
) -> tuple[np.ndarray, list[str], list[Dropped]]:
    """The metric as an animals x epochs matrix, complete animals only.

    A within-subject test needs every animal in every epoch, so an animal
    missing any one is left out entirely (listwise), and named. So is one
    whose epoch was clipped (see :func:`clipped`), unless ``include_partial``.
    ``group`` restricts to one group's animals.
    """
    tidy = tidy.reset_index(drop=True)
    cut = clipped(tidy)
    rows = tidy[tidy["range"].isin(epochs)]
    if group is not None:
        rows = rows[rows["group"].map(_group) == group]
    table: dict[str, dict[str, float]] = {}
    short: dict[str, list[str]] = {}
    for i, row in rows.iterrows():
        cells = table.setdefault(str(row["session"]), {})
        value = row.get(metric)
        cells[str(row["range"])] = float("nan") if _missing(value) else float(value)
        if cut[i] and not include_partial:
            short.setdefault(str(row["session"]), []).append(cut[i])
    kept, matrix, dropped = [], [], []
    for session, cells in table.items():
        missing = [e for e in epochs if _missing(cells.get(e))]
        if missing:
            dropped.append(Dropped(session, f"no {metric} in {', '.join(missing)}"))
            continue
        if session in short:
            dropped.append(Dropped(session, "; ".join(short[session])))
            continue
        kept.append(session)
        matrix.append([cells[e] for e in epochs])
    out = np.asarray(matrix, dtype=float).reshape(len(kept), len(epochs))
    return out, kept, dropped
