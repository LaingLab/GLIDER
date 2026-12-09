"""One session as lanes on a single time axis.

The event log has always held everything a hardware raster needs — every
pin edge and every commanded write, timestamped against a session epoch
the other recorders share. Nothing had drawn it. This builds the lanes;
:mod:`glider.gui.review.timeline` draws them.

Qt-free on purpose, in the same way :mod:`glider.analysis.behavior.session_view`
is: the axis arithmetic and the lane building are the parts worth testing,
and neither needs a display.

Everything here is in **flow-relative milliseconds** — t=0 is
StartExperiment, matching what an analyst already reasons in. Events that
predate flow start (device initialisation, which is exactly when a rig is
most likely to be left in the wrong state) carry negative times and are
drawn rather than clipped.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from glider.analysis.behavior.session_view import SessionView
    from glider.analysis.session import Session

logger = logging.getLogger(__name__)

__all__ = [
    "BehaviorLane",
    "FrameMap",
    "Lane",
    "LaneSummary",
    "Marker",
    "Segment",
    "Timeline",
    "build_frame_map",
    "build_timeline",
    "describe_summary",
    "describe_value",
    "format_ms",
    "hardware_in_range",
    "hardware_lanes",
    "is_binary",
    "lane_role",
    "rate_at",
    "value_at",
]


@dataclass(frozen=True)
class FrameMap:
    """Frame index to flow-relative milliseconds, and back.

    Args:
        frames: Frame indices, sorted ascending, one per known sample.
        ms: The flow-relative time of each of those frames.
        source: ``"tracking"`` for the empirical per-frame map,
            ``"frame_rate"`` for the nominal-rate estimate.
    """

    frames: np.ndarray
    ms: np.ndarray
    source: str

    def ms_of(self, frame: int) -> float:
        """When ``frame`` happened. Clamps outside the known range."""
        return float(np.interp(float(frame), self.frames, self.ms))

    def frame_at(self, ms: float) -> int:
        """The first frame at or after ``ms``. Clamps outside the known range.

        A ceiling, not a rounding: a time landing between two frames resolves
        to the later one. Callers depend on that — the bar's column edges are
        half-open spans, and rounding to the nearer frame would let two
        adjacent columns claim the same one.

        Interpolated between knots, as :meth:`ms_of` is. Picking the next
        *knot* instead sent every time on a two-knot frame-rate map to the
        last frame, so every click on the timeline landed there.
        """
        if len(self.frames) == 0:
            return 0
        exact = float(np.interp(float(ms), self.ms, self.frames))
        # A hair under a whole frame is that frame: float error in ms_of's
        # round trip must not push a frame's own time to the next one.
        return int(np.ceil(exact - 1e-6))


def build_frame_map(session: Session, flow_offset_ms: float = 0.0) -> FrameMap | None:
    """The frame/time mapping for a session, or None if it has neither.

    Resolved in order:

    1. The tracking CSV's own ``frame`` and ``elapsed_ms`` columns. This is
       an empirical map and stays correct across dropped frames, which a
       nominal-rate calculation does not — a dropped frame shifts every
       later frame by one in the nominal version and by nothing here.
    2. :attr:`Session.frame_rate` against the frame index, for a recording
       whose tracking is too thin for (1).
    3. Neither: ``None``. The caller draws no hardware lanes, which is
       correct rather than degraded — an ethogram-only session has no
       hardware data to place on a time axis.

    Args:
        session: The loaded recording.
        flow_offset_ms: Session-elapsed ms of flow start, subtracted from
            every time so the result is flow-relative.
    """
    tracking = session.tracking
    # Video frame 0's value in the tracking's own numbering (see
    # _first_tracked_frame; a "# Frame Index: video" file is already video).
    video_zero = _first_tracked_frame(tracking, getattr(session, "metadata", None))
    anchor_ms = 0.0
    if not tracking.empty and {"frame", "elapsed_ms"}.issubset(tracking.columns):
        pairs = tracking[["frame", "elapsed_ms"]].apply(pd.to_numeric, errors="coerce").dropna()
        # Several objects in one frame share a timestamp; one row per frame.
        pairs = pairs.drop_duplicates(subset="frame").sort_values("frame")
        frames = pairs["frame"].to_numpy(dtype=float)
        ms = pairs["elapsed_ms"].to_numpy(dtype=float)
        if len(ms):
            anchor_ms = float(ms[0]) - (float(frames[0]) - video_zero) * (
                1000.0 / session.frame_rate if session.frame_rate else 0.0
            )
        # np.interp needs rising times. A clock step back mid-run repeats or
        # reverses a stretch of stamps; only those rows are set aside, and the
        # rest of the map stays empirical rather than all of it falling back
        # to the nominal rate.
        rising = ms > np.maximum.accumulate(np.concatenate([[-np.inf], ms[:-1]]))
        if len(ms) and not rising.all():
            logger.warning(
                "tracking elapsed_ms steps backwards at %d frame(s); timing those "
                "frames from their neighbours",
                int((~rising).sum()),
            )
            frames, ms = frames[rising], ms[rising]
        if len(ms) >= 2:
            return FrameMap(frames=frames, ms=ms - flow_offset_ms, source="tracking")

    fps = session.frame_rate
    if fps:
        # The first logged frame is video index 0, whether the logger counted
        # from 0 or 1 -- as in the tracking map above -- at the time the
        # tracking says it was, not at 0: hardware and flow-relative epochs
        # would otherwise sit off the video by the camera's start-up delay.
        first = float(video_zero)
        last = first + 1.0
        if not tracking.empty and "frame" in tracking.columns:
            last = max(last, float(pd.to_numeric(tracking["frame"], errors="coerce").max()))
        frames = np.array([first, last])
        return FrameMap(
            frames=frames,
            ms=anchor_ms + (frames - first) / fps * 1000.0 - flow_offset_ms,
            source="frame_rate",
        )

    return None


#: Full-scale value per pin type, for turning a written value into a bar
#: height. Normalising by each lane's own observed maximum instead would be
#: marginally cheaper and would draw a PWM that never exceeded 10 as full
#: brightness — same amount of code, wrong picture.
_PIN_FULL_SCALE = {
    "DIGITAL": 1.0,
    "PWM": 255.0,
    "SERVO": 180.0,
    "ANALOG": 1023.0,
}


@dataclass(frozen=True)
class Segment:
    """A device holding one value over a span of time."""

    start_ms: float
    end_ms: float
    value: float
    level: float  # 0.0-1.0, for bar height


@dataclass(frozen=True)
class Marker:
    """An instant with no level — a non-numeric event value."""

    at_ms: float
    label: str


@dataclass(frozen=True)
class Lane:
    """One row of the raster."""

    key: str
    label: str
    board_id: str
    segments: list[Segment]
    markers: list[Marker]
    pin_type: str = ""
    # "input" when the device reported changes (input_change rows), so the
    # timeline can colour what the rig *sensed* apart from what it *drove*.
    direction: str = "output"

    @cached_property
    def starts_ms(self) -> np.ndarray:
        """Segment start times, for bisecting. Segments are built in time order."""
        return np.array([s.start_ms for s in self.segments], dtype=float)

    @cached_property
    def ends_ms(self) -> np.ndarray:
        return np.array([s.end_ms for s in self.segments], dtype=float)

    @cached_property
    def values(self) -> np.ndarray:
        return np.array([s.value for s in self.segments], dtype=float)

    @cached_property
    def binary(self) -> bool:
        """Whether the lane only ever held 0 and 1 -- a switch, drawn as blocks."""
        return self.pin_type in ("", "DIGITAL") and all(
            s.value in (0.0, 1.0) for s in self.segments
        )

    @cached_property
    def rising_ms(self) -> np.ndarray:
        """When the value went from zero (or nothing) to above zero."""
        rises, previous = [], 0.0
        for segment in self.segments:
            if segment.value > 0 >= previous:
                rises.append(segment.start_ms)
            previous = segment.value
        return np.array(rises, dtype=float)


def _cell(value) -> str:
    """A CSV cell as text.

    Two shapes have to be flattened. Empty cells arrive as NaN rather than
    "". And a column that mixes blanks with numbers — `pin` does, because
    flow_marker rows leave it empty — is inferred as float64, so pin 7
    arrives as 7.0 and would otherwise name a lane "board0:pin7.0".
    """
    if value is None:
        return ""
    if isinstance(value, float):
        if value != value:  # NaN
            return ""
        if value.is_integer():
            return str(int(value))
    text = str(value)
    return "" if text in ("nan", "NaN", "<NA>", "None") else text.strip()


def _full_scale(pin_types: list[str], observed_max: float) -> float:
    """The value that should draw as a full-height bar.

    The pin type's known range when there is one, except where the lane
    actually exceeded it — a 12-bit board reads an ANALOG pin to 4095, and
    clipping that at the 10-bit 1023 would draw the whole session as one
    saturated row.
    """
    for pin_type in pin_types:
        full = _PIN_FULL_SCALE.get(pin_type.upper())
        if full is not None:
            return full if observed_max <= full else observed_max
    return observed_max if observed_max > 0 else 1.0


def hardware_lanes(
    session: Session,
    flow_offset_ms: float = 0.0,
    end_ms: float | None = None,
) -> list[Lane]:
    """One lane per device, from the event log.

    Each event sets its device's value and that value holds until the
    device's next event — a zero-order hold. One rule covers digital, PWM
    and servo: a digital pin gives full-height blocks and a PWM ramp gives
    stepped ones, without a branch per pin type.

    Args:
        session: The loaded recording.
        flow_offset_ms: Session-elapsed ms of flow start, subtracted from
            every event time.
        end_ms: Where the last held value stops. Defaults to the last
            event's own time, which draws it as zero-width.
    """
    events = session.events
    if events.empty:
        return []

    rows = events[events["source"] != "flow_marker"].copy()
    if rows.empty:
        return []

    rows["_ms"] = rows["elapsed_ms"].astype(float) - flow_offset_ms
    rows["_device"] = [_cell(v) for v in rows["device_id"]]
    rows["_board"] = [_cell(v) for v in rows["board_id"]]
    rows["_pin"] = [_cell(v) for v in rows["pin"]]
    rows["_pin_type"] = [_cell(v) for v in rows["pin_type"]]
    rows["_source"] = [_cell(v) for v in rows["source"]]
    # A write the logger could not tie to a device goes to the device that
    # other rows on the same board and pin name, so the pin is one lane under
    # one name: otherwise whether it was "LED" or "board0:pin5" -- and so its
    # hw_* column in a cohort export -- turned on which rows happened to name it.
    named = {
        (board, pin): device
        for device, board, pin in zip(rows["_device"], rows["_board"], rows["_pin"], strict=True)
        if device and pin
    }
    rows["_device"] = [
        device or named.get((board, pin), "")
        for device, board, pin in zip(rows["_device"], rows["_board"], rows["_pin"], strict=True)
    ]
    # A board-level write with no resolved device still deserves a row.
    rows["_key"] = [
        device or f"{board}:pin{pin}"
        for device, board, pin in zip(rows["_device"], rows["_board"], rows["_pin"], strict=True)
    ]
    rows = rows.sort_values("_ms", kind="stable")

    tail = end_ms if end_ms is not None else float(rows["_ms"].max())

    lanes: list[Lane] = []
    for key, group in rows.groupby("_key", sort=False):
        times = group["_ms"].to_numpy(dtype=float)
        markers: list[Marker] = []
        levels: list[tuple[float, float]] = []  # (ms, numeric value)

        for ms, raw in zip(times, group["value"], strict=True):
            text = _cell(raw)
            if not text:
                # The event logger writes "" for a None value, not a
                # missing cell — neither a level nor a marker for that.
                continue
            try:
                levels.append((float(ms), float(text)))
            except ValueError:
                markers.append(Marker(at_ms=float(ms), label=text))

        observed_max = max((v for _, v in levels), default=0.0)
        full = _full_scale(list(dict.fromkeys(group["_pin_type"])), observed_max)

        segments = [
            Segment(
                start_ms=ms,
                # The last segment ends at `tail` unless that end would
                # precede its own start — a session can legitimately end
                # before its last event (camera stops before the flow
                # tears down), and a negative span draws as an inverted
                # or invisible rect.
                end_ms=(levels[i + 1][0] if i + 1 < len(levels) else max(tail, ms)),
                value=value,
                level=max(0.0, min(1.0, value / full)),
            )
            for i, (ms, value) in enumerate(levels)
        ]

        pin_types = [t for t in dict.fromkeys(group["_pin_type"]) if t]
        direction = "input" if any(s.startswith("input") for s in group["_source"]) else "output"
        label = _cell(group["_device"].iloc[0]) or str(key)
        lanes.append(
            Lane(
                key=str(key),
                label=label,
                board_id=_cell(group["_board"].iloc[0]),
                segments=segments,
                markers=markers,
                pin_type=pin_types[0].upper() if pin_types else "",
                direction=direction,
            )
        )

    lanes.sort(key=lambda lane: (lane.board_id, lane.key))
    return lanes


@dataclass(frozen=True)
class BehaviorLane:
    """Per-frame behaviour labels, and where they came from.

    Deliberately not converted to :class:`Segment` runs. The bar resolves
    behaviour per *pixel column* by majority rather than drawing one rect
    per run, because a five-minute session holds ~9000 rows against ~2000
    pixels and sub-pixel rects blend by coverage — which is what made
    every colour on the old bar an average of several behaviours.
    """

    source: str  # "ethogram" | "tracking"
    labels: list[str]
    frames: np.ndarray


@dataclass(frozen=True)
class Timeline:
    """Everything drawable about one session, on one flow-relative axis."""

    lanes: list[Lane]
    behavior: list[BehaviorLane]
    frame_map: FrameMap | None
    flow_start_ms: float | None
    flow_end_ms: float | None
    start_ms: float
    end_ms: float


def _flow_elapsed(session: Session, marker: str) -> float | None:
    """Session-elapsed ms of a flow marker, or None if it never fired."""
    events = session.events
    if events.empty:
        return None
    hit = events[(events["source"] == "flow_marker") & (events["value"] == marker)]
    if hit.empty:
        return None
    return float(hit["elapsed_ms"].iloc[0])


def _first_tracked_frame(tracking, metadata: dict | None = None) -> int:
    """1 when the logger numbered this recording's frames from 1, else 0.

    The rule :meth:`SessionView.from_recording` uses for ``first_video_frame``:
    the tracking logger does ``_frame_count += 1`` before its first write,
    while an ethogram counts video indices from 0. A file whose
    ``# Frame Index`` header says ``video`` already holds video indices.
    """
    import pandas as pd

    if tracking.empty or "frame" not in tracking.columns:
        return 0
    if str((metadata or {}).get("Frame Index", "")).strip().lower() == "video":
        return 0
    frames = pd.to_numeric(tracking["frame"], errors="coerce").dropna()
    return 1 if len(frames) and frames.min() >= 1 else 0


def build_timeline(session: Session | None, view: SessionView | None = None) -> Timeline:
    """Assemble a session into lanes on one axis.

    Args:
        session: A loaded recording, or None for an ethogram-only view.
        view: An optional :class:`~glider.analysis.behavior.session_view.SessionView`,
            contributing the classifier ethogram as its own behaviour lane.

    A live recording carries ``behavioral_state`` in its tracking CSV and a
    behaviour apply-run produces a classifier ethogram. These are different
    things at different quality, so when both are present they stay two
    lanes. Collapsing them would misrepresent provenance.
    """
    behavior: list[BehaviorLane] = []
    if view is not None and view.has_labels:
        behavior.append(
            BehaviorLane(source="ethogram", labels=list(view.labels), frames=view.frames)
        )

    if session is None:
        return Timeline(
            lanes=[],
            behavior=behavior,
            frame_map=None,
            flow_start_ms=None,
            flow_end_ms=None,
            start_ms=0.0,
            end_ms=0.0,
        )

    flow_start_elapsed = _flow_elapsed(session, "start")
    flow_end_elapsed = _flow_elapsed(session, "end")
    offset = flow_start_elapsed or 0.0

    frame_map = build_frame_map(session, offset)
    if flow_start_elapsed is None and frame_map is not None:
        # No flow start, so the ruler counts from the video ("video_start"),
        # as an ethogram-only session of the same cohort does: frame 0 at 0,
        # not at the recorders' shared epoch plus the camera's start-up delay.
        # Otherwise a cohort range lands that delay apart in the two.
        first = _first_tracked_frame(session.tracking, getattr(session, "metadata", None))
        period = 1000.0 / session.frame_rate if session.frame_rate else 0.0
        # Extrapolated back when the first row is later than the first frame
        # (nothing was tracked at the very start): ms_of would clamp there.
        offset = frame_map.ms_of(first) - max(0.0, frame_map.frames[0] - first) * period
        frame_map = FrameMap(
            frames=frame_map.frames, ms=frame_map.ms - offset, source=frame_map.source
        )
    # One timeline, one numbering -- the view's, since its playhead, selection
    # and ethogram lane all speak it. An ethogram counts video indices from 0
    # and the logger from 1, so without this ethogram frame n was drawn at
    # the time of video frame n - 1 and every device sat a frame off the video.
    shift = 0
    if view is not None:
        shift = (
            _first_tracked_frame(session.tracking, getattr(session, "metadata", None))
            - view.first_video_frame
        )
    if shift and frame_map is not None:
        frame_map = FrameMap(
            frames=frame_map.frames - shift, ms=frame_map.ms, source=frame_map.source
        )

    tracking = session.tracking
    if not tracking.empty and "behavioral_state" in tracking.columns:
        # A multi-subject recording has one tracking row per object per
        # frame, all sharing a frame number. Deduping across objects (as a
        # single global drop_duplicates would) silently keeps whichever
        # object's row happens to sort first and discards the rest — so
        # group by object_id *before* deduping, and only dedup within one
        # object's own rows, where it is safe because a single object has
        # exactly one row per frame. An older/hand-made CSV without an
        # object_id column at all falls back to one lane, unchanged — and
        # so does one whose object_id column is present but entirely
        # empty, since there is then nothing to group by.
        object_ids = []
        if "object_id" in tracking.columns:
            ids = pd.to_numeric(tracking["object_id"], errors="coerce")
            real = tracking[ids >= 0]
            pairs = real[["frame", "object_id"]].drop_duplicates()
            # The live tracker issues a new id after a detection loss, so one
            # animal is ids 0, 1, 2... over a session. Ids are separate animals
            # only when two share a frame -- the rule SessionView uses too.
            if pairs["frame"].duplicated().any():
                object_ids = sorted(tracking["object_id"].dropna().unique())
            elif len(real):
                tracking = real
        if not object_ids:
            object_ids = [None]

        # "multi_object" is decided by how many objects actually produced
        # a lane, not by how many distinct object_id values exist.
        # tracking_logger.py writes object_id=-1 with a blank
        # behavioral_state for motion-only/heartbeat rows; that id never
        # survives the per-object dropna() below, but counting raw ids
        # would still see it and wrongly rename a single real subject's
        # lane to "tracking[0]". Counting surviving lanes instead needs no
        # knowledge of sentinel values, so a future sentinel id — or a
        # second object whose behavioral_state is entirely blank — can't
        # reintroduce the same bug.
        per_object_frames = []
        for object_id in object_ids:
            obj_tracking = (
                tracking if object_id is None else tracking[tracking["object_id"] == object_id]
            )
            per_frame = obj_tracking[["frame", "behavioral_state"]].dropna()
            per_frame = per_frame.drop_duplicates(subset="frame").sort_values("frame")
            if len(per_frame):
                per_object_frames.append((object_id, per_frame))

        multi_object = len(per_object_frames) > 1
        for object_id, per_frame in per_object_frames:
            source = "tracking" if not multi_object else f"tracking[{int(object_id)}]"
            behavior.append(
                BehaviorLane(
                    source=source,
                    labels=[str(v) for v in per_frame["behavioral_state"]],
                    frames=per_frame["frame"].to_numpy(dtype=int) - shift,
                )
            )

    # The axis spans everything drawable. A session with device-init writes
    # 30s before flow start shows those 30s: unlike a windowed ethogram's
    # empty lead-in, a pre-flow region holds content, and it answers the
    # most common question a hardware session raises — was a device already
    # in the wrong state before the run began.
    candidates_start = [0.0]
    candidates_end = [0.0]
    if frame_map is not None and len(frame_map.ms):
        candidates_start.append(float(frame_map.ms[0]))
        candidates_end.append(float(frame_map.ms[-1]))
    if not session.events.empty:
        event_ms = session.events["elapsed_ms"].astype(float) - offset
        candidates_start.append(float(event_ms.min()))
        candidates_end.append(float(event_ms.max()))
    if flow_end_elapsed is not None:
        candidates_end.append(flow_end_elapsed - offset)

    start_ms = min(candidates_start)
    end_ms = max(candidates_end)

    return Timeline(
        lanes=hardware_lanes(session, offset, end_ms),
        behavior=behavior,
        frame_map=frame_map,
        flow_start_ms=None if flow_start_elapsed is None else 0.0,
        flow_end_ms=None if flow_end_elapsed is None else flow_end_elapsed - offset,
        start_ms=start_ms,
        end_ms=end_ms,
    )


# ---------------------------------------------------------------------------
# Questions the review window asks of a lane
# ---------------------------------------------------------------------------


def value_at(lane: Lane, ms: float) -> float | None:
    """The value ``lane`` held at ``ms``, or None before its first level.

    Zero-order hold, the same rule the segments are built with.
    """
    index = int(np.searchsorted(lane.starts_ms, float(ms), side="right")) - 1
    return None if index < 0 else lane.segments[index].value


def rate_at(lane: Lane, ms: float, window_ms: float = 1000.0) -> float | None:
    """Pulses per second around ``ms``, when the lane is being pulsed.

    Needs two rising edges inside the window: one edge is a switch, not a train.
    """
    edges = lane.rising_ms
    lo, hi = np.searchsorted(edges, [ms - window_ms / 2, ms + window_ms / 2])
    inside = edges[lo:hi]
    if len(inside) < 2 or inside[-1] <= inside[0]:
        return None
    return (len(inside) - 1) / (inside[-1] - inside[0]) * 1000.0


def is_binary(lane: Lane) -> bool:
    """Whether the lane only ever held 0 and 1 (see :attr:`Lane.binary`)."""
    return lane.binary


def lane_role(lane: Lane) -> str:
    """``"input"``, ``"motor"`` or ``"output"`` -- what colour the lane draws in."""
    if lane.direction == "input":
        return "input"
    if lane.pin_type in ("PWM", "SERVO"):
        return "motor"
    return "output"


def describe_value(lane: Lane, ms: float) -> tuple[str, bool]:
    """What a track header shows for ``lane`` at the playhead: (text, active).

    A pulse train reads as its rate rather than as the instantaneous level, so
    the header does not flicker ON/OFF ten times a second during playback.
    """
    value = value_at(lane, ms)
    if value is None:
        return "—", False
    if is_binary(lane):
        rate = rate_at(lane, ms)
        if rate is not None:
            return f"ON · {rate:.0f} Hz", True
        return ("ON", True) if value > 0 else ("OFF", False)
    text = f"{value:g}°" if lane.pin_type == "SERVO" else f"{value:g}"
    return text, value > 0


@dataclass(frozen=True)
class LaneSummary:
    """What one device did inside a selected range."""

    key: str
    label: str
    pin_type: str
    binary: bool
    on_ms: float
    rising_edges: int
    changes: list[tuple[float, float, float]]  # (ms, from, to), at most five
    n_changes: int
    value_at_start: float | None
    first_rise_ms: float | None


_MAX_CHANGES = 5


def hardware_in_range(lanes: list[Lane], start_ms: float, end_ms: float) -> list[LaneSummary]:
    """Per device: time on, pulses, and value changes inside ``[start_ms, end_ms)``.

    A device that did nothing in the range and held nothing above zero is left
    out, so the inspector lists what happened rather than every pin on the rig.
    """
    out: list[LaneSummary] = []
    for lane in lanes:
        on = sum(
            max(0.0, min(s.end_ms, end_ms) - max(s.start_ms, start_ms))
            for s in lane.segments
            if s.value > 0
        )
        edges = lane.rising_ms
        inside = edges[(edges >= start_ms) & (edges < end_ms)]
        changes: list[tuple[float, float, float]] = []
        previous = None
        for segment in lane.segments:
            moved = previous is not None and segment.value != previous
            if moved and start_ms <= segment.start_ms < end_ms:
                changes.append((segment.start_ms, previous, segment.value))
            previous = segment.value
        if on <= 0 and not changes:
            continue
        out.append(
            LaneSummary(
                key=lane.key,
                label=lane.label,
                pin_type=lane.pin_type,
                binary=is_binary(lane),
                on_ms=on,
                rising_edges=len(inside),
                changes=changes[:_MAX_CHANGES],
                n_changes=len(changes),
                value_at_start=value_at(lane, start_ms),
                first_rise_ms=float(inside[0]) if len(inside) else None,
            )
        )
    return out


def format_ms(ms: float) -> str:
    """Flow-relative time as ``m:ss.s``, negative before flow start."""
    sign = "-" if ms < 0 else ""
    minutes, tenths = divmod(round(abs(ms) / 100.0), 600)
    return f"{sign}{minutes}:{tenths / 10:04.1f}"


def describe_summary(summary: LaneSummary) -> str:
    """One line for the inspector's Hardware section."""
    if summary.binary:
        on_s = summary.on_ms / 1000.0
        if summary.rising_edges == 1 and summary.first_rise_ms is not None and on_s < 1.0:
            return f"1× at {format_ms(summary.first_rise_ms)}"
        if summary.rising_edges > 1:
            return f"{on_s:.1f} s on · {summary.rising_edges} pulses"
        return f"{on_s:.1f} s on"
    unit = "°" if summary.pin_type == "SERVO" else ""
    if not summary.changes:
        return f"held {summary.value_at_start or 0:g}{unit}"
    at, before, after = summary.changes[0]
    text = f"{before:g}{unit} → {after:g}{unit} at {format_ms(at)}"
    more = summary.n_changes - 1
    return text + (f" (+{more} more)" if more > 0 else "")
