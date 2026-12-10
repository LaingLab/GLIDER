"""A timed, hardware-free simulation of a flow, for Dry Run (LL-118).

The engine runs every Start Experiment (and every Timer) as its own task at
once, holds a Delay for its duration, repeats a Loop on its period, and stops
a box at its End. Dry Run used to show only the order nodes are reached, one
step per node and one Start after another. This module plays the flow on a
simulated clock instead, with the engine's rules, so the canvas lights the
way a real run would:

- every Start (and Timer and event source) begins at t=0, side by side;
- a Delay stays lit for its duration, a Loop for all its iterations;
- several wires out of one port run side by side, as the engine gathers them;
- a Sequence runs its outputs one after another;
- a Function Call runs its function's body, then moves on;
- an End stops its box (or, without boxes, the whole flow).

What it cannot know, it shows rather than guesses: a node with more than one
way out (a branch, a Wait For Input's triggered/timeout) follows all of them,
and an End reached that way lights but stops nothing, since in the real run
the other way may have been taken. An event source (a Zone or Behavior Input)
fires once, at the start, to show what it would set off.

No Qt here: the simulation is plain data, so it can be tested without a view.
The canvas side (``dry_run.DryRun``) advances it on a timer and lights nodes.
"""

from __future__ import annotations

import heapq
import itertools
from collections.abc import Iterator
from dataclasses import dataclass, field

#: Where a walk starts.
START_TYPES = ("StartExperiment",)
#: Only reached through a Function Call that names them.
FUNCTION_START_TYPES = ("StartFunction",)
#: More than one exec output, but each runs: not a choice between them.
ALL_OUTPUTS_RUN = ("Loop", "Sequence")
#: A Loop whose iteration takes no time at all would spin on one instant
#: forever. The engine would too, but a preview can't show that: give each
#: such iteration this long instead.
MIN_ITERATION_S = 0.05
#: Steps one advance() may take before handing back to the GUI.
MAX_STEPS_PER_ADVANCE = 20_000


@dataclass
class SimNode:
    """What the simulation needs to know about one node."""

    node_type: str
    settings: dict = field(default_factory=dict)
    #: Names of the node's exec output ports, in port order.
    exec_outputs: list[str] = field(default_factory=list)
    #: Whether the node has any exec input port (event sources have none).
    has_exec_input: bool = True


@dataclass
class SimGraph:
    """The flow, as nodes and the exec wires between them."""

    nodes: dict[str, SimNode] = field(default_factory=dict)
    #: (node id, exec output name) -> the nodes it is wired to.
    wires: dict[tuple[str, str], list[str]] = field(default_factory=dict)

    def targets(self, node_id: str, output: str) -> list[str]:
        return self.wires.get((node_id, output), [])

    def has_wire_out(self, node_id: str) -> bool:
        node = self.nodes[node_id]
        return any(self.targets(node_id, name) for name in node.exec_outputs)

    def box_of(self, start_id: str | None) -> str | None:
        """The box a Start node runs, or None."""
        if start_id is None or start_id not in self.nodes:
            return None
        box = str(self.nodes[start_id].settings.get("box") or "").strip()
        return box or None

    def function_body(self, name: str) -> str | None:
        """The Start Function node of the function called ``name``."""
        if not name:
            return None
        for nid, node in self.nodes.items():
            if (
                node.node_type in FUNCTION_START_TYPES
                and node.settings.get("function_name") == name
            ):
                return nid
        return None


@dataclass(frozen=True)
class SimEvent:
    """A node lighting up or going dark, at ``time`` seconds into the run."""

    time: float
    node_id: str
    active: bool
    #: The Start node whose chain this is (its box colour), or None.
    origin: str | None


# --- settings, read the way the nodes read them --------------------------------


def _number(settings: dict, key: str, default: float) -> float:
    try:
        return float(settings.get(key, default))
    except (TypeError, ValueError):
        return default


def delay_seconds(settings: dict) -> float:
    """A Delay node's duration in seconds."""
    duration = _number(settings, "duration", 1.0)
    if settings.get("unit") == "milliseconds":
        duration /= 1000.0
    return max(0.0, duration)


def timer_interval(settings: dict) -> float:
    """A Timer node's interval in seconds (at least 10 ms, as the node uses)."""
    interval = _number(settings, "interval", 1.0)
    if settings.get("unit") == "milliseconds":
        interval /= 1000.0
    return max(0.01, interval)


# --- the scheduler ----------------------------------------------------------------


class _Sleep:
    __slots__ = ("seconds",)

    def __init__(self, seconds: float):
        self.seconds = max(0.0, seconds)


class _Spawn:
    """Start these children now and resume when all of them have finished."""

    __slots__ = ("children",)

    def __init__(self, children: list):
        # Each child is ("node", node_id, speculative) or ("gen", factory).
        self.children = children


class _Task:
    __slots__ = ("gen", "group", "parent", "node", "entered", "waiting", "cancelled", "lit")

    def __init__(self, group: str | None, parent: _Task | None, node: str | None, now: float):
        self.gen: Iterator | None = None
        self.group = group
        self.parent = parent
        self.node = node
        self.entered = now
        self.waiting = 0
        self.cancelled = False
        self.lit: str | None = None


class FlowSimulator:
    """Plays a :class:`SimGraph` on a simulated clock.

    Call :meth:`start`, then :meth:`advance` with growing times; each call
    returns the lights that changed up to then. :attr:`done` once nothing is
    left running (a flow with a Timer or an endless Loop runs until stopped).
    """

    def __init__(self, graph: SimGraph):
        self._graph = graph
        self._heap: list = []
        self._seq = itertools.count()
        self._live: set[_Task] = set()
        self._lit_count: dict[str, int] = {}
        self._events: list[SimEvent] = []
        self._boxes_done: set[str] = set()
        self._started = False
        self.now = 0.0

    # -- public ----------------------------------------------------------------

    @property
    def done(self) -> bool:
        return self._started and not self._live

    @property
    def boxes(self) -> list[str]:
        """Box names of the flow's Starts, in no particular order, without repeats."""
        return sorted(
            {b for nid in self.start_nodes() if (b := self._graph.box_of(nid)) is not None}
        )

    @property
    def boxes_running(self) -> list[str]:
        return [b for b in self.boxes if b not in self._boxes_done]

    def start_nodes(self) -> list[str]:
        return [n for n, node in self._graph.nodes.items() if node.node_type in START_TYPES]

    def event_sources(self) -> list[str]:
        """Nodes that set things off by themselves: no exec input, a wire out."""
        return [
            nid
            for nid, node in self._graph.nodes.items()
            if not node.has_exec_input
            and node.node_type not in START_TYPES + FUNCTION_START_TYPES
            and self._graph.has_wire_out(nid)
        ]

    def start(self) -> None:
        """Everything that begins on its own begins now, side by side."""
        self._started = True
        for nid in self.start_nodes():
            self._launch(("node", nid, False), group=nid, parent=None)
        for nid in self.event_sources():
            self._launch(("node", nid, False), group=None, parent=None)

    def advance(self, until: float) -> list[SimEvent]:
        """Run everything due by ``until``; return the light changes, in order."""
        self._events = []
        steps = 0
        while self._heap and self._heap[0][0] <= until:
            when, _seq, task, value = heapq.heappop(self._heap)
            if task.cancelled:
                continue
            self.now = max(self.now, when)
            self._step(task, value)
            steps += 1
            if steps >= MAX_STEPS_PER_ADVANCE:
                return self._events  # the rest next time; time stays where it got to
        if not self.done:
            self.now = max(self.now, until)
        return self._events

    def next_time(self) -> float | None:
        """When the next thing happens, or None if nothing is scheduled."""
        while self._heap and self._heap[0][2].cancelled:
            heapq.heappop(self._heap)
        return self._heap[0][0] if self._heap else None

    def lit_nodes(self) -> list[str]:
        return [nid for nid, count in self._lit_count.items() if count > 0]

    # -- scheduling ------------------------------------------------------------

    def _push(self, when: float, task: _Task, value=None) -> None:
        heapq.heappush(self._heap, (when, next(self._seq), task, value))

    def _launch(self, child, group: str | None, parent: _Task | None) -> None:
        kind = child[0]
        if kind == "node":
            _kind, nid, speculative = child
            task = _Task(group, parent, nid, self.now)
            task.gen = self._node(task, nid, speculative)
        else:
            task = _Task(group, parent, None, self.now)
            task.gen = child[1](task)
        self._live.add(task)
        self._push(self.now, task)

    def _step(self, task: _Task, value) -> None:
        try:
            command = task.gen.send(value)
        except StopIteration:
            self._finish(task)
            return
        if isinstance(command, _Sleep):
            self._push(self.now + command.seconds, task)
        elif isinstance(command, _Spawn):
            if not command.children:
                self._push(self.now, task)
                return
            task.waiting = len(command.children)
            for child in command.children:
                self._launch(child, group=task.group, parent=task)
        else:  # pragma: no cover - a programming error in a node handler
            raise TypeError(f"unexpected command {command!r}")

    def _finish(self, task: _Task) -> None:
        self._unlight(task)
        self._live.discard(task)
        parent = task.parent
        if parent is not None and not parent.cancelled:
            parent.waiting -= 1
            if parent.waiting == 0:
                self._push(self.now, parent)

    def _cancel(self, task: _Task) -> None:
        task.cancelled = True
        self._unlight(task)
        self._live.discard(task)

    # -- lights ----------------------------------------------------------------

    def _light(self, task: _Task, nid: str) -> None:
        if task.lit == nid:
            return
        self._unlight(task)
        task.lit = nid
        count = self._lit_count.get(nid, 0)
        self._lit_count[nid] = count + 1
        if count == 0:
            self._events.append(SimEvent(self.now, nid, True, task.group))

    def _unlight(self, task: _Task) -> None:
        nid = task.lit
        if nid is None:
            return
        task.lit = None
        count = self._lit_count.get(nid, 0) - 1
        self._lit_count[nid] = max(0, count)
        if count <= 0:
            self._events.append(SimEvent(self.now, nid, False, task.group))

    # -- ending ----------------------------------------------------------------

    def _end(self, task: _Task) -> None:
        """An End was reached for certain: stop its box, or everything."""
        box = self._graph.box_of(task.group)
        if box is not None and box in self._boxes_done:
            return  # that box has already ended
        if box is not None:
            self._boxes_done.add(box)
            for other in list(self._live):
                if other is not task and self._graph.box_of(other.group) == box:
                    self._cancel(other)
            if self.boxes_running:
                return
        for other in list(self._live):
            if other is not task:
                self._cancel(other)

    # -- nodes -----------------------------------------------------------------

    def _fire(self, nid: str, output: str, speculative: bool):
        targets = self._graph.targets(nid, output)
        if targets:
            yield _Spawn([("node", t, speculative) for t in targets])

    def _fire_all(self, nid: str, speculative: bool):
        """Every exec output at once (a choice we can't make: all ways are shown)."""
        node = self._graph.nodes[nid]
        children = [
            ("node", t, speculative)
            for name in node.exec_outputs
            for t in self._graph.targets(nid, name)
        ]
        if children:
            yield _Spawn(children)

    def _reentered(self, task: _Task, nid: str, node_type: str) -> bool:
        """A wire led back into a node this chain is still inside.

        A Loop's body wired back into the Loop, or a cycle that takes no time
        at all, would never end; the engine would start them again, but a
        preview stops the chain there instead.
        """
        parent = task.parent
        while parent is not None:
            if parent.node == nid and (node_type == "Loop" or parent.entered == self.now):
                return True
            parent = parent.parent
        return False

    def _node(self, task: _Task, nid: str, speculative: bool):
        node = self._graph.nodes.get(nid)
        if node is None:
            return
        kind = node.node_type
        if self._reentered(task, nid, kind):
            return
        settings = node.settings
        many_ways = len(node.exec_outputs) > 1 and kind not in ALL_OUTPUTS_RUN

        if kind == "Delay":
            self._light(task, nid)
            yield _Sleep(delay_seconds(settings))
            self._unlight(task)
            yield from self._fire_all(nid, speculative or many_ways)

        elif kind == "Loop":
            yield from self._loop(task, nid, node, speculative)

        elif kind == "Timer":
            yield from self._timer(task, nid, node, speculative)

        elif kind == "Sequence":
            self._light(task, nid)
            self._unlight(task)
            for output in node.exec_outputs:
                yield from self._fire(nid, output, speculative)

        elif kind == "WaitForInput":
            self._light(task, nid)
            timeout = _number(settings, "timeout", 0.0)
            children: list = [("node", t, True) for t in self._graph.targets(nid, "triggered")]
            if timeout > 0 and self._graph.targets(nid, "timeout"):

                def after_timeout(_task, wait=timeout):
                    yield _Sleep(wait)
                    yield from self._fire(nid, "timeout", True)

                children.append(("gen", after_timeout))
            self._unlight(task)
            if children:
                yield _Spawn(children)

        elif kind == "FunctionCall":
            self._light(task, nid)
            body = self._graph.function_body(str(settings.get("function_name") or ""))
            if body is not None:
                yield _Spawn([("node", body, speculative)])
            self._unlight(task)
            yield from self._fire_all(nid, speculative)

        elif kind == "EndExperiment":
            self._light(task, nid)
            self._unlight(task)
            if not speculative:
                self._end(task)

        else:
            # Everything else (a write, a read, a Start, an event source, an End
            # Function) is instant: it flashes and passes the run on.
            self._light(task, nid)
            self._unlight(task)
            event_source = not node.has_exec_input and kind not in START_TYPES
            yield from self._fire_all(nid, speculative or many_ways or event_source)

    def _loop(self, task: _Task, nid: str, node: SimNode, speculative: bool):
        """Body ``count`` times (0: until stopped), one ``delay`` apart, then done.

        As the engine schedules it: iteration k is due a period after k-1, or
        when k-1's body ended if that ran past the period.
        """
        count = int(_number(node.settings, "count", 0))
        period = max(0.0, _number(node.settings, "delay", 1.0))
        self._light(task, nid)
        iteration = 0
        due = self.now
        while count <= 0 or iteration < count:
            iteration_start = self.now
            yield from self._fire(nid, "body", speculative)
            body_end = self.now
            iteration += 1
            if count > 0 and iteration >= count:
                break
            due = max(due + period, body_end)
            if due <= iteration_start:  # the whole iteration took no time
                due = iteration_start + MIN_ITERATION_S
            if due > self.now:
                yield _Sleep(due - self.now)
        self._unlight(task)
        yield from self._fire(nid, "done", speculative)

    def _timer(self, task: _Task, nid: str, node: SimNode, speculative: bool):
        """A tick every interval from the start, for as long as the run goes."""
        interval = timer_interval(node.settings)
        next_tick = self.now
        while True:
            next_tick += interval
            if next_tick < self.now:
                next_tick = self.now  # the last tick's work overran: restart from now
            yield _Sleep(next_tick - self.now)
            self._light(task, nid)
            self._unlight(task)
            yield from self._fire(nid, "Tick", speculative)
