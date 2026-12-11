"""Dry run: play the flow on the canvas without running it (LL-59, LL-118).

Lights each node as the flow would reach it, on the flow's own timing, so a
graph can be checked by eye before anything is wired to an animal. It touches
no hardware, starts no experiment and records nothing -- it reads the canvas
and the session's node settings, and that is all.

Timing is real (a 30 s Delay stays lit for 30 s, at 1x) and every Start runs
side by side, as in a real run; see ``flow_sim`` for the rules. ``plan_walk``
is the old order-only walk, kept for what can be reached at all.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from PySide6.QtCore import QObject, QTimer, Signal

from glider.gui.node_graph.flow_sim import FlowSimulator, SimGraph, SimNode
from glider.gui.node_graph.port_item import PortType

logger = logging.getLogger(__name__)

#: Where a walk starts, before any event source.
START_TYPES = ("StartExperiment",)
#: Only reached through a Function Call that names them.
FUNCTION_START_TYPES = ("StartFunction",)


def _node_type(item) -> str:
    return getattr(item, "_actual_node_type", None) or item.node_type


def plan_walk(
    nodes: dict,
    connections: dict,
    function_name: Callable[[str], str] = lambda _nid: "",
) -> list[str]:
    """The node ids in the order a dry run lights them; each appears once.

    ``nodes`` and ``connections`` are the graph view's items. Only wires
    leaving an *exec* output are followed: a value wire says where data goes,
    not what runs next. ``function_name(node_id)`` gives a Function Call's or
    Start Function's function name, so a call steps into its body.
    """
    exec_out: dict[str, list[tuple[int, str]]] = {nid: [] for nid in nodes}
    has_exec_in: set[str] = set()
    for conn in connections.values():
        src = nodes.get(conn.from_node_id)
        if src is None or conn.to_node_id not in nodes:
            continue
        ports = src.output_ports
        if not 0 <= conn.from_port < len(ports):
            continue
        if ports[conn.from_port].port_type is not PortType.EXEC:
            continue
        exec_out[conn.from_node_id].append((conn.from_port, conn.to_node_id))
        has_exec_in.add(conn.to_node_id)
    for targets in exec_out.values():
        targets.sort()  # in port order: a Loop's body before its done

    functions: dict[str, str] = {}
    for nid, item in nodes.items():
        if _node_type(item) in FUNCTION_START_TYPES and function_name(nid):
            functions.setdefault(function_name(nid), nid)

    order: list[str] = []
    seen: set[str] = set()

    def walk(nid: str) -> None:
        # Iterative, in visit order: a long chain must not hit the recursion limit.
        stack = [nid]
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            order.append(current)
            nexts = [to for _port, to in exec_out.get(current, ())]
            if _node_type(nodes[current]) == "FunctionCall":
                body = functions.get(function_name(current))
                if body is not None:
                    nexts.insert(0, body)  # the body runs before the call moves on
            stack.extend(reversed(nexts))

    def by_position(nid: str):
        p = nodes[nid].pos()
        return (p.x(), p.y())

    starts = sorted(
        (nid for nid, item in nodes.items() if _node_type(item) in START_TYPES), key=by_position
    )
    for nid in starts:
        walk(nid)

    # Event sources: something that fires on its own (no wire in, a wire out).
    events = sorted(
        (
            nid
            for nid, item in nodes.items()
            if nid not in seen
            and nid not in has_exec_in
            and exec_out[nid]
            and _node_type(item) not in FUNCTION_START_TYPES
        ),
        key=by_position,
    )
    for nid in events:
        walk(nid)
    return order


def build_sim_graph(
    nodes: dict,
    connections: dict,
    settings: Callable[[str], dict] = lambda _nid: {},
) -> SimGraph:
    """The canvas as a :class:`SimGraph`: node types, settings and exec wires.

    ``settings(node_id)`` gives a node's saved settings (its session state).
    """
    graph = SimGraph()
    for nid, item in nodes.items():
        graph.nodes[nid] = SimNode(
            node_type=_node_type(item),
            settings=dict(settings(nid) or {}),
            exec_outputs=[p.name for p in item.output_ports if p.port_type is PortType.EXEC],
            has_exec_input=any(p.port_type is PortType.EXEC for p in item.input_ports),
        )
    for conn in connections.values():
        src = nodes.get(conn.from_node_id)
        if src is None or conn.to_node_id not in nodes:
            continue
        ports = src.output_ports
        if not 0 <= conn.from_port < len(ports):
            continue
        port = ports[conn.from_port]
        if port.port_type is not PortType.EXEC:
            continue
        graph.wires.setdefault((conn.from_node_id, port.name), []).append(conn.to_node_id)
    for targets in graph.wires.values():
        # The same order every time: top of the canvas first.
        targets.sort(key=lambda nid: (nodes[nid].pos().y(), nodes[nid].pos().x()))
    return graph


class DryRun(QObject):
    """Plays a flow on a graph view in real time (times ``speed``)."""

    #: Simulated seconds into the run, as it advances.
    progressed = Signal(float)
    finished = Signal()

    TICK_MS = 30

    def __init__(
        self,
        graph_view,
        graph: SimGraph,
        speed: float = 1.0,
        parent: QObject | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ):
        super().__init__(parent)
        self._view = graph_view
        self._sim = FlowSimulator(graph)
        self._speed = float(speed)
        self._clock = clock
        self._sim_time = 0.0
        self._last = 0.0
        self._lit: set[str] = set()
        self._timer = QTimer(self)
        self._timer.setInterval(self.TICK_MS)
        self._timer.timeout.connect(self._tick)

    @property
    def running(self) -> bool:
        return self._timer.isActive()

    @property
    def speed(self) -> float:
        return self._speed

    @property
    def elapsed(self) -> float:
        """Simulated seconds since the dry run started."""
        return self._sim_time

    @property
    def simulator(self) -> FlowSimulator:
        return self._sim

    def set_speed(self, speed: float) -> None:
        """Change speed mid-run; time already played stays played."""
        self._speed = max(0.01, float(speed))

    def start(self) -> None:
        self._sim.start()
        self._sim_time = 0.0
        self._last = self._clock()
        self._apply(self._sim.advance(0.0))  # the Starts light at once
        if self._sim.done:
            self._finish()
            return
        self._timer.start()

    def stop(self) -> None:
        if self._timer.isActive():
            self._finish()

    def _tick(self) -> None:
        now = self._clock()
        self._sim_time += (now - self._last) * self._speed
        self._last = now
        self._apply(self._sim.advance(self._sim_time))
        self.progressed.emit(self._sim_time)
        if self._sim.done:
            self._finish()

    def _finish(self) -> None:
        self._timer.stop()
        for nid in list(self._lit):
            self._view.set_node_active(nid, False)
        self._lit.clear()
        self.finished.emit()

    def _colour(self, origin: str | None):
        if origin is None:
            return None
        item = self._view.nodes.get(origin)
        return getattr(item, "box_color", None) if item is not None else None

    def _apply(self, events) -> None:
        for event in events:
            if event.node_id not in self._view.nodes:
                continue
            if event.active:
                self._lit.add(event.node_id)
                colour = self._colour(event.origin)
                if colour is None:
                    self._view.set_node_active(event.node_id, True)
                else:
                    self._view.set_node_active(event.node_id, True, colour)
            else:
                self._lit.discard(event.node_id)
                self._view.set_node_active(event.node_id, False)
