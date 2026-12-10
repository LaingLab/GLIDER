"""Dry run: walk the flow on the canvas without running it (LL-59).

Lights each node in the order the flow would reach it, one step at a time,
so a graph can be checked by eye before anything is wired to an animal. It
touches no hardware, starts no experiment and records nothing -- it reads the
canvas and the session's node settings, and that is all.

It shows order, not timing or logic: a Delay is one step like any other, every
way out of a branch is followed, and a loop's body is walked once. Event
sources (Zone Input, Behavior Input, a Timer) have no wire in from Start, so
each is walked afterwards as a starting point of its own.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from PySide6.QtCore import QObject, QTimer, Signal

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


class DryRun(QObject):
    """Plays a planned walk on a graph view, one node per ``step_ms``."""

    #: (index, total, node id) as each node lights.
    stepped = Signal(int, int, str)
    finished = Signal()

    STEP_MS = 600

    def __init__(self, graph_view, order: list[str], parent: QObject | None = None):
        super().__init__(parent)
        self._view = graph_view
        self._order = list(order)
        self._index = 0
        self._lit: str | None = None
        # Multi-box: a boxed Start's colour carries down its chain.
        self._color = None
        conns = getattr(graph_view, "connections", None) or {}
        self._wired_in = {getattr(c, "to_node_id", None) for c in conns.values()}
        self._timer = QTimer(self)
        self._timer.setInterval(self.STEP_MS)
        self._timer.timeout.connect(self._step)

    @property
    def running(self) -> bool:
        return self._timer.isActive()

    def start(self) -> None:
        if not self._order:
            self.finished.emit()
            return
        self._index = 0
        self._step()
        self._timer.start()

    def stop(self) -> None:
        if self._timer.isActive():
            self._timer.stop()
            self._unlight()
            self.finished.emit()

    def _unlight(self) -> None:
        # set_active(False) lingers, so the last node fades as the next lights.
        if self._lit is not None:
            self._view.set_node_active(self._lit, False)
            self._lit = None

    def _step(self) -> None:
        self._unlight()
        if self._index >= len(self._order):
            self._timer.stop()
            self.finished.emit()
            return
        nid = self._order[self._index]
        self._index += 1
        item = self._view.nodes.get(nid)
        if item is not None:
            if _node_type(item) in START_TYPES:
                self._color = getattr(item, "box_color", None)
            elif nid not in self._wired_in:
                self._color = None  # an event source: in no box
            if self._color is None:
                self._view.set_node_active(nid, True)
            else:
                self._view.set_node_active(nid, True, self._color)
            self._view.ensureVisible(item, 60, 60)
            self._lit = nid
        self.stepped.emit(self._index, len(self._order), nid)
