"""The Dry Run simulation: real timing, Starts side by side (LL-118)."""

from __future__ import annotations

import pytest

from glider.gui.node_graph.flow_sim import FlowSimulator, SimGraph, SimNode

ONE_OUT = ["next"]


def _graph(nodes: dict, wires: list[tuple[str, str, str]]) -> SimGraph:
    """``nodes``: id -> SimNode; ``wires``: (from, output, to)."""
    graph = SimGraph(nodes=dict(nodes))
    for src, output, dst in wires:
        graph.wires.setdefault((src, output), []).append(dst)
    return graph


def start(box: str = "") -> SimNode:
    return SimNode("StartExperiment", {"box": box} if box else {}, ONE_OUT, False)


def delay(seconds: float, unit: str = "seconds") -> SimNode:
    return SimNode("Delay", {"duration": seconds, "unit": unit}, ["Completed"])


def write() -> SimNode:
    return SimNode("Output", {}, ["next"])


def end() -> SimNode:
    return SimNode("EndExperiment", {}, [])


def _play(graph: SimGraph, until: float = 1000.0, step: float = 0.01):
    """Run to ``until`` (or done); return {node: [on times]} and {node: [off times]}."""
    sim = FlowSimulator(graph)
    sim.start()
    on: dict[str, list[float]] = {}
    off: dict[str, list[float]] = {}
    t = 0.0
    while True:
        for e in sim.advance(t):
            (on if e.active else off).setdefault(e.node_id, []).append(round(e.time, 3))
        if sim.done or t >= until:
            break
        t = round(t + step, 6)
    return sim, on, off


def test_two_starts_run_side_by_side():
    graph = _graph(
        {
            "a": start(),
            "da": delay(1.0),
            "wa": write(),
            "b": start(),
            "db": delay(0.3),
            "wb": write(),
        },
        [
            ("a", "next", "da"),
            ("da", "Completed", "wa"),
            ("b", "next", "db"),
            ("db", "Completed", "wb"),
        ],
    )
    sim, on, off = _play(graph)
    assert on["a"] == [0.0] and on["b"] == [0.0]
    assert on["da"] == [0.0] and on["db"] == [0.0]
    # Box B's shorter Delay ends first, as in a real run -- not after A's.
    assert on["wb"] == [0.3] and on["wa"] == [1.0]
    assert sim.done


def test_a_delay_is_lit_for_its_duration():
    graph = _graph(
        {"s": start(), "d": delay(250, "milliseconds"), "w": write()},
        [("s", "next", "d"), ("d", "Completed", "w")],
    )
    _sim, on, off = _play(graph)
    assert on["d"] == [0.0] and off["d"] == [0.25]


def test_a_loop_repeats_on_its_period_then_runs_done():
    loop = SimNode("Loop", {"count": 3, "delay": 2.0}, ["body", "done"])
    graph = _graph(
        {"s": start(), "loop": loop, "w": write(), "e": end()},
        [("s", "next", "loop"), ("loop", "body", "w"), ("loop", "done", "e")],
    )
    sim, on, off = _play(graph)
    assert on["w"] == [0.0, 2.0, 4.0]
    assert on["e"] == [4.0]  # done straight after the last body
    assert on["loop"] == [0.0] and off["loop"] == [4.0]  # lit throughout
    assert sim.done


def test_a_loop_body_longer_than_its_period_pushes_the_next_iteration():
    loop = SimNode("Loop", {"count": 2, "delay": 1.0}, ["body", "done"])
    graph = _graph(
        {"s": start(), "loop": loop, "d": delay(3.0), "w": write()},
        [("s", "next", "loop"), ("loop", "body", "d"), ("d", "Completed", "w")],
    )
    _sim, on, _off = _play(graph)
    assert on["d"] == [0.0, 3.0]
    assert on["w"] == [3.0, 6.0]


def test_a_body_wired_back_into_its_loop_does_not_restart_it():
    loop = SimNode("Loop", {"count": 2, "delay": 1.0}, ["body", "done"])
    graph = _graph(
        {"s": start(), "loop": loop, "w": write()},
        [("s", "next", "loop"), ("loop", "body", "w"), ("w", "next", "loop")],
    )
    sim, on, _off = _play(graph)
    assert on["loop"] == [0.0]
    assert on["w"] == [0.0, 1.0]
    assert sim.done


def test_an_endless_zero_period_loop_does_not_hang():
    loop = SimNode("Loop", {"count": 0, "delay": 0.0}, ["body", "done"])
    graph = _graph(
        {"s": start(), "loop": loop, "w": write()}, [("s", "next", "loop"), ("loop", "body", "w")]
    )
    sim, on, _off = _play(graph, until=1.0, step=0.1)
    assert not sim.done  # runs until stopped, as in a real run
    assert 10 <= len(on["w"]) <= 30


def test_a_timer_ticks_at_its_interval_from_the_start():
    timer = SimNode("Timer", {"interval": 500, "unit": "milliseconds"}, ["Tick"], False)
    graph = _graph({"t": timer, "w": write()}, [("t", "Tick", "w")])
    sim, on, _off = _play(graph, until=2.0, step=0.05)
    assert on["w"] == [0.5, 1.0, 1.5, 2.0]
    assert not sim.done


def test_a_sequence_runs_its_outputs_one_after_another():
    seq = SimNode("Sequence", {}, ["Then 0", "Then 1"])
    graph = _graph(
        {"s": start(), "seq": seq, "d": delay(1.0), "w": write()},
        [("s", "next", "seq"), ("seq", "Then 0", "d"), ("seq", "Then 1", "w")],
    )
    _sim, on, _off = _play(graph)
    assert on["w"] == [1.0]  # after Then 0's Delay


def test_two_wires_out_of_one_port_run_side_by_side():
    graph = _graph(
        {"s": start(), "d1": delay(1.0), "d2": delay(2.0), "w1": write(), "w2": write()},
        [
            ("s", "next", "d1"),
            ("s", "next", "d2"),
            ("d1", "Completed", "w1"),
            ("d2", "Completed", "w2"),
        ],
    )
    _sim, on, _off = _play(graph)
    assert on["d1"] == [0.0] and on["d2"] == [0.0]
    assert on["w1"] == [1.0] and on["w2"] == [2.0]


def test_an_end_stops_only_its_own_box():
    graph = _graph(
        {
            "a": start("Box 1"),
            "da": delay(1.0),
            "ea": end(),
            "b": start("Box 2"),
            "db": delay(3.0),
            "wb": write(),
            "eb": end(),
        },
        [
            ("a", "next", "da"),
            ("da", "Completed", "ea"),
            ("b", "next", "db"),
            ("db", "Completed", "wb"),
            ("wb", "next", "eb"),
        ],
    )
    sim = FlowSimulator(graph)
    sim.start()
    sim.advance(1.5)
    assert sim.boxes_running == ["Box 2"] and not sim.done
    lit = sim.lit_nodes()
    assert "db" in lit and "da" not in lit
    sim.advance(3.5)
    assert sim.done and sim.boxes_running == []


def test_an_end_in_one_box_cancels_that_boxs_other_chains():
    loop = SimNode("Loop", {"count": 0, "delay": 1.0}, ["body", "done"])
    graph = _graph(
        {
            "a": start("Box 1"),
            "loop": loop,
            "w": write(),
            "d": delay(2.5),
            "e": end(),
            "b": start("Box 2"),
            "db": delay(10.0),
        },
        [
            ("a", "next", "loop"),
            ("a", "next", "d"),
            ("loop", "body", "w"),
            ("d", "Completed", "e"),
            ("b", "next", "db"),
        ],
    )
    sim, on, off = _play(graph, until=5.0, step=0.05)
    assert on["w"] == [0.0, 1.0, 2.0]  # the endless loop stopped at Box 1's End
    assert off["loop"] == [2.5]
    assert "db" in sim.lit_nodes()  # Box 2 carries on


def test_without_boxes_an_end_stops_everything():
    timer = SimNode("Timer", {"interval": 0.5}, ["Tick"], False)
    graph = _graph(
        {"s": start(), "d": delay(1.2), "e": end(), "t": timer, "w": write()},
        [("s", "next", "d"), ("d", "Completed", "e"), ("t", "Tick", "w")],
    )
    sim, on, _off = _play(graph, until=5.0, step=0.05)
    assert sim.done
    assert on["w"] == [0.5, 1.0]


def test_an_end_down_a_branch_lights_but_stops_nothing():
    branch = SimNode("Threshold", {}, ["above", "below"])
    graph = _graph(
        {"s": start(), "br": branch, "e": end(), "d": delay(2.0), "w": write()},
        [("s", "next", "br"), ("br", "above", "e"), ("br", "below", "d"), ("d", "Completed", "w")],
    )
    sim, on, _off = _play(graph)
    assert on["e"] == [0.0]  # both ways are shown...
    assert on["w"] == [2.0]  # ...and the End on one did not cut off the other


def test_wait_for_input_shows_triggered_now_and_timeout_later():
    wait = SimNode("WaitForInput", {"timeout": 5.0}, ["triggered", "timeout"])
    graph = _graph(
        {"s": start(), "wait": wait, "yes": write(), "no": write()},
        [("s", "next", "wait"), ("wait", "triggered", "yes"), ("wait", "timeout", "no")],
    )
    _sim, on, _off = _play(graph)
    assert on["yes"] == [0.0] and on["no"] == [5.0]


def test_a_function_call_runs_the_body_then_moves_on():
    body = SimNode("StartFunction", {"function_name": "pulse"}, ["next"], False)
    call = SimNode("FunctionCall", {"function_name": "pulse"}, ["next"])
    graph = _graph(
        {"s": start(), "call": call, "w": write(), "fs": body, "fd": delay(1.5)},
        [("s", "next", "call"), ("call", "next", "w"), ("fs", "next", "fd")],
    )
    _sim, on, off = _play(graph)
    assert on["fd"] == [0.0]
    assert off["call"] == [1.5] and on["w"] == [1.5]


def test_an_event_source_fires_once_at_the_start_and_a_lone_node_never_runs():
    source = SimNode("Zone Input", {}, ["On Enter", "On Exit"], False)
    graph = _graph(
        {"s": start(), "z": source, "w": write(), "stray": delay(1.0)},
        [("z", "On Enter", "w")],
    )
    _sim, on, _off = _play(graph)
    assert on["z"] == [0.0] and on["w"] == [0.0]
    assert "stray" not in on


@pytest.mark.parametrize("bad", ["", "abc", None])
def test_bad_settings_fall_back_to_defaults(bad):
    graph = _graph(
        {"s": start(), "d": SimNode("Delay", {"duration": bad}, ["Completed"]), "w": write()},
        [("s", "next", "d"), ("d", "Completed", "w")],
    )
    _sim, on, _off = _play(graph)
    assert on["w"] == [1.0]
