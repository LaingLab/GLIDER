"""
Regression test: the experiment duration reported by GliderCore must be
anchored to the *flow's* logical start/end, not to wall-clock around the
session-state transitions.

Bug being prevented: a ``StartExperiment → Delay(N) → EndExperiment`` flow
should report exactly ``N`` seconds, but previously the runner timer and
the tracking CSV's ``# Duration (s)`` footer both measured
``state→RUNNING`` through ``state→READY``. ``state→READY`` only fires
*after* ``_handle_flow_complete()`` runs the entire teardown sequence
(stop flow engine + stop recorders + drive devices low + atomic-rename
file outputs), which has 100-400ms of variable I/O latency on a Pi. A
"10s delay" displayed as 10.11s / 10.43s run-to-run.

The fix introduces three contracts on ``GliderCore``:
  1. ``_flow_start_monotonic`` is set the moment the flow becomes live
     (i.e., right after ``await self._flow_engine.start()`` returns from
     ``start_experiment``).
  2. ``_flow_end_monotonic`` is set at the *top* of ``_handle_flow_complete``
     and ``_stop_experiment_locked`` — BEFORE any teardown I/O runs.
  3. ``last_flow_duration_s`` is a property that returns
     ``_flow_end_monotonic - _flow_start_monotonic``, or ``None`` if not yet
     both set.

These tests verify each contract directly without spinning up a real
flow / camera / recorder — the contract is the unit of correctness.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from glider.core.glider_core import GliderCore


@pytest.mark.asyncio
async def test_handle_flow_complete_captures_end_time_before_teardown():
    """Simulate a 0.5s flow: set flow-start, wait, fire _on_flow_complete.

    The reported duration must reflect the 0.5s wait — NOT 0.5s plus
    whatever ``_handle_flow_complete``'s teardown took. We test by
    making the teardown artificially slow (sleep 0.3s in a patched
    ``_set_all_devices_low``) and asserting the duration is still
    ~0.5s and not ~0.8s.
    """
    core = GliderCore()
    await core.initialize()

    try:
        # Patch _set_all_devices_low to add 300ms of synthetic teardown
        # latency — simulates the variable-I/O cost on a real Pi.
        original = core._set_all_devices_low
        teardown_started: list[float] = []

        async def slow_safe_state():
            teardown_started.append(time.monotonic())
            await asyncio.sleep(0.3)
            await original()

        core._set_all_devices_low = slow_safe_state

        # Simulate a 0.5s flow. Capture flow-start, sleep, fire complete.
        start = time.monotonic()
        core._flow_start_monotonic = start
        await asyncio.sleep(0.5)
        before_complete = time.monotonic()
        core._on_flow_complete()
        after_complete = time.monotonic()

        # _on_flow_complete schedules _handle_flow_complete as a background
        # task; wait for it (including the 0.3s patched teardown) to finish.
        await asyncio.wait_for(asyncio.gather(*core._background_tasks), timeout=5.0)

        duration = core.last_flow_duration_s
        assert (
            duration is not None
        ), "last_flow_duration_s was never set after _on_flow_complete fired"

        # The contract: the end is stamped synchronously inside
        # _on_flow_complete, before the (0.3s) teardown starts. Bracketing
        # the stamp by the call, rather than asserting a ~0.5s window, keeps
        # this exact on a slow runner, where the sleep itself can overshoot.
        end = start + duration
        assert before_complete <= end <= after_complete, (
            f"Flow end was stamped {end - after_complete:+.3f}s after "
            f"_on_flow_complete returned — the timer is capturing teardown latency."
        )
        assert teardown_started and end <= teardown_started[0]
    finally:
        await core.shutdown()


@pytest.mark.asyncio
async def test_stop_experiment_captures_end_time_before_teardown():
    """User-initiated STOP must capture _flow_end_monotonic immediately,
    before any teardown I/O. Same shape as the test above, exercising the
    ``_stop_experiment_locked`` path instead of ``_handle_flow_complete``.
    """
    core = GliderCore()
    await core.initialize()

    try:
        original_engine_stop = core._flow_engine.stop
        original = core._set_all_devices_low
        teardown_started: list[float] = []

        # The flow engine stop is the first teardown step; the slow
        # safe-state makes a regression (end stamped after teardown) a
        # 0.3s difference rather than a tie on a coarse clock.
        async def engine_stop(*args, **kwargs):
            teardown_started.append(time.monotonic())
            return await original_engine_stop(*args, **kwargs)

        async def slow_safe_state():
            await asyncio.sleep(0.3)
            await original()

        core._flow_engine.stop = engine_stop
        core._set_all_devices_low = slow_safe_state

        # The session needs to exist for _stop_experiment_locked to run.
        # initialize() creates it; just sanity-check.
        assert core.session is not None

        # Simulate 0.5s of running flow, then user clicks STOP.
        start = time.monotonic()
        core._flow_start_monotonic = start
        await asyncio.sleep(0.5)
        before_stop = time.monotonic()
        await core.stop_experiment()

        duration = core.last_flow_duration_s
        assert duration is not None, "last_flow_duration_s was never set after stop_experiment"
        # Bracket the stamp between the STOP click and the first teardown
        # step instead of asserting a ~0.5s window: a slow CI runner can
        # oversleep the 0.5s by far more than the 0.3s teardown (macOS has
        # measured 1.17s), which says nothing about where the stamp is taken.
        end = start + duration
        assert teardown_started, "stop_experiment never stopped the flow engine"
        assert before_stop <= end <= teardown_started[0], (
            f"Stop-experiment end was stamped {end - teardown_started[0]:+.3f}s "
            f"after teardown began — teardown latency is leaking into the duration."
        )
    finally:
        await core.shutdown()


@pytest.mark.asyncio
async def test_last_flow_duration_is_none_before_first_run():
    """Fresh core: no flow has run yet, so the duration should be None
    (not 0, not a stale value)."""
    core = GliderCore()
    await core.initialize()
    try:
        assert core.last_flow_duration_s is None
    finally:
        await core.shutdown()
