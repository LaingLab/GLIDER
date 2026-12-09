"""Time-left estimates shared by training, frame extraction and Batch Pose."""

from __future__ import annotations

import pytest

from glider.gui.widgets.eta import EtaTracker, format_eta


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (None, ""),
        (-1, ""),
        (float("inf"), ""),
        (float("nan"), ""),
        (0, "less than a minute left"),
        (59, "less than a minute left"),
        (60, "about 1 min left"),
        (9 * 60 + 10, "about 9 min left"),
        (89 * 60, "about 89 min left"),
        (2 * 3600, "about 2 h left"),
        (2 * 3600 + 15 * 60, "about 2 h 15 min left"),
    ],
)
def test_format_eta(seconds, text):
    assert format_eta(seconds) == text


class _Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_no_estimate_until_a_step_completes():
    clock = _Clock()
    eta = EtaTracker(clock)
    assert eta.update(0, 100) is None
    clock.now += 30
    assert eta.update(0, 100) is None  # the same step, repeated: still no rate
    clock.now += 30
    assert eta.update(1, 100) == pytest.approx(99 * 60)
    assert eta.text(1, 100) == "about 1 h 39 min left"


def test_time_spent_on_the_current_step_counts():
    clock = _Clock()
    eta = EtaTracker(clock)
    eta.update(0, 10)
    clock.now += 60
    eta.update(1, 10)  # 60 s per step, 9 left
    clock.now += 20
    assert eta.update(1, 10) == pytest.approx(9 * 60 - 20)


def test_rate_is_averaged_over_completed_steps():
    clock = _Clock()
    eta = EtaTracker(clock)
    eta.update(5, 20)  # starts watching part-way through
    clock.now += 10
    eta.update(6, 20)
    clock.now += 30
    assert eta.update(7, 20) == pytest.approx(13 * 20)


def test_reset_and_a_count_going_backwards_start_over():
    clock = _Clock()
    eta = EtaTracker(clock)
    eta.update(0, 10)
    clock.now += 5
    assert eta.update(1, 10) is not None
    assert eta.update(0, 50) is None  # a new phase with its own count
    eta.reset()
    assert eta.update(3, 10) is None


def test_default_clock_is_perf_counter():
    import time

    assert EtaTracker()._clock is time.perf_counter
