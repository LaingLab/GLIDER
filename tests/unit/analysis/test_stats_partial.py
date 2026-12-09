"""Clipped epochs and float-noise constants in the epoch comparisons (LL-94)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from glider.analysis.stats import (
    compare_epochs,
    compare_groups,
    compare_mixed,
    run_between,
    run_one_sample,
    run_paired,
)
from glider.analysis.stats.frames import clipped
from glider.analysis.stats.repeated import run_repeated


def _tidy(short_session: str | None = None) -> pd.DataFrame:
    """Six animals in two groups, Baseline 0-60 s and Stim 60-120 s.

    ``short_session`` ended at 90 s, so its Stim was measured over 30 s.
    """
    rng = np.random.default_rng(0)
    rows = []
    for i in range(6):
        session = f"m{i}"
        for name, lo, hi in (("Baseline", 0.0, 60.0), ("Stim", 60.0, 120.0)):
            end = 90.0 if (session == short_session and name == "Stim") else hi
            rows.append(
                {
                    "session": session,
                    "group": "A" if i < 3 else "B",
                    "range": name,
                    "t0": "flow_start",
                    "start_s": lo,
                    "end_s": end - 0.03,  # a frame short of nominal: still full
                    "distance_cm": float(rng.normal(100, 10)) * (end - lo) / 60,
                }
            )
    return pd.DataFrame(rows)


def test_clipped_names_the_short_row_only():
    reasons = clipped(_tidy("m1"))
    assert (reasons != "").sum() == 1
    assert reasons[3].startswith("Stim clipped: 30.0 of 60.0 s")


def test_compare_groups_leaves_out_a_clipped_epoch():
    r = compare_groups(_tidy("m1"), "distance_cm", "Stim")
    assert r.n == {"A": 2, "B": 3}
    assert [d.session for d in r.dropped] == ["m1"]
    assert "clipped" in r.dropped[0].reason
    kept = compare_groups(_tidy("m1"), "distance_cm", "Stim", include_partial=True)
    assert kept.n == {"A": 3, "B": 3}
    # Baseline was full for everyone.
    assert compare_groups(_tidy("m1"), "distance_cm", "Baseline").n == {"A": 3, "B": 3}


def test_compare_epochs_and_mixed_drop_the_animal():
    tidy = _tidy("m4")
    r = compare_epochs(tidy, "distance_cm", ["Baseline", "Stim"])
    assert [d.session for d in r.dropped] == ["m4"]
    assert sum(r.n.values()) == 2 * 5
    mixed = compare_mixed(tidy, "distance_cm", ["Baseline", "Stim"])
    assert "m4" in [d.session for d in mixed.dropped]


def test_no_clipping_drops_nothing():
    assert compare_groups(_tidy(), "distance_cm", "Stim").dropped == []


# -- float noise is not spread ---------------------------------------------

NOISY = 0.1 + 0.2  # 0.30000000000000004


def test_explicit_t_test_on_noisy_constants_is_refused():
    r = run_between({"A": [0.3, NOISY, 0.3], "B": [NOISY, 0.3, 0.3]}, "x", "welch")
    assert math.isnan(r.statistic) and "no spread" in r.warnings[0]


def test_paired_t_on_noisy_constant_differences_is_refused():
    a = np.array([0.3, 0.3, 0.3, 0.3])
    b = np.array([NOISY, 0.3, NOISY, 0.3])
    r = run_paired(a, b, test="paired_t")
    assert math.isnan(r.statistic)
    assert math.isnan(r.effect)


def test_one_sample_t_on_noisy_constant_is_refused():
    r = run_one_sample([NOISY, 0.3, NOISY], mu=0.3, test="t")
    assert math.isnan(r.statistic)


def test_rm_anova_with_a_rounding_error_term_has_no_f():
    m = np.array([[0.3, NOISY, 0.3], [NOISY, 0.3, 0.3], [0.3, 0.3, NOISY]])
    assert math.isnan(run_repeated(m, ["a", "b", "c"], test="rm_anova").statistic)


def test_real_small_spread_still_tests():
    r = run_between({"A": [1.0, 1.001, 0.999], "B": [2.0, 2.001, 1.999]}, "x", "welch")
    # Means 1 apart, each group's SD 0.001: t = -1 / (0.001 * sqrt(2/3)).
    assert r.statistic == pytest.approx(-1 / (0.001 * (2 / 3) ** 0.5), rel=1e-6)
