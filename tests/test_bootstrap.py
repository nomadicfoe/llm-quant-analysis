"""Confidence-interval helpers for pass@1."""
import numpy as np
import pytest

from src.bootstrap import bootstrap_ci, mcnemar_exact_p, paired_diff, wilson_ci


def test_wilson_matches_known_value_and_edges():
    lo, hi = wilson_ci(148, 500)
    assert lo == pytest.approx(0.2577, abs=1e-3) and hi == pytest.approx(0.3374, abs=1e-3)
    assert wilson_ci(0, 10)[0] == 0.0
    assert wilson_ci(10, 10)[1] == 1.0
    assert wilson_ci(0, 0) == (0.0, 1.0)


def test_bootstrap_ci_brackets_the_mean():
    x = (np.random.default_rng(0).random(400) < 0.3).astype(int)
    lo, hi = bootstrap_ci(x, n_boot=2000)
    assert lo < x.mean() < hi


def test_identical_models_have_zero_diff_and_p_one():
    a = (np.random.default_rng(1).random(300) < 0.3).astype(int)
    d = paired_diff(a, a.copy(), n_boot=500)
    assert d["diff"] == 0 and d["lo"] == 0 and d["hi"] == 0 and d["mcnemar_p"] == 1.0


def test_a_real_gap_is_detected():
    rng = np.random.default_rng(2)
    b = (rng.random(500) < 0.4).astype(int)
    a = b.copy()
    a[np.flatnonzero(b)[:40]] = 0          # a loses 40 problems b solves
    d = paired_diff(a, b, n_boot=2000)
    assert d["diff"] == pytest.approx(-0.08) and d["hi"] < 0 and d["mcnemar_p"] < 0.001
    assert (d["only_a"], d["only_b"]) == (0, 40)


def test_paired_interval_is_tighter_than_two_separate_intervals():
    rng = np.random.default_rng(3)
    b = (rng.random(500) < 0.3).astype(int)
    a = b.copy()
    a[:6] = 1 - a[:6]                       # models agree on 494 of 500 problems
    d = paired_diff(a, b, n_boot=2000)
    separate = sum(wilson_ci(int(v.sum()), 500)[1] - wilson_ci(int(v.sum()), 500)[0] for v in (a, b))
    assert d["hi"] - d["lo"] < separate / 3


def test_mcnemar_exact():
    assert mcnemar_exact_p(10, 10) == 1.0
    assert mcnemar_exact_p(0, 8) == pytest.approx(2 / 256)
    assert mcnemar_exact_p(0, 0) == 1.0


def test_paired_diff_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        paired_diff([1, 0], [1, 0, 1])
