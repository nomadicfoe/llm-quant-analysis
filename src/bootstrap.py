"""Confidence intervals for pass@1. numpy only, so CI can run it without torch.

MBPP at n=500 is a small test set: one problem is 0.2 points, and a 30% pass rate has a
95% interval of about +-4 points. A gate that says "pass@1 may drop at most 3 points"
has to be read against that. Two tools:

  wilson_ci      interval for one model's pass rate (needs only passes and n)
  paired_diff    interval for the difference between two models on the SAME problems.
                 Paired resampling is much tighter than comparing two separate
                 intervals, because most problems are solved (or failed) by both.
"""
from math import comb, sqrt

import numpy as np


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def bootstrap_ci(x, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def mcnemar_exact_p(only_a: int, only_b: int) -> float:
    """Two-sided exact p-value for 'a and b solve the same share of problems'.
    only_a / only_b = problems that exactly one of the two models solved."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_diff(a, b, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05) -> dict:
    """a, b: 0/1 per-problem results on the same problems. Reports mean(a) - mean(b)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("a and b must cover the same problems")
    d = a - b
    lo, hi = bootstrap_ci(d, n_boot, seed, alpha)
    only_a = int(((a == 1) & (b == 0)).sum())
    only_b = int(((a == 0) & (b == 1)).sum())
    return {"diff": float(d.mean()), "lo": lo, "hi": hi,
            "only_a": only_a, "only_b": only_b,
            "mcnemar_p": mcnemar_exact_p(only_a, only_b)}
