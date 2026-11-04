"""Statistics helpers: seed summaries, bootstrap CIs, paired tests, multiple-testing correction."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import stats as sps

__all__ = [
    "PairedTestResult",
    "bootstrap_ci",
    "holm_correction",
    "kendall_tau",
    "mean_std",
    "rank_biserial",
    "wilcoxon_test",
]

FloatArray = npt.NDArray[np.float64]
# scipy computes exact Wilcoxon p-values for up to this many pairs without ties.
_EXACT_WILCOXON_MAX_N = 50


def _as_array(values: Sequence[float] | FloatArray) -> FloatArray:
    return np.asarray(values, dtype=np.float64)


def mean_std(values: Sequence[float] | FloatArray) -> tuple[float, float]:
    """Mean and sample standard deviation (ddof=1); the std of a single value is 0."""
    array = _as_array(values)
    if array.size == 0:
        raise ValueError("expected at least one value")
    std = float(array.std(ddof=1)) if array.size > 1 else 0.0
    return float(array.mean()), std


def bootstrap_ci(
    values: Sequence[float] | FloatArray,
    *,
    confidence: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval of the mean.

    With few values (e.g. 5 seeds) the interval is rough; it is meant to show the spread,
    not to replace a paired test.
    """
    array = _as_array(values)
    if array.size == 0:
        raise ValueError("expected at least one value")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if array.size == 1:
        return float(array[0]), float(array[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, array.size, size=(n_resamples, array.size))
    means = array[idx].mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [tail, 1.0 - tail])
    return float(low), float(high)


def rank_biserial(differences: Sequence[float] | FloatArray) -> float:
    """Matched-pairs rank-biserial correlation of paired differences, in [-1, 1].

    r = (W+ - W-) / (W+ + W-), where W+ / W- are the sums of the ranks of |d| for positive /
    negative differences; zero differences are dropped. +1 means every non-zero difference
    favours the first sample.
    """
    diffs = _as_array(differences)
    diffs = diffs[diffs != 0]
    if diffs.size == 0:
        return 0.0
    ranks = sps.rankdata(np.abs(diffs))
    w_plus = float(ranks[diffs > 0].sum())
    w_minus = float(ranks[diffs < 0].sum())
    return (w_plus - w_minus) / (w_plus + w_minus)


@dataclass(frozen=True)
class PairedTestResult:
    """Result of a paired comparison of per-user values ``a`` vs ``b``.

    Attributes:
        n_pairs: Number of aligned pairs.
        n_nonzero: Pairs with a non-zero difference (the ones the test uses).
        mean_a: Mean of ``a``.
        mean_b: Mean of ``b``.
        statistic: Wilcoxon signed-rank statistic.
        p_value: Two-sided p-value (1.0 if all differences are zero).
        effect_size: Rank-biserial correlation (positive means ``a`` > ``b``).
    """

    n_pairs: int
    n_nonzero: int
    mean_a: float
    mean_b: float
    statistic: float
    p_value: float
    effect_size: float


def wilcoxon_test(
    a: Sequence[float] | FloatArray, b: Sequence[float] | FloatArray
) -> PairedTestResult:
    """Two-sided Wilcoxon signed-rank test on paired values (zero differences dropped).

    ``a`` and ``b`` must already be aligned (same users in the same order).
    """
    x, y = _as_array(a), _as_array(b)
    if x.shape != y.shape:
        raise ValueError(f"paired samples must have the same length, got {x.size} and {y.size}")
    if x.size == 0:
        raise ValueError("expected at least one pair")
    diffs = x - y
    nonzero = diffs[diffs != 0]
    if nonzero.size == 0:
        statistic, p_value = 0.0, 1.0
    else:
        has_ties = np.unique(np.abs(nonzero)).size < nonzero.size
        exact = nonzero.size <= _EXACT_WILCOXON_MAX_N and not has_ties
        result = sps.wilcoxon(nonzero, method="exact" if exact else "approx")
        statistic, p_value = float(result.statistic), float(result.pvalue)
    return PairedTestResult(
        n_pairs=int(x.size),
        n_nonzero=int(nonzero.size),
        mean_a=float(x.mean()),
        mean_b=float(y.mean()),
        statistic=statistic,
        p_value=p_value,
        effect_size=rank_biserial(diffs),
    )


def holm_correction(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, returned in the input order.

    Sorted ascending, the i-th (0-indexed) of m p-values is multiplied by (m - i); a running
    maximum keeps the adjusted values monotone, and they are capped at 1.
    """
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for position, index in enumerate(order):
        running = max(running, min(1.0, (m - position) * p_values[index]))
        adjusted[index] = running
    return adjusted


def kendall_tau(x: Sequence[float], y: Sequence[float]) -> float:
    """Kendall rank correlation of two score lists (NaN if undefined, e.g. constant input)."""
    if len(x) != len(y):
        raise ValueError(f"expected equal lengths, got {len(x)} and {len(y)}")
    if len(x) < 2 or len(set(x)) < 2 or len(set(y)) < 2:
        return math.nan
    return float(sps.kendalltau(x, y).statistic)
