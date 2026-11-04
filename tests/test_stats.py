from __future__ import annotations

import math

import numpy as np
import pytest

from recsys_audit.stats import (
    bootstrap_ci,
    holm_correction,
    kendall_tau,
    mean_std,
    rank_biserial,
    wilcoxon_test,
)


def test_mean_std() -> None:
    # values 1, 2, 3: mean 2, sample variance ((1)^2 + 0 + 1^2) / 2 = 1 -> std 1
    assert mean_std([1.0, 2.0, 3.0]) == (2.0, 1.0)
    assert mean_std([5.0]) == (5.0, 0.0)
    with pytest.raises(ValueError):
        mean_std([])


def test_bootstrap_ci_contains_mean_and_is_deterministic() -> None:
    values = [0.40, 0.42, 0.41, 0.43, 0.39]
    low, high = bootstrap_ci(values, seed=1)
    assert low <= np.mean(values) <= high
    assert min(values) <= low and high <= max(values)
    assert bootstrap_ci(values, seed=1) == (low, high)


def test_bootstrap_ci_edge_cases() -> None:
    assert bootstrap_ci([0.3]) == (0.3, 0.3)
    assert bootstrap_ci([0.5, 0.5, 0.5]) == (0.5, 0.5)
    with pytest.raises(ValueError):
        bootstrap_ci([0.1, 0.2], confidence=1.0)


def test_rank_biserial() -> None:
    # d = [3, -1, 2, 0]: zeros dropped; |d| ranks: 1 -> 1, 2 -> 2, 3 -> 3
    # W+ = 3 + 2 = 5, W- = 1 -> r = (5 - 1) / 6 = 2/3
    assert rank_biserial([3.0, -1.0, 2.0, 0.0]) == pytest.approx(2 / 3)
    assert rank_biserial([1.0, 2.0]) == 1.0
    assert rank_biserial([0.0, 0.0]) == 0.0


def test_wilcoxon_detects_consistent_improvement() -> None:
    rng = np.random.default_rng(0)
    b = rng.uniform(0, 1, size=200)
    a = b + rng.uniform(0.01, 0.1, size=200)  # a is always better
    result = wilcoxon_test(a, b)
    assert result.p_value < 1e-10
    assert result.effect_size == 1.0
    assert result.n_pairs == result.n_nonzero == 200
    assert result.mean_a > result.mean_b


def test_wilcoxon_small_exact_case() -> None:
    # d = 1..6 all positive, no ties: W- = 0; exact two-sided p = 2 / 2^6 = 0.03125
    result = wilcoxon_test([2, 3, 4, 5, 6, 7], [1, 1, 1, 1, 1, 1])
    assert result.p_value == pytest.approx(0.03125)


def test_wilcoxon_identical_samples() -> None:
    result = wilcoxon_test([1.0, 0.0, 1.0], [1.0, 0.0, 1.0])
    assert result.p_value == 1.0
    assert result.n_nonzero == 0
    assert result.effect_size == 0.0


def test_wilcoxon_binary_values_with_ties() -> None:
    # typical HR@K data: many zero differences and tied |d| = 1 -> normal approximation
    a = [1, 1, 1, 0, 1, 1, 0, 1, 1, 1] * 10
    b = [0, 1, 0, 0, 1, 0, 0, 1, 0, 1] * 10
    result = wilcoxon_test(a, b)
    assert result.n_nonzero == 40
    assert result.p_value < 0.001


def test_wilcoxon_validates_input() -> None:
    with pytest.raises(ValueError, match="same length"):
        wilcoxon_test([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        wilcoxon_test([], [])


def test_holm_correction() -> None:
    # sorted p: 0.01 (x3 = 0.03), 0.02 (x2 = 0.04), 0.04 (x1 = 0.04) ; returned in input order
    assert holm_correction([0.04, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])
    # monotonicity: 0.01*4=0.04, 0.011*3=0.033 -> raised to 0.04, capped at 1
    assert holm_correction([0.01, 0.011, 0.5, 0.9]) == pytest.approx([0.04, 0.04, 1.0, 1.0])
    assert holm_correction([]) == []


def test_kendall_tau() -> None:
    assert kendall_tau([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert kendall_tau([1, 2, 3], [30, 20, 10]) == pytest.approx(-1.0)
    # one discordant pair out of three: (2 - 1) / 3
    assert kendall_tau([1, 2, 3], [10, 30, 20]) == pytest.approx(1 / 3)
    assert math.isnan(kendall_tau([1], [1]))
    assert math.isnan(kendall_tau([1, 1], [1, 2]))
