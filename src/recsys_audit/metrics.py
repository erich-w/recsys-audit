"""Full-ranking accuracy metrics: HR@K, NDCG@K and MRR@K.

Conventions (ranks are 1-indexed):

* **HR@K** (hit rate) is 1 if any relevant item is in the top K, else 0.
* **NDCG@K** is DCG@K / IDCG@K with binary relevance, where an item at rank r contributes
  1 / log2(r + 1). With one relevant item this is 1 / log2(rank + 1), or 0 outside the top K.
* **MRR@K** is 1 / rank of the first relevant item if that rank is <= K, else 0.

Per-user values are averaged over the test users that have predictions; users without
predictions are counted and reported, never silently scored as 0 or dropped.
"""

from __future__ import annotations

import math
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from recsys_audit.data import Interactions, PredictionRun

__all__ = [
    "METRIC_NAMES",
    "RunMetrics",
    "evaluate_run",
    "hr_at_k",
    "metric_key",
    "mrr_at_k",
    "ndcg_at_k",
    "parse_metric_key",
    "per_user_metrics",
    "random_ranker_expectation",
    "target_items",
]

METRIC_NAMES: tuple[str, ...] = ("HR", "NDCG", "MRR")
_KEY = re.compile(r"^(HR|NDCG|MRR)@([1-9][0-9]*)$")


def metric_key(name: str, k: int) -> str:
    """``("NDCG", 10) -> "NDCG@10"``."""
    return f"{name}@{k}"


def parse_metric_key(key: str) -> tuple[str, int]:
    """``"NDCG@10" -> ("NDCG", 10)``."""
    match = _KEY.match(key)
    if match is None:
        raise ValueError(f"expected a metric key like 'NDCG@10', got {key!r}")
    return match.group(1), int(match.group(2))


def _check_k(k: int) -> None:
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")


def _relevant_ranks(ranked: Sequence[str], relevant: Collection[str], k: int) -> list[int]:
    """1-indexed ranks of the relevant items within the top ``k``."""
    return [rank for rank, item in enumerate(ranked[:k], start=1) if item in relevant]


def _idcg(n_relevant: int, k: int) -> float:
    return sum(1.0 / math.log2(r + 1) for r in range(1, min(n_relevant, k) + 1))


def hr_at_k(ranked: Sequence[str], relevant: Collection[str], k: int) -> float:
    """Hit rate: 1.0 if any relevant item is in the top ``k`` of ``ranked``."""
    _check_k(k)
    return 1.0 if _relevant_ranks(ranked, relevant, k) else 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: Collection[str], k: int) -> float:
    """Normalised discounted cumulative gain with binary relevance."""
    _check_k(k)
    if not relevant:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 1) for r in _relevant_ranks(ranked, relevant, k))
    return dcg / _idcg(len(relevant), k)


def mrr_at_k(ranked: Sequence[str], relevant: Collection[str], k: int) -> float:
    """Reciprocal rank of the first relevant item, 0.0 if none is in the top ``k``."""
    _check_k(k)
    ranks = _relevant_ranks(ranked, relevant, k)
    return 1.0 / ranks[0] if ranks else 0.0


def per_user_metrics(
    ranked_items: Mapping[str, Sequence[str]],
    targets: Mapping[str, Collection[str]],
    ks: Sequence[int],
) -> pd.DataFrame:
    """Per-user HR/NDCG/MRR at each K for users present in both mappings.

    Returns:
        DataFrame indexed by ``user_id`` (sorted) with one column per metric key, ordered
        ``HR@k1, HR@k2, ..., NDCG@k1, ..., MRR@k1, ...``.
    """
    ks = sorted(set(ks))
    for k in ks:
        _check_k(k)
    max_k = ks[-1]
    users = sorted(set(ranked_items) & set(targets))
    columns = [metric_key(name, k) for name in METRIC_NAMES for k in ks]
    values = np.zeros((len(users), len(columns)), dtype=np.float64)

    for row, user in enumerate(users):
        relevant = targets[user]
        ranks = _relevant_ranks(ranked_items[user], relevant, max_k)
        for col_k, k in enumerate(ks):
            in_k = [r for r in ranks if r <= k]
            if not in_k:
                continue
            values[row, col_k] = 1.0
            dcg = sum(1.0 / math.log2(r + 1) for r in in_k)
            values[row, len(ks) + col_k] = dcg / _idcg(len(relevant), k)
            values[row, 2 * len(ks) + col_k] = 1.0 / in_k[0]

    return pd.DataFrame(values, index=pd.Index(users, name="user_id"), columns=columns)


@dataclass(frozen=True, eq=False)
class RunMetrics:
    """Metrics of one prediction run.

    Attributes:
        name: Run name.
        per_user: Per-user metric values (see :func:`per_user_metrics`).
        means: Mean of each metric over evaluated users.
        n_evaluated: Number of test users with predictions.
        missing_users: Test users without predictions (not included in the means).
        n_extra_users: Users with predictions who are not test users (ignored).
    """

    name: str
    per_user: pd.DataFrame
    means: dict[str, float]
    n_evaluated: int
    missing_users: tuple[str, ...]
    n_extra_users: int


def evaluate_run(
    run: PredictionRun, targets: Mapping[str, Collection[str]], ks: Sequence[int]
) -> RunMetrics:
    """Compute per-user and mean metrics of ``run`` against ``targets``."""
    per_user = per_user_metrics(run.ranked_items, targets, ks)
    means = {c: float(per_user[c].mean()) if len(per_user) else 0.0 for c in per_user.columns}
    missing = tuple(sorted(set(targets) - set(run.ranked_items)))
    extra = len(set(run.ranked_items) - set(targets))
    return RunMetrics(
        name=run.name,
        per_user=per_user,
        means=means,
        n_evaluated=len(per_user),
        missing_users=missing,
        n_extra_users=extra,
    )


def target_items(interactions: Interactions) -> dict[str, frozenset[str]]:
    """Relevant items per test user: every item the user interacted with in the test split."""
    test = interactions.test
    grouped = test.groupby("user_id", sort=True)["item_id"].agg(frozenset)
    return {str(user): items for user, items in grouped.items()}


def random_ranker_expectation(
    n_candidates: int, k: int, n_relevant: int = 1, n_targets: int | None = None
) -> dict[str, float]:
    """Expected HR/NDCG/MRR@K of a uniformly random ranking of ``n_candidates`` items, of
    which ``n_relevant`` are relevant.

    ``n_targets`` is the user's total number of relevant items (default ``n_relevant``); it
    sets IDCG, as in :func:`ndcg_at_k`, so targets missing from the candidate set lower NDCG
    exactly as they do for the model.

    With n candidates, r relevant and m = min(k, n), each rank holds a relevant item with
    probability r/n, and the first relevant item is at rank i with probability
    C(n - i, r - 1) / C(n, r). Hence
    HR = 1 - C(n - r, m) / C(n, m), NDCG = (r/n) * sum_{i<=m} 1/log2(i + 1) / IDCG and
    MRR = sum_{i<=m} (1/i) * C(n - i, r - 1) / C(n, r). With r = 1 these are m/n,
    (1/n) * sum 1/log2(i + 1) and (1/n) * sum 1/i.
    """
    _check_k(k)
    if n_candidates < 1:
        raise ValueError(f"n_candidates must be at least 1, got {n_candidates}")
    if not 0 <= n_relevant <= n_candidates:
        raise ValueError(
            f"n_relevant must be between 0 and n_candidates ({n_candidates}), got {n_relevant}"
        )
    targets = n_relevant if n_targets is None else n_targets
    if targets < n_relevant:
        raise ValueError(f"n_targets ({targets}) cannot be smaller than n_relevant ({n_relevant})")
    keys = [metric_key(name, k) for name in METRIC_NAMES]
    if n_relevant == 0:
        return dict.fromkeys(keys, 0.0)

    n, r, m = n_candidates, n_relevant, min(k, n_candidates)
    ranks = np.arange(1, m + 1, dtype=np.float64)
    hr = 1.0 - math.comb(n - r, m) / math.comb(n, m)
    dcg = (r / n) * float(np.sum(1.0 / np.log2(ranks + 1.0)))
    total = math.comb(n, r)
    mrr = sum(math.comb(n - i, r - 1) / total / i for i in range(1, m + 1))
    return {
        keys[0]: hr,
        keys[1]: dcg / _idcg(targets, k),
        keys[2]: float(mrr),
    }
