"""Synthetic evaluation setups with optional, deliberately injected flaws.

:func:`make_dataset` builds interactions plus model predictions that pass every audit check
when no flaws are injected. Each flaw flag breaks exactly the property one check looks at,
so tests (and ``recsys-audit demo``) can show clean -> PASS and flawed -> WARN/FAIL.

The clean setup:

* Item popularity follows a Zipf distribution.
* Every user has 5 or more training interactions, then one validation and one test
  interaction. Training happens in the first 80% of a one-year timeline, validation in the
  next 10% and test in the last 10%, so the split is a global temporal cutoff.
* A user's history never repeats an item, every test target appears in training, and no row
  appears in two splits.
* The model ranks all unseen items by training popularity and, with some probability,
  moves the true target into the top 10; it clearly beats MostPop. Five seeds are
  generated, plus five seeds of a weaker comparison model.
* The reported numbers match the predictions.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from recsys_audit.data import Interactions, PredictionRun, Predictions

__all__ = ["FLAWS", "SyntheticDataset", "make_dataset"]

FLAWS: frozenset[str] = frozenset(
    {
        "global_leakage",  # user activity spread over the timeline + leave-last-one-out split
        "user_order_violation",  # some users' test interaction precedes their own training data
        "split_overlap",  # some test rows are duplicated into the validation split
        "cold_items",  # some test targets never appear in training
        "sampled_candidates",  # predictions rank 1 target + 99 sampled negatives
        "weak_model",  # the model ranks items at random, far below MostPop
        "wrong_reported_metric",  # reported NDCG@10 is inflated
        "single_seed",  # only one model run
    }
)

# Generator parameters (they shape the synthetic data; audit thresholds live in AuditConfig).
_ZIPF_EXPONENT = 1.0
_T0 = 1_600_000_000  # 2020-09-13, unix seconds
_DURATION = 365 * 24 * 3600
_TRAIN_END = 0.8  # fraction of the timeline
_VALID_END = 0.9
_MIN_HISTORY = 5
_EXTRA_HISTORY_MEAN = 15
_N_RUNS = 5
_N_RECS = 50
_MODEL_HIT_PROB = 0.35  # chance the model moves the target into its top 10
_COMPARISON_HIT_PROB = 0.2  # same for the weaker comparison model
_TOP_SLOTS = 10
_N_CANDIDATES = 100  # 1 target + 99 sampled negatives
_COLD_ITEM_SHARE = 0.05  # share of the catalogue held out of training when injecting cold items
_COLD_TARGET_SHARE = 0.2  # share of test targets replaced by cold items
_ORDER_VIOLATION_SHARE = 0.05
_OVERLAP_SHARE = 0.05
_REPORTED_KS = (10, 20)
_WRONG_METRIC = "NDCG@10"
_WRONG_METRIC_OFFSET = 0.03

IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True, eq=False)
class SyntheticDataset:
    """A synthetic evaluation setup.

    Attributes:
        interactions: Interactions with a train/valid/test split.
        predictions: Model runs, comparison-model runs and reported numbers.
        injected: The flaws that were injected.
    """

    interactions: Interactions
    predictions: Predictions
    injected: frozenset[str]


def make_dataset(
    n_users: int = 1000,
    n_items: int = 500,
    seed: int = 0,
    *,
    inject: Iterable[str] = (),
) -> SyntheticDataset:
    """Generate a synthetic evaluation setup, optionally with injected flaws.

    Args:
        n_users: Number of users (each becomes a test user), at least 10.
        n_items: Catalogue size, at least 50. With fewer than ~150 items the sampled
            candidate sets (``sampled_candidates``) are smaller than 100.
        seed: Random seed; the same arguments always give the same dataset.
        inject: Flaw flags from :data:`FLAWS`.

    Raises:
        ValueError: on an unknown flaw flag or a too-small dataset.
    """
    flaws = frozenset(inject)
    unknown = flaws - FLAWS
    if unknown:
        raise ValueError(f"unknown flaw(s) {sorted(unknown)}; expected any of {sorted(FLAWS)}")
    if n_users < 10:
        raise ValueError(f"n_users must be at least 10, got {n_users}")
    if n_items < 50:
        raise ValueError(f"n_items must be at least 50, got {n_items}")

    rng = np.random.default_rng(seed)
    item_names = np.array([f"i{i}" for i in range(n_items)])
    user_names = [f"u{u}" for u in range(n_users)]

    popularity = _zipf_weights(n_items, rng)
    cold_pool = _least_popular(popularity, _COLD_ITEM_SHARE) if "cold_items" in flaws else None
    sequences = _sample_sequences(n_users, popularity, cold_pool, rng)
    _make_test_targets_warm(sequences, popularity)
    if cold_pool is not None:
        for u in _pick_users(n_users, _COLD_TARGET_SHARE, rng):
            sequences[u][-1] = rng.choice(cold_pool)

    times = [
        _timestamps(len(seq), rng, spread_users="global_leakage" in flaws) for seq in sequences
    ]
    if "user_order_violation" in flaws:
        for u in _pick_users(n_users, _ORDER_VIOLATION_SHARE, rng):
            train_start = times[u][:-2].min()
            times[u][-1] = train_start - rng.integers(3600, 24 * 3600)

    interactions = _build_interactions(
        sequences, times, user_names, item_names, rng, overlap="split_overlap" in flaws
    )
    predictions = _build_predictions(sequences, user_names, item_names, n_items, seed, flaws)
    return SyntheticDataset(interactions=interactions, predictions=predictions, injected=flaws)


# --------------------------------------------------------------------------------------
# Interactions
# --------------------------------------------------------------------------------------


def _zipf_weights(n_items: int, rng: np.random.Generator) -> npt.NDArray[np.float64]:
    """Zipf popularity weights, assigned to item indices in random order."""
    ranks = np.empty(n_items, dtype=np.float64)
    ranks[rng.permutation(n_items)] = np.arange(1, n_items + 1)
    weights: npt.NDArray[np.float64] = ranks**-_ZIPF_EXPONENT
    normalised: npt.NDArray[np.float64] = weights / weights.sum()
    return normalised


def _least_popular(popularity: npt.NDArray[np.float64], share: float) -> IntArray:
    count = max(1, round(len(popularity) * share))
    return np.argsort(popularity, kind="stable")[:count].astype(np.int64)


def _pick_users(n_users: int, share: float, rng: np.random.Generator) -> IntArray:
    count = max(1, round(n_users * share))
    return np.sort(rng.choice(n_users, size=count, replace=False)).astype(np.int64)


def _sample_sequences(
    n_users: int,
    popularity: npt.NDArray[np.float64],
    cold_pool: IntArray | None,
    rng: np.random.Generator,
) -> list[IntArray]:
    """Per-user item sequences: training history, then the valid item, then the test item.

    Items are drawn without replacement, so a user never repeats an item.
    """
    weights = popularity.copy()
    if cold_pool is not None:
        weights[cold_pool] = 0.0
    weights /= weights.sum()
    max_history = max(_MIN_HISTORY, int(np.count_nonzero(weights)) // 3)

    sequences: list[IntArray] = []
    for _ in range(n_users):
        history = min(_MIN_HISTORY + int(rng.poisson(_EXTRA_HISTORY_MEAN)), max_history)
        seq = rng.choice(len(weights), size=history + 2, replace=False, p=weights)
        sequences.append(seq.astype(np.int64))
    return sequences


def _make_test_targets_warm(sequences: list[IntArray], popularity: npt.NDArray[np.float64]) -> None:
    """Replace test targets that never occur in training with a popular unseen item."""
    train_items = np.unique(np.concatenate([seq[:-2] for seq in sequences]))
    by_popularity = np.argsort(-popularity, kind="stable")
    warm_by_popularity = by_popularity[np.isin(by_popularity, train_items)]
    for seq in sequences:
        if seq[-1] in train_items:
            continue
        unseen = warm_by_popularity[~np.isin(warm_by_popularity, seq)]
        seq[-1] = unseen[0]


def _timestamps(length: int, rng: np.random.Generator, *, spread_users: bool) -> IntArray:
    """Timestamps for one user's sequence (history, valid, test), sorted ascending.

    Clean: history in the first 80% of the timeline, valid in the next 10%, test in the
    last 10%. With ``spread_users`` each user is active in a random sub-window of the whole
    timeline instead, so a leave-last-one-out split leaks future data globally.
    """
    if spread_users:
        start = rng.uniform(0.0, 0.7)
        end = start + rng.uniform(0.1, 0.3)
        fractions = np.sort(rng.uniform(start, end, size=length))
    else:
        history = np.sort(rng.uniform(0.0, _TRAIN_END, size=length - 2))
        valid = rng.uniform(_TRAIN_END, _VALID_END)
        test = rng.uniform(_VALID_END, 1.0)
        fractions = np.concatenate([history, [valid, test]])
    return (_T0 + np.floor(fractions * _DURATION)).astype(np.int64)


def _build_interactions(
    sequences: list[IntArray],
    times: list[IntArray],
    user_names: list[str],
    item_names: npt.NDArray[np.str_],
    rng: np.random.Generator,
    *,
    overlap: bool,
) -> Interactions:
    users: list[str] = []
    items: list[str] = []
    stamps: list[int] = []
    splits: list[str] = []
    for user, seq, ts in zip(user_names, sequences, times, strict=True):
        n = len(seq)
        users.extend([user] * n)
        items.extend(item_names[seq].tolist())
        stamps.extend(ts.tolist())
        splits.extend(["train"] * (n - 2) + ["valid", "test"])

    if overlap:
        # Duplicate some users' test rows into the validation split.
        for u in _pick_users(len(user_names), _OVERLAP_SHARE, rng):
            users.append(user_names[u])
            items.append(str(item_names[sequences[u][-1]]))
            stamps.append(int(times[u][-1]))
            splits.append("valid")

    df = pd.DataFrame(
        {
            "user_id": users,
            "item_id": items,
            "timestamp": np.asarray(stamps, dtype=np.int64),
            "split": splits,
        }
    )
    return Interactions(df, source="<synthetic>")


# --------------------------------------------------------------------------------------
# Predictions
# --------------------------------------------------------------------------------------


def _build_predictions(
    sequences: list[IntArray],
    user_names: list[str],
    item_names: npt.NDArray[np.str_],
    n_items: int,
    seed: int,
    flaws: frozenset[str],
) -> Predictions:
    train_counts = np.bincount(np.concatenate([seq[:-2] for seq in sequences]), minlength=n_items)
    pop_order = np.argsort(-train_counts, kind="stable").astype(np.int64)
    warm = train_counts > 0

    # Per user: unseen items (not in history or the valid item) in popularity order.
    unseen_by_pop: list[IntArray] = []
    for seq in sequences:
        seen = np.zeros(n_items, dtype=bool)
        seen[seq[:-1]] = True
        unseen_by_pop.append(pop_order[~seen[pop_order]])

    candidates: list[IntArray] | None = None
    if "sampled_candidates" in flaws:
        cand_rng = np.random.default_rng([seed, 3])
        candidates = []
        for seq, unseen in zip(sequences, unseen_by_pop, strict=True):
            negatives = unseen[unseen != seq[-1]]
            size = min(_N_CANDIDATES - 1, len(negatives))
            sampled = cand_rng.choice(negatives, size=size, replace=False)
            candidates.append(cand_rng.permutation(np.append(sampled, seq[-1])).astype(np.int64))

    n_runs = 1 if "single_seed" in flaws else _N_RUNS
    weak = "weak_model" in flaws

    def make_run(
        name: str, rng: np.random.Generator, hit_prob: float, random: bool
    ) -> PredictionRun:
        ranked: dict[str, tuple[str, ...]] = {}
        pools: dict[str, tuple[str, ...]] = {}
        for u, (user, seq) in enumerate(zip(user_names, sequences, strict=True)):
            target = seq[-1]
            if random:
                order = rng.permutation(unseen_by_pop[u])
            else:
                order = unseen_by_pop[u]
                if warm[target] and rng.random() < hit_prob:
                    order = np.insert(order[order != target], rng.integers(_TOP_SLOTS), target)
            if candidates is not None:
                order = order[np.isin(order, candidates[u])]
                pools[user] = tuple(item_names[candidates[u]].tolist())
            ranked[user] = tuple(item_names[order[:_N_RECS]].tolist())
        return PredictionRun(name=name, ranked_items=ranked, candidates=pools or None)

    runs = tuple(
        make_run(f"model_seed{r}", np.random.default_rng([seed, 1, r]), _MODEL_HIT_PROB, weak)
        for r in range(n_runs)
    )
    comparison = tuple(
        make_run(
            f"comparison_seed{r}", np.random.default_rng([seed, 2, r]), _COMPARISON_HIT_PROB, False
        )
        for r in range(_N_RUNS)
    )

    targets = {
        user: str(item_names[seq[-1]]) for user, seq in zip(user_names, sequences, strict=True)
    }
    reported = _reported_numbers(runs, targets)
    if "wrong_reported_metric" in flaws:
        reported[_WRONG_METRIC] = round(min(1.0, reported[_WRONG_METRIC] + _WRONG_METRIC_OFFSET), 4)
    return Predictions(runs=runs, baseline_runs=comparison, reported=reported)


def _reported_numbers(runs: tuple[PredictionRun, ...], targets: dict[str, str]) -> dict[str, float]:
    """Mean HR/NDCG/MRR@K over runs, rounded to 4 decimals like a paper table.

    Single relevant item per user with 1-indexed rank r: HR = 1, NDCG = 1/log2(r + 1),
    MRR = 1/r if r <= K, else 0.
    """
    reported: dict[str, float] = {}
    for k in _REPORTED_KS:
        hr, ndcg, mrr = [], [], []
        for run in runs:
            ranks = np.array(
                [_rank(run.ranked_items[user], target) for user, target in targets.items()],
                dtype=np.float64,
            )
            hit = ranks <= k
            hr.append(hit.mean())
            ndcg.append(np.where(hit, 1.0 / np.log2(ranks + 1.0), 0.0).mean())
            mrr.append(np.where(hit, 1.0 / ranks, 0.0).mean())
        reported[f"HR@{k}"] = round(float(np.mean(hr)), 4)
        reported[f"NDCG@{k}"] = round(float(np.mean(ndcg)), 4)
        reported[f"MRR@{k}"] = round(float(np.mean(mrr)), 4)
    return reported


def _rank(ranked: tuple[str, ...], target: str) -> float:
    """1-indexed rank of ``target`` in ``ranked``, or infinity if absent."""
    try:
        return float(ranked.index(target) + 1)
    except ValueError:
        return float("inf")
