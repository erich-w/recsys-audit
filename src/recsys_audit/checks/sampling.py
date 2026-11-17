"""C2: sampled-metric inflation.

Ranking the target against a small sample of negatives instead of the whole catalogue
inflates metrics and can change which model looks best.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from recsys_audit.baselines import most_pop, recent_pop, user_histories
from recsys_audit.checks.base import (
    Check,
    CheckResult,
    evaluate_runs,
    mean_metrics,
    recommends_seen_items,
)
from recsys_audit.config import AuditConfig
from recsys_audit.data import Interactions, PredictionRun, Predictions
from recsys_audit.metrics import metric_key, random_ranker_expectation, target_items
from recsys_audit.stats import kendall_tau

CHECK_ID = "sampled_metrics"
TITLE = "Sampled-metric inflation"

_REC = (
    "Report full-ranking metrics; sampled metrics are inconsistent with full-ranking ones and "
    "can flip the ordering of models."
)


def _random_expectation(
    run: PredictionRun,
    users: list[str],
    ks: tuple[int, ...],
    targets: dict[str, frozenset[str]],
) -> dict[str, float]:
    """Mean expected score of a random ranker over each user's candidate set, counting the
    user's targets that are in that set (users can have several test items)."""
    pools = run.candidates or {}
    sums: dict[str, float] = {}
    for user in users:
        pool = pools[user]
        relevant = len(targets[user].intersection(pool))
        for k in ks:
            expected = random_ranker_expectation(
                len(pool), k, n_relevant=relevant, n_targets=len(targets[user])
            )
            for key, value in expected.items():
                sums[key] = sums.get(key, 0.0) + value
    return {key: total / len(users) for key, total in sums.items()} if users else sums


def _model_ordering(
    interactions: Interactions,
    sampled_run: PredictionRun,
    sampled_runs: list[PredictionRun],
    full_runs: tuple[PredictionRun, ...],
    targets: dict[str, frozenset[str]],
    config: AuditConfig,
    exclude_seen: bool,
) -> dict[str, Any]:
    """Primary metric of the model, MostPop and RecentPop under sampled vs full ranking,
    plus Kendall tau between the two orderings at each K."""
    users = sorted(set(sampled_run.ranked_items) & set(targets))
    n = config.max_k
    pools = sampled_run.candidates
    baselines: dict[str, dict[str, PredictionRun]] = {
        "MostPop": {
            "sampled": most_pop(
                interactions, users, n, exclude_seen=exclude_seen, candidates=pools
            ),
            "full": most_pop(interactions, users, n, exclude_seen=exclude_seen),
        },
        "RecentPop": {
            "sampled": recent_pop(
                interactions,
                users,
                n,
                window=config.recent_window,
                exclude_seen=exclude_seen,
                candidates=pools,
            ),
            "full": recent_pop(
                interactions, users, n, window=config.recent_window, exclude_seen=exclude_seen
            ),
        },
    }
    scores: dict[str, dict[str, dict[str, float]]] = {
        "model": {
            "sampled": mean_metrics(evaluate_runs(sampled_runs, targets, config.ks)),
            "full": mean_metrics(evaluate_runs(full_runs, targets, config.ks)),
        }
    }
    for name, runs in baselines.items():
        scores[name] = {
            protocol: evaluate_runs([run], targets, config.ks)[0].means
            for protocol, run in runs.items()
        }

    names = list(scores)
    ordering: dict[str, Any] = {}
    for k in config.ks:
        key = metric_key(config.primary_metric, k)
        sampled = [scores[m]["sampled"][key] for m in names]
        full = [scores[m]["full"][key] for m in names]
        flips = [
            f"{names[i]} vs {names[j]}"
            for i in range(len(names))
            for j in range(i + 1, len(names))
            if np.sign(sampled[i] - sampled[j]) != np.sign(full[i] - full[j])
        ]
        tau = kendall_tau(sampled, full)
        ordering[key] = {
            "sampled": dict(zip(names, sampled, strict=True)),
            "full": dict(zip(names, full, strict=True)),
            "kendall_tau": None if math.isnan(tau) else tau,
            "flipped_pairs": flips,
        }
    return ordering


def check_sampled_metrics(
    interactions: Interactions, predictions: Predictions | None, config: AuditConfig
) -> CheckResult:
    """Flag metrics computed on sampled candidate sets and quantify the inflation."""
    if predictions is None:
        return CheckResult(
            CHECK_ID,
            TITLE,
            "SKIP",
            "No predictions were given.",
            {},
            "Pass --predictions to check how metrics are computed.",
        )

    sampled_runs = [r for r in predictions.runs if r.is_sampled]
    sampled_baselines = [r for r in predictions.baseline_runs if r.is_sampled]
    n_items = int(interactions.df["item_id"].nunique())
    if not sampled_runs and not sampled_baselines:
        return CheckResult(
            CHECK_ID,
            TITLE,
            "PASS",
            "Predictions rank the full catalogue, not sampled candidate sets.",
            {"sampled": False, "catalogue_size": n_items},
            "No action needed.",
        )

    runs = sampled_runs or sampled_baselines
    sizes = [len(pool) for run in runs for pool in (run.candidates or {}).values()]
    smallest, median_size = min(sizes), float(np.median(sizes))
    targets = target_items(interactions)
    first = runs[0]
    users = sorted(set(first.ranked_items) & set(targets))
    model = mean_metrics(evaluate_runs(runs, targets, config.ks))
    random = _random_expectation(first, users, config.ks, targets)
    vs_random = {
        key: {
            "model": model[key],
            "random_ranker": random[key],
            "ratio": model[key] / random[key] if random[key] > 0 else None,
        }
        for key in random
    }

    details: dict[str, Any] = {
        "sampled": True,
        "sampled_runs": [r.name for r in sampled_runs],
        "sampled_baseline_runs": [r.name for r in sampled_baselines],
        "catalogue_size": n_items,
        "candidates_min": smallest,
        "candidates_median": median_size,
        "candidates_max": max(sizes),
        "min_candidates": config.min_candidates,
        "model_vs_random_ranker": vs_random,
    }

    if sampled_runs and predictions.full_runs:
        exclude_seen = not recommends_seen_items(
            predictions.full_runs, user_histories(interactions)
        )[0]
        details["sampled_vs_full_ordering"] = _model_ordering(
            interactions,
            first,
            sampled_runs,
            predictions.full_runs,
            targets,
            config,
            exclude_seen,
        )

    key = metric_key(config.primary_metric, config.ks[0])
    ratio = vs_random[key]["ratio"]
    inflation = f" The model's {key} is {ratio:.1f}x a random ranker's." if ratio else ""
    flips = details.get("sampled_vs_full_ordering", {}).get(key, {}).get("flipped_pairs", [])
    flip_note = (
        f" Sampled vs full ranking flips {len(flips)} model pair(s) on {key}." if flips else ""
    )

    if smallest < config.min_candidates:
        summary = (
            f"Metrics are computed on sampled candidate sets as small as {smallest} "
            f"items (fewer than {config.min_candidates}) out of {n_items:,}." + flip_note
        )
        return CheckResult(CHECK_ID, TITLE, "FAIL", summary, details, _REC)

    summary = (
        f"Metrics are computed on sampled candidate sets of about {median_size:.0f} items "
        f"instead of the full catalogue of {n_items:,}.{inflation}{flip_note}"
    )
    return CheckResult(CHECK_ID, TITLE, "WARN", summary, details, _REC)


CHECK = Check(
    check_id=CHECK_ID,
    code="C2",
    title=TITLE,
    detects="Metrics computed on sampled candidate sets instead of the full catalogue.",
    reference="Krichene & Rendle, On Sampled Metrics for Item Recommendation, KDD 2020",
    run=check_sampled_metrics,
)
