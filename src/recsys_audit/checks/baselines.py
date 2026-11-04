"""C5: baseline sanity.

A model that does not clearly beat popularity baselines on the same test users is not
evidence of progress, however good its absolute numbers look.
"""

from __future__ import annotations

import math
from typing import Any

from recsys_audit.baselines import most_pop, recent_pop, user_histories
from recsys_audit.checks.base import (
    Check,
    CheckResult,
    Finding,
    combine_findings,
    evaluate_runs,
    fmt,
    mean_metrics,
    pct,
    recommends_seen_items,
)
from recsys_audit.config import AuditConfig
from recsys_audit.data import Interactions, PredictionRun, Predictions
from recsys_audit.metrics import metric_key, target_items

CHECK_ID = "baseline_sanity"
TITLE = "Baseline sanity"

_REC = (
    "Include simple popularity baselines (MostPop, RecentPop) in the results table and tune "
    "them; check the training pipeline if the model cannot beat them."
)


def _relative_gain(model: float, baseline: float) -> float:
    if baseline > 0:
        return (model - baseline) / baseline
    return math.inf if model > 0 else 0.0


def check_baseline_sanity(
    interactions: Interactions, predictions: Predictions | None, config: AuditConfig
) -> CheckResult:
    """Compare the model with MostPop and RecentPop on the same users and candidates."""
    if predictions is None:
        return CheckResult(
            CHECK_ID,
            TITLE,
            "SKIP",
            "No predictions were given, so the model cannot be compared with baselines.",
            {},
            "Pass --predictions to compare the model with popularity baselines.",
        )

    targets = target_items(interactions)
    histories = user_histories(interactions)
    exclude_seen = not recommends_seen_items(predictions.runs, histories)[0]

    def baselines_for(run: PredictionRun) -> tuple[PredictionRun, PredictionRun]:
        users = sorted(set(run.ranked_items) & set(targets))
        kwargs: dict[str, Any] = {"exclude_seen": exclude_seen, "candidates": run.candidates}
        return (
            most_pop(interactions, users, config.max_k, **kwargs),
            recent_pop(interactions, users, config.max_k, window=config.recent_window, **kwargs),
        )

    # Baselines follow the model's protocol: same users, same candidate sets, same seen-item
    # filtering. With sampled candidates they are recomputed for every run's candidates.
    if any(run.is_sampled for run in predictions.runs):
        pairs = [baselines_for(run) for run in predictions.runs]
    else:
        pairs = [baselines_for(predictions.runs[0])]
    model = mean_metrics(evaluate_runs(predictions.runs, targets, config.ks))
    mostpop = mean_metrics(evaluate_runs([p[0] for p in pairs], targets, config.ks))
    recentpop = mean_metrics(evaluate_runs([p[1] for p in pairs], targets, config.ks))

    table = {
        key: {"model": model[key], "MostPop": mostpop[key], "RecentPop": recentpop[key]}
        for key in model
    }
    keys = [metric_key(config.primary_metric, k) for k in config.ks]
    gains = {
        key: {
            "vs_MostPop": _relative_gain(model[key], mostpop[key]),
            "vs_RecentPop": _relative_gain(model[key], recentpop[key]),
        }
        for key in keys
    }
    details: dict[str, Any] = {
        "metrics": table,
        "relative_gain": gains,
        "baselines_exclude_seen_items": exclude_seen,
        "sampled_candidates": any(run.is_sampled for run in predictions.runs),
        "recent_window": config.recent_window,
        "baseline_margin": config.baseline_margin,
    }

    findings: list[Finding] = []
    not_beaten = [k for k in keys if model[k] <= mostpop[k]]
    small = [
        k for k in keys if k not in not_beaten and gains[k]["vs_MostPop"] < config.baseline_margin
    ]
    recent_wins = [k for k in keys if model[k] <= recentpop[k]]
    if not_beaten:
        k = not_beaten[0]
        findings.append(
            Finding(
                "FAIL",
                f"The model does not beat MostPop: {k} {fmt(model[k])} vs {fmt(mostpop[k])}.",
                _REC,
            )
        )
    if small:
        k = small[0]
        findings.append(
            Finding(
                "WARN",
                f"The model beats MostPop by only {pct(gains[k]['vs_MostPop'])} on {k} "
                f"(margin {pct(config.baseline_margin)}).",
                _REC,
            )
        )
    if recent_wins and not not_beaten:
        k = recent_wins[0]
        findings.append(
            Finding(
                "WARN",
                f"RecentPop matches or beats the model on {k} ({fmt(recentpop[k])} vs "
                f"{fmt(model[k])}).",
                _REC,
            )
        )

    k = keys[0]
    pass_summary = (
        f"The model beats MostPop by {pct(gains[k]['vs_MostPop'])} and RecentPop by "
        f"{pct(gains[k]['vs_RecentPop'])} on {k}."
    )
    return combine_findings(
        CHECK_ID,
        TITLE,
        findings,
        pass_summary=pass_summary,
        pass_recommendation="Report these baselines alongside the model.",
        details=details,
    )


CHECK = Check(
    check_id=CHECK_ID,
    code="C5",
    title=TITLE,
    detects="Models that do not clearly beat MostPop / RecentPop on the same test users.",
    reference="Ferrari Dacrema et al., Are We Really Making Much Progress? A Worrying "
    "Analysis of Recent Neural Recommendation Approaches, RecSys 2019",
    run=check_baseline_sanity,
)
