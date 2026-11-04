"""C4: metric recomputation.

Recompute HR/NDCG/MRR@K from the predictions with the reference implementation and compare
them with the reported numbers. Catches off-by-one ranks, wrong NDCG normalisation,
averaging over the wrong set of users, and best-seed reporting.
"""

from __future__ import annotations

from typing import Any

from recsys_audit.checks.base import (
    Check,
    CheckResult,
    Finding,
    combine_findings,
    evaluate_runs,
    fmt,
    mean_metrics,
    pct,
)
from recsys_audit.config import AuditConfig
from recsys_audit.data import Interactions, Predictions
from recsys_audit.metrics import parse_metric_key, target_items

CHECK_ID = "metric_recomputation"
TITLE = "Metric recomputation"


def check_metric_recomputation(
    interactions: Interactions, predictions: Predictions | None, config: AuditConfig
) -> CheckResult:
    """Recompute metrics and compare them with reported values within ``metric_tol``."""
    if predictions is None:
        return CheckResult(
            CHECK_ID,
            TITLE,
            "SKIP",
            "No predictions were given, so metrics cannot be recomputed.",
            {},
            "Pass --predictions (and --reported) to recompute and cross-check metrics.",
        )

    reported = dict(predictions.reported or {})
    ks = sorted(set(config.ks) | {parse_metric_key(key)[1] for key in reported})
    targets = target_items(interactions)
    evaluations = evaluate_runs(predictions.runs, targets, ks)
    recomputed = mean_metrics(evaluations)
    n_runs = len(evaluations)
    n_test_users = len(targets)

    missing = max(len(e.missing_users) for e in evaluations)
    extra = max(e.n_extra_users for e in evaluations)
    short_lists = max(
        sum(
            len(items) < config.max_k for user, items in run.ranked_items.items() if user in targets
        )
        for run in predictions.runs
    )

    details: dict[str, Any] = {
        "runs": n_runs,
        "test_users": n_test_users,
        "evaluated_users": min(e.n_evaluated for e in evaluations),
        "test_users_without_predictions": missing,
        "non_test_users_with_predictions": extra,
        "users_with_fewer_than_max_k_items": short_lists,
        "recomputed_mean": recomputed,
        "recomputed_per_run": {e.name: e.means for e in evaluations},
        "metric_tol": config.metric_tol,
    }

    findings: list[Finding] = []
    comparison: dict[str, dict[str, Any]] = {}
    for key, claimed in reported.items():
        mean_value = recomputed[key]
        diff = claimed - mean_value
        matching_runs = [
            e.name for e in evaluations if abs(claimed - e.means[key]) <= config.metric_tol
        ]
        comparison[key] = {
            "reported": claimed,
            "recomputed": mean_value,
            "difference": diff,
            "matches_mean": abs(diff) <= config.metric_tol,
            "matching_runs": matching_runs,
        }
        if abs(diff) <= config.metric_tol:
            continue
        if matching_runs and n_runs > 1:
            findings.append(
                Finding(
                    "WARN",
                    f"Reported {key} = {fmt(claimed)} matches a single run "
                    f"({', '.join(matching_runs[:3])}) but not the mean over {n_runs} runs "
                    f"({fmt(mean_value)}).",
                    "Report the mean (and std) over all seeds, not the best seed.",
                )
            )
        else:
            findings.append(
                Finding(
                    "FAIL",
                    f"Reported {key} = {fmt(claimed)} differs from the recomputed "
                    f"{fmt(mean_value)} (difference {abs(diff):.4f} > tolerance "
                    f"{config.metric_tol}).",
                    "Recompute the reported metrics with a reference implementation; check rank "
                    "indexing, NDCG normalisation and which users are averaged.",
                )
            )
    if comparison:
        details["comparison"] = comparison

    if missing:
        findings.append(
            Finding(
                "WARN",
                f"{missing} of {n_test_users} test users ({pct(missing / n_test_users)}) have no "
                "predictions, so metrics average over a subset.",
                "Produce predictions for every test user, or state which users were excluded.",
            )
        )
    if extra:
        findings.append(
            Finding(
                "WARN",
                f"{extra} users with predictions are not test users.",
                "Check that metrics are averaged over the test users only.",
            )
        )
    if short_lists:
        findings.append(
            Finding(
                "WARN",
                f"{short_lists} users have fewer than {config.max_k} recommendations, so @"
                f"{config.max_k} metrics are truncated.",
                f"Return at least {config.max_k} items per user.",
            )
        )

    key = f"{config.primary_metric}@{config.ks[0]}"
    if reported:
        pass_summary = (
            f"All {len(reported)} reported metrics match the recomputed values within "
            f"±{config.metric_tol}."
        )
    else:
        pass_summary = (
            f"Recomputed {key} = {fmt(recomputed[key])} over {n_runs} run(s); no reported "
            "numbers were given to compare."
        )
    return combine_findings(
        CHECK_ID,
        TITLE,
        findings,
        pass_summary=pass_summary,
        pass_recommendation="Report the recomputed values (mean over seeds)."
        if not reported
        else "No action needed.",
        details=details,
    )


CHECK = Check(
    check_id=CHECK_ID,
    code="C4",
    title=TITLE,
    detects="Reported metrics that differ from a reference recomputation from the predictions.",
    reference="Sun et al., Are We Evaluating Rigorously? Benchmarking Recommendation for "
    "Reproducible Evaluation and Fair Comparison, RecSys 2020",
    run=check_metric_recomputation,
)
