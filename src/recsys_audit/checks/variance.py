"""C6: seed variance and significance.

A single run says nothing about how much results move between seeds, and an improvement
smaller than the seed-to-seed spread, or one that is not statistically significant, is not
evidence that one model is better than another.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd

from recsys_audit.checks.base import (
    Check,
    CheckResult,
    Finding,
    combine_findings,
    evaluate_runs,
    fmt,
)
from recsys_audit.config import AuditConfig
from recsys_audit.data import Interactions, Predictions
from recsys_audit.metrics import RunMetrics, metric_key, target_items
from recsys_audit.stats import bootstrap_ci, holm_correction, mean_std, wilcoxon_test

CHECK_ID = "seed_variance"
TITLE = "Seed variance and significance"


def _seed_summary(evaluations: Sequence[RunMetrics], config: AuditConfig) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key in evaluations[0].means:
        values = [e.means[key] for e in evaluations]
        mean, std = mean_std(values)
        low, high = bootstrap_ci(values, n_resamples=config.n_bootstrap, seed=config.seed)
        summary[key] = {"mean": mean, "std": std, "ci95": [low, high], "values": values}
    return summary


def _per_user_mean(evaluations: Sequence[RunMetrics]) -> pd.DataFrame:
    """Per-user metrics averaged over runs, for users present in every run."""
    frames = [e.per_user for e in evaluations]
    common = frames[0].index
    for frame in frames[1:]:
        common = common.intersection(frame.index)
    return sum((f.loc[common] for f in frames[1:]), frames[0].loc[common]) / len(frames)


def check_seed_variance(
    interactions: Interactions, predictions: Predictions | None, config: AuditConfig
) -> CheckResult:
    """Summarise seed variance and test the model against the comparison model."""
    seeds_rec = (
        f"Run at least {config.recommended_seeds} seeds and report mean ± std "
        "(or a confidence interval) for every metric."
    )
    if predictions is None:
        return CheckResult(CHECK_ID, TITLE, "SKIP", "No predictions were given.", {}, seeds_rec)

    targets = target_items(interactions)
    model_evals = evaluate_runs(predictions.runs, targets, config.ks)
    model_summary = _seed_summary(model_evals, config)
    n_runs = len(model_evals)
    details: dict[str, Any] = {
        "runs": n_runs,
        "model": model_summary,
        "alpha": config.alpha,
    }
    findings: list[Finding] = []
    keys = [metric_key(config.primary_metric, k) for k in config.ks]
    k0 = keys[0]

    if n_runs < 2:
        findings.append(
            Finding(
                "WARN",
                "Only one run was given, so seed-to-seed variance cannot be estimated.",
                seeds_rec,
            )
        )

    if not predictions.baseline_runs:
        m = model_summary[k0]
        spread = f" ± {fmt(m['std'])}" if n_runs > 1 else ""
        return combine_findings(
            CHECK_ID,
            TITLE,
            findings,
            pass_summary=(
                f"Across {n_runs} runs, {k0} = {fmt(m['mean'])}{spread}; no comparison model "
                "was given for a significance test."
            ),
            pass_recommendation=(
                "Report mean ± std; pass --baseline-predictions to test a claimed improvement."
            ),
            details=details,
        )

    base_evals = evaluate_runs(predictions.baseline_runs, targets, config.ks)
    base_summary = _seed_summary(base_evals, config)
    model_users = _per_user_mean(model_evals)
    base_users = _per_user_mean(base_evals)
    common = model_users.index.intersection(base_users.index)
    model_users, base_users = model_users.loc[common], base_users.loc[common]

    all_keys = list(model_summary)
    tests = {key: wilcoxon_test(model_users[key], base_users[key]) for key in all_keys}
    adjusted = dict(
        zip(all_keys, holm_correction([t.p_value for t in tests.values()]), strict=True)
    )
    comparison: dict[str, Any] = {}
    for key in all_keys:
        gap = model_summary[key]["mean"] - base_summary[key]["mean"]
        comparison[key] = {
            "model_mean": model_summary[key]["mean"],
            "baseline_mean": base_summary[key]["mean"],
            "gap": gap,
            "seed_std": max(model_summary[key]["std"], base_summary[key]["std"]),
            "p_value": tests[key].p_value,
            "p_value_holm": adjusted[key],
            "effect_size_rank_biserial": tests[key].effect_size,
            "paired_users": tests[key].n_pairs,
        }
    details |= {
        "baseline_runs": len(base_evals),
        "baseline": base_summary,
        "comparison": comparison,
    }

    can_estimate_std = n_runs > 1 or len(base_evals) > 1
    for key in keys:
        c = comparison[key]
        if c["gap"] <= 0:
            findings.append(
                Finding(
                    "WARN",
                    f"The model does not improve on the comparison model on {key} "
                    f"({fmt(c['model_mean'])} vs {fmt(c['baseline_mean'])}).",
                    "Do not claim an improvement over the comparison model.",
                )
            )
        elif can_estimate_std and c["seed_std"] > c["gap"]:
            findings.append(
                Finding(
                    "FAIL",
                    f"The seed-to-seed std of {key} ({fmt(c['seed_std'])}) is larger than the "
                    f"claimed gap to the comparison model ({fmt(c['gap'])}).",
                    "Do not claim an improvement that is smaller than seed noise; run more seeds "
                    "or report the comparison as inconclusive.",
                )
            )
        elif c["p_value_holm"] > config.alpha:
            findings.append(
                Finding(
                    "WARN",
                    f"The improvement on {key} is not significant (Holm-adjusted p = "
                    f"{c['p_value_holm']:.3f} > {config.alpha}).",
                    "Report the paired test; do not claim a significant improvement.",
                )
            )

    c = comparison[k0]
    p_text = "p < 0.001" if c["p_value_holm"] < 0.001 else f"p = {c['p_value_holm']:.3f}"
    return combine_findings(
        CHECK_ID,
        TITLE,
        findings,
        pass_summary=(
            f"The model beats the comparison model on {k0} by {fmt(c['gap'])} "
            f"({p_text}, Holm-adjusted Wilcoxon), above the seed std of {fmt(c['seed_std'])}."
        ),
        pass_recommendation="Report mean ± std over seeds and the paired test.",
        details=details,
    )


CHECK = Check(
    check_id=CHECK_ID,
    code="C6",
    title=TITLE,
    detects="Single-seed results, gaps smaller than seed noise, non-significant improvements.",
    reference="Sun et al., Are We Evaluating Rigorously? Benchmarking Recommendation for "
    "Reproducible Evaluation and Fair Comparison, RecSys 2020",
    run=check_seed_variance,
)
