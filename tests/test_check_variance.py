from __future__ import annotations

import dataclasses

from recsys_audit.checks.variance import check_seed_variance
from recsys_audit.config import AuditConfig
from recsys_audit.metrics import evaluate_run, target_items
from tests.helpers import dataset

CONFIG = AuditConfig()


def test_skips_without_predictions() -> None:
    result = check_seed_variance(dataset().interactions, None, CONFIG)
    assert result.status == "SKIP"
    assert "at least 5 seeds" in result.recommendation


def test_clean_passes() -> None:
    ds = dataset()
    result = check_seed_variance(ds.interactions, ds.predictions, CONFIG)
    assert result.status == "PASS"
    summary = result.details["model"]["NDCG@10"]
    assert len(summary["values"]) == 5
    assert summary["ci95"][0] <= summary["mean"] <= summary["ci95"][1]
    comparison = result.details["comparison"]["NDCG@10"]
    assert comparison["gap"] > comparison["seed_std"]
    assert comparison["p_value_holm"] < 0.05
    assert comparison["effect_size_rank_biserial"] > 0
    assert comparison["paired_users"] == 300


def test_single_seed_warns() -> None:
    ds = dataset("single_seed")
    result = check_seed_variance(ds.interactions, ds.predictions, CONFIG)
    assert result.status == "WARN"
    assert "Only one run" in result.summary
    assert result.details["model"]["NDCG@10"]["std"] == 0.0


def test_without_comparison_model_passes_with_summary() -> None:
    ds = dataset()
    preds = dataclasses.replace(ds.predictions, baseline_runs=())
    result = check_seed_variance(ds.interactions, preds, CONFIG)
    assert result.status == "PASS"
    assert "±" in result.summary
    assert "comparison" not in result.details


def test_gap_smaller_than_seed_std_fails() -> None:
    # Comparison model = the model's own runs with the best seed swapped for the worst one:
    # a tiny positive gap but the full seed-to-seed spread.
    ds = dataset()
    targets = target_items(ds.interactions)
    runs = sorted(
        ds.predictions.runs, key=lambda r: evaluate_run(r, targets, [10]).means["NDCG@10"]
    )
    comparison = (runs[0], *runs[:-1])
    preds = dataclasses.replace(ds.predictions, baseline_runs=comparison)
    result = check_seed_variance(ds.interactions, preds, CONFIG)
    assert result.status == "FAIL"
    assert "larger than the claimed gap" in result.summary


def test_no_improvement_warns() -> None:
    ds = dataset()
    preds = dataclasses.replace(ds.predictions, baseline_runs=ds.predictions.runs)
    result = check_seed_variance(ds.interactions, preds, CONFIG)
    assert result.status == "WARN"
    assert "does not improve" in result.summary
    assert result.details["comparison"]["NDCG@10"]["p_value"] == 1.0


def test_non_significant_improvement_warns() -> None:
    # One run each: no std estimate, and comparing a run with a near-identical run gives a
    # tiny, non-significant gap.
    ds = dataset()
    model_run, other = ds.predictions.runs[0], ds.predictions.runs[1]
    targets = target_items(ds.interactions)
    score = {r.name: evaluate_run(r, targets, [10]).means["NDCG@10"] for r in (model_run, other)}
    better, worse = sorted((model_run, other), key=lambda r: -score[r.name])
    preds = dataclasses.replace(ds.predictions, runs=(better,), baseline_runs=(worse,))
    result = check_seed_variance(ds.interactions, preds, AuditConfig(ks=(10,)))
    assert result.status == "WARN"
    assert any("not significant" in issue for issue in result.details["issues"])
