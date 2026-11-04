from __future__ import annotations

import dataclasses

import pytest

from recsys_audit.checks.sampling import check_sampled_metrics
from recsys_audit.config import AuditConfig
from tests.helpers import dataset

CONFIG = AuditConfig()


def test_skips_without_predictions() -> None:
    assert check_sampled_metrics(dataset().interactions, None, CONFIG).status == "SKIP"


def test_clean_full_ranking_passes() -> None:
    ds = dataset()
    result = check_sampled_metrics(ds.interactions, ds.predictions, CONFIG)
    assert result.status == "PASS"
    assert result.details["sampled"] is False


def test_sampled_candidates_warn() -> None:
    ds = dataset("sampled_candidates")
    result = check_sampled_metrics(ds.interactions, ds.predictions, CONFIG)
    assert result.status == "WARN"
    assert result.details["candidates_min"] == 100
    assert result.details["candidates_median"] == 100
    # random ranker on 100 candidates: HR@10 = 10 / 100
    hr = result.details["model_vs_random_ranker"]["HR@10"]
    assert hr["random_ranker"] == pytest.approx(0.1)
    assert hr["ratio"] > 1
    assert "full-ranking metrics" in result.recommendation


def test_small_candidate_sets_fail() -> None:
    # a 60-item catalogue leaves fewer than 99 unseen negatives per user
    ds = dataset("sampled_candidates", n_items=60)
    result = check_sampled_metrics(ds.interactions, ds.predictions, CONFIG)
    assert result.status == "FAIL"
    assert result.details["candidates_min"] < 100


def test_full_predictions_give_sampled_vs_full_ordering() -> None:
    sampled = dataset("sampled_candidates")
    # same seed and no other flaws: the clean runs are the same model, ranked in full
    full_runs = dataset().predictions.runs
    preds = dataclasses.replace(sampled.predictions, full_runs=full_runs)
    result = check_sampled_metrics(sampled.interactions, preds, CONFIG)
    ordering = result.details["sampled_vs_full_ordering"]["NDCG@10"]
    assert set(ordering["sampled"]) == {"model", "MostPop", "RecentPop"}
    # sampled scores are inflated for every model
    for name, value in ordering["sampled"].items():
        assert value >= ordering["full"][name]
    assert ordering["kendall_tau"] is None or -1.0 <= ordering["kendall_tau"] <= 1.0
