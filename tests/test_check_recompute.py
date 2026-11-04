from __future__ import annotations

import dataclasses

import pytest

from recsys_audit.checks.recompute import check_metric_recomputation
from recsys_audit.config import AuditConfig
from recsys_audit.data import PredictionRun, Predictions
from tests.helpers import dataset

CONFIG = AuditConfig()


def test_skips_without_predictions() -> None:
    assert check_metric_recomputation(dataset().interactions, None, CONFIG).status == "SKIP"


def test_clean_passes() -> None:
    ds = dataset()
    result = check_metric_recomputation(ds.interactions, ds.predictions, CONFIG)
    assert result.status == "PASS"
    assert result.details["test_users_without_predictions"] == 0
    assert all(c["matches_mean"] for c in result.details["comparison"].values())
    assert "match the recomputed values" in result.summary


def test_wrong_reported_metric_fails() -> None:
    ds = dataset("wrong_reported_metric")
    result = check_metric_recomputation(ds.interactions, ds.predictions, CONFIG)
    assert result.status == "FAIL"
    comparison = result.details["comparison"]["NDCG@10"]
    assert comparison["difference"] == pytest.approx(0.03, abs=1e-4)
    assert not comparison["matches_mean"]
    assert "NDCG@10" in result.summary


def test_passes_without_reported_numbers() -> None:
    ds = dataset()
    preds = dataclasses.replace(ds.predictions, reported=None)
    result = check_metric_recomputation(ds.interactions, preds, CONFIG)
    assert result.status == "PASS"
    assert "no reported numbers" in result.summary
    assert "comparison" not in result.details


def test_best_seed_reporting_warns() -> None:
    ds = dataset()
    per_run = check_metric_recomputation(ds.interactions, ds.predictions, CONFIG).details[
        "recomputed_per_run"
    ]
    best = max(per_run, key=lambda name: per_run[name]["HR@10"])
    preds = dataclasses.replace(ds.predictions, reported={"HR@10": per_run[best]["HR@10"]})
    result = check_metric_recomputation(ds.interactions, preds, CONFIG)
    assert result.status == "WARN"
    assert "matches a single run" in result.summary
    assert best in result.details["comparison"]["HR@10"]["matching_runs"]


def test_reported_k_outside_config_is_recomputed() -> None:
    ds = dataset()
    preds = dataclasses.replace(ds.predictions, reported={"HR@5": 0.0})
    result = check_metric_recomputation(ds.interactions, preds, CONFIG)
    assert "HR@5" in result.details["recomputed_mean"]
    assert result.status == "FAIL"


def test_missing_extra_and_short_predictions_warn() -> None:
    ds = dataset()
    ranked = dict(ds.predictions.runs[0].ranked_items)
    users = sorted(ranked)
    del ranked[users[0]]  # one test user without predictions
    ranked[users[1]] = ranked[users[1]][:5]  # a list shorter than max K = 20
    ranked["not_a_test_user"] = ("i1",)
    preds = Predictions(runs=(PredictionRun("r", ranked),))
    result = check_metric_recomputation(ds.interactions, preds, CONFIG)
    assert result.status == "WARN"
    d = result.details
    assert d["test_users_without_predictions"] == 1
    assert d["non_test_users_with_predictions"] == 1
    assert d["users_with_fewer_than_max_k_items"] == 1
    assert d["evaluated_users"] == 299
    assert len(d["issues"]) == 3
