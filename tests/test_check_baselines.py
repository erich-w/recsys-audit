from __future__ import annotations

from recsys_audit.baselines import most_pop
from recsys_audit.checks.baselines import check_baseline_sanity
from recsys_audit.config import AuditConfig
from recsys_audit.data import Predictions
from tests.helpers import dataset

CONFIG = AuditConfig()


def test_skips_without_predictions() -> None:
    assert check_baseline_sanity(dataset().interactions, None, CONFIG).status == "SKIP"


def test_clean_passes() -> None:
    ds = dataset()
    result = check_baseline_sanity(ds.interactions, ds.predictions, CONFIG)
    assert result.status == "PASS"
    table = result.details["metrics"]["NDCG@10"]
    assert table["model"] > table["MostPop"] > 0
    assert table["model"] > table["RecentPop"] > 0
    assert result.details["baselines_exclude_seen_items"] is True
    assert "beats MostPop by" in result.summary


def test_weak_model_fails() -> None:
    ds = dataset("weak_model")
    result = check_baseline_sanity(ds.interactions, ds.predictions, CONFIG)
    assert result.status == "FAIL"
    assert "does not beat MostPop" in result.summary
    assert "popularity baselines" in result.recommendation


def test_mostpop_itself_fails() -> None:
    # A "model" that is MostPop does not beat MostPop.
    ds = dataset()
    run = most_pop(ds.interactions, ds.interactions.test_users, 20)
    result = check_baseline_sanity(ds.interactions, Predictions(runs=(run,)), CONFIG)
    assert result.status == "FAIL"


def test_small_margin_warns() -> None:
    ds = dataset()
    result = check_baseline_sanity(
        ds.interactions, ds.predictions, AuditConfig(baseline_margin=1.0)
    )
    # the synthetic model beats MostPop, but by less than 100%
    assert result.status == "WARN"
    assert "only" in result.summary


def test_sampled_candidates_baselines_use_the_same_candidates() -> None:
    ds = dataset("sampled_candidates")
    result = check_baseline_sanity(ds.interactions, ds.predictions, CONFIG)
    assert result.details["sampled_candidates"] is True
    assert result.status == "PASS"
