from __future__ import annotations

import pytest

from recsys_audit.checks import ALL_CHECKS
from recsys_audit.runner import audit, get_checks
from tests.helpers import dataset


def test_audit_runs_every_check() -> None:
    ds = dataset()
    report = audit(ds.interactions, ds.predictions)
    assert [r.check_id for r in report.results] == [c.check_id for c in ALL_CHECKS]
    assert report.dataset["test_users"] == 300
    assert report.dataset["runs"][0] == "model_seed0"


def test_overall_status_and_counts() -> None:
    ds = dataset("global_leakage")
    report = audit(ds.interactions, ds.predictions)
    assert report.status == "FAIL"
    assert report.has_failures
    assert report.counts["FAIL"] >= 1
    assert sum(report.counts.values()) == len(report.results)
    assert report.result("temporal_leakage").status == "FAIL"
    with pytest.raises(KeyError):
        report.result("nope")


def test_select_checks_by_id_or_code() -> None:
    assert [c.code for c in get_checks(["c1"])] == ["C1"]
    assert [c.code for c in get_checks(["temporal_leakage"])] == ["C1"]
    with pytest.raises(ValueError, match="unknown check"):
        get_checks(["C99"])


def test_clean_data_passes_every_check() -> None:
    ds = dataset()
    report = audit(ds.interactions, ds.predictions)
    assert {r.check_id: r.status for r in report.results} == {
        c.check_id: "PASS" for c in ALL_CHECKS
    }
    assert report.status == "PASS"


@pytest.mark.parametrize(
    ("flaw", "check_id", "status"),
    [
        ("global_leakage", "temporal_leakage", "FAIL"),
        ("user_order_violation", "temporal_leakage", "FAIL"),
        ("sampled_candidates", "sampled_metrics", "WARN"),
        ("split_overlap", "test_composition", "FAIL"),
        ("cold_items", "test_composition", "WARN"),
        ("wrong_reported_metric", "metric_recomputation", "FAIL"),
        ("weak_model", "baseline_sanity", "FAIL"),
        ("single_seed", "seed_variance", "WARN"),
    ],
)
def test_each_flaw_is_caught(flaw: str, check_id: str, status: str) -> None:
    ds = dataset(flaw)
    assert audit(ds.interactions, ds.predictions).result(check_id).status == status


def test_without_predictions_prediction_checks_skip() -> None:
    report = audit(dataset().interactions)
    statuses = {r.check_id: r.status for r in report.results}
    assert statuses["temporal_leakage"] == "PASS"
    assert statuses["test_composition"] == "PASS"
    for check_id in ("sampled_metrics", "metric_recomputation", "baseline_sanity", "seed_variance"):
        assert statuses[check_id] == "SKIP"
    assert report.status == "PASS"
