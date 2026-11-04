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
