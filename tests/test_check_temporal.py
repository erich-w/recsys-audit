from __future__ import annotations

import pandas as pd

from recsys_audit.checks.temporal import check_temporal_leakage
from recsys_audit.config import AuditConfig
from recsys_audit.data import Interactions
from tests.helpers import dataset

CONFIG = AuditConfig()


def test_clean_passes() -> None:
    result = check_temporal_leakage(dataset().interactions, None, CONFIG)
    assert result.status == "PASS"
    assert result.details["share_with_future_training_data"] == 0.0
    assert result.details["users_with_test_before_own_training"] == 0


def test_global_leakage_fails() -> None:
    result = check_temporal_leakage(dataset("global_leakage").interactions, None, CONFIG)
    assert result.status == "FAIL"
    assert result.details["share_with_future_training_data"] > 0.5
    assert result.details["users_with_test_before_own_training"] == 0
    assert "trains on the future" in result.summary
    assert "global timestamp cutoff" in result.recommendation


def test_moderate_global_leakage_warns() -> None:
    config = AuditConfig(leak_fail=1.0)
    result = check_temporal_leakage(dataset("global_leakage").interactions, None, config)
    assert result.status == "WARN"


def test_user_order_violation_fails() -> None:
    result = check_temporal_leakage(dataset("user_order_violation").interactions, None, CONFIG)
    assert result.status == "FAIL"
    assert result.details["users_with_test_before_own_training"] == 15  # 5% of 300 users
    assert "earlier than their own training data" in result.summary


def test_hand_computed_example() -> None:
    # train at t = 10, 20, 30 (u1, u2, u2); tests: u1 at 15 (2 later train rows),
    # u2 at 40 (none) -> 50% leaky, median 2 later rows; no per-user violation
    df = pd.DataFrame(
        {
            "user_id": ["u1", "u2", "u2", "u1", "u2"],
            "item_id": ["a", "b", "c", "d", "e"],
            "timestamp": [10, 20, 30, 15, 40],
            "split": ["train", "train", "train", "test", "test"],
        }
    )
    result = check_temporal_leakage(Interactions(df), None, CONFIG)
    assert result.status == "WARN"
    assert result.details["share_with_future_training_data"] == 0.5
    assert result.details["median_future_training_interactions"] == 2.0
    assert result.details["median_future_share_of_train"] == 2 / 3


def _frame(rows: list[tuple[str, str, int, str]]) -> Interactions:
    return Interactions(pd.DataFrame(rows, columns=["user_id", "item_id", "timestamp", "split"]))


def test_clean_reports_no_validation_leakage() -> None:
    result = check_temporal_leakage(dataset().interactions, None, CONFIG)
    assert result.details["share_with_future_validation_data"] == 0.0
    assert result.details["users_with_test_before_own_validation"] == 0


def test_future_validation_data_warns() -> None:
    # all training (t <= 20) precedes both tests (30, 50), so no training leakage; u2's
    # validation row at 40 is later than u1's test at 30 -> 1 of 2 tests (50%) is leaky
    interactions = _frame(
        [
            ("u1", "a", 10, "train"),
            ("u2", "b", 20, "train"),
            ("u1", "c", 25, "valid"),
            ("u2", "d", 40, "valid"),
            ("u1", "e", 30, "test"),
            ("u2", "f", 50, "test"),
        ]
    )
    result = check_temporal_leakage(interactions, None, CONFIG)
    assert result.status == "WARN"
    assert result.details["share_with_future_training_data"] == 0.0
    assert result.details["share_with_future_validation_data"] == 0.5
    assert result.details["users_with_test_before_own_validation"] == 0
    assert "model selection" in result.summary
    assert "validation" in result.recommendation


def test_test_before_own_validation_fails() -> None:
    # u1's test (25) is after their training (10) but before their own validation row (30)
    interactions = _frame(
        [
            ("u1", "a", 10, "train"),
            ("u2", "b", 15, "train"),
            ("u1", "c", 30, "valid"),
            ("u1", "d", 25, "test"),
            ("u2", "e", 40, "test"),
        ]
    )
    result = check_temporal_leakage(interactions, None, CONFIG)
    assert result.status == "FAIL"
    assert result.details["users_with_test_before_own_training"] == 0
    assert result.details["users_with_test_before_own_validation"] == 1
    assert result.details["example_violating_users"] == ["u1"]
    assert "earlier than their own validation data" in result.summary
