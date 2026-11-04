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
