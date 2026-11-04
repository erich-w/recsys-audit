from __future__ import annotations

import pandas as pd
import pytest

from recsys_audit.checks.composition import check_test_composition
from recsys_audit.config import AuditConfig
from recsys_audit.data import Interactions
from tests.helpers import dataset

CONFIG = AuditConfig()


def test_clean_passes() -> None:
    ds = dataset()
    result = check_test_composition(ds.interactions, ds.predictions, CONFIG)
    assert result.status == "PASS"
    details = result.details
    assert details["cold_item_share"] == 0.0
    assert details["cold_user_share"] == 0.0
    assert details["repeat_target_share"] == 0.0
    assert details["split_overlap_rows"] == 0
    assert details["short_history_share"] == 0.0
    assert details["predictions_contain_seen_items"] is False


def test_clean_passes_without_predictions() -> None:
    result = check_test_composition(dataset().interactions, None, CONFIG)
    assert result.status == "PASS"
    assert "predictions_contain_seen_items" not in result.details


def test_split_overlap_fails() -> None:
    ds = dataset("split_overlap")
    result = check_test_composition(ds.interactions, ds.predictions, CONFIG)
    assert result.status == "FAIL"
    assert result.details["split_overlap_rows"] == 15
    assert result.details["split_overlap_by_splits"] == {"test/valid": 15}
    assert "more than one split" in result.summary


def test_cold_items_warn() -> None:
    ds = dataset("cold_items")
    result = check_test_composition(ds.interactions, ds.predictions, CONFIG)
    assert result.status == "WARN"
    assert result.details["cold_item_share"] == pytest.approx(0.2, abs=0.02)
    assert "cold items" in result.summary


def test_unreachable_repeat_targets_warn() -> None:
    # Turn 20% of test targets into items from the user's own training history; the
    # synthetic model never recommends seen items, so those targets become unreachable.
    ds = dataset()
    df = ds.interactions.df.copy()
    first_train = df[df["split"] == "train"].groupby("user_id")["item_id"].first()
    test_rows = df.index[df["split"] == "test"][:60]
    df.loc[test_rows, "item_id"] = first_train[df.loc[test_rows, "user_id"]].to_numpy()

    result = check_test_composition(Interactions(df), ds.predictions, CONFIG)
    assert result.status == "WARN"
    assert result.details["repeat_target_share"] == pytest.approx(0.2)
    assert "unreachable" in result.summary


def test_hand_computed_example_with_several_issues() -> None:
    # u1: 1 train row (short history), test item "z" never in train (cold item)
    # u2: no train rows (cold user, short history), test item "a" (warm)
    # u1's train row duplicated in valid (split overlap)
    df = pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u1", "u2"],
            "item_id": ["a", "a", "z", "a"],
            "timestamp": [1, 1, 5, 6],
            "split": ["train", "valid", "test", "test"],
        }
    )
    result = check_test_composition(Interactions(df), None, CONFIG)
    assert result.status == "FAIL"
    d = result.details
    assert d["cold_item_share"] == 0.5
    assert d["cold_user_share"] == 0.5
    assert d["short_history_share"] == 1.0
    assert d["split_overlap_by_splits"] == {"train/valid": 1}
    assert len(d["issues"]) == 4
    assert result.summary.endswith("(+3 more issues)")
