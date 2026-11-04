from __future__ import annotations

import pandas as pd
import pytest

from recsys_audit.data import Interactions, PredictionRun, Predictions
from recsys_audit.errors import AuditInputError


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u1", "u2", "u2"],
            "item_id": ["a", "b", "c", "a", "d"],
            "timestamp": [1, 2, 3, 1, 4],
            "split": ["train", "train", "test", "train", "test"],
        }
    )


def test_interactions_split_views() -> None:
    inter = Interactions(_frame())
    assert len(inter) == 5
    assert len(inter.train) == 3
    assert inter.valid.empty
    assert list(inter.test["item_id"]) == ["c", "d"]
    assert inter.test_users == ["u1", "u2"]
    assert "train=3" in repr(inter)


def test_interactions_rejects_wrong_columns() -> None:
    with pytest.raises(AuditInputError, match="expected columns"):
        Interactions(_frame().drop(columns="split"))


def test_interactions_rejects_non_integer_timestamps() -> None:
    df = _frame().assign(timestamp=["x"] * 5)
    with pytest.raises(AuditInputError, match="column 'timestamp'"):
        Interactions(df)


def test_interactions_rejects_unknown_split() -> None:
    df = _frame().assign(split=["train", "train", "TEST", "train", "test"])
    with pytest.raises(AuditInputError, match="column 'split'"):
        Interactions(df)


def test_prediction_run_properties() -> None:
    full = PredictionRun("run", {"u2": ("a",), "u1": ("b", "c")})
    assert full.users == ["u1", "u2"]
    assert len(full) == 2
    assert not full.is_sampled
    sampled = PredictionRun("run", {"u1": ("b",)}, candidates={"u1": ("a", "b")})
    assert sampled.is_sampled
    assert "sampled" in repr(sampled)


def test_predictions_need_a_run() -> None:
    with pytest.raises(AuditInputError, match="at least one prediction run"):
        Predictions(runs=())
