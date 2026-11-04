"""The MovieLens example's split logic, on a tiny fake ratings.dat (no download)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from recsys_audit import audit

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "movielens_1m.py"


@pytest.fixture(scope="module")
def example() -> ModuleType:
    spec = importlib.util.spec_from_file_location("movielens_1m", EXAMPLE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["movielens_1m"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def ratings_file(tmp_path: Path) -> Path:
    # user 1 is active early (t = 1..5), user 2 late (t = 6..10): leave-last-one-out leaks
    lines = [f"1::{10 + t}::5::{t}" for t in range(1, 6)]
    lines += [f"2::{20 + t}::3::{t}" for t in range(6, 11)]
    path = tmp_path / "ratings.dat"
    path.write_text("\n".join(lines) + "\n", encoding="latin-1")
    return path


def test_load_ratings(example: ModuleType, ratings_file: Path) -> None:
    df = example.load_ratings(ratings_file)
    assert list(df.columns) == ["user_id", "item_id", "timestamp"]
    assert len(df) == 10
    assert df["timestamp"].dtype == "int64"


def test_leave_last_one_out_split_leaks(example: ModuleType, ratings_file: Path) -> None:
    inter = example.leave_last_one_out(example.load_ratings(ratings_file))
    test = inter.test.set_index("user_id")["timestamp"]
    assert test.to_dict() == {"1": 5, "2": 10}
    assert len(inter.valid) == 2
    # user 1's test (t=5) precedes all of user 2's training data: 1 of 2 test rows leaks,
    # which is above leak_warn (5%) but not above leak_fail (50%)
    result = audit(inter).result("temporal_leakage")
    assert result.details["share_with_future_training_data"] == 0.5
    assert result.status == "WARN"


def test_global_cutoff_does_not_leak(example: ModuleType, ratings_file: Path) -> None:
    inter = example.global_cutoff(example.load_ratings(ratings_file))
    assert inter.train["timestamp"].max() < inter.test["timestamp"].min()
    assert audit(inter).result("temporal_leakage").status == "PASS"
