from __future__ import annotations

import pandas as pd
import pytest

from recsys_audit.baselines import most_pop, popularity_ranking, recent_pop, user_histories
from recsys_audit.data import Interactions


@pytest.fixture
def inter() -> Interactions:
    # train counts: a=3, b=2, c=2, d=1 ; in the last 10% of the train timeline (t >= 91): d, c
    rows = [
        ("u1", "a", 0, "train"),
        ("u1", "b", 10, "train"),
        ("u2", "a", 20, "train"),
        ("u2", "b", 30, "train"),
        ("u3", "a", 40, "train"),
        ("u3", "c", 50, "train"),
        ("u1", "c", 95, "train"),
        ("u2", "d", 100, "train"),
        ("u1", "e", 110, "valid"),
        ("u1", "f", 120, "test"),
        ("u2", "e", 120, "test"),
        ("u3", "f", 120, "test"),
    ]
    return Interactions(pd.DataFrame(rows, columns=["user_id", "item_id", "timestamp", "split"]))


def test_popularity_ranking_breaks_ties_by_item_id(inter: Interactions) -> None:
    assert popularity_ranking(inter.train) == ["a", "b", "c", "d"]
    assert popularity_ranking(inter.train.iloc[:0]) == []


def test_user_histories_include_valid(inter: Interactions) -> None:
    assert user_histories(inter)["u1"] == {"a", "b", "c", "e"}


def test_most_pop_excludes_seen_items(inter: Interactions) -> None:
    run = most_pop(inter, ["u1", "u2", "u3"], 2)
    assert run.name == "MostPop"
    assert run.ranked_items["u1"] == ("d",)  # a, b, c and e are in u1's history
    assert run.ranked_items["u2"] == ("c",)
    assert run.ranked_items["u3"] == ("b", "d")
    assert not run.is_sampled


def test_most_pop_without_exclusion(inter: Interactions) -> None:
    run = most_pop(inter, ["u1"], 3, exclude_seen=False)
    assert run.ranked_items["u1"] == ("a", "b", "c")


def test_most_pop_on_candidates(inter: Interactions) -> None:
    # items outside training ("f", "z") rank last, ties broken by id
    run = most_pop(inter, ["u3"], 3, candidates={"u3": ["z", "f", "d", "b"]})
    assert run.ranked_items["u3"] == ("b", "d", "f")
    assert run.candidates == {"u3": ("z", "f", "d", "b")}


def test_recent_pop_prefers_recent_items(inter: Interactions) -> None:
    # train spans t = 0..100, window 0.1 -> cutoff 90: recent items c (95) and d (100)
    run = recent_pop(inter, ["u3"], 3, exclude_seen=False)
    assert run.name == "RecentPop"
    assert run.ranked_items["u3"] == ("c", "d", "a")


def test_recent_pop_window_validation(inter: Interactions) -> None:
    with pytest.raises(ValueError, match="window"):
        recent_pop(inter, ["u1"], 3, window=0.0)


def test_n_must_be_positive(inter: Interactions) -> None:
    with pytest.raises(ValueError, match="n must be"):
        most_pop(inter, ["u1"], 0)
