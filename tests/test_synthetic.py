from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
import pytest

from recsys_audit.data import PredictionRun
from recsys_audit.synthetic import FLAWS, SyntheticDataset, make_dataset

N_USERS = 300
N_ITEMS = 200


def _make(*flaws: str) -> SyntheticDataset:
    return make_dataset(N_USERS, N_ITEMS, seed=7, inject=set(flaws))


@pytest.fixture(scope="module")
def clean() -> SyntheticDataset:
    return _make()


def _targets(ds: SyntheticDataset) -> dict[str, str]:
    test = ds.interactions.test
    return dict(zip(test["user_id"], test["item_id"], strict=True))


def _hit_rate(ranked: Mapping[str, tuple[str, ...]], targets: Mapping[str, str], k: int) -> float:
    return float(np.mean([targets[u] in ranked[u][:k] for u in targets]))


def _most_pop(ds: SyntheticDataset, k: int) -> dict[str, tuple[str, ...]]:
    """MostPop from train, excluding each user's train and valid items."""
    df = ds.interactions.df
    ranking = list(ds.interactions.train["item_id"].value_counts().index)
    seen = df[df["split"] != "test"].groupby("user_id")["item_id"].agg(set)
    out = {}
    for user in ds.interactions.test_users:
        out[user] = tuple([i for i in ranking if i not in seen[user]][:k])
    return out


def _mean_hit_rate(runs: tuple[PredictionRun, ...], targets: Mapping[str, str], k: int) -> float:
    return float(np.mean([_hit_rate(run.ranked_items, targets, k) for run in runs]))


# --------------------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------------------


def test_flags_match_spec() -> None:
    assert {
        "global_leakage",
        "user_order_violation",
        "split_overlap",
        "cold_items",
        "sampled_candidates",
        "weak_model",
        "wrong_reported_metric",
        "single_seed",
    } == FLAWS


def test_same_seed_gives_same_dataset(clean: SyntheticDataset) -> None:
    again = _make()
    pd.testing.assert_frame_equal(again.interactions.df, clean.interactions.df)
    assert again.predictions.runs[0].ranked_items == clean.predictions.runs[0].ranked_items
    assert again.predictions.reported == clean.predictions.reported


def test_different_seed_gives_different_dataset(clean: SyntheticDataset) -> None:
    other = make_dataset(N_USERS, N_ITEMS, seed=8)
    assert not other.interactions.df.equals(clean.interactions.df)


def test_unknown_flaw_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown flaw"):
        make_dataset(inject={"global_leakage", "typo"})


@pytest.mark.parametrize(("n_users", "n_items"), [(5, 100), (100, 10)])
def test_too_small_dataset_is_rejected(n_users: int, n_items: int) -> None:
    with pytest.raises(ValueError, match="at least"):
        make_dataset(n_users, n_items)


def test_all_flaws_compose() -> None:
    ds = _make(*FLAWS)
    assert ds.injected == FLAWS
    assert len(ds.predictions.runs) == 1


# --------------------------------------------------------------------------------------
# Clean data: every property the checks look at holds
# --------------------------------------------------------------------------------------


def test_clean_split_shape(clean: SyntheticDataset) -> None:
    counts = pd.crosstab(clean.interactions.df["user_id"], clean.interactions.df["split"])
    assert len(counts) == N_USERS
    assert (counts["test"] == 1).all()
    assert (counts["valid"] == 1).all()
    assert (counts["train"] >= 5).all()
    assert clean.injected == frozenset()


def test_clean_split_is_a_global_temporal_cutoff(clean: SyntheticDataset) -> None:
    inter = clean.interactions
    assert inter.train["timestamp"].max() < inter.valid["timestamp"].min()
    assert inter.valid["timestamp"].max() < inter.test["timestamp"].min()


def test_clean_has_no_repeats_cold_items_or_overlap(clean: SyntheticDataset) -> None:
    df = clean.interactions.df
    assert not df.duplicated(["user_id", "item_id"]).any()  # covers repeats and split overlap
    assert set(clean.interactions.test["item_id"]) <= set(clean.interactions.train["item_id"])


def test_clean_predictions(clean: SyntheticDataset) -> None:
    preds = clean.predictions
    assert len(preds.runs) == 5
    assert len(preds.baseline_runs) == 5
    seen = clean.interactions.df.query("split != 'test'").groupby("user_id")["item_id"].agg(set)
    for run in (*preds.runs, *preds.baseline_runs):
        assert not run.is_sampled
        assert run.users == clean.interactions.test_users
        for user, items in run.ranked_items.items():
            assert len(items) == 50
            assert not seen[user] & set(items)


def test_clean_model_beats_most_pop_and_comparison(clean: SyntheticDataset) -> None:
    targets = _targets(clean)
    model = _mean_hit_rate(clean.predictions.runs, targets, 10)
    comparison = _mean_hit_rate(clean.predictions.baseline_runs, targets, 10)
    most_pop = _hit_rate(_most_pop(clean, 10), targets, 10)
    assert model > 1.05 * most_pop
    assert model > comparison > most_pop


def test_clean_reported_numbers_match_predictions(clean: SyntheticDataset) -> None:
    reported = clean.predictions.reported
    assert reported is not None
    assert set(reported) == {f"{m}@{k}" for m in ("HR", "NDCG", "MRR") for k in (10, 20)}
    hr10 = _mean_hit_rate(clean.predictions.runs, _targets(clean), 10)
    assert reported["HR@10"] == pytest.approx(hr10, abs=5e-5)
    assert reported["MRR@10"] <= reported["NDCG@10"] <= reported["HR@10"]


# --------------------------------------------------------------------------------------
# Each injected flaw breaks its property
# --------------------------------------------------------------------------------------


def test_global_leakage() -> None:
    inter = _make("global_leakage").interactions
    train_ts = np.sort(inter.train["timestamp"].to_numpy())
    test_ts = inter.test["timestamp"].to_numpy()
    later_train = len(train_ts) - np.searchsorted(train_ts, test_ts, side="right")
    assert (later_train > 0).mean() > 0.5
    # ...while each user's own ordering is still intact
    last_train = inter.train.groupby("user_id")["timestamp"].max()
    test_by_user = inter.test.set_index("user_id")["timestamp"]
    assert (test_by_user >= last_train[test_by_user.index]).all()


def test_user_order_violation() -> None:
    inter = _make("user_order_violation").interactions
    first_train = inter.train.groupby("user_id")["timestamp"].min()
    test_by_user = inter.test.set_index("user_id")["timestamp"]
    violations = int((test_by_user < first_train[test_by_user.index]).sum())
    assert violations == round(0.05 * N_USERS)


def test_split_overlap() -> None:
    df = _make("split_overlap").interactions.df
    dup = df[df.duplicated(["user_id", "item_id", "timestamp"], keep=False)]
    assert set(dup["split"]) == {"valid", "test"}
    assert len(dup) == 2 * round(0.05 * N_USERS)
    assert (df["split"] == "test").sum() == N_USERS  # still one target per user


def test_cold_items() -> None:
    inter = _make("cold_items").interactions
    cold = ~inter.test["item_id"].isin(set(inter.train["item_id"]))
    assert cold.mean() == pytest.approx(0.2, abs=0.02)


def test_sampled_candidates(clean: SyntheticDataset) -> None:
    ds = _make("sampled_candidates")
    targets = _targets(ds)
    for run in ds.predictions.runs:
        assert run.candidates is not None
        for user, pool in run.candidates.items():
            assert len(pool) == 100
            assert targets[user] in pool
            assert set(run.ranked_items[user]) <= set(pool)
    sampled_hr = _mean_hit_rate(ds.predictions.runs, targets, 10)
    full_hr = _mean_hit_rate(clean.predictions.runs, _targets(clean), 10)
    assert sampled_hr > full_hr  # sampled metrics are inflated


def test_weak_model() -> None:
    ds = _make("weak_model")
    targets = _targets(ds)
    model = _mean_hit_rate(ds.predictions.runs, targets, 10)
    assert model < _hit_rate(_most_pop(ds, 10), targets, 10)


def test_wrong_reported_metric(clean: SyntheticDataset) -> None:
    wrong = _make("wrong_reported_metric").predictions.reported
    right = clean.predictions.reported
    assert wrong is not None and right is not None
    assert wrong["NDCG@10"] == pytest.approx(right["NDCG@10"] + 0.03)
    assert {k: v for k, v in wrong.items() if k != "NDCG@10"} == {
        k: v for k, v in right.items() if k != "NDCG@10"
    }


def test_single_seed() -> None:
    preds = _make("single_seed").predictions
    assert len(preds.runs) == 1
    assert len(preds.baseline_runs) == 5
