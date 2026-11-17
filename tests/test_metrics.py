from __future__ import annotations

import itertools
import math

import pandas as pd
import pytest

from recsys_audit.data import Interactions, PredictionRun
from recsys_audit.metrics import (
    evaluate_run,
    hr_at_k,
    metric_key,
    mrr_at_k,
    ndcg_at_k,
    parse_metric_key,
    per_user_metrics,
    random_ranker_expectation,
    target_items,
)

RANKED = ["a", "b", "c", "d", "e"]


@pytest.mark.parametrize(
    ("target", "k", "hr", "ndcg", "mrr"),
    [
        # rank 1: NDCG = 1/log2(2) = 1, MRR = 1/1
        ("a", 5, 1.0, 1.0, 1.0),
        # rank 3: NDCG = 1/log2(4) = 0.5, MRR = 1/3
        ("c", 5, 1.0, 0.5, 1 / 3),
        # rank 3 but K = 2: outside the top K -> all zero
        ("c", 2, 0.0, 0.0, 0.0),
        # rank 3 with K = 3: boundary is inclusive
        ("c", 3, 1.0, 0.5, 1 / 3),
        # rank 2: NDCG = 1/log2(3) = 0.63093, MRR = 0.5
        ("b", 10, 1.0, 1 / math.log2(3), 0.5),
        # not recommended at all
        ("z", 10, 0.0, 0.0, 0.0),
    ],
)
def test_single_relevant_item(target: str, k: int, hr: float, ndcg: float, mrr: float) -> None:
    assert hr_at_k(RANKED, {target}, k) == hr
    assert ndcg_at_k(RANKED, {target}, k) == pytest.approx(ndcg)
    assert mrr_at_k(RANKED, {target}, k) == pytest.approx(mrr)


def test_multiple_relevant_items() -> None:
    # relevant b (rank 2) and d (rank 4), K = 5
    # DCG  = 1/log2(3) + 1/log2(5) = 0.63093 + 0.43068 = 1.06161
    # IDCG = 1/log2(2) + 1/log2(3) = 1 + 0.63093     = 1.63093
    # NDCG = 0.65092; MRR uses the first hit (rank 2) = 0.5; HR = 1
    relevant = {"b", "d"}
    expected_ndcg = (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    assert ndcg_at_k(RANKED, relevant, 5) == pytest.approx(expected_ndcg)
    assert ndcg_at_k(RANKED, relevant, 5) == pytest.approx(0.65092, abs=1e-5)
    assert mrr_at_k(RANKED, relevant, 5) == 0.5
    assert hr_at_k(RANKED, relevant, 5) == 1.0


def test_idcg_is_capped_at_k() -> None:
    # 3 relevant items, K = 1, hit at rank 1: IDCG@1 = 1, so NDCG = 1
    assert ndcg_at_k(RANKED, {"a", "b", "c"}, 1) == 1.0


def test_empty_inputs() -> None:
    assert ndcg_at_k(RANKED, set(), 5) == 0.0
    assert hr_at_k([], {"a"}, 5) == 0.0


def test_k_must_be_positive() -> None:
    with pytest.raises(ValueError, match="k must be at least 1"):
        hr_at_k(RANKED, {"a"}, 0)


def test_metric_keys() -> None:
    assert metric_key("NDCG", 10) == "NDCG@10"
    assert parse_metric_key("MRR@20") == ("MRR", 20)
    with pytest.raises(ValueError):
        parse_metric_key("Recall@10")


def test_per_user_metrics_matches_scalar_functions() -> None:
    ranked = {"u1": ["a", "b", "c"], "u2": ["c", "a", "b"], "u3": ["x", "y", "z"]}
    targets = {"u1": {"b"}, "u2": {"b", "c"}, "u3": {"a"}, "u4": {"a"}}
    df = per_user_metrics(ranked, targets, [2, 1])
    assert list(df.columns) == ["HR@1", "HR@2", "NDCG@1", "NDCG@2", "MRR@1", "MRR@2"]
    assert list(df.index) == ["u1", "u2", "u3"]  # u4 has no predictions
    for user in df.index:
        for k in (1, 2):
            assert df.loc[user, f"HR@{k}"] == hr_at_k(ranked[user], targets[user], k)
            assert df.loc[user, f"NDCG@{k}"] == pytest.approx(
                ndcg_at_k(ranked[user], targets[user], k)
            )
            assert df.loc[user, f"MRR@{k}"] == mrr_at_k(ranked[user], targets[user], k)


def test_evaluate_run_averages_over_users_with_predictions() -> None:
    # u1 hit at rank 1 (NDCG 1), u2 hit at rank 2 (NDCG 0.63093), u3 has no predictions,
    # u9 is not a test user. HR@2 = (1 + 1) / 2 = 1.0; MRR@2 = (1 + 0.5) / 2 = 0.75;
    # NDCG@2 = (1 + 0.63093) / 2 = 0.81546
    run = PredictionRun("r", {"u1": ("a", "b"), "u2": ("a", "b"), "u9": ("a",)})
    targets = {"u1": frozenset({"a"}), "u2": frozenset({"b"}), "u3": frozenset({"a"})}
    result = evaluate_run(run, targets, [2])
    assert result.means["HR@2"] == 1.0
    assert result.means["MRR@2"] == 0.75
    assert result.means["NDCG@2"] == pytest.approx(0.81546, abs=1e-5)
    assert result.n_evaluated == 2
    assert result.missing_users == ("u3",)
    assert result.n_extra_users == 1


def test_evaluate_run_without_overlap() -> None:
    result = evaluate_run(PredictionRun("r", {"u1": ("a",)}), {"u2": frozenset({"a"})}, [10])
    assert result.n_evaluated == 0
    assert result.means["HR@10"] == 0.0


def test_target_items_groups_test_rows() -> None:
    df = pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u1", "u2"],
            "item_id": ["a", "b", "c", "d"],
            "timestamp": [1, 2, 3, 4],
            "split": ["train", "test", "test", "test"],
        }
    )
    assert target_items(Interactions(df)) == {"u1": frozenset({"b", "c"}), "u2": frozenset({"d"})}


def test_random_ranker_expectation() -> None:
    # 100 candidates, K = 10: HR = 10/100 = 0.1
    # MRR = (1 + 1/2 + ... + 1/10) / 100 = 2.928968 / 100
    # NDCG = sum_{r=1..10} 1/log2(r+1) / 100 = 4.543559 / 100
    exp = random_ranker_expectation(100, 10)
    assert exp["HR@10"] == pytest.approx(0.1)
    assert exp["MRR@10"] == pytest.approx(0.02928968, abs=1e-8)
    assert exp["NDCG@10"] == pytest.approx(0.04543559, abs=1e-8)
    # K larger than the candidate set: HR = 1
    assert random_ranker_expectation(5, 10)["HR@10"] == 1.0
    with pytest.raises(ValueError):
        random_ranker_expectation(0, 10)


def test_random_ranker_expectation_several_targets() -> None:
    # 4 candidates, 2 relevant, K = 2. The C(4, 2) = 6 equally likely relevant position pairs:
    # {1,2} {1,3} {1,4} {2,3} {2,4} {3,4}
    # HR:   1     1     1     1     1     0      -> 5/6 (= 1 - C(2,2)/C(4,2))
    # MRR:  1     1     1    1/2   1/2    0      -> 4/6
    # DCG:  1+g   1     1     g     g     0      with g = 1/log2(3); E = (3 + 3g)/6 = (1 + g)/2
    # IDCG@2 with 2 targets = 1 + g -> NDCG = 1/2 (= r/n * IDCG / IDCG)
    exp = random_ranker_expectation(4, 2, n_relevant=2)
    assert exp["HR@2"] == pytest.approx(5 / 6)
    assert exp["MRR@2"] == pytest.approx(4 / 6)
    assert exp["NDCG@2"] == pytest.approx(0.5)
    # one of the user's 2 targets missing from the pool: same as one relevant item for HR/MRR,
    # but IDCG still counts both targets: NDCG = (1/4)(1 + g) / (1 + g) = 1/4
    one = random_ranker_expectation(4, 2, n_relevant=1, n_targets=2)
    assert one["HR@2"] == pytest.approx(2 / 4)
    assert one["MRR@2"] == pytest.approx((1 + 1 / 2) / 4)
    assert one["NDCG@2"] == pytest.approx(0.25)
    # no relevant item in the pool: nothing to find
    assert set(random_ranker_expectation(4, 2, n_relevant=0, n_targets=1).values()) == {0.0}
    # r = 1 reduces to the single-target formulas
    assert random_ranker_expectation(100, 10, n_relevant=1) == pytest.approx(
        random_ranker_expectation(100, 10)
    )
    with pytest.raises(ValueError):
        random_ranker_expectation(4, 2, n_relevant=5)
    with pytest.raises(ValueError):
        random_ranker_expectation(4, 2, n_relevant=2, n_targets=1)


def test_random_ranker_expectation_matches_simulation() -> None:
    # 20 candidates, 3 relevant, K = 5: exact expectation vs the mean over every placement
    # (C(20, 3) = 1140 equally likely sets of relevant ranks)
    n, r, k = 20, 3, 5
    ranked = [str(i) for i in range(1, n + 1)]
    sums = {"HR@5": 0.0, "NDCG@5": 0.0, "MRR@5": 0.0}
    combos = list(itertools.combinations(ranked, r))
    for relevant in combos:
        sums["HR@5"] += hr_at_k(ranked, relevant, k)
        sums["NDCG@5"] += ndcg_at_k(ranked, relevant, k)
        sums["MRR@5"] += mrr_at_k(ranked, relevant, k)
    exp = random_ranker_expectation(n, k, n_relevant=r)
    for key, total in sums.items():
        assert exp[key] == pytest.approx(total / len(combos))
