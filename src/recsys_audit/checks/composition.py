"""C3: test-set composition.

Who and what is in the test set changes what the metrics mean: cold items and users that an
ID-based model cannot rank, repeat targets that a "filter seen items" step makes unreachable,
rows duplicated across splits, and users with too little history.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from recsys_audit.baselines import user_histories
from recsys_audit.checks.base import (
    Check,
    CheckResult,
    Finding,
    combine_findings,
    pct,
    recommends_seen_items,
)
from recsys_audit.config import AuditConfig
from recsys_audit.data import Interactions, Predictions

CHECK_ID = "test_composition"
TITLE = "Test-set composition"

_KEY = ["user_id", "item_id", "timestamp"]


def _split_overlap(df: pd.DataFrame) -> tuple[int, dict[str, int]]:
    """Number of (user, item, timestamp) keys present in more than one split, by split pair."""
    keys = df[[*_KEY, "split"]].drop_duplicates()
    splits_per_key = keys.groupby(_KEY)["split"].agg(lambda s: "/".join(sorted(s)))
    overlapping = splits_per_key[splits_per_key.str.contains("/")]
    return len(overlapping), {str(k): int(v) for k, v in overlapping.value_counts().items()}


def check_test_composition(
    interactions: Interactions, predictions: Predictions | None, config: AuditConfig
) -> CheckResult:
    """Measure cold items/users, repeat targets, split overlap and short histories."""
    df = interactions.df
    train = interactions.train
    test = interactions.test
    test_users = test["user_id"].unique()
    n_users = len(test_users)

    cold_item = ~test["item_id"].isin(set(train["item_id"]))
    train_counts = train.groupby("user_id").size().reindex(test_users, fill_value=0)
    cold_user_share = float((train_counts == 0).mean()) if n_users else 0.0
    short_share = float((train_counts < config.min_history).mean()) if n_users else 0.0

    histories = user_histories(interactions)
    repeat = [
        item in histories.get(user, ())
        for user, item in zip(test["user_id"], test["item_id"], strict=True)
    ]
    repeat_share = sum(repeat) / len(repeat) if repeat else 0.0
    cold_item_share = float(cold_item.mean()) if len(test) else 0.0

    n_overlap, overlap_pairs = _split_overlap(df)

    details: dict[str, Any] = {
        "test_interactions": len(test),
        "test_users": n_users,
        "cold_item_share": cold_item_share,
        "cold_user_share": cold_user_share,
        "repeat_target_share": repeat_share,
        "split_overlap_rows": n_overlap,
        "split_overlap_by_splits": overlap_pairs,
        "short_history_share": short_share,
        "min_history": config.min_history,
        "median_train_interactions_per_test_user": float(train_counts.median()) if n_users else 0.0,
    }

    filters_seen: bool | None = None
    if predictions is not None:
        any_seen, share_with_seen = recommends_seen_items(predictions.runs, histories)
        filters_seen = not any_seen
        details["predictions_contain_seen_items"] = any_seen
        details["share_of_lists_with_seen_items"] = share_with_seen

    findings: list[Finding] = []
    if n_overlap:
        findings.append(
            Finding(
                "FAIL",
                f"{n_overlap} identical (user, item, timestamp) rows appear in more than one "
                "split.",
                "Deduplicate interactions before splitting so no row is in two splits.",
            )
        )
    if cold_item_share > config.cold_item_warn:
        findings.append(
            Finding(
                "WARN",
                f"{pct(cold_item_share)} of test targets never appear in training (cold items).",
                "Report cold-item targets separately or remove them; ID-based models cannot rank "
                "items they never saw.",
            )
        )
    if cold_user_share > config.cold_user_warn:
        findings.append(
            Finding(
                "WARN",
                f"{pct(cold_user_share)} of test users have no training history (cold users).",
                "Report cold-start users separately; sequential models need a history to "
                "condition on.",
            )
        )
    if short_share > config.short_history_warn:
        findings.append(
            Finding(
                "WARN",
                f"{pct(short_share)} of test users have fewer than {config.min_history} "
                "training interactions.",
                "Report results by history length, or state the minimum history used for "
                "filtering.",
            )
        )
    if repeat_share > config.repeat_target_warn and filters_seen:
        findings.append(
            Finding(
                "WARN",
                f"{pct(repeat_share)} of test targets are items the user already interacted with, "
                "but the model never recommends seen items, so those targets are unreachable.",
                "Decide explicitly whether repeat consumption counts: keep seen items rankable, "
                "or remove repeat targets from the test set and say so.",
            )
        )

    return combine_findings(
        CHECK_ID,
        TITLE,
        findings,
        pass_summary=(
            "No split overlap, and cold items, cold users, short histories and unreachable "
            "repeat targets are below their thresholds."
        ),
        pass_recommendation="No action needed; describe the test-set filtering in the paper.",
        details=details,
    )


CHECK = Check(
    check_id=CHECK_ID,
    code="C3",
    title=TITLE,
    detects="Cold items/users, unreachable repeat targets, rows in two splits, short histories.",
    reference="Sun et al., Are We Evaluating Rigorously? Benchmarking Recommendation for "
    "Reproducible Evaluation and Fair Comparison, RecSys 2020",
    run=check_test_composition,
)
