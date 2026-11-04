"""C1: global temporal leakage.

With leave-last-one-out splits, a user's test interaction can be older than other users'
training interactions, so the model learns from the "future" relative to that test point.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from recsys_audit.checks.base import Check, CheckResult, pct
from recsys_audit.config import AuditConfig
from recsys_audit.data import Interactions, Predictions

CHECK_ID = "temporal_leakage"
TITLE = "Global temporal leakage"

_REC_GLOBAL = (
    "Use a global timestamp cutoff split (all training data before the first test "
    "interaction), or report results under both protocols."
)
_REC_USER = (
    "Fix the split so that every user's test interactions come after their own training "
    "interactions (sort each user's history by timestamp before holding out the last items)."
)


def _iso(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def check_temporal_leakage(
    interactions: Interactions, predictions: Predictions | None, config: AuditConfig
) -> CheckResult:
    """Count test interactions that have training interactions (from any user) after them."""
    train = interactions.train
    test = interactions.test
    train_ts = np.sort(train["timestamp"].to_numpy())
    test_ts = test["timestamp"].to_numpy()

    # Training interactions strictly later than each test interaction, across all users.
    n_future = len(train_ts) - np.searchsorted(train_ts, test_ts, side="right")
    leaky = n_future > 0
    share_leaky = float(leaky.mean()) if len(test_ts) else 0.0
    median_future = float(np.median(n_future[leaky])) if leaky.any() else 0.0

    # Per-user ordering: test interaction earlier than the user's own latest training one.
    last_train = train.groupby("user_id")["timestamp"].max().rename("last_train")
    joined = test.join(last_train, on="user_id")
    violation = joined["timestamp"] < joined["last_train"]
    violating_users = sorted(joined.loc[violation, "user_id"].unique())
    n_test_users = test["user_id"].nunique()

    details = {
        "test_interactions": len(test_ts),
        "test_interactions_with_future_training_data": int(leaky.sum()),
        "share_with_future_training_data": share_leaky,
        "median_future_training_interactions": median_future,
        "median_future_share_of_train": median_future / len(train_ts) if len(train_ts) else 0.0,
        "users_with_test_before_own_training": len(violating_users),
        "example_violating_users": violating_users[:5],
        "train_period": [_iso(int(train_ts[0])), _iso(int(train_ts[-1]))] if len(train_ts) else [],
        "test_period": [_iso(int(test_ts.min())), _iso(int(test_ts.max()))] if len(test_ts) else [],
        "leak_warn": config.leak_warn,
        "leak_fail": config.leak_fail,
    }

    if violating_users:
        share_users = len(violating_users) / n_test_users
        return CheckResult(
            CHECK_ID,
            TITLE,
            "FAIL",
            f"{len(violating_users)} test users ({pct(share_users)}) have a test interaction "
            "that is earlier than their own training data.",
            details,
            _REC_USER,
        )

    leak_sentence = (
        f"{pct(share_leaky)} of test interactions happen before some training interactions "
        f"(median {median_future:,.0f} later training interactions), so the model trains on "
        "the future."
    )
    if share_leaky > config.leak_fail:
        return CheckResult(CHECK_ID, TITLE, "FAIL", leak_sentence, details, _REC_GLOBAL)
    if share_leaky > config.leak_warn:
        return CheckResult(CHECK_ID, TITLE, "WARN", leak_sentence, details, _REC_GLOBAL)

    summary = (
        "All test interactions come after all training interactions."
        if share_leaky == 0
        else f"Only {pct(share_leaky)} of test interactions have later training data "
        f"(threshold {pct(config.leak_warn)})."
    )
    return CheckResult(
        CHECK_ID,
        TITLE,
        "PASS",
        summary,
        details,
        "No action needed; state the split protocol in the paper.",
    )


CHECK = Check(
    check_id=CHECK_ID,
    code="C1",
    title=TITLE,
    detects="Test interactions that are older than training interactions (global or per user).",
    reference="Ji et al., A Critical Study on Data Leakage in Recommender System Offline "
    "Evaluation, ACM TOIS 2023",
    run=check_temporal_leakage,
)
