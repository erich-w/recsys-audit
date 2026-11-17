"""C1: global temporal leakage.

With leave-last-one-out splits, a user's test interaction can be older than other users'
training interactions, so the model learns from the "future" relative to that test point.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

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
    "Fix the split so that every user's test interactions come after their own training and "
    "validation interactions (sort each user's history by timestamp before holding out the "
    "last items)."
)
_REC_VALID = (
    "Cut the validation split at a global timestamp too (all validation data before the first "
    "test interaction), or state that model selection used validation data from the test period."
)


def _iso(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def check_temporal_leakage(
    interactions: Interactions, predictions: Predictions | None, config: AuditConfig
) -> CheckResult:
    """Count test interactions that have training or validation interactions (from any user)
    after them."""
    train = interactions.train
    valid = interactions.valid
    test = interactions.test
    train_ts = np.sort(train["timestamp"].to_numpy())
    valid_ts = np.sort(valid["timestamp"].to_numpy())
    test_ts = test["timestamp"].to_numpy()

    # Training interactions strictly later than each test interaction, across all users.
    n_future = len(train_ts) - np.searchsorted(train_ts, test_ts, side="right")
    leaky = n_future > 0
    share_leaky = float(leaky.mean()) if len(test_ts) else 0.0
    median_future = float(np.median(n_future[leaky])) if leaky.any() else 0.0

    # Same for the validation split: it does not train the model, but it selects it.
    leaky_valid = (len(valid_ts) - np.searchsorted(valid_ts, test_ts, side="right")) > 0
    share_leaky_valid = float(leaky_valid.mean()) if len(test_ts) else 0.0

    # Per-user ordering: test interaction earlier than the user's own latest training /
    # validation one.
    def users_with_test_before(split: pd.DataFrame) -> list[str]:
        last = split.groupby("user_id")["timestamp"].max().rename("last")
        joined = test.join(last, on="user_id")
        return sorted(joined.loc[joined["timestamp"] < joined["last"], "user_id"].unique())

    violating_users = users_with_test_before(train)
    violating_valid_users = users_with_test_before(valid)
    n_test_users = test["user_id"].nunique()

    details = {
        "test_interactions": len(test_ts),
        "test_interactions_with_future_training_data": int(leaky.sum()),
        "share_with_future_training_data": share_leaky,
        "median_future_training_interactions": median_future,
        "median_future_share_of_train": median_future / len(train_ts) if len(train_ts) else 0.0,
        "test_interactions_with_future_validation_data": int(leaky_valid.sum()),
        "share_with_future_validation_data": share_leaky_valid,
        "users_with_test_before_own_training": len(violating_users),
        "users_with_test_before_own_validation": len(violating_valid_users),
        "example_violating_users": (violating_users or violating_valid_users)[:5],
        "train_period": [_iso(int(train_ts[0])), _iso(int(train_ts[-1]))] if len(train_ts) else [],
        "valid_period": [_iso(int(valid_ts[0])), _iso(int(valid_ts[-1]))] if len(valid_ts) else [],
        "test_period": [_iso(int(test_ts.min())), _iso(int(test_ts.max()))] if len(test_ts) else [],
        "leak_warn": config.leak_warn,
        "leak_fail": config.leak_fail,
    }

    for users, split_name in ((violating_users, "training"), (violating_valid_users, "validation")):
        if users:
            return CheckResult(
                CHECK_ID,
                TITLE,
                "FAIL",
                f"{len(users)} test users ({pct(len(users) / n_test_users)}) have a test "
                f"interaction that is earlier than their own {split_name} data.",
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
    if share_leaky_valid > config.leak_warn:
        return CheckResult(
            CHECK_ID,
            TITLE,
            "WARN",
            f"{pct(share_leaky_valid)} of test interactions happen before some validation "
            "interactions, so model selection (early stopping, tuning) sees the future.",
            details,
            _REC_VALID,
        )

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
    detects="Test interactions that are older than training or validation interactions "
    "(global or per user).",
    reference="Ji et al., A Critical Study on Data Leakage in Recommender System Offline "
    "Evaluation, ACM TOIS 2023",
    run=check_temporal_leakage,
)
