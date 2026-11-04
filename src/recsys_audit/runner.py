"""Run checks and collect their results."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from recsys_audit.checks import ALL_CHECKS
from recsys_audit.checks.base import STATUSES, Check, CheckResult, Status, worst_status
from recsys_audit.config import AuditConfig
from recsys_audit.data import Interactions, Predictions

__all__ = ["AuditReport", "audit", "get_checks"]


@dataclass(frozen=True)
class AuditReport:
    """Results of an audit.

    Attributes:
        results: One result per check, in registry order.
        config: The configuration used.
        dataset: Summary numbers about the inputs.
    """

    results: tuple[CheckResult, ...]
    config: AuditConfig
    dataset: dict[str, Any] = field(default_factory=dict)

    @property
    def status(self) -> Status:
        """Overall status: the most severe check status."""
        return worst_status(r.status for r in self.results)

    @property
    def counts(self) -> dict[Status, int]:
        """Number of results per status (FAIL, WARN, PASS, SKIP)."""
        return {s: sum(r.status == s for r in self.results) for s in STATUSES}

    @property
    def has_failures(self) -> bool:
        """True if any check failed."""
        return any(r.status == "FAIL" for r in self.results)

    def result(self, check_id: str) -> CheckResult:
        """Result of the check with this id."""
        for r in self.results:
            if r.check_id == check_id:
                return r
        raise KeyError(check_id)


def get_checks(selected: Iterable[str] | None = None) -> tuple[Check, ...]:
    """Registered checks, optionally only those whose id or code (``C1``) is selected."""
    if selected is None:
        return ALL_CHECKS
    wanted = [s.strip() for s in selected]
    by_name = {c.check_id: c for c in ALL_CHECKS} | {c.code.lower(): c for c in ALL_CHECKS}
    unknown = [s for s in wanted if s.lower() not in by_name and s not in by_name]
    if unknown:
        valid = ", ".join(f"{c.code}/{c.check_id}" for c in ALL_CHECKS)
        raise ValueError(f"unknown check(s) {unknown}; expected any of {valid}")
    chosen = {by_name.get(s, by_name.get(s.lower())) for s in wanted}
    return tuple(c for c in ALL_CHECKS if c in chosen)


def _dataset_summary(interactions: Interactions, predictions: Predictions | None) -> dict[str, Any]:
    df = interactions.df
    counts = df["split"].value_counts()
    summary: dict[str, Any] = {
        "source": interactions.source,
        "interactions": len(df),
        "users": int(df["user_id"].nunique()),
        "items": int(df["item_id"].nunique()),
        "train": int(counts.get("train", 0)),
        "valid": int(counts.get("valid", 0)),
        "test": int(counts.get("test", 0)),
        "test_users": int(interactions.test["user_id"].nunique()),
    }
    if predictions is not None:
        summary |= {
            "runs": [r.name for r in predictions.runs],
            "baseline_runs": [r.name for r in predictions.baseline_runs],
            "full_runs": [r.name for r in predictions.full_runs],
            "sampled_candidates": any(r.is_sampled for r in predictions.runs),
            "reported": dict(predictions.reported) if predictions.reported else None,
        }
    return summary


def audit(
    interactions: Interactions,
    predictions: Predictions | None = None,
    config: AuditConfig | None = None,
    *,
    checks: Iterable[str] | None = None,
) -> AuditReport:
    """Run the audit.

    Args:
        interactions: Interactions with a train/valid/test split.
        predictions: Model runs and optional extras; checks that need them SKIP without.
        config: Thresholds and K values (defaults if omitted).
        checks: Ids or codes of the checks to run (all if omitted).

    Returns:
        An :class:`AuditReport` with one result per check.
    """
    config = config or AuditConfig()
    results = tuple(check(interactions, predictions, config) for check in get_checks(checks))
    return AuditReport(
        results=results, config=config, dataset=_dataset_summary(interactions, predictions)
    )
