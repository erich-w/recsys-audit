"""Check result type, check protocol and shared helpers."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from recsys_audit.config import AuditConfig
from recsys_audit.data import Interactions, PredictionRun, Predictions
from recsys_audit.metrics import RunMetrics, evaluate_run

__all__ = [
    "STATUSES",
    "Check",
    "CheckFunction",
    "CheckResult",
    "Finding",
    "Status",
    "combine_findings",
    "evaluate_runs",
    "fmt",
    "mean_metrics",
    "pct",
    "recommends_seen_items",
    "worst_status",
]

Status = Literal["PASS", "WARN", "FAIL", "SKIP"]
STATUSES: tuple[Status, ...] = ("FAIL", "WARN", "PASS", "SKIP")
_SEVERITY: dict[Status, int] = {"SKIP": 0, "PASS": 1, "WARN": 2, "FAIL": 3}


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one check.

    Attributes:
        check_id: Stable identifier, e.g. ``"temporal_leakage"``.
        title: Human-readable name.
        status: PASS, WARN, FAIL or SKIP.
        summary: One plain-English sentence.
        details: The numbers behind the verdict (JSON-serialisable).
        recommendation: What to do about it.
    """

    check_id: str
    title: str
    status: Status
    summary: str
    details: dict[str, Any] = field(default_factory=dict)
    recommendation: str = ""


CheckFunction = Callable[[Interactions, "Predictions | None", AuditConfig], CheckResult]


@dataclass(frozen=True)
class Check:
    """A registered audit check.

    Attributes:
        check_id: Stable identifier.
        code: Short code used in the spec and reports (C1-C6).
        title: Human-readable name.
        detects: One line on what the check looks for.
        reference: Paper motivating the check.
        run: The check function.
    """

    check_id: str
    code: str
    title: str
    detects: str
    reference: str
    run: CheckFunction

    def __call__(
        self, interactions: Interactions, predictions: Predictions | None, config: AuditConfig
    ) -> CheckResult:
        return self.run(interactions, predictions, config)


def worst_status(statuses: Iterable[Status]) -> Status:
    """Most severe status (FAIL > WARN > PASS > SKIP); SKIP if empty."""
    return max(statuses, key=_SEVERITY.__getitem__, default="SKIP")


@dataclass(frozen=True)
class Finding:
    """One issue found by a check that looks at several properties."""

    status: Status
    sentence: str
    recommendation: str


def combine_findings(
    check_id: str,
    title: str,
    findings: Sequence[Finding],
    *,
    pass_summary: str,
    pass_recommendation: str,
    details: dict[str, Any],
) -> CheckResult:
    """Merge findings into one result: worst status, its sentence as summary, all advice."""
    if not findings:
        return CheckResult(check_id, title, "PASS", pass_summary, details, pass_recommendation)
    ordered = sorted(findings, key=lambda f: -_SEVERITY[f.status])
    status = ordered[0].status
    summary = ordered[0].sentence
    if len(ordered) > 1:
        summary += f" (+{len(ordered) - 1} more issue{'s' if len(ordered) > 2 else ''})"
    recommendations = list(dict.fromkeys(f.recommendation for f in ordered))
    details = {**details, "issues": [f"{f.status}: {f.sentence}" for f in ordered]}
    return CheckResult(check_id, title, status, summary, details, " ".join(recommendations))


def pct(share: float) -> str:
    """Format a share as a percentage: 0.1234 -> '12.3%'."""
    return f"{100 * share:.1f}%"


def fmt(value: float) -> str:
    """Format a metric value with 4 decimals."""
    return f"{value:.4f}"


def evaluate_runs(
    runs: Sequence[PredictionRun], targets: Mapping[str, frozenset[str]], ks: Sequence[int]
) -> list[RunMetrics]:
    """Evaluate each run."""
    return [evaluate_run(run, targets, ks) for run in runs]


def mean_metrics(evaluations: Sequence[RunMetrics]) -> dict[str, float]:
    """Mean of each metric over runs."""
    keys = evaluations[0].means.keys()
    return {k: float(np.mean([e.means[k] for e in evaluations])) for k in keys}


def recommends_seen_items(
    runs: Sequence[PredictionRun], histories: Mapping[str, set[str]]
) -> tuple[bool, float]:
    """Whether any run recommends items from the user's history, and the share of
    (run, user) lists that contain at least one such item."""
    lists = 0
    with_seen = 0
    for run in runs:
        for user, items in run.ranked_items.items():
            lists += 1
            history = histories.get(user)
            if history and not history.isdisjoint(items):
                with_seen += 1
    return with_seen > 0, (with_seen / lists if lists else 0.0)
