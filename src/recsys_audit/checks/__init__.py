"""Registry of audit checks.

Every check is a pure function ``(Interactions, Predictions | None, AuditConfig) ->
CheckResult`` wrapped in a :class:`~recsys_audit.checks.base.Check` with its metadata.
"""

from __future__ import annotations

from recsys_audit.checks import (
    baselines,
    composition,
    recompute,
    sampling,
    temporal,
    variance,
)
from recsys_audit.checks.base import Check, CheckResult, Status

__all__ = ["ALL_CHECKS", "Check", "CheckResult", "Status", "check_code"]

ALL_CHECKS: tuple[Check, ...] = (
    temporal.CHECK,
    sampling.CHECK,
    composition.CHECK,
    recompute.CHECK,
    baselines.CHECK,
    variance.CHECK,
)


def check_code(check_id: str) -> str:
    """Short code (``C1``...) of a registered check, or ``""`` if unknown."""
    return next((c.code for c in ALL_CHECKS if c.check_id == check_id), "")
