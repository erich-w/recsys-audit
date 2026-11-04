"""JSON report."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from recsys_audit import __version__
from recsys_audit.checks import check_code
from recsys_audit.runner import AuditReport

__all__ = ["report_to_dict", "to_json"]


def _jsonable(value: Any) -> Any:
    """Convert numpy scalars, tuples, sets and non-finite floats to JSON-safe values."""
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, set | frozenset):
        return sorted(_jsonable(v) for v in value)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def report_to_dict(report: AuditReport) -> dict[str, Any]:
    """Plain, JSON-serialisable dictionary of the report."""
    return {
        "tool": "recsys-audit",
        "version": __version__,
        "status": report.status,
        "counts": dict(report.counts),
        "dataset": _jsonable(report.dataset),
        "config": _jsonable(report.config.to_dict()),
        "checks": [
            {
                "check_id": r.check_id,
                "code": check_code(r.check_id),
                "title": r.title,
                "status": r.status,
                "summary": r.summary,
                "recommendation": r.recommendation,
                "details": _jsonable(r.details),
            }
            for r in report.results
        ],
    }


def to_json(report: AuditReport, *, indent: int = 2) -> str:
    """The report as a JSON string."""
    return json.dumps(report_to_dict(report), indent=indent, allow_nan=False) + "\n"
