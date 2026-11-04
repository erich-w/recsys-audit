"""recsys-audit: audit sequential recommender evaluation setups for methodological pitfalls."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from recsys_audit.checks import ALL_CHECKS, Check, CheckResult
from recsys_audit.config import AuditConfig
from recsys_audit.data import Interactions, PredictionRun, Predictions
from recsys_audit.errors import AuditInputError
from recsys_audit.io import (
    interactions_from_frame,
    load_interactions,
    load_predictions,
    load_reported,
    load_runs,
    load_split_files,
)
from recsys_audit.runner import AuditReport, audit
from recsys_audit.synthetic import FLAWS, SyntheticDataset, make_dataset

try:
    __version__ = version("recsys-audit")
except PackageNotFoundError:  # pragma: no cover - only when running from an uninstalled tree
    __version__ = "0.0.0"

__all__ = [
    "ALL_CHECKS",
    "FLAWS",
    "AuditConfig",
    "AuditInputError",
    "AuditReport",
    "Check",
    "CheckResult",
    "Interactions",
    "PredictionRun",
    "Predictions",
    "SyntheticDataset",
    "__version__",
    "audit",
    "interactions_from_frame",
    "load_interactions",
    "load_predictions",
    "load_reported",
    "load_runs",
    "load_split_files",
    "make_dataset",
]
