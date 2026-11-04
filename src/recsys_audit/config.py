"""Audit configuration: K values and every threshold the checks use.

Defaults follow SPEC.md. Override them in Python (``AuditConfig(leak_warn=0.1)``), from a TOML
file (:meth:`AuditConfig.from_toml`) or from ``key=value`` strings
(:meth:`AuditConfig.with_overrides`, used by the CLI's ``--set``).
"""

from __future__ import annotations

import dataclasses
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from recsys_audit.errors import AuditInputError
from recsys_audit.metrics import METRIC_NAMES

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - exercised on Python 3.10 in CI
    import tomli as tomllib

__all__ = ["AuditConfig"]

_TOML_TABLE = "recsys-audit"


@dataclass(frozen=True)
class AuditConfig:
    """Thresholds and settings for all checks.

    Shares (``*_warn``, ``leak_*``) are fractions in [0, 1].
    """

    # Metrics
    ks: tuple[int, ...] = (10, 20)
    """Cut-offs K for HR/NDCG/MRR@K."""
    primary_metric: str = "NDCG"
    """Metric used for verdicts that compare models (C5, C6): HR, NDCG or MRR."""

    # C1 temporal leakage
    leak_warn: float = 0.05
    """WARN if more than this share of test interactions has later training data."""
    leak_fail: float = 0.50
    """FAIL if more than this share of test interactions has later training data."""

    # C2 sampled metrics
    min_candidates: int = 100
    """FAIL if a sampled candidate set is smaller than this."""

    # C3 test-set composition
    cold_item_warn: float = 0.05
    """WARN if more than this share of test targets never appears in training."""
    cold_user_warn: float = 0.05
    """WARN if more than this share of test users has no training history."""
    repeat_target_warn: float = 0.05
    """WARN if more than this share of targets is already in the user's history while the
    model never recommends seen items."""
    min_history: int = 3
    """A test user with fewer training interactions than this has a short history."""
    short_history_warn: float = 0.10
    """WARN if more than this share of test users has a short history."""

    # C4 metric recomputation
    metric_tol: float = 0.005
    """FAIL if a reported metric differs from the recomputed value by more than this."""

    # C5 baselines
    recent_window: float = 0.10
    """RecentPop counts interactions in this final share of the training timeline."""
    baseline_margin: float = 0.05
    """WARN if the model beats MostPop by less than this relative margin."""

    # C6 seed variance and significance
    alpha: float = 0.05
    """Significance level after Holm-Bonferroni correction."""
    recommended_seeds: int = 5
    """Number of seeds recommended when too few runs are given."""
    n_bootstrap: int = 10_000
    """Bootstrap resamples for confidence intervals."""
    seed: int = 0
    """Random seed for bootstrap resampling."""

    def __post_init__(self) -> None:
        ks = tuple(sorted(set(self.ks)))
        if not ks or any(k < 1 for k in ks):
            raise ValueError(f"ks must be positive integers, got {self.ks}")
        object.__setattr__(self, "ks", ks)

        metric = self.primary_metric.upper()
        if metric not in METRIC_NAMES:
            raise ValueError(
                f"primary_metric must be one of {list(METRIC_NAMES)}, got {self.primary_metric!r}"
            )
        object.__setattr__(self, "primary_metric", metric)

        for name in (
            "leak_warn",
            "leak_fail",
            "cold_item_warn",
            "cold_user_warn",
            "repeat_target_warn",
            "short_history_warn",
            "metric_tol",
            "baseline_margin",
        ):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {value}")
        if self.leak_warn > self.leak_fail:
            raise ValueError(
                f"leak_warn ({self.leak_warn}) must not exceed leak_fail ({self.leak_fail})"
            )
        if not 0.0 < self.recent_window <= 1.0:
            raise ValueError(f"recent_window must be in (0, 1], got {self.recent_window}")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")
        for name in ("min_candidates", "min_history", "recommended_seeds", "n_bootstrap"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)}")

    @property
    def max_k(self) -> int:
        """Largest K."""
        return self.ks[-1]

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict representation (tuples become lists)."""
        return {
            f.name: list(v) if isinstance(v := getattr(self, f.name), tuple) else v
            for f in dataclasses.fields(self)
        }

    def replace(self, **changes: Any) -> AuditConfig:
        """Copy with some fields changed."""
        return dataclasses.replace(self, **changes)

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any], *, source: str = "<config>") -> AuditConfig:
        """Build from a mapping of field names to values (TOML-style types)."""
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise AuditInputError(
                f"unknown setting(s) {unknown}; expected any of {sorted(known)}", source=source
            )
        defaults = cls()
        typed: dict[str, Any] = {}
        for name, value in values.items():
            typed[name] = _coerce(name, value, getattr(defaults, name), source)
        try:
            return cls(**typed)
        except ValueError as exc:
            raise AuditInputError(str(exc), source=source) from exc

    @classmethod
    def from_toml(cls, path: str | os.PathLike[str]) -> AuditConfig:
        """Load settings from a TOML file.

        Settings may sit at the top level, in a ``[recsys-audit]`` table, or in
        ``[tool.recsys-audit]`` (so ``pyproject.toml`` works).
        """
        source = os.fspath(path)
        if not os.path.isfile(source):
            raise AuditInputError("file not found", source=source)
        try:
            data = tomllib.loads(Path(source).read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            raise AuditInputError(f"invalid TOML ({exc})", source=source) from exc
        if _TOML_TABLE in data.get("tool", {}):
            data = data["tool"][_TOML_TABLE]
        elif _TOML_TABLE in data:
            data = data[_TOML_TABLE]
        return cls.from_mapping(data, source=source)

    def with_overrides(self, assignments: list[str] | tuple[str, ...]) -> AuditConfig:
        """Apply ``key=value`` strings, e.g. ``["leak_warn=0.1", "ks=5,10"]``."""
        defaults = dataclasses.asdict(self)
        values: dict[str, Any] = {}
        for assignment in assignments:
            key, sep, raw = assignment.partition("=")
            key = key.strip().replace("-", "_")
            if not sep or not key:
                raise AuditInputError(f"expected key=value, got {assignment!r}", source="--set")
            if key not in defaults:
                raise AuditInputError(
                    f"unknown setting {key!r}; expected any of {sorted(defaults)}", source="--set"
                )
            values[key] = _parse_string(key, raw.strip(), getattr(self, key))
        merged = {**self.to_dict(), **values}
        return AuditConfig.from_mapping(merged, source="--set")


def _parse_string(name: str, raw: str, default: Any) -> Any:
    try:
        if isinstance(default, tuple):
            return tuple(int(part) for part in raw.split(",") if part.strip())
        if isinstance(default, int):
            return int(raw)
        if isinstance(default, float):
            return float(raw)
    except ValueError as exc:
        raise AuditInputError(
            f"expected a {type(default).__name__} for {name!r}, got {raw!r}", source="--set"
        ) from exc
    return raw


def _coerce(name: str, value: Any, default: Any, source: str) -> Any:
    expected = type(default).__name__
    if isinstance(default, tuple):
        items = value if isinstance(value, list | tuple) else [value]
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in items):
            raise AuditInputError(
                f"expected a list of integers for {name!r}, got {value!r}", source=source
            )
        return tuple(items)
    if isinstance(default, float):
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise AuditInputError(f"expected a number for {name!r}, got {value!r}", source=source)
        return float(value)
    if isinstance(default, int):
        if isinstance(value, bool) or not isinstance(value, int):
            raise AuditInputError(f"expected an integer for {name!r}, got {value!r}", source=source)
        return value
    if not isinstance(value, type(default)):
        raise AuditInputError(f"expected a {expected} for {name!r}, got {value!r}", source=source)
    return value
