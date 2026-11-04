"""Value formatting shared by the Markdown and terminal reports."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

STATUS_ICON = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌", "SKIP": "⏭️"}
STATUS_STYLE = {"PASS": "bold green", "WARN": "bold yellow", "FAIL": "bold red", "SKIP": "dim"}


def label(key: str) -> str:
    """``"cold_item_share" -> "cold item share"``; metric keys like ``NDCG@10`` unchanged."""
    return key if "@" in key else key.replace("_", " ")


def detail_value(key: str, v: Any) -> str:
    """Like :func:`value`, with shares shown as percentages and tiny p-values as <0.0001."""
    if "share" in key and isinstance(v, float) and math.isfinite(v):
        return f"{100 * v:.1f}%"
    if key.startswith("p_value") and isinstance(v, float) and 0 <= v < 1e-4:
        return "<0.0001"
    return value(v)


def value(v: Any) -> str:
    """Compact human-readable form of a detail value."""
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        if math.isinf(v):
            return "∞"
        if math.isnan(v):
            return "-"
        if abs(v) < 5e-5:
            v = 0.0  # avoid "-0.0000"
        if v.is_integer() and abs(v) >= 1:
            return f"{v:,.0f}"
        return f"{v:.4f}" if abs(v) < 10 else f"{v:,.2f}"
    if isinstance(v, list | tuple):
        return ", ".join(value(x) for x in v) if v else "-"
    if isinstance(v, Mapping):
        return ", ".join(f"{label(str(k))}: {value(x)}" for k, x in v.items()) if v else "-"
    return str(v)


def is_table(v: Any) -> bool:
    """A non-empty mapping of mappings that share the same keys (rendered as a table)."""
    if not isinstance(v, Mapping) or not v:
        return False
    rows = list(v.values())
    if not all(isinstance(r, Mapping) and r for r in rows):
        return False
    columns = list(rows[0].keys())
    return all(list(r.keys()) == columns for r in rows) and not any(
        isinstance(x, Mapping) for r in rows for x in r.values()
    )
