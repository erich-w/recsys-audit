from __future__ import annotations

import json
import math

from rich.console import Console

from recsys_audit.checks.base import CheckResult
from recsys_audit.config import AuditConfig
from recsys_audit.report import render_terminal, report_to_dict, to_json, to_markdown
from recsys_audit.report._format import detail_value, is_table, value
from recsys_audit.runner import AuditReport, audit
from tests.helpers import dataset


def _flawed_report() -> AuditReport:
    ds = dataset("global_leakage", "split_overlap", "wrong_reported_metric")
    return audit(ds.interactions, ds.predictions)


def test_json_report_is_valid_and_complete() -> None:
    report = _flawed_report()
    data = json.loads(to_json(report))
    assert data["tool"] == "recsys-audit"
    assert data["status"] == "FAIL"
    assert [c["code"] for c in data["checks"]] == ["C1", "C2", "C3", "C4", "C5", "C6"]
    assert data["config"]["ks"] == [10, 20]
    assert data["dataset"]["test_users"] == 300
    assert sum(data["counts"].values()) == 6


def test_json_handles_non_finite_and_numpy_values() -> None:
    import numpy as np

    result = CheckResult(
        "x", "X", "PASS", "s", {"inf": math.inf, "np": np.float64(0.5), "set": {"b", "a"}}
    )
    report = AuditReport(results=(result,), config=AuditConfig())
    details = report_to_dict(report)["checks"][0]["details"]
    assert details == {"inf": None, "np": 0.5, "set": ["a", "b"]}
    json.loads(to_json(report))


def test_markdown_report_structure() -> None:
    md = to_markdown(_flawed_report())
    assert md.startswith("# recsys-audit report")
    assert "**Overall: ❌ FAIL**" in md
    assert "| C1 | Global temporal leakage | ❌ FAIL |" in md
    assert "## C4 · Metric recomputation — ❌ FAIL" in md
    assert "**Recommendation:**" in md
    assert "<details><summary>Details</summary>" in md
    assert "`&lt;synthetic&gt;`" not in md  # source in backticks is not escaped twice
    assert "`<synthetic>`" in md


def test_markdown_escapes_html_and_pipes() -> None:
    result = CheckResult("x", "X", "WARN", "a <b> | c", {}, "do <this>")
    md = to_markdown(AuditReport(results=(result,), config=AuditConfig()))
    assert "a &lt;b&gt; \\| c" in md
    assert "do &lt;this&gt;" in md


def test_terminal_report() -> None:
    console = Console(record=True, width=120)
    render_terminal(_flawed_report(), console)
    text = console.export_text()
    assert "Global temporal leakage" in text
    assert "Recommendations" in text
    assert "Overall: FAIL" in text


def test_terminal_report_verbose_shows_details() -> None:
    ds = dataset()
    console = Console(record=True, width=160)
    render_terminal(audit(ds.interactions, ds.predictions), console, verbose=True)
    text = console.export_text()
    assert "Recommendations" not in text
    assert "MostPop" in text  # C5 metrics table
    assert "Overall: PASS" in text


def test_value_formatting() -> None:
    assert value(None) == "-"
    assert value(True) == "yes"
    assert value(12345) == "12,345"
    assert value(0.123456) == "0.1235"
    assert value(-0.00001) == "0.0000"
    assert value(math.inf) == "∞"
    assert value(7085.0) == "7,085"
    assert value([1, 0.5]) == "1, 0.5000"
    assert value({"a_b": 1}) == "a b: 1"
    assert detail_value("cold_item_share", 0.2) == "20.0%"
    assert detail_value("p_value_holm", 1e-9) == "<0.0001"


def test_is_table() -> None:
    assert is_table({"r1": {"a": 1, "b": 2}, "r2": {"a": 3, "b": 4}})
    assert not is_table({"r1": {"a": 1}, "r2": {"b": 2}})
    assert not is_table({"r1": 1})
    assert not is_table({})
