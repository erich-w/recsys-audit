from __future__ import annotations

import json
import os
import subprocess
import sys
from importlib.metadata import entry_points
from pathlib import Path

import pytest
from typer.testing import CliRunner

import recsys_audit
from recsys_audit.cli import app, run_cli

runner = CliRunner()
SMALL = ["--users", "200", "--items", "150"]


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert f"recsys-audit {recsys_audit.__version__}" in result.output
    assert recsys_audit.__version__ != "0.0.0"


def test_no_args_shows_help() -> None:
    result = runner.invoke(app, [])
    assert "Usage" in result.output


def test_checks_lists_every_check() -> None:
    result = runner.invoke(app, ["checks"], env={"COLUMNS": "200"})
    assert result.exit_code == 0
    for check_id in (
        "temporal_leakage",
        "sampled_metrics",
        "test_composition",
        "metric_recomputation",
        "baseline_sanity",
        "seed_variance",
    ):
        assert check_id in result.output


def test_demo_writes_reports(tmp_path: Path) -> None:
    md, js = tmp_path / "demo.md", tmp_path / "demo.json"
    result = runner.invoke(app, ["demo", *SMALL, "--report", str(md), "--json", str(js)])
    assert result.exit_code == 0, result.output
    assert "Overall: FAIL" in result.output
    assert md.read_text(encoding="utf-8").startswith("# recsys-audit report")
    data = json.loads(js.read_text(encoding="utf-8"))
    assert data["status"] == "FAIL"
    assert {c["code"]: c["status"] for c in data["checks"]}["C1"] == "FAIL"


def test_demo_strict_exits_1_on_failures(tmp_path: Path) -> None:
    result = runner.invoke(app, ["demo", *SMALL, "--report", str(tmp_path / "r.md"), "--strict"])
    assert result.exit_code == 1


def test_demo_clean_passes_strict(tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["demo", *SMALL, "--clean", "--strict", "--report", str(tmp_path / "r.md")]
    )
    assert result.exit_code == 0, result.output
    assert "Overall: PASS" in result.output


def test_demo_inject_and_verbose(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["demo", *SMALL, "--inject", "weak_model", "-v", "--report", str(tmp_path / "r.md")],
        env={"COLUMNS": "200"},
    )
    assert result.exit_code == 0, result.output
    assert "does not beat MostPop" in result.output
    assert "share with future training data" in result.output  # verbose details


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--inject", "typo"], "unknown flaw"),
        (["--clean", "--inject", "weak_model"], "either --clean or --inject"),
    ],
)
def test_demo_bad_options(args: list[str], message: str) -> None:
    result = runner.invoke(app, ["demo", *SMALL, *args])
    assert result.exit_code == 2
    assert message in result.output


def _save_demo_data(tmp_path: Path, *flags: str) -> Path:
    data = tmp_path / "data"
    result = runner.invoke(
        app,
        ["demo", *SMALL, *flags, "--save-data", str(data), "--report", str(tmp_path / "d.md")],
    )
    assert result.exit_code == 0, result.output
    return data


def test_run_on_saved_files_matches_demo(tmp_path: Path) -> None:
    data = _save_demo_data(tmp_path)
    js = tmp_path / "run.json"
    result = runner.invoke(
        app,
        [
            "run",
            "--interactions",
            str(data / "interactions.csv"),
            "--predictions",
            str(data / "runs" / "model_seed*.jsonl"),
            "--baseline-predictions",
            str(data / "runs" / "comparison_seed*.jsonl"),
            "--reported",
            str(data / "reported.json"),
            "--json",
            str(js),
            "--strict",
        ],
    )
    assert result.exit_code == 1, result.output
    statuses = {
        c["code"]: c["status"] for c in json.loads(js.read_text(encoding="utf-8"))["checks"]
    }
    assert statuses == {
        "C1": "FAIL",
        "C2": "WARN",
        "C3": "WARN",
        "C4": "FAIL",
        "C5": "PASS",
        "C6": "WARN",
    }


def test_run_clean_with_options(tmp_path: Path) -> None:
    data = _save_demo_data(tmp_path, "--clean")
    config = tmp_path / "audit.toml"
    config.write_text("leak_warn = 0.1\n")
    js = tmp_path / "run.json"
    result = runner.invoke(
        app,
        [
            "run",
            "--interactions",
            str(data / "interactions.csv"),
            "--predictions",
            str(data / "runs" / "model_seed*.jsonl"),
            "--k",
            "5",
            "--k",
            "10",
            "--config",
            str(config),
            "--set",
            "metric_tol=0.01",
            "--check",
            "C1",
            "--check",
            "metric_recomputation",
            "--json",
            str(js),
            "--strict",
        ],
    )
    assert result.exit_code == 0, result.output
    report = json.loads(js.read_text(encoding="utf-8"))
    assert [c["code"] for c in report["checks"]] == ["C1", "C4"]
    assert report["config"]["ks"] == [5, 10]
    assert report["config"]["leak_warn"] == 0.1
    assert report["config"]["metric_tol"] == 0.01


def test_run_with_split_files(tmp_path: Path) -> None:
    header = "user_id,item_id,timestamp\n"
    (tmp_path / "train.csv").write_text(header + "u1,a,1\nu1,b,2\nu2,a,3\n")
    (tmp_path / "test.csv").write_text(header + "u1,c,10\nu2,b,11\n")
    result = runner.invoke(
        app,
        ["run", "--train", str(tmp_path / "train.csv"), "--test", str(tmp_path / "test.csv")],
    )
    assert result.exit_code == 0, result.output
    assert "SKIP" in result.output  # prediction checks skip without predictions


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ([], "pass --interactions"),
        (["--interactions", "x.csv", "--train", "t.csv"], "not both"),
        (["--interactions", "missing.csv"], "file not found"),
        (["--train", "t.csv"], "pass --interactions"),
    ],
)
def test_run_bad_options(args: list[str], message: str) -> None:
    result = runner.invoke(app, ["run", *args])
    assert result.exit_code == 2
    assert message in result.output


def test_run_extras_need_predictions(tmp_path: Path) -> None:
    data = _save_demo_data(tmp_path, "--clean")
    result = runner.invoke(
        app,
        ["run", "--interactions", str(data / "interactions.csv"), "--reported", "r.json"],
    )
    assert result.exit_code == 2
    assert "need --predictions" in result.output


def test_run_bad_threshold_override(tmp_path: Path) -> None:
    data = _save_demo_data(tmp_path, "--clean")
    result = runner.invoke(
        app,
        ["run", "--interactions", str(data / "interactions.csv"), "--set", "leak_warn=9"],
    )
    assert result.exit_code == 2
    assert "between 0 and 1" in result.output


def test_errors_with_brackets_are_printed_verbatim(tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("user_id,item_id\nu1,a\n")
    result = runner.invoke(app, ["run", "--interactions", str(bad)])
    assert result.exit_code == 2
    assert "['timestamp', 'split']" in result.output


def test_entry_point_keeps_quoted_globs_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Goes through sys.argv, unlike CliRunner: Click only expands globs on Windows in that path,
    # which turned a quoted multi-seed glob into "unexpected extra argument(s)".
    data = _save_demo_data(tmp_path, "--clean")
    argv = [
        "recsys-audit",
        "run",
        "--interactions",
        str(data / "interactions.csv"),
        "--predictions",
        str(data / "runs" / "model_seed*.jsonl"),
        "--baseline-predictions",
        str(data / "runs" / "comparison_seed*.jsonl"),
        "--strict",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exit_info:
        run_cli()
    assert exit_info.value.code == 0


def test_console_script_uses_run_cli() -> None:
    script = entry_points(group="console_scripts", name="recsys-audit")
    assert [entry.value for entry in script] == ["recsys_audit.cli:run_cli"]


@pytest.mark.parametrize("encoding", ["cp1252", "ascii"])
def test_verbose_output_survives_limited_encodings(tmp_path: Path, encoding: str) -> None:
    # A subprocess gives the CLI a real, strict output stream, like a redirect on Windows does.
    code = "from recsys_audit.cli import run_cli; run_cli()"
    result = subprocess.run(
        [sys.executable, "-c", code, "demo", *SMALL, "--verbose", "--report", "r.md"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONIOENCODING": encoding},
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode(encoding, "replace")
    assert "Overall: FAIL" in result.stdout.decode(encoding)
