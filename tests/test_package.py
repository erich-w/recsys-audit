from __future__ import annotations

from typer.testing import CliRunner

import recsys_audit
from recsys_audit.cli import app

runner = CliRunner()


def test_version_is_set() -> None:
    assert recsys_audit.__version__
    assert recsys_audit.__version__ != "0.0.0"


def test_cli_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert f"recsys-audit {recsys_audit.__version__}" in result.output


def test_cli_without_args_shows_help() -> None:
    result = runner.invoke(app, [])
    assert "Usage" in result.output
