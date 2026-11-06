"""Command-line interface: ``recsys-audit run | demo | checks``.

Exit codes: 0 = audit completed (or no FAIL with ``--strict``), 1 = a check FAILed and
``--strict`` was given, 2 = invalid input or options.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from recsys_audit import __version__
from recsys_audit.checks import ALL_CHECKS
from recsys_audit.config import AuditConfig
from recsys_audit.data import Interactions, Predictions
from recsys_audit.errors import AuditInputError
from recsys_audit.io import (
    load_interactions,
    load_predictions,
    load_split_files,
    write_interactions,
    write_reported,
    write_run,
)
from recsys_audit.report import render_terminal, to_json, to_markdown
from recsys_audit.runner import AuditReport, audit
from recsys_audit.synthetic import FLAWS, make_dataset

app = typer.Typer(
    name="recsys-audit",
    help="Audit sequential recommender evaluation setups for common methodological pitfalls.",
    no_args_is_help=True,
    add_completion=False,
    rich_markup_mode="rich",
)

DEMO_FLAWS = (
    "global_leakage",
    "sampled_candidates",
    "cold_items",
    "wrong_reported_metric",
    "single_seed",
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"recsys-audit {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = False,
) -> None:
    """Audit sequential recommender evaluation setups for common methodological pitfalls."""


def _fail(message: str) -> typer.Exit:
    Console(stderr=True).print(
        f"[bold red]Error:[/] {escape(message)}", highlight=False, soft_wrap=True
    )
    return typer.Exit(code=2)


def _build_config(
    config_file: Path | None, ks: list[int] | None, overrides: list[str] | None
) -> AuditConfig:
    config = AuditConfig.from_toml(config_file) if config_file else AuditConfig()
    if ks:
        config = config.replace(ks=tuple(ks))
    if overrides:
        config = config.with_overrides(overrides)
    return config


def _finish(
    report: AuditReport,
    *,
    console: Console,
    markdown: Path | None,
    json_path: Path | None,
    strict: bool,
    verbose: bool,
) -> None:
    render_terminal(report, console, verbose=verbose)
    for path, text, kind in ((markdown, to_markdown, "Markdown"), (json_path, to_json, "JSON")):
        if path is None:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text(report), encoding="utf-8")
        console.print(f"{kind} report written to [bold]{escape(str(path))}[/]", highlight=False)
    if strict and report.has_failures:
        raise typer.Exit(code=1)


ReportOpt = Annotated[
    Path | None, typer.Option("--report", help="Write a Markdown report to this file.")
]
JsonOpt = Annotated[Path | None, typer.Option("--json", help="Write a JSON report to this file.")]
StrictOpt = Annotated[
    bool, typer.Option("--strict", help="Exit with code 1 if any check FAILs (for CI).")
]
VerboseOpt = Annotated[
    bool, typer.Option("--verbose", "-v", help="Show the details behind every check.")
]


@app.command()
def run(
    interactions: Annotated[
        Path | None,
        typer.Option(help="CSV with user_id, item_id, timestamp, split.", show_default=False),
    ] = None,
    train: Annotated[
        Path | None, typer.Option(help="Train CSV (instead of --interactions).")
    ] = None,
    valid: Annotated[Path | None, typer.Option(help="Validation CSV (optional).")] = None,
    test: Annotated[Path | None, typer.Option(help="Test CSV (instead of --interactions).")] = None,
    predictions: Annotated[
        str | None, typer.Option(help='JSONL file or glob of model runs, e.g. "runs/seed_*.jsonl".')
    ] = None,
    baseline_predictions: Annotated[
        str | None, typer.Option(help="JSONL file or glob of a comparison model's runs.")
    ] = None,
    full_predictions: Annotated[
        str | None,
        typer.Option(help="Full-ranking runs of the model, when --predictions are sampled."),
    ] = None,
    reported: Annotated[
        Path | None, typer.Option(help='JSON with claimed metrics, e.g. {"NDCG@10": 0.41}.')
    ] = None,
    k: Annotated[
        list[int] | None, typer.Option("--k", help="Cut-off K (repeatable). Default: 10 and 20.")
    ] = None,
    config: Annotated[
        Path | None, typer.Option("--config", help="TOML file with thresholds.")
    ] = None,
    set_: Annotated[
        list[str] | None,
        typer.Option("--set", help="Override a threshold, e.g. --set leak_warn=0.1 (repeatable)."),
    ] = None,
    check: Annotated[
        list[str] | None,
        typer.Option("--check", help="Run only this check, by id or code (repeatable)."),
    ] = None,
    report: ReportOpt = None,
    json: JsonOpt = None,
    strict: StrictOpt = False,
    verbose: VerboseOpt = False,
) -> None:
    """Audit an evaluation setup from interaction and prediction files."""
    console = Console()
    try:
        if interactions is not None:
            if train or valid or test:
                raise _fail("use either --interactions or --train/--valid/--test, not both")
            data: Interactions = load_interactions(interactions)
        elif train is not None and test is not None:
            data = load_split_files(train=train, test=test, valid=valid)
        else:
            raise _fail("pass --interactions, or both --train and --test")

        if predictions is None and (baseline_predictions or full_predictions or reported):
            raise _fail(
                "--baseline-predictions, --full-predictions and --reported need --predictions"
            )
        preds: Predictions | None = None
        if predictions is not None:
            preds = load_predictions(
                predictions,
                baseline=baseline_predictions,
                full=full_predictions,
                reported=reported,
            )
        cfg = _build_config(config, k, set_)
        result = audit(data, preds, cfg, checks=check)
    except (AuditInputError, ValueError) as exc:
        raise _fail(str(exc)) from exc
    _finish(
        result, console=console, markdown=report, json_path=json, strict=strict, verbose=verbose
    )


def _save_dataset(dataset_dir: Path, ds_preds: Predictions, inter: Interactions) -> str:
    """Write the synthetic dataset as files and return the equivalent ``run`` command."""
    write_interactions(inter, dataset_dir / "interactions.csv")
    for r in ds_preds.runs:
        write_run(r, dataset_dir / "runs" / f"{r.name}.jsonl")
    for r in ds_preds.baseline_runs:
        write_run(r, dataset_dir / "runs" / f"{r.name}.jsonl")
    parts = [
        "recsys-audit run",
        f"--interactions {dataset_dir / 'interactions.csv'}",
        f'--predictions "{dataset_dir / "runs" / "model_seed*.jsonl"}"',
        f'--baseline-predictions "{dataset_dir / "runs" / "comparison_seed*.jsonl"}"',
    ]
    if ds_preds.reported:
        write_reported(ds_preds.reported, dataset_dir / "reported.json")
        parts.append(f"--reported {dataset_dir / 'reported.json'}")
    return " \\\n  ".join(parts)


@app.command()
def demo(
    clean: Annotated[
        bool, typer.Option("--clean", help="Generate data without flaws (everything should PASS).")
    ] = False,
    inject: Annotated[
        list[str] | None,
        typer.Option(
            "--inject",
            help=f"Flaw to inject (repeatable). Default: {', '.join(DEMO_FLAWS)}. "
            f"Available: {', '.join(sorted(FLAWS))}.",
        ),
    ] = None,
    users: Annotated[int, typer.Option(help="Number of synthetic users.")] = 1000,
    items: Annotated[int, typer.Option(help="Number of synthetic items.")] = 500,
    seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
    save_data: Annotated[
        Path | None,
        typer.Option(help="Also write the synthetic input files to this directory."),
    ] = None,
    report: Annotated[Path | None, typer.Option("--report", help="Markdown report path.")] = Path(
        "recsys-audit-demo.md"
    ),
    json: JsonOpt = None,
    strict: StrictOpt = False,
    verbose: VerboseOpt = False,
) -> None:
    """Audit synthetic data with injected flaws (or --clean data) to see every check in action."""
    console = Console()
    if clean and inject:
        raise _fail("use either --clean or --inject, not both")
    flaws: tuple[str, ...] = () if clean else tuple(inject or DEMO_FLAWS)
    try:
        ds = make_dataset(users, items, seed, inject=set(flaws))
    except ValueError as exc:
        raise _fail(str(exc)) from exc

    described = ", ".join(sorted(flaws)) if flaws else "none (clean data)"
    console.print(f"[dim]Synthetic data · seed {seed} · injected flaws: {described}[/]")
    if save_data is not None:
        command = _save_dataset(save_data, ds.predictions, ds.interactions)
        console.print(
            f"Synthetic input files written to [bold]{escape(str(save_data))}[/]; audit them with:"
        )
        console.print(escape(command), highlight=False, soft_wrap=True)
    result = audit(ds.interactions, ds.predictions)
    _finish(
        result, console=console, markdown=report, json_path=json, strict=strict, verbose=verbose
    )


@app.command("checks")
def list_checks() -> None:
    """List the audit checks and what they detect."""
    table = Table(show_lines=True)
    table.add_column("Code", no_wrap=True)
    table.add_column("ID", no_wrap=True, style="cyan")
    table.add_column("Detects")
    table.add_column("Reference", style="dim")
    for c in ALL_CHECKS:
        table.add_row(c.code, c.check_id, c.detects, c.reference)
    Console().print(table)


def run_cli() -> None:
    """Console-script entry point.

    On Windows, Click expands glob patterns in ``sys.argv`` by default, which splits a quoted
    ``--predictions "runs/*.jsonl"`` into several arguments. The loaders expand globs themselves.

    Output redirected on Windows uses a legacy code page, which cannot encode every character in
    a report, so unencodable characters are escaped instead of crashing the audit.
    """
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="backslashreplace")
    app(windows_expand_args=False)
