"""Command-line interface for recsys-audit.

Phase 0 placeholder: only ``--version`` is wired up. The ``run``, ``demo`` and ``checks``
commands arrive in later phases (see SPEC.md section 6).
"""

from __future__ import annotations

import typer

from recsys_audit import __version__

app = typer.Typer(
    name="recsys-audit",
    help="Audit sequential recommender evaluation setups for common methodological pitfalls.",
    no_args_is_help=True,
    add_completion=False,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"recsys-audit {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show the version and exit.",
    ),
) -> None:
    """Audit sequential recommender evaluation setups for common methodological pitfalls."""
