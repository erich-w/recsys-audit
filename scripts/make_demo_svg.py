"""Regenerate docs/demo.svg, the terminal screenshot used in the README.

Usage: uv run python scripts/make_demo_svg.py
"""

from __future__ import annotations

from pathlib import Path

from rich.console import Console

from recsys_audit import audit, make_dataset
from recsys_audit.cli import DEMO_FLAWS
from recsys_audit.report import render_terminal

OUT = Path(__file__).resolve().parent.parent / "docs" / "demo.svg"


def main() -> None:
    console = Console(record=True, width=112, force_terminal=True, color_system="truecolor")
    console.print("[bold]$[/] recsys-audit demo", highlight=False)
    console.print(f"[dim]Injected flaws: {', '.join(sorted(DEMO_FLAWS))}[/]")
    ds = make_dataset(inject=set(DEMO_FLAWS))
    render_terminal(audit(ds.interactions, ds.predictions), console)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    console.save_svg(str(OUT), title="recsys-audit demo")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
