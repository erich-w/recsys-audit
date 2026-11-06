"""Rich terminal report."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from rich.console import Console, Group
from rich.padding import Padding
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from recsys_audit.checks import check_code
from recsys_audit.report._format import STATUS_STYLE, detail_value, is_table, label, value
from recsys_audit.runner import AuditReport

__all__ = ["render_terminal"]


def _status(status: str) -> Text:
    return Text(status, style=STATUS_STYLE[status])


def _details_table(details: Mapping[str, Any]) -> Group:
    parts: list[Any] = []
    flat = Table.grid(padding=(0, 2))
    flat.add_column(style="dim")
    flat.add_column()
    for key, v in details.items():
        if key == "issues":
            continue
        if is_table(v):
            columns = list(next(iter(v.values())).keys())
            table = Table(title=label(key), title_justify="left", box=None, pad_edge=False)
            table.add_column("")
            for c in columns:
                table.add_column(label(str(c)), justify="right")
            for name, row in v.items():
                table.add_row(str(name), *(detail_value(str(c), row[c]) for c in columns))
            parts.append(Padding(table, (1, 0, 0, 0)))
        else:
            flat.add_row(label(key), detail_value(key, v))
    return Group(flat, *parts)


def render_terminal(report: AuditReport, console: Console, *, verbose: bool = False) -> None:
    """Print the report: a summary table, then advice for every non-passing check."""
    ds = report.dataset
    header = (
        f"{value(ds.get('interactions'))} interactions · {value(ds.get('users'))} users · "
        f"{value(ds.get('items'))} items · {value(ds.get('test_users'))} test users"
    )
    if "runs" in ds:
        header += f" · {len(ds['runs'])} run(s)"
    console.print(Text("recsys-audit", style="bold"), Text(header, style="dim"))

    table = Table(show_lines=False, expand=False)
    table.add_column("", style="dim", no_wrap=True)
    table.add_column("Check", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Summary", overflow="fold")
    for r in report.results:
        table.add_row(check_code(r.check_id), r.title, _status(r.status), r.summary)
    console.print(table)

    if verbose:
        for r in report.results:
            body: list[Any] = []
            issues = r.details.get("issues", [])
            if len(issues) > 1:
                body.append(Text("\n".join(f"• {i}" for i in issues)))
            if r.recommendation:
                body.append(Text.assemble(("-> ", "bold"), r.recommendation))
            if r.details:
                body.append(_details_table(r.details))
            title = Text.assemble(
                (f"{check_code(r.check_id)} {r.title} ", "bold"), _status(r.status)
            )
            console.print(
                Panel(
                    Group(*body),
                    title=title,
                    title_align="left",
                    border_style=STATUS_STYLE[r.status],
                )
            )
    else:
        flagged = [r for r in report.results if r.status in ("WARN", "FAIL")]
        if flagged:
            advice = Table.grid(padding=(0, 1))
            advice.add_column(style="dim", no_wrap=True)
            advice.add_column(no_wrap=True)
            advice.add_column(overflow="fold")
            for r in flagged:
                advice.add_row(check_code(r.check_id), _status(r.status), r.recommendation)
            console.print(Text("Recommendations", style="bold"))
            console.print(Padding(advice, (0, 0, 0, 1)))

    counts = report.counts
    tally = "  ".join(f"{n} {s}" for s, n in counts.items() if n)
    console.print(Text.assemble(("Overall: ", "bold"), _status(report.status), f"   {tally}"))
