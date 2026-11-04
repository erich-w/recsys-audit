"""Render an :class:`~recsys_audit.runner.AuditReport` for terminals, Markdown and JSON."""

from __future__ import annotations

from recsys_audit.report.json import report_to_dict, to_json
from recsys_audit.report.markdown import to_markdown
from recsys_audit.report.terminal import render_terminal

__all__ = ["render_terminal", "report_to_dict", "to_json", "to_markdown"]
