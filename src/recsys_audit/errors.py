"""Exceptions raised by recsys-audit."""

from __future__ import annotations

import os

__all__ = ["AuditInputError"]


class AuditInputError(ValueError):
    """An input file or object does not match the documented format.

    The message names the source (file), the location (line) and the column when they are
    known, followed by what was expected, e.g.::

        interactions.csv, line 7, column 'timestamp': expected unix seconds or ISO 8601, got 'x'
    """

    def __init__(
        self,
        problem: str,
        *,
        source: str | os.PathLike[str] | None = None,
        column: str | None = None,
        line: int | None = None,
    ) -> None:
        self.problem = problem
        self.source = None if source is None else os.fspath(source)
        self.column = column
        self.line = line
        super().__init__(self._format())

    def _format(self) -> str:
        where: list[str] = []
        if self.source is not None:
            where.append(self.source)
        if self.line is not None:
            where.append(f"line {self.line}")
        if self.column is not None:
            where.append(f"column '{self.column}'")
        return f"{', '.join(where)}: {self.problem}" if where else self.problem
