from __future__ import annotations

from recsys_audit.errors import AuditInputError


def test_message_names_source_line_and_column() -> None:
    err = AuditInputError("expected a number", source="data.csv", line=7, column="timestamp")
    assert str(err) == "data.csv, line 7, column 'timestamp': expected a number"
    assert (err.source, err.line, err.column) == ("data.csv", 7, "timestamp")


def test_message_without_location() -> None:
    assert str(AuditInputError("bad input")) == "bad input"


def test_is_a_value_error() -> None:
    assert isinstance(AuditInputError("x"), ValueError)
