"""Load and save the input files documented in SPEC.md section 3.

Every loader validates its input and raises :class:`~recsys_audit.errors.AuditInputError`
naming the file, the line and the column at fault, and what was expected.
"""

from __future__ import annotations

import glob
import json
import math
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from recsys_audit.data import INTERACTION_COLUMNS, SPLITS, Interactions, PredictionRun, Predictions
from recsys_audit.errors import AuditInputError

__all__ = [
    "interactions_from_frame",
    "load_interactions",
    "load_predictions",
    "load_reported",
    "load_runs",
    "load_split_files",
    "write_interactions",
    "write_reported",
    "write_run",
]

PathLike = str | os.PathLike[str]

_BASE_COLUMNS = ("user_id", "item_id", "timestamp")
# Unix seconds above this are after the year 5000: almost certainly milliseconds.
_MAX_UNIX_SECONDS = 10**11
_MAX_LINES_IN_MESSAGE = 3
_METRIC_KEY = re.compile(r"^(HR|NDCG|MRR)@([1-9][0-9]*)$", re.IGNORECASE)


# --------------------------------------------------------------------------------------
# Interactions
# --------------------------------------------------------------------------------------


def _lines(mask: npt.ArrayLike) -> str:
    """Format the CSV line numbers (header is line 1) of the first offending rows."""
    positions = np.flatnonzero(np.asarray(mask))
    shown = ", ".join(str(p + 2) for p in positions[:_MAX_LINES_IN_MESSAGE])
    more = len(positions) - _MAX_LINES_IN_MESSAGE
    suffix = f" and {more} more" if more > 0 else ""
    word = "line" if len(positions) == 1 else "lines"
    return f"{word} {shown}{suffix}"


def _parse_timestamps(values: pd.Series, source: str) -> npt.NDArray[np.int64]:
    """Parse unix seconds or ISO 8601 strings into int64 unix seconds."""
    numeric = pd.to_numeric(values, errors="coerce")
    is_numeric = numeric.notna().to_numpy()

    if is_numeric.all():
        array = numeric.to_numpy(dtype=np.float64)
        if not np.isfinite(array).all():
            raise AuditInputError(
                f"expected finite unix seconds ({_lines(~np.isfinite(array))})",
                source=source,
                column="timestamp",
            )
        if (np.abs(array) >= _MAX_UNIX_SECONDS).any():
            raise AuditInputError(
                "values look like milliseconds; expected unix seconds "
                f"({_lines(np.abs(array) >= _MAX_UNIX_SECONDS)})",
                source=source,
                column="timestamp",
            )
        return np.asarray(np.floor(array), dtype=np.int64)

    if is_numeric.any():
        first = values.iloc[int(np.flatnonzero(~is_numeric)[0])]
        raise AuditInputError(
            "mix of unix timestamps and non-numeric values; expected unix seconds like the "
            f"other rows, got {first!r} ({_lines(~is_numeric)})",
            source=source,
            column="timestamp",
        )

    parsed = pd.to_datetime(values, format="ISO8601", utc=True, errors="coerce")
    bad = parsed.isna().to_numpy()
    if bad.any():
        first = values.iloc[int(np.flatnonzero(bad)[0])]
        raise AuditInputError(
            f"expected unix seconds or ISO 8601, got {first!r} ({_lines(bad)})",
            source=source,
            column="timestamp",
        )
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    seconds = (parsed - epoch) // pd.Timedelta(seconds=1)
    return np.asarray(seconds, dtype=np.int64)


def interactions_from_frame(
    df: pd.DataFrame,
    *,
    source: str = "<DataFrame>",
    split: str | None = None,
) -> Interactions:
    """Validate and normalise a raw interactions DataFrame.

    Args:
        df: Must contain ``user_id``, ``item_id``, ``timestamp`` and, unless ``split`` is
            given, ``split``. Extra columns are dropped. Timestamps may be unix seconds or
            ISO 8601 strings (naive times are taken as UTC).
        source: Name used in error messages.
        split: Assign this split to every row (used when splits come in separate files).
            If the frame also has a ``split`` column, it must agree.

    Raises:
        AuditInputError: if a column is missing, empty, or has an unexpected value.
    """
    if split is not None and split not in SPLITS:
        raise ValueError(f"split must be one of {list(SPLITS)}, got {split!r}")

    df = df.rename(columns=lambda c: str(c).strip())
    required = _BASE_COLUMNS if split is not None else INTERACTION_COLUMNS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise AuditInputError(
            f"missing required column(s) {missing}; found {list(df.columns)}", source=source
        )
    if df.empty:
        raise AuditInputError("expected at least one interaction, got none", source=source)

    out = pd.DataFrame(index=pd.RangeIndex(len(df)))
    for column in ("user_id", "item_id"):
        values = df[column].astype(str).str.strip().to_numpy()
        empty = (values == "") | df[column].isna().to_numpy()
        if empty.any():
            raise AuditInputError(
                f"expected a non-empty id ({_lines(empty)})", source=source, column=column
            )
        out[column] = values

    raw_ts = df["timestamp"]
    empty_ts = raw_ts.isna().to_numpy() | (raw_ts.astype(str).str.strip() == "").to_numpy()
    if empty_ts.any():
        raise AuditInputError(
            f"expected a timestamp ({_lines(empty_ts)})", source=source, column="timestamp"
        )
    if pd.api.types.is_numeric_dtype(raw_ts):
        ts_values = raw_ts.reset_index(drop=True)
    else:
        ts_values = raw_ts.astype(str).str.strip().reset_index(drop=True)
    out["timestamp"] = _parse_timestamps(ts_values, source)

    if "split" in df.columns:
        splits = df["split"].astype(str).str.strip().str.lower().to_numpy()
        if split is not None:
            conflict = splits != split
            if conflict.any():
                raise AuditInputError(
                    f"file was given as the {split!r} split but its split column disagrees "
                    f"({_lines(conflict)})",
                    source=source,
                    column="split",
                )
        invalid = ~np.isin(splits, SPLITS)
        if invalid.any():
            first = df["split"].iloc[int(np.flatnonzero(invalid)[0])]
            raise AuditInputError(
                f"expected one of {list(SPLITS)}, got {first!r} ({_lines(invalid)})",
                source=source,
                column="split",
            )
        out["split"] = splits
    else:
        out["split"] = split

    return Interactions(out, source=source)


def _read_csv(path: PathLike) -> pd.DataFrame:
    source = os.fspath(path)
    if not os.path.isfile(source):
        raise AuditInputError("file not found", source=source)
    try:
        # Read everything as text so ids like "007" or "NA" survive unchanged.
        return pd.read_csv(source, dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError as exc:
        raise AuditInputError("file is empty; expected a CSV with a header", source=source) from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise AuditInputError(f"could not parse CSV ({exc})", source=source) from exc


def _require_train_and_test(interactions: Interactions) -> Interactions:
    present = set(interactions.df["split"].unique())
    for name in ("train", "test"):
        if name not in present:
            raise AuditInputError(
                f"expected at least one {name!r} row, got none",
                source=interactions.source,
                column="split",
            )
    return interactions


def load_interactions(path: PathLike) -> Interactions:
    """Load ``interactions.csv`` with columns ``user_id, item_id, timestamp, split``.

    Raises:
        AuditInputError: if the file is missing or malformed, or has no train or test rows.
    """
    source = os.fspath(path)
    return _require_train_and_test(interactions_from_frame(_read_csv(path), source=source))


def load_split_files(
    train: PathLike,
    test: PathLike,
    valid: PathLike | None = None,
) -> Interactions:
    """Load separate train / test (and optional valid) CSVs with ``user_id, item_id, timestamp``.

    The ``split`` column is added from the file each row came from.
    """
    files: list[tuple[str, PathLike]] = [("train", train)]
    if valid is not None:
        files.append(("valid", valid))
    files.append(("test", test))

    frames = [
        interactions_from_frame(_read_csv(path), source=os.fspath(path), split=name).df
        for name, path in files
    ]
    combined = pd.concat(frames, ignore_index=True)
    source = ", ".join(os.fspath(path) for _, path in files)
    return _require_train_and_test(Interactions(combined, source=source))


def write_interactions(interactions: Interactions, path: PathLike) -> Path:
    """Write interactions as a single CSV in the canonical format."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    interactions.df.to_csv(out, index=False)
    return out


# --------------------------------------------------------------------------------------
# Predictions (JSONL)
# --------------------------------------------------------------------------------------


def _as_id(value: Any) -> str | None:
    """Return the id as a string, or None if it is not a str/int (bools are rejected)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    if isinstance(value, int):
        return str(value)
    return None


def _id_list(value: Any, *, field_name: str, source: str, line: int) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise AuditInputError(
            f"expected a list of item ids, got {type(value).__name__}",
            source=source,
            line=line,
            column=field_name,
        )
    ids: list[str] = []
    for position, raw in enumerate(value):
        item = _as_id(raw)
        if item is None:
            raise AuditInputError(
                f"expected item ids to be strings or integers, got {raw!r} at position {position}",
                source=source,
                line=line,
                column=field_name,
            )
        ids.append(item)
    if len(set(ids)) != len(ids):
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        raise AuditInputError(
            f"expected unique item ids, got duplicates {duplicates[:_MAX_LINES_IN_MESSAGE]}",
            source=source,
            line=line,
            column=field_name,
        )
    return tuple(ids)


def _load_run(path: Path) -> PredictionRun:
    source = os.fspath(path)
    ranked: dict[str, tuple[str, ...]] = {}
    candidates: dict[str, tuple[str, ...]] = {}
    first_line_without_candidates: int | None = None
    first_line_with_candidates: int | None = None

    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise AuditInputError("expected a UTF-8 encoded JSONL file", source=source) from exc

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            record = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise AuditInputError(f"invalid JSON ({exc.msg})", source=source, line=line_no) from exc
        if not isinstance(record, dict):
            raise AuditInputError(
                f"expected a JSON object, got {type(record).__name__}", source=source, line=line_no
            )

        for key in ("user_id", "ranked_items"):
            if key not in record:
                raise AuditInputError(
                    "missing required field", source=source, line=line_no, column=key
                )
        user = _as_id(record["user_id"])
        if user is None:
            raise AuditInputError(
                f"expected a non-empty string or integer, got {record['user_id']!r}",
                source=source,
                line=line_no,
                column="user_id",
            )
        if user in ranked:
            raise AuditInputError(
                f"duplicate predictions for user {user!r}; expected one line per user",
                source=source,
                line=line_no,
                column="user_id",
            )
        items = _id_list(
            record["ranked_items"], field_name="ranked_items", source=source, line=line_no
        )
        ranked[user] = items

        if "candidates" in record and record["candidates"] is not None:
            first_line_with_candidates = first_line_with_candidates or line_no
            pool = _id_list(
                record["candidates"], field_name="candidates", source=source, line=line_no
            )
            pool_set = set(pool)
            outside = [i for i in items if i not in pool_set]
            if outside:
                raise AuditInputError(
                    "expected every ranked item to be in the candidate set, got "
                    f"{outside[:_MAX_LINES_IN_MESSAGE]} outside it",
                    source=source,
                    line=line_no,
                    column="ranked_items",
                )
            candidates[user] = pool
        else:
            first_line_without_candidates = first_line_without_candidates or line_no

        if first_line_with_candidates and first_line_without_candidates:
            raise AuditInputError(
                "expected 'candidates' on every line or on none; line "
                f"{first_line_with_candidates} has it but line "
                f"{first_line_without_candidates} does not",
                source=source,
                column="candidates",
            )

    if not ranked:
        raise AuditInputError("expected at least one prediction line, got none", source=source)
    return PredictionRun(
        name=path.stem, ranked_items=ranked, candidates=candidates if candidates else None
    )


def _expand(pattern: PathLike) -> list[Path]:
    text = os.fspath(pattern)
    if glob.has_magic(text):
        matches = sorted(glob.glob(text))
        if not matches:
            raise AuditInputError("no files match this pattern", source=text)
        return [Path(m) for m in matches]
    if not os.path.isfile(text):
        raise AuditInputError("file not found", source=text)
    return [Path(text)]


def load_runs(pattern: PathLike) -> tuple[PredictionRun, ...]:
    """Load one prediction run per JSONL file matching ``pattern`` (a path or a glob).

    Files are loaded in sorted order; each run is named after its file stem.
    """
    return tuple(_load_run(path) for path in _expand(pattern))


def load_predictions(
    predictions: PathLike,
    *,
    baseline: PathLike | None = None,
    full: PathLike | None = None,
    reported: PathLike | None = None,
) -> Predictions:
    """Load model runs plus optional baseline runs, full-ranking runs and reported numbers."""
    return Predictions(
        runs=load_runs(predictions),
        baseline_runs=load_runs(baseline) if baseline is not None else (),
        full_runs=load_runs(full) if full is not None else (),
        reported=load_reported(reported) if reported is not None else None,
    )


def write_run(run: PredictionRun, path: PathLike) -> Path:
    """Write a prediction run as JSONL, one line per user (sorted by user id)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for user in run.users:
            record: dict[str, Any] = {"user_id": user, "ranked_items": list(run.ranked_items[user])}
            if run.candidates is not None:
                record["candidates"] = list(run.candidates[user])
            handle.write(json.dumps(record) + "\n")
    return out


# --------------------------------------------------------------------------------------
# Reported numbers
# --------------------------------------------------------------------------------------


def _normalise_metric_key(key: str, source: str) -> str:
    match = _METRIC_KEY.match(key.strip())
    if match is None:
        raise AuditInputError(
            f"expected a metric name like 'NDCG@10', 'HR@20' or 'MRR@10', got {key!r}",
            source=source,
        )
    return f"{match.group(1).upper()}@{int(match.group(2))}"


def load_reported(path: PathLike) -> dict[str, float]:
    """Load reported metric values, e.g. ``{"NDCG@10": 0.412, "HR@10": 0.655}``.

    Metric names are normalised to upper case (``ndcg@10`` -> ``NDCG@10``).
    """
    source = os.fspath(path)
    if not os.path.isfile(source):
        raise AuditInputError("file not found", source=source)
    try:
        data = json.loads(Path(source).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AuditInputError(f"invalid JSON ({exc.msg})", source=source, line=exc.lineno) from exc
    if not isinstance(data, dict) or not data:
        raise AuditInputError(
            'expected a non-empty JSON object like {"NDCG@10": 0.412}', source=source
        )
    return _validate_reported(data, source)


def _validate_reported(data: Mapping[str, Any], source: str) -> dict[str, float]:
    reported: dict[str, float] = {}
    for raw_key, value in data.items():
        key = _normalise_metric_key(str(raw_key), source)
        if key in reported:
            raise AuditInputError(f"metric {key!r} is given more than once", source=source)
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise AuditInputError(
                f"expected a number for {raw_key!r}, got {value!r}", source=source
            )
        number = float(value)
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise AuditInputError(
                f"expected {raw_key!r} to be between 0 and 1, got {value!r}", source=source
            )
        reported[key] = number
    return reported


def write_reported(reported: Mapping[str, float], path: PathLike) -> Path:
    """Write reported metric values as a JSON object."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(reported), indent=2) + "\n", encoding="utf-8")
    return out
