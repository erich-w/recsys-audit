"""In-memory containers for interactions and model predictions.

The containers hold already-validated, normalised data:

* user and item ids are strings (so ids from CSV and JSONL files always compare equal),
* timestamps are ``int64`` unix seconds,
* ``split`` is one of ``"train"``, ``"valid"``, ``"test"``.

Use :mod:`recsys_audit.io` to build them from files or raw DataFrames; the constructors only
check cheap structural invariants.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import pandas as pd

from recsys_audit.errors import AuditInputError

__all__ = [
    "INTERACTION_COLUMNS",
    "SPLITS",
    "Interactions",
    "PredictionRun",
    "Predictions",
]

SPLITS: tuple[str, ...] = ("train", "valid", "test")
INTERACTION_COLUMNS: tuple[str, ...] = ("user_id", "item_id", "timestamp", "split")


@dataclass(frozen=True, eq=False)
class Interactions:
    """User-item interactions with a train/valid/test split.

    Attributes:
        df: DataFrame with exactly the columns ``user_id`` (str), ``item_id`` (str),
            ``timestamp`` (int64 unix seconds) and ``split`` (``train``/``valid``/``test``).
        source: Where the data came from, used in messages.
    """

    df: pd.DataFrame
    source: str = "<DataFrame>"

    def __post_init__(self) -> None:
        columns = list(self.df.columns)
        if columns != list(INTERACTION_COLUMNS):
            raise AuditInputError(
                f"expected columns {list(INTERACTION_COLUMNS)}, got {columns}", source=self.source
            )
        if not pd.api.types.is_integer_dtype(self.df["timestamp"]):
            raise AuditInputError(
                f"expected int64 unix seconds, got dtype {self.df['timestamp'].dtype}",
                source=self.source,
                column="timestamp",
            )
        unknown = set(self.df["split"].unique()) - set(SPLITS)
        if unknown:
            raise AuditInputError(
                f"expected one of {list(SPLITS)}, got {sorted(map(str, unknown))}",
                source=self.source,
                column="split",
            )

    def _split(self, name: str) -> pd.DataFrame:
        return self.df.loc[self.df["split"] == name]

    @property
    def train(self) -> pd.DataFrame:
        """Training interactions."""
        return self._split("train")

    @property
    def valid(self) -> pd.DataFrame:
        """Validation interactions (may be empty)."""
        return self._split("valid")

    @property
    def test(self) -> pd.DataFrame:
        """Test interactions."""
        return self._split("test")

    @property
    def test_users(self) -> list[str]:
        """Sorted unique ids of users with at least one test interaction."""
        return sorted(self.test["user_id"].unique())

    def __len__(self) -> int:
        return len(self.df)

    def __repr__(self) -> str:
        counts = self.df["split"].value_counts()
        parts = ", ".join(f"{s}={int(counts.get(s, 0))}" for s in SPLITS)
        return f"Interactions(source={self.source!r}, {parts})"


@dataclass(frozen=True, eq=False)
class PredictionRun:
    """Top-N recommendations of one model run (one seed) for each test user.

    Attributes:
        name: Run name, usually the file stem (``"model_seed1"``).
        ranked_items: ``user_id -> ranked item ids``, best first.
        candidates: ``user_id -> candidate item ids`` if the model only ranked a sampled
            candidate set, else ``None`` (full ranking).
    """

    name: str
    ranked_items: Mapping[str, tuple[str, ...]]
    candidates: Mapping[str, tuple[str, ...]] | None = None

    @property
    def users(self) -> list[str]:
        """Sorted ids of the users this run has predictions for."""
        return sorted(self.ranked_items)

    @property
    def is_sampled(self) -> bool:
        """True if metrics from this run are computed over sampled candidate sets."""
        return self.candidates is not None

    def __len__(self) -> int:
        return len(self.ranked_items)

    def __repr__(self) -> str:
        kind = "sampled" if self.is_sampled else "full"
        return f"PredictionRun(name={self.name!r}, users={len(self)}, {kind})"


@dataclass(frozen=True)
class Predictions:
    """Everything prediction-side that the checks may use.

    Attributes:
        runs: Runs of the audited model, one per seed.
        baseline_runs: Runs of a comparison model (optional, used by the significance check).
        full_runs: Full-ranking runs of the audited model, given when ``runs`` use sampled
            candidates (optional, used by the sampled-metrics check).
        reported: Metric values claimed in a paper or log, e.g. ``{"NDCG@10": 0.41}``
            (optional, used by the recomputation check).
    """

    runs: tuple[PredictionRun, ...]
    baseline_runs: tuple[PredictionRun, ...] = ()
    full_runs: tuple[PredictionRun, ...] = ()
    reported: Mapping[str, float] | None = field(default=None)

    def __post_init__(self) -> None:
        if not self.runs:
            raise AuditInputError("expected at least one prediction run, got none")
