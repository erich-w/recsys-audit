"""Audit two splits of MovieLens-1M: a leaky leave-last-one-out split and a global cutoff.

Leave-last-one-out (each user's last rating is the test item) is the most common protocol for
sequential recommenders, but MovieLens users were active at very different times, so most
test items are older than other users' training data: the model trains on the future
(Ji et al., TOIS 2023). A global timestamp cutoff avoids this, at the cost of cold users.

This example audits the splits themselves (checks C1 and C3); no model is trained. Add your
model's predictions with ``recsys-audit run --predictions ...`` to run the other checks.

Usage:
    uv run python examples/movielens_1m.py [--data-dir DIR] [--out-dir DIR]

The dataset (about 6 MB) is downloaded from GroupLens on first use. Please read its licence
and citation terms: https://grouplens.org/datasets/movielens/1m/
"""

from __future__ import annotations

import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from rich.console import Console

from recsys_audit import AuditConfig, Interactions, audit, interactions_from_frame
from recsys_audit.report import render_terminal, to_markdown

URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
RATINGS = "ml-1m/ratings.dat"


def download(data_dir: Path) -> Path:
    """Download and extract ``ratings.dat`` into ``data_dir`` (once)."""
    target = data_dir / RATINGS
    if target.exists():
        return target
    data_dir.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(URL, headers={"User-Agent": "recsys-audit-example"})
    with urllib.request.urlopen(request, timeout=60) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    archive.extract(RATINGS, data_dir)
    return target


def load_ratings(path: Path) -> pd.DataFrame:
    """Read ``UserID::MovieID::Rating::Timestamp`` lines into user_id, item_id, timestamp."""
    df = pd.read_csv(
        path,
        sep="::",
        engine="python",
        names=["user_id", "item_id", "rating", "timestamp"],
        dtype=str,
        encoding="latin-1",
    )
    return df[["user_id", "item_id", "timestamp"]].assign(
        timestamp=lambda d: d["timestamp"].astype(int)
    )


def leave_last_one_out(ratings: pd.DataFrame) -> Interactions:
    """Each user's last interaction is test, the one before is valid, the rest is train."""
    df = ratings.sort_values(["user_id", "timestamp", "item_id"], kind="stable")
    position_from_end = df.groupby("user_id").cumcount(ascending=False)
    split = pd.Series("train", index=df.index)
    split[position_from_end == 1] = "valid"
    split[position_from_end == 0] = "test"
    return interactions_from_frame(df.assign(split=split), source="ML-1M leave-last-one-out")


def global_cutoff(ratings: pd.DataFrame, valid_q: float = 0.8, test_q: float = 0.9) -> Interactions:
    """Split the global timeline at the ``valid_q`` and ``test_q`` timestamp quantiles."""
    t_valid, t_test = ratings["timestamp"].quantile([valid_q, test_q])
    split = pd.Series("train", index=ratings.index)
    split[ratings["timestamp"] >= t_valid] = "valid"
    split[ratings["timestamp"] >= t_test] = "test"
    return interactions_from_frame(ratings.assign(split=split), source="ML-1M global cutoff")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path.home() / ".cache" / "recsys-audit")
    parser.add_argument("--out-dir", type=Path, default=Path("movielens_audit"))
    args = parser.parse_args()

    console = Console()
    ratings = load_ratings(download(args.data_dir))
    console.print(f"Loaded {len(ratings):,} ratings from MovieLens-1M\n")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    config = AuditConfig()
    for name, interactions in (
        ("leave_last_one_out", leave_last_one_out(ratings)),
        ("global_cutoff", global_cutoff(ratings)),
    ):
        console.rule(interactions.source)
        report = audit(interactions, None, config)
        render_terminal(report, console)
        out = args.out_dir / f"{name}.md"
        out.write_text(to_markdown(report), encoding="utf-8")
        console.print(f"Markdown report: {out}\n")


if __name__ == "__main__":
    main()
