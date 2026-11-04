from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest

from recsys_audit.data import PredictionRun
from recsys_audit.errors import AuditInputError
from recsys_audit.io import (
    interactions_from_frame,
    load_interactions,
    load_predictions,
    load_reported,
    load_runs,
    load_split_files,
    write_interactions,
    write_reported,
    write_run,
)
from recsys_audit.synthetic import make_dataset

WriteFile = Callable[[str, str], Path]

CSV = """user_id,item_id,timestamp,split
u1,i1,100,train
u1,i2,200,train
u1,i3,300,test
2,007,150,train
2,NA,400,test
"""

# --------------------------------------------------------------------------------------
# Interactions
# --------------------------------------------------------------------------------------


def test_load_interactions(write_file: WriteFile) -> None:
    inter = load_interactions(write_file("interactions.csv", CSV))
    df = inter.df
    assert list(df.columns) == ["user_id", "item_id", "timestamp", "split"]
    assert df["timestamp"].dtype == "int64"
    # ids are kept verbatim as strings: no int parsing, no NA conversion
    assert list(df["user_id"]) == ["u1", "u1", "u1", "2", "2"]
    assert list(df["item_id"])[-2:] == ["007", "NA"]
    assert inter.test_users == ["2", "u1"]
    assert inter.source.endswith("interactions.csv")


def test_iso_timestamps_are_converted_to_unix_seconds(write_file: WriteFile) -> None:
    path = write_file(
        "iso.csv",
        "user_id,item_id,timestamp,split\n"
        "u1,i1,1970-01-01T00:01:40Z,train\n"  # 100 s
        "u1,i2,1970-01-01 00:03:20,test\n"  # naive -> UTC, 200 s
        "u2,i1,1970-01-01T01:00:00+01:00,train\n"  # 0 s
        "u2,i2,1970-01-01T00:05:00.9Z,test\n",  # fractional seconds floored, 300 s
    )
    assert list(load_interactions(path).df["timestamp"]) == [100, 200, 0, 300]


def test_extra_columns_dropped_and_whitespace_stripped(write_file: WriteFile) -> None:
    path = write_file(
        "x.csv",
        " user_id , item_id ,timestamp,split,rating\n u1 , i1 ,100, Train ,5\nu1,i2,200,TEST,4\n",
    )
    df = load_interactions(path).df
    assert list(df.columns) == ["user_id", "item_id", "timestamp", "split"]
    assert list(df["user_id"]) == ["u1", "u1"]
    assert list(df["split"]) == ["train", "test"]


def test_missing_column_error_names_file_and_column(write_file: WriteFile) -> None:
    path = write_file("bad.csv", "user_id,item_id,split\nu1,i1,train\n")
    with pytest.raises(AuditInputError) as info:
        load_interactions(path)
    message = str(info.value)
    assert "bad.csv" in message
    assert "'timestamp'" in message


@pytest.mark.parametrize(
    ("row", "column", "fragment"),
    [
        ("u1,,100,train", "item_id", "line 3"),
        (",i1,100,train", "user_id", "line 3"),
        ("u1,i1,,train", "timestamp", "expected a timestamp"),
        ("u1,i1,yesterday,train", "timestamp", "'yesterday'"),
        ("u1,i1,100,holdout", "split", "'holdout'"),
    ],
)
def test_bad_values_are_reported_with_line_and_column(
    write_file: WriteFile, row: str, column: str, fragment: str
) -> None:
    path = write_file("bad.csv", f"user_id,item_id,timestamp,split\nu1,i0,50,train\n{row}\n")
    with pytest.raises(AuditInputError) as info:
        load_interactions(path)
    assert info.value.column == column
    assert fragment in str(info.value)


def test_millisecond_timestamps_are_rejected(write_file: WriteFile) -> None:
    path = write_file("ms.csv", "user_id,item_id,timestamp,split\nu1,i1,1600000000000,train\n")
    with pytest.raises(AuditInputError, match="milliseconds"):
        load_interactions(path)


def test_mixed_timestamp_formats_are_rejected(write_file: WriteFile) -> None:
    path = write_file(
        "mixed.csv",
        "user_id,item_id,timestamp,split\nu1,i1,100,train\nu1,i2,2020-01-01,test\n",
    )
    with pytest.raises(AuditInputError, match="mix of unix timestamps"):
        load_interactions(path)


def test_many_bad_lines_are_summarised(write_file: WriteFile) -> None:
    rows = "".join(f"u1,i{i},100,bogus\n" for i in range(5))
    path = write_file("many.csv", "user_id,item_id,timestamp,split\n" + rows)
    with pytest.raises(AuditInputError, match=r"lines 2, 3, 4 and 2 more"):
        load_interactions(path)


def test_missing_test_split_is_rejected(write_file: WriteFile) -> None:
    path = write_file("notest.csv", "user_id,item_id,timestamp,split\nu1,i1,100,train\n")
    with pytest.raises(AuditInputError, match="'test' row"):
        load_interactions(path)


@pytest.mark.parametrize(
    ("content", "fragment"),
    [("", "file is empty"), ("user_id,item_id,timestamp,split\n", "at least one interaction")],
)
def test_empty_files_are_rejected(write_file: WriteFile, content: str, fragment: str) -> None:
    with pytest.raises(AuditInputError, match=fragment):
        load_interactions(write_file("empty.csv", content))


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(AuditInputError, match="file not found"):
        load_interactions(tmp_path / "nope.csv")


def test_load_split_files(write_file: WriteFile) -> None:
    header = "user_id,item_id,timestamp\n"
    inter = load_split_files(
        train=write_file("train.csv", header + "u1,i1,100\nu1,i2,200\n"),
        valid=write_file("valid.csv", header + "u1,i3,300\n"),
        test=write_file("test.csv", header + "u1,i4,400\n"),
    )
    assert list(inter.df["split"]) == ["train", "train", "valid", "test"]
    assert list(inter.df["timestamp"]) == [100, 200, 300, 400]


def test_load_split_files_without_valid(write_file: WriteFile) -> None:
    header = "user_id,item_id,timestamp\n"
    inter = load_split_files(
        train=write_file("train.csv", header + "u1,i1,100\n"),
        test=write_file("test.csv", header + "u1,i4,400\n"),
    )
    assert inter.valid.empty


def test_split_file_with_conflicting_split_column(write_file: WriteFile) -> None:
    header = "user_id,item_id,timestamp,split\n"
    with pytest.raises(AuditInputError, match="split column disagrees"):
        load_split_files(
            train=write_file("train.csv", header + "u1,i1,100,test\n"),
            test=write_file("test.csv", header + "u1,i4,400,test\n"),
        )


def test_interactions_from_frame_accepts_numeric_and_datetime_columns() -> None:
    numeric = pd.DataFrame(
        {
            "user_id": [1, 1],
            "item_id": [10, 11],
            "timestamp": [5.0, 6.0],
            "split": ["train", "test"],
        }
    )
    df = interactions_from_frame(numeric).df
    assert list(df["user_id"]) == ["1", "1"]
    assert list(df["timestamp"]) == [5, 6]

    dates = numeric.assign(timestamp=pd.to_datetime(["1970-01-01 00:00:05", "1970-01-01 00:00:06"]))
    assert list(interactions_from_frame(dates).df["timestamp"]) == [5, 6]


def test_interactions_round_trip(tmp_path: Path) -> None:
    original = make_dataset(50, 60, seed=1).interactions
    loaded = load_interactions(write_interactions(original, tmp_path / "out" / "inter.csv"))
    pd.testing.assert_frame_equal(loaded.df, original.df)


# --------------------------------------------------------------------------------------
# Predictions
# --------------------------------------------------------------------------------------


def test_load_runs_from_glob(write_file: WriteFile, tmp_path: Path) -> None:
    write_file("runs/seed_2.jsonl", '{"user_id": "u1", "ranked_items": ["b", "a"]}\n')
    write_file(
        "runs/seed_1.jsonl",
        '{"user_id": "u1", "ranked_items": ["a", "b"]}\n\n{"user_id": 2, "ranked_items": [7]}\n',
    )
    runs = load_runs(str(tmp_path / "runs" / "seed_*.jsonl"))
    assert [r.name for r in runs] == ["seed_1", "seed_2"]
    assert runs[0].ranked_items == {"u1": ("a", "b"), "2": ("7",)}
    assert not runs[0].is_sampled


def test_load_sampled_run(write_file: WriteFile) -> None:
    path = write_file(
        "run.jsonl",
        '{"user_id": "u1", "ranked_items": ["i9", "i3"], "candidates": ["i3", "i9", "i1"]}\n',
    )
    (run,) = load_runs(path)
    assert run.is_sampled
    assert run.candidates == {"u1": ("i3", "i9", "i1")}


@pytest.mark.parametrize(
    ("lines", "fragment"),
    [
        (['{"user_id": "u1", "ranked_items": ["a"'], "line 1: invalid JSON"),
        (['["u1", ["a"]]'], "expected a JSON object"),
        (['{"ranked_items": ["a"]}'], "column 'user_id': missing required field"),
        (['{"user_id": "u1"}'], "column 'ranked_items': missing required field"),
        (['{"user_id": true, "ranked_items": ["a"]}'], "column 'user_id'"),
        (['{"user_id": "u1", "ranked_items": "a"}'], "expected a list"),
        (['{"user_id": "u1", "ranked_items": ["a", 1.5]}'], "position 1"),
        (['{"user_id": "u1", "ranked_items": ["a", "b", "a"]}'], "duplicates ['a']"),
        (
            [
                '{"user_id": "u1", "ranked_items": ["a"]}',
                '{"user_id": "u1", "ranked_items": ["b"]}',
            ],
            "line 2, column 'user_id': duplicate predictions",
        ),
        (
            ['{"user_id": "u1", "ranked_items": ["a", "z"], "candidates": ["a", "b"]}'],
            "['z'] outside",
        ),
        (
            [
                '{"user_id": "u1", "ranked_items": ["a"], "candidates": ["a", "b"]}',
                '{"user_id": "u2", "ranked_items": ["a"]}',
            ],
            "on every line or on none",
        ),
        ([""], "at least one prediction line"),
    ],
)
def test_bad_prediction_files(write_file: WriteFile, lines: list[str], fragment: str) -> None:
    path = write_file("run.jsonl", "\n".join(lines) + "\n")
    with pytest.raises(AuditInputError) as info:
        load_runs(path)
    assert fragment in str(info.value)
    assert "run.jsonl" in str(info.value)


def test_glob_without_matches(tmp_path: Path) -> None:
    with pytest.raises(AuditInputError, match="no files match"):
        load_runs(str(tmp_path / "*.jsonl"))


def test_missing_prediction_file(tmp_path: Path) -> None:
    with pytest.raises(AuditInputError, match="file not found"):
        load_runs(tmp_path / "run.jsonl")


def test_run_round_trip(tmp_path: Path) -> None:
    run = PredictionRun(
        "r", {"u2": ("a", "b"), "u1": ("c",)}, candidates={"u2": ("b", "a"), "u1": ("c", "d")}
    )
    (loaded,) = load_runs(write_run(run, tmp_path / "r.jsonl"))
    assert loaded.name == "r"
    assert loaded.ranked_items == run.ranked_items
    assert loaded.candidates == run.candidates


def test_load_predictions_bundle(write_file: WriteFile) -> None:
    model = write_file("model.jsonl", '{"user_id": "u1", "ranked_items": ["a"]}\n')
    base = write_file("base.jsonl", '{"user_id": "u1", "ranked_items": ["b"]}\n')
    reported = write_file("reported.json", '{"ndcg@10": 0.4}')
    preds = load_predictions(model, baseline=base, reported=reported)
    assert [r.name for r in preds.runs] == ["model"]
    assert [r.name for r in preds.baseline_runs] == ["base"]
    assert preds.reported == {"NDCG@10": 0.4}

    alone = load_predictions(model)
    assert alone.baseline_runs == ()
    assert alone.reported is None


# --------------------------------------------------------------------------------------
# Reported numbers
# --------------------------------------------------------------------------------------


def test_load_reported_normalises_keys(write_file: WriteFile) -> None:
    path = write_file("r.json", '{"ndcg@10": 0.412, "HR@10": 0.655, "Mrr@20": 1}')
    assert load_reported(path) == {"NDCG@10": 0.412, "HR@10": 0.655, "MRR@20": 1.0}


@pytest.mark.parametrize(
    ("content", "fragment"),
    [
        ("{not json", "invalid JSON"),
        ("[0.4]", "non-empty JSON object"),
        ("{}", "non-empty JSON object"),
        ('{"Recall@10": 0.4}', "'Recall@10'"),
        ('{"NDCG@0": 0.4}', "'NDCG@0'"),
        ('{"NDCG@10": "0.4"}', "expected a number"),
        ('{"NDCG@10": true}', "expected a number"),
        ('{"NDCG@10": 41.2}', "between 0 and 1"),
        ('{"NDCG@10": 0.4, "ndcg@10": 0.5}', "more than once"),
    ],
)
def test_bad_reported_files(write_file: WriteFile, content: str, fragment: str) -> None:
    with pytest.raises(AuditInputError, match=r"r\.json") as info:
        load_reported(write_file("r.json", content))
    assert fragment in str(info.value)


def test_missing_reported_file(tmp_path: Path) -> None:
    with pytest.raises(AuditInputError, match="file not found"):
        load_reported(tmp_path / "r.json")


def test_reported_round_trip(tmp_path: Path) -> None:
    reported = {"NDCG@10": 0.25, "HR@10": 0.5}
    assert load_reported(write_reported(reported, tmp_path / "r.json")) == reported
