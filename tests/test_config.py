from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from recsys_audit.config import AuditConfig
from recsys_audit.errors import AuditInputError

WriteFile = Callable[[str, str], Path]


def test_defaults_follow_spec() -> None:
    config = AuditConfig()
    assert config.ks == (10, 20)
    assert (config.leak_warn, config.leak_fail) == (0.05, 0.5)
    assert config.min_candidates == 100
    assert config.min_history == 3
    assert config.metric_tol == 0.005
    assert (config.recent_window, config.baseline_margin) == (0.1, 0.05)
    assert config.alpha == 0.05
    assert config.max_k == 20


def test_ks_are_sorted_and_deduplicated() -> None:
    assert AuditConfig(ks=(20, 5, 20)).ks == (5, 20)


def test_primary_metric_is_normalised() -> None:
    assert AuditConfig(primary_metric="hr").primary_metric == "HR"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ks": ()},
        {"ks": (0, 10)},
        {"primary_metric": "Recall"},
        {"leak_warn": 1.5},
        {"leak_warn": 0.6, "leak_fail": 0.5},
        {"alpha": 0.0},
        {"recent_window": 0.0},
        {"min_candidates": 0},
    ],
)
def test_invalid_values_are_rejected(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        AuditConfig(**kwargs)  # type: ignore[arg-type]


def test_from_toml_top_level(write_file: WriteFile) -> None:
    path = write_file("audit.toml", "ks = [5, 10]\nleak_warn = 0.1\nmin_candidates = 50\n")
    config = AuditConfig.from_toml(path)
    assert config.ks == (5, 10)
    assert config.leak_warn == 0.1
    assert config.min_candidates == 50


def test_from_toml_tool_table(write_file: WriteFile) -> None:
    path = write_file(
        "pyproject.toml", '[project]\nname = "x"\n\n[tool.recsys-audit]\nalpha = 0.01\n'
    )
    assert AuditConfig.from_toml(path).alpha == 0.01


def test_from_toml_named_table(write_file: WriteFile) -> None:
    path = write_file("a.toml", "[recsys-audit]\nleak_fail = 1\n")  # int accepted for float
    assert AuditConfig.from_toml(path).leak_fail == 1.0


@pytest.mark.parametrize(
    ("content", "fragment"),
    [
        ("leak_warning = 0.1", "unknown setting"),
        ('leak_warn = "high"', "expected a number"),
        ("ks = [10, 2.5]", "list of integers"),
        ("min_history = 2.5", "expected an integer"),
        ("leak_warn = 2.0", "between 0 and 1"),
        ("not toml =", "invalid TOML"),
    ],
)
def test_bad_toml(write_file: WriteFile, content: str, fragment: str) -> None:
    with pytest.raises(AuditInputError, match=fragment) as info:
        AuditConfig.from_toml(write_file("bad.toml", content))
    assert "bad.toml" in str(info.value)


def test_missing_toml(tmp_path: Path) -> None:
    with pytest.raises(AuditInputError, match="file not found"):
        AuditConfig.from_toml(tmp_path / "nope.toml")


def test_with_overrides() -> None:
    config = AuditConfig().with_overrides(
        ["leak_warn=0.2", "ks=5,50", "min-candidates=10", "primary_metric=hr"]
    )
    assert config.leak_warn == 0.2
    assert config.ks == (5, 50)
    assert config.min_candidates == 10
    assert config.primary_metric == "HR"


@pytest.mark.parametrize(
    ("assignment", "fragment"),
    [
        ("leak_warn", "expected key=value"),
        ("nope=1", "unknown setting"),
        ("leak_warn=lots", "expected a float"),
        ("leak_warn=3", "between 0 and 1"),
    ],
)
def test_bad_overrides(assignment: str, fragment: str) -> None:
    with pytest.raises(AuditInputError, match=fragment):
        AuditConfig().with_overrides([assignment])


def test_to_dict_round_trips() -> None:
    config = AuditConfig(ks=(5,), leak_warn=0.2)
    assert AuditConfig.from_mapping(config.to_dict()) == config
