"""Leakage guard (CLAUDE.md hard rule 4)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from prostatedx.data.marksheet import (
    LEAKAGE_COLUMNS,
    REPORT_COLUMNS,
    FeatureSet,
    LeakageError,
    assert_no_leakage,
    feature_frame,
    labels,
    load_marksheet,
)


def test_load_indexes_by_study_key(synthetic_marksheet: Path) -> None:
    ms = load_marksheet(synthetic_marksheet)
    assert list(ms.index[:2]) == ["900_9000", "901_9001"]


@pytest.mark.parametrize("fs", list(FeatureSet))
def test_feature_frame_never_contains_leakage(synthetic_marksheet: Path, fs: FeatureSet) -> None:
    out = feature_frame(load_marksheet(synthetic_marksheet), fs)
    assert not set(out.columns) & LEAKAGE_COLUMNS


def test_primary_excludes_report_psad_and_volume(synthetic_marksheet: Path) -> None:
    out = feature_frame(load_marksheet(synthetic_marksheet), FeatureSet.PRIMARY)
    assert list(out.columns) == ["patient_age", "psa"]
    assert not set(out.columns) & REPORT_COLUMNS


def test_ablation_allows_report_columns(synthetic_marksheet: Path) -> None:
    out = feature_frame(load_marksheet(synthetic_marksheet), FeatureSet.REPORT_ABLATION)
    assert set(out.columns) >= REPORT_COLUMNS


@pytest.mark.parametrize("col", sorted(LEAKAGE_COLUMNS))
@pytest.mark.parametrize("fs", list(FeatureSet))
def test_assert_no_leakage_rejects_each_column(col: str, fs: FeatureSet) -> None:
    with pytest.raises(LeakageError):
        assert_no_leakage(["patient_age", col], fs)


def test_primary_rejects_report_columns() -> None:
    with pytest.raises(LeakageError):
        assert_no_leakage(["psa", "psad"], FeatureSet.PRIMARY)


def test_missing_values_stay_nan(synthetic_marksheet: Path) -> None:
    out = feature_frame(load_marksheet(synthetic_marksheet), FeatureSet.PRIMARY)
    assert out.loc["901_9001", "psa"] != out.loc["901_9001", "psa"]  # NaN


def test_labels_binary(synthetic_marksheet: Path) -> None:
    y = labels(load_marksheet(synthetic_marksheet))
    assert y.tolist() == [1, 0, 1, 0]


def test_schema_change_is_rejected(synthetic_marksheet: Path, tmp_path: Path) -> None:
    df = pd.read_csv(synthetic_marksheet)
    df["new_col"] = 1
    p = tmp_path / "m2.csv"
    df.to_csv(p, index=False)
    with pytest.raises(ValueError, match="unexpected columns"):
        load_marksheet(p)
