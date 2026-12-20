"""PI-CAI marksheet schema and leakage guard (CLAUDE.md hard rule 4).

The marksheet (``picai_labels/clinical_information/marksheet.csv``) mixes model inputs with
columns that encode or leak the label. This module is the only place that reads it. Feature
code receives frames produced by :func:`feature_frame`, which can never contain a leakage
column.

Columns (verified against picai_labels commit pinned in ``data_manifests``):
``patient_id, study_id, mri_date, patient_age, psa, psad, prostate_volume, histopath_type,
lesion_PIRADS, lesion_GS, lesion_ISUP, case_ISUP, case_csPCa, center``.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Iterable
from enum import StrEnum
from pathlib import Path

import pandas as pd

from prostatedx.utils.test_lock import TestSetLockedError, locked_study_keys

EXPECTED_COLUMNS: tuple[str, ...] = (
    "patient_id",
    "study_id",
    "mri_date",
    "patient_age",
    "psa",
    "psad",
    "prostate_volume",
    "histopath_type",
    "lesion_PIRADS",
    "lesion_GS",
    "lesion_ISUP",
    "case_ISUP",
    "case_csPCa",
    "center",
)

ID_COLUMNS: tuple[str, ...] = ("patient_id", "study_id")
LABEL_COLUMN = "case_csPCa"

#: Never reach feature code. ``histopath_type`` is missing for unbiopsied negatives, so its
#: missingness encodes the label; lesion/case grades ARE the label; ``mri_date`` and
#: ``center`` enable shortcut learning. ``lesion_PIRADS`` is stratification-only (rule 5).
LEAKAGE_COLUMNS: frozenset[str] = frozenset(
    {
        "histopath_type",
        "lesion_PIRADS",
        "lesion_GS",
        "lesion_ISUP",
        "case_ISUP",
        "case_csPCa",
        "mri_date",
        "center",
    }
)

#: Report-derived quantities: allowed ONLY in the report-based ablation and the
#: clinical-only comparator, never in the primary model (which derives them from images).
REPORT_COLUMNS: frozenset[str] = frozenset({"psad", "prostate_volume"})

PRIMARY_FEATURES: tuple[str, ...] = ("patient_age", "psa")


class FeatureSet(StrEnum):
    """Which clinical feature set a consumer is allowed to see."""

    PRIMARY = "primary"  # age, PSA (model derives volume + PSAD itself)
    REPORT_ABLATION = "report_ablation"  # + report PSAD and volume
    CLINICAL_COMPARATOR = "clinical_comparator"  # same columns as the ablation


class LeakageError(ValueError):
    """Raised when a forbidden column would reach feature code."""


def study_key(patient_id: object, study_id: object) -> str:
    """Canonical study key used across PI-CAI files: ``{patient_id}_{study_id}``."""
    return f"{patient_id}_{study_id}"


def load_marksheet(path: Path) -> pd.DataFrame:
    """Read the raw marksheet and validate its schema. Index is the study key.

    The raw frame still contains leakage columns: pass it only to :func:`feature_frame`,
    :func:`labels`, or stratification code, never to a model.
    """
    df = pd.read_csv(path, dtype={"patient_id": str, "study_id": str})
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"marksheet is missing columns: {sorted(missing)}")
    extra = set(df.columns) - set(EXPECTED_COLUMNS)
    if extra:
        raise ValueError(f"marksheet has unexpected columns (update the schema): {sorted(extra)}")
    df.index = pd.Index(
        [study_key(p, s) for p, s in zip(df.patient_id, df.study_id, strict=True)],
        name="study_key",
    )
    if df.index.has_duplicates:
        raise ValueError("duplicate study keys in marksheet")
    if not set(df[LABEL_COLUMN].unique()) <= {"YES", "NO"}:
        raise ValueError("case_csPCa must be YES/NO")
    return df


def allowed_columns(feature_set: FeatureSet) -> tuple[str, ...]:
    """Return the marksheet columns a consumer of ``feature_set`` may see."""
    if feature_set is FeatureSet.PRIMARY:
        return PRIMARY_FEATURES
    return (*PRIMARY_FEATURES, "psad", "prostate_volume")


def feature_frame(marksheet: pd.DataFrame, feature_set: FeatureSet) -> pd.DataFrame:
    """Return ONLY the allowed clinical input columns (units: age years, PSA ng/mL,
    PSAD ng/mL^2, volume mL). Missing values stay NaN; missingness flags are added downstream.
    """
    cols = allowed_columns(feature_set)
    out = marksheet.loc[:, list(cols)].copy()
    assert_no_leakage(out.columns, feature_set)
    return out


def assert_no_leakage(
    columns: pd.Index | list[str] | tuple[str, ...], feature_set: FeatureSet
) -> None:
    """Raise :class:`LeakageError` if forbidden columns are present for ``feature_set``."""
    cols = set(columns)
    bad = cols & LEAKAGE_COLUMNS
    if feature_set is FeatureSet.PRIMARY:
        bad |= cols & REPORT_COLUMNS
    if bad:
        raise LeakageError(f"forbidden columns for {feature_set.value}: {sorted(bad)}")


def labels(marksheet: pd.DataFrame) -> pd.Series:
    """Binary case label (1 = csPCa, ISUP >= 2) indexed by study key."""
    return (marksheet[LABEL_COLUMN] == "YES").astype("int8").rename("y")


def report_volumes(path: Path, keys: Iterable[str]) -> dict[str, float]:
    """Report prostate volume (mL) for ``keys``, read for QC only (ADR-0013).

    Uses exactly three columns (the two IDs and ``prostate_volume``) of the wanted rows; no
    label or other leakage column is kept, and fold-4 keys are refused even after the unlock. The value is a QC cross-check of the
    whole-gland mask's volume;
    it must never become a model input outside the report ablation (hard rule 4). Studies with
    no reported volume are left out.
    """
    wanted = set(keys)
    n_locked = len(wanted & locked_study_keys())
    if n_locked:  # unconditional: QC never reads locked studies, even after the unlock
        raise TestSetLockedError(f"{n_locked} requested studies are in the locked fold 4")
    out: dict[str, float] = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key = study_key(row["patient_id"].strip(), row["study_id"].strip())
            if key not in wanted:
                continue  # other rows (fold 4 among them) are dropped as they are read
            try:
                vol = float(row.get("prostate_volume") or "nan")
            except ValueError:
                continue
            if math.isfinite(vol) and vol > 0:
                out[key] = vol
    return out
