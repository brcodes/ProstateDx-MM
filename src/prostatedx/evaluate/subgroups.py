"""Subgroup analyses: AUROC and paired ΔAUROC per stratum, the PI-RADS 3 analysis, and
descriptive tables for outcome-defined strata.

Rules this module encodes:

- **PI-RADS is stratification only** (hard rule 5). The PI-RADS 3 analysis compares *our*
  models with each other inside the PI-RADS 3 stratum; it never scores PI-RADS as a
  competitor, and outputs carry ``stratification_only=True``.
- **Outcome-defined strata** (e.g. ``histopath_type``: only biopsied men can be positive) are
  reported descriptively only (counts and score distribution), never with AUROC.
- Strata with fewer than ``min_per_class`` positives or negatives get no AUROC (``NaN``) and
  are marked ``too_small``; they still appear in the table with their counts.

Band edges below are proposals for the SAP, which fixes them before unlock.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from prostatedx.evaluate.bootstrap import (
    N_BOOT_DEFAULT,
    bootstrap_metric,
    paired_bootstrap_delta,
)
from prostatedx.evaluate.metrics import METRICS

AGE_EDGES: tuple[float, ...] = (60.0, 70.0)  # years: <60, 60-69, ≥70
PSA_EDGES: tuple[float, ...] = (4.0, 10.0, 20.0)  # ng/mL: <4, 4-10, 10-20, ≥20
VOLUME_EDGES: tuple[float, ...] = (40.0, 80.0)  # mL: <40, 40-80, ≥80
MIN_PER_CLASS = 5


def band(values: pd.Series, edges: Sequence[float], unit: str = "") -> pd.Series:
    """Label each value with a half-open band ``[lo, hi)``; missing stays ``"missing"``."""
    labels = []
    bounds = [-np.inf, *edges, np.inf]
    for lo, hi in itertools.pairwise(bounds):
        if np.isinf(lo):
            labels.append(f"<{hi:g}{unit}")
        elif np.isinf(hi):
            labels.append(f">={lo:g}{unit}")
        else:
            labels.append(f"{lo:g}-<{hi:g}{unit}")
    cut = pd.cut(values, bins=bounds, labels=labels, right=False)
    return cut.astype("object").where(values.notna(), "missing")


def _stratum_iter(df: pd.DataFrame, by: str) -> list[tuple[Any, pd.DataFrame]]:
    return [(k, g) for k, g in df.groupby(by, sort=True, dropna=False)]


def _too_small(y: pd.Series, min_per_class: int) -> bool:
    return bool(int(y.sum()) < min_per_class or int((1 - y).sum()) < min_per_class)


def subgroup_auroc(
    df: pd.DataFrame,
    by: str,
    score: str,
    rng: np.random.Generator,
    y: str = "label",
    group: str = "patient_id",
    n_boot: int = N_BOOT_DEFAULT,
    min_per_class: int = MIN_PER_CLASS,
) -> pd.DataFrame:
    """AUROC with a patient-clustered CI in each stratum of ``by`` (forest-plot rows)."""
    rows: list[dict[str, Any]] = []
    for key, g in _stratum_iter(df, by):
        row: dict[str, Any] = {
            "by": by,
            "stratum": key,
            "n": len(g),
            "n_pos": int(g[y].sum()),
        }
        if _too_small(g[y], min_per_class):
            row.update(estimate=np.nan, lo=np.nan, hi=np.nan, too_small=True)
        else:
            e = bootstrap_metric(
                g[y].to_numpy(),
                g[score].to_numpy(),
                g[group].to_numpy(),
                METRICS["auroc"],
                rng,
                n_boot,
            )
            row.update(estimate=e.estimate, lo=e.lo, hi=e.hi, too_small=False)
        rows.append(row)
    return pd.DataFrame(rows)


def subgroup_delta_auroc(
    df: pd.DataFrame,
    by: str,
    score_a: str,
    score_b: str,
    rng: np.random.Generator,
    y: str = "label",
    group: str = "patient_id",
    n_boot: int = N_BOOT_DEFAULT,
    min_per_class: int = MIN_PER_CLASS,
) -> pd.DataFrame:
    """Paired ΔAUROC (``score_b - score_a``) per stratum, e.g. multimodal vs image-only by
    PSA availability."""
    rows: list[dict[str, Any]] = []
    for key, g in _stratum_iter(df, by):
        row: dict[str, Any] = {"by": by, "stratum": key, "n": len(g), "n_pos": int(g[y].sum())}
        if _too_small(g[y], min_per_class):
            row.update(
                auroc_a=np.nan,
                auroc_b=np.nan,
                delta=np.nan,
                lo=np.nan,
                hi=np.nan,
                p_value=np.nan,
                too_small=True,
            )
        else:
            d = paired_bootstrap_delta(
                g[y].to_numpy(),
                g[score_a].to_numpy(),
                g[score_b].to_numpy(),
                g[group].to_numpy(),
                METRICS["auroc"],
                rng,
                n_boot,
            )
            row.update(
                auroc_a=d.estimate_a,
                auroc_b=d.estimate_b,
                delta=d.delta,
                lo=d.lo,
                hi=d.hi,
                p_value=d.p_value,
                too_small=False,
            )
        rows.append(row)
    return pd.DataFrame(rows)


def pirads3_delta_auroc(
    df: pd.DataFrame,
    score_a: str,
    score_b: str,
    rng: np.random.Generator,
    pirads: str = "pirads",
    y: str = "label",
    group: str = "patient_id",
    n_boot: int = N_BOOT_DEFAULT,
) -> dict[str, Any]:
    """Pre-specified PI-RADS 3 analysis: ΔAUROC of two of our models inside PI-RADS 3.

    PI-RADS is used only to select the stratum (the clinical gray zone where PSAD drives the
    biopsy decision); it is never a score here.
    """
    sub = df[df[pirads] == 3]
    out: dict[str, Any] = {
        "stratum": "PI-RADS 3",
        "stratification_only": True,
        "n": len(sub),
        "n_pos": int(sub[y].sum()),
    }
    if _too_small(sub[y], MIN_PER_CLASS):
        out["too_small"] = True
        return out
    d = paired_bootstrap_delta(
        sub[y].to_numpy(),
        sub[score_a].to_numpy(),
        sub[score_b].to_numpy(),
        sub[group].to_numpy(),
        METRICS["auroc"],
        rng,
        n_boot,
    )
    out.update(d.as_dict(), too_small=False)
    return out


def descriptive_by(df: pd.DataFrame, by: str, score: str, y: str = "label") -> pd.DataFrame:
    """Counts and score quartiles per stratum, without discrimination metrics.

    For outcome-defined strata such as ``histopath_type`` (descriptive only).
    """
    rows = []
    for key, g in _stratum_iter(df, by):
        q = g[score].quantile([0.25, 0.5, 0.75]).to_numpy()
        rows.append(
            {
                "by": by,
                "stratum": key,
                "n": len(g),
                "n_pos": int(g[y].sum()),
                "score_q25": float(q[0]),
                "score_median": float(q[1]),
                "score_q75": float(q[2]),
                "descriptive_only": True,
            }
        )
    return pd.DataFrame(rows)
