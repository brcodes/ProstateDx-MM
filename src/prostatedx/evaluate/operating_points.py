"""Pre-specified operating points: thresholds fixed on out-of-fold predictions, then applied.

The SAP fixes the thresholds for 90% and 95% sensitivity on the folds 0-3 out-of-fold (OOF)
predictions. They are frozen in ``docs/SAP.md`` before unlock and applied unchanged to fold 4
and to Prostate158; the achieved sensitivity there is whatever it turns out to be. Never refit
a threshold on a test set.

A study is called positive when ``score >= threshold``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from prostatedx.evaluate.bootstrap import N_BOOT_DEFAULT, bootstrap_statistic
from prostatedx.evaluate.metrics import rule_operating_point

TARGET_SENSITIVITIES: tuple[float, ...] = (0.90, 0.95)


def threshold_at_sensitivity(y: npt.ArrayLike, score: npt.ArrayLike, target: float) -> float:
    """Highest threshold whose sensitivity (``score >= t``) is at least ``target``.

    The highest such threshold gives the best specificity among thresholds that meet the
    target. Known answer: with positive scores [0.9, 0.8, 0.7, 0.6] and target 0.75, the
    threshold is 0.7 (3 of 4 positives called).
    """
    if not 0 < target <= 1:
        raise ValueError("target sensitivity must be in (0, 1]")
    y_arr = np.asarray(y).astype(bool)
    s = np.asarray(score, dtype=float)
    pos = np.sort(s[y_arr])[::-1]
    if pos.size == 0:
        raise ValueError("no positive studies")
    k = int(np.ceil(target * pos.size - 1e-12))  # number of positives that must be called
    return float(pos[k - 1])


def fix_operating_points(
    y_oof: npt.ArrayLike,
    score_oof: npt.ArrayLike,
    targets: Sequence[float] = TARGET_SENSITIVITIES,
) -> dict[str, float]:
    """Thresholds for each target sensitivity on OOF predictions, keyed ``"sens_0.90"``."""
    return {f"sens_{t:.2f}": threshold_at_sensitivity(y_oof, score_oof, t) for t in targets}


def evaluate_at_threshold(
    y: npt.ArrayLike,
    score: npt.ArrayLike,
    threshold: float,
    groups: npt.ArrayLike,
    rng: np.random.Generator,
    n_boot: int = N_BOOT_DEFAULT,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Sensitivity, specificity, PPV, NPV and biopsies avoided at a fixed threshold, each with
    a patient-clustered bootstrap CI."""
    y_arr = np.asarray(y).astype(int)
    called = np.asarray(score, dtype=float) >= threshold
    point = rule_operating_point(y_arr, called)
    out: dict[str, Any] = {"threshold": float(threshold), "counts": point}
    for name in ("sensitivity", "specificity", "ppv", "npv", "biopsies_avoided"):

        def stat(idx: npt.NDArray[np.intp], name: str = name) -> float:
            return float(rule_operating_point(y_arr[idx], called[idx])[name])

        out[name] = bootstrap_statistic(len(y_arr), groups, stat, rng, n_boot, alpha).as_dict()
    return out


def evaluate_operating_points(
    y: npt.ArrayLike,
    score: npt.ArrayLike,
    thresholds: dict[str, float],
    groups: npt.ArrayLike,
    rng: np.random.Generator,
    n_boot: int = N_BOOT_DEFAULT,
) -> dict[str, dict[str, Any]]:
    """Apply each frozen threshold to (test) predictions."""
    return {
        k: evaluate_at_threshold(y, score, t, groups, rng, n_boot) for k, t in thresholds.items()
    }
