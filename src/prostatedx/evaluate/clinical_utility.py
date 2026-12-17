"""Biopsies avoided by the model at fixed sensitivity, compared with the PSAD-rule comparator.

The model threshold is fixed on out-of-fold predictions (never on the test set), either at a
pre-specified sensitivity (90% / 95%) or at the PSAD rule's own OOF sensitivity, so the
comparison asks: *at the sensitivity the rule achieves, how many more (or fewer) biopsies does
the model avoid, and how many csPCa does it miss?*

The PSAD rule is passed in as a binary call (1 = biopsy). ``prostatedx.clinical.baseline``
builds it from the reported PSAD, with missing PSAD counted as biopsy.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from prostatedx.evaluate.bootstrap import (
    N_BOOT_DEFAULT,
    bootstrap_p_value,
    cluster_resamples,
    percentile_ci,
)
from prostatedx.evaluate.metrics import rule_operating_point
from prostatedx.evaluate.operating_points import threshold_at_sensitivity

_COMPARED = ("biopsies_avoided", "sensitivity", "specificity")


def threshold_matching_rule(
    y_oof: npt.ArrayLike, score_oof: npt.ArrayLike, rule_oof: npt.ArrayLike
) -> float:
    """Model threshold whose OOF sensitivity is at least the rule's OOF sensitivity."""
    sens = rule_operating_point(np.asarray(y_oof), np.asarray(rule_oof))["sensitivity"]
    return threshold_at_sensitivity(y_oof, score_oof, float(sens))


def biopsies_avoided_vs_rule(
    y: npt.ArrayLike,
    score: npt.ArrayLike,
    rule_called: npt.ArrayLike,
    threshold: float,
    groups: npt.ArrayLike,
    rng: np.random.Generator,
    n_boot: int = N_BOOT_DEFAULT,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Model (``score >= threshold``) vs rule on the same studies, with paired bootstrap Δs.

    Returns both operating points (with per-1,000-men counts of biopsies avoided and csPCa
    missed) and, for biopsies avoided, sensitivity and specificity, ``model - rule`` with a
    patient-clustered CI and bootstrap p-value.
    """
    y_arr = np.asarray(y).astype(int)
    model = np.asarray(score, dtype=float) >= threshold
    rule = np.asarray(rule_called).astype(bool)
    n = len(y_arr)

    def per_1000(op: dict[str, float]) -> dict[str, float]:
        return {
            **op,
            "biopsies_avoided_per_1000": 1000 * op["biopsies_avoided"],
            "missed_cspca_per_1000": 1000 * op["missed_cspca"] / n,
        }

    op_model = per_1000(rule_operating_point(y_arr, model))
    op_rule = per_1000(rule_operating_point(y_arr, rule))
    reps: dict[str, list[float]] = {k: [] for k in _COMPARED}
    for idx in cluster_resamples(groups, rng, n_boot):
        m = rule_operating_point(y_arr[idx], model[idx])
        r = rule_operating_point(y_arr[idx], rule[idx])
        for k in _COMPARED:
            d = m[k] - r[k]
            if np.isfinite(d):
                reps[k].append(d)
    deltas: dict[str, dict[str, float]] = {}
    for k in _COMPARED:
        lo, hi = percentile_ci(reps[k], alpha)
        deltas[k] = {
            "delta": op_model[k] - op_rule[k],
            "lo": lo,
            "hi": hi,
            "p_value": bootstrap_p_value(reps[k]),
            "n_used": len(reps[k]),
        }
    return {
        "threshold": float(threshold),
        "model": op_model,
        "rule": op_rule,
        "delta_model_minus_rule": deltas,
        "n_boot": n_boot,
    }
