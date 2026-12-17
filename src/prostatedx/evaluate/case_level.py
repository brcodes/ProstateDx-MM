"""Case-level SAP bundle: discrimination, fixed operating points, calibration, comparisons.

One call per model on one evaluation set (OOF folds 0-3 during development; fold 4 or
Prostate158 once, after unlock). The output is a plain dict written next to the run's
provenance; RESULTS.md cites it by path and run ID.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations
from typing import Any

import numpy as np
import numpy.typing as npt

from prostatedx.evaluate.bootstrap import N_BOOT_DEFAULT, bootstrap_metric, paired_bootstrap_delta
from prostatedx.evaluate.calibration import calibration_report
from prostatedx.evaluate.delong import delong_auc_ci, delong_paired_test
from prostatedx.evaluate.metrics import METRICS
from prostatedx.evaluate.operating_points import evaluate_operating_points


def case_level_report(
    y: npt.ArrayLike,
    prob: npt.ArrayLike,
    groups: npt.ArrayLike,
    thresholds: Mapping[str, float],
    rng: np.random.Generator,
    n_boot: int = N_BOOT_DEFAULT,
) -> dict[str, Any]:
    """AUROC and AUPRC (clustered bootstrap CIs; DeLong CI alongside), the frozen operating
    points, and calibration. ``prob`` should be the calibrated case probability."""
    y_arr = np.asarray(y).astype(int)
    p = np.asarray(prob, dtype=float)
    g = np.asarray(groups)
    return {
        "n": len(y_arr),
        "n_pos": int(y_arr.sum()),
        "n_patients": int(np.unique(g).size),
        "auroc": bootstrap_metric(y_arr, p, g, METRICS["auroc"], rng, n_boot).as_dict(),
        "auroc_delong": delong_auc_ci(y_arr, p),
        "auprc": bootstrap_metric(y_arr, p, g, METRICS["auprc"], rng, n_boot).as_dict(),
        "operating_points": evaluate_operating_points(y_arr, p, dict(thresholds), g, rng, n_boot),
        "calibration": calibration_report(y_arr, p),
    }


def compare_models(
    y: npt.ArrayLike,
    scores: Mapping[str, npt.ArrayLike],
    groups: npt.ArrayLike,
    rng: np.random.Generator,
    n_boot: int = N_BOOT_DEFAULT,
) -> list[dict[str, Any]]:
    """Pairwise ΔAUROC (``b - a``, in the order given) on the same studies.

    Primary: patient-clustered paired bootstrap. Secondary: paired DeLong (assumes independent
    studies). E.g. ``{"clinical_only": ..., "image_only": ..., "multimodal": ...}``.
    """
    y_arr = np.asarray(y).astype(int)
    out = []
    for a, b in combinations(scores, 2):
        boot = paired_bootstrap_delta(
            y_arr, scores[a], scores[b], groups, METRICS["auroc"], rng, n_boot
        )
        out.append(
            {
                "a": a,
                "b": b,
                "paired_bootstrap": boot.as_dict(),
                "delong": delong_paired_test(y_arr, scores[a], scores[b]).as_dict(),
            }
        )
    return out
