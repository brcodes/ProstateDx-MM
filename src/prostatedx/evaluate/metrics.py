"""Case-level metrics with patient-clustered bootstrap CIs.

Bootstrap replicates resample **patients** (with all their studies), because some patients
contribute more than one study (PI-CAI: 1,500 studies from 1,476 patients).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

Metric = Callable[[npt.NDArray[Any], npt.NDArray[Any]], float]

METRICS: dict[str, Metric] = {
    "auroc": lambda y, p: float(roc_auc_score(y, p)),
    "auprc": lambda y, p: float(average_precision_score(y, p)),
}


def cluster_bootstrap_ci(
    y: npt.NDArray[Any],
    score: npt.NDArray[Any],
    groups: npt.NDArray[Any],
    metric: Metric,
    rng: np.random.Generator,
    n_boot: int = 2000,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Point estimate and percentile ``1 - alpha`` CI, resampling clusters (patients).

    Replicates whose resample contains a single class are skipped (their count is small for
    realistic prevalence; it is not reported because it is ~0 at PI-CAI prevalence).
    """
    y = np.asarray(y)
    score = np.asarray(score)
    point = metric(y, score)
    uniq, inv = np.unique(np.asarray(groups), return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    stats = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        idx = np.concatenate([members[g] for g in pick])
        if np.unique(y[idx]).size < 2:
            continue
        stats.append(metric(y[idx], score[idx]))
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return point, float(lo), float(hi)


def calibration_summary(y: npt.NDArray[Any], prob: npt.NDArray[Any]) -> dict[str, float]:
    """Brier score plus calibration intercept and slope (logistic recalibration on logit p)."""
    from sklearn.linear_model import LogisticRegression

    p = np.clip(np.asarray(prob, dtype=float), 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(alpha=0.0).fit(logit, y)  # unpenalized (sklearn >= 1.10 API)
    return {
        "brier": float(brier_score_loss(y, p)),
        "calibration_slope": float(lr.coef_[0, 0]),
        "calibration_intercept_joint": float(lr.intercept_[0]),
        "mean_predicted": float(p.mean()),
        "observed_rate": float(np.mean(y)),
    }


def rule_operating_point(y: npt.NDArray[Any], positive: npt.NDArray[Any]) -> dict[str, float]:
    """Sensitivity, specificity, PPV, NPV and share of biopsies avoided for a binary rule."""
    y = np.asarray(y).astype(bool)
    pos = np.asarray(positive).astype(bool)
    tp = int((y & pos).sum())
    fn = int((y & ~pos).sum())
    tn = int((~y & ~pos).sum())
    fp = int((~y & pos).sum())

    def ratio(a: int, b: int) -> float:
        return a / b if b else float("nan")

    return {
        "sensitivity": ratio(tp, tp + fn),
        "specificity": ratio(tn, tn + fp),
        "ppv": ratio(tp, tp + fp),
        "npv": ratio(tn, tn + fn),
        "biopsies_avoided": ratio(tn + fn, len(y)),
        "missed_cspca": fn,
        "n": len(y),
    }
