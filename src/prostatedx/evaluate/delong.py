"""DeLong AUROC variance and the paired DeLong test (secondary to the paired bootstrap).

Fast algorithm of Sun & Xu (2014, IEEE Signal Process. Lett. 21:1389), which gives the same
structural components as DeLong, DeLong & Clarke-Pearson (1988, Biometrics 44:837) with
midranks, so ties count 1/2.

DeLong assumes independent studies. PI-CAI has a few patients with two studies, so the SAP
treats the patient-clustered paired bootstrap as primary and DeLong as a secondary check.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import stats


@dataclass(frozen=True)
class DeLongResult:
    """Paired DeLong comparison of two scores on the same studies (``b - a``)."""

    auc_a: float
    auc_b: float
    delta: float
    se: float
    lo: float
    hi: float
    z: float
    p_value: float

    def as_dict(self) -> dict[str, float]:
        """Plain dict for JSON output."""
        return asdict(self)


def _midrank(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Midranks (1-based, ties get the average rank)."""
    return np.asarray(stats.rankdata(x, method="average"), dtype=np.float64)


def _structural_components(
    y: npt.NDArray[Any], scores: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """AUCs (k,), V10 (k, m) over positives and V01 (k, n) over negatives for k score rows."""
    pos = np.asarray(y).astype(bool)
    m, n = int(pos.sum()), int((~pos).sum())
    if m == 0 or n == 0:
        raise ValueError("DeLong needs at least one positive and one negative study")
    k = scores.shape[0]
    aucs = np.empty(k)
    v10 = np.empty((k, m))
    v01 = np.empty((k, n))
    for r in range(k):
        x, yneg = scores[r, pos], scores[r, ~pos]
        tx, ty, tz = _midrank(x), _midrank(yneg), _midrank(np.concatenate([x, yneg]))
        aucs[r] = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
        v10[r] = (tz[:m] - tx) / n
        v01[r] = 1.0 - (tz[m:] - ty) / m
    return aucs, v10, v01


def delong_covariance(
    y: npt.ArrayLike, *scores: npt.ArrayLike
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """AUCs and their DeLong covariance matrix for one or more scores on the same studies."""
    s = np.vstack([np.asarray(sc, dtype=np.float64) for sc in scores])
    aucs, v10, v01 = _structural_components(np.asarray(y), s)
    m, n = v10.shape[1], v01.shape[1]
    s10 = np.atleast_2d(np.cov(v10)) if m > 1 else np.zeros((len(aucs), len(aucs)))
    s01 = np.atleast_2d(np.cov(v01)) if n > 1 else np.zeros((len(aucs), len(aucs)))
    return aucs, s10 / m + s01 / n


def delong_auc_ci(y: npt.ArrayLike, score: npt.ArrayLike, alpha: float = 0.05) -> dict[str, float]:
    """AUROC with a DeLong (normal-approximation) CI, clipped to [0, 1]."""
    aucs, cov = delong_covariance(y, score)
    se = float(np.sqrt(max(cov[0, 0], 0.0)))
    zc = float(stats.norm.ppf(1 - alpha / 2))
    auc = float(aucs[0])
    return {"auroc": auc, "se": se, "lo": max(0.0, auc - zc * se), "hi": min(1.0, auc + zc * se)}


def delong_paired_test(
    y: npt.ArrayLike, score_a: npt.ArrayLike, score_b: npt.ArrayLike, alpha: float = 0.05
) -> DeLongResult:
    """Two-sided paired DeLong test of AUROC(b) - AUROC(a) on the same studies.

    If the variance of the difference is zero (e.g. identical scores), z is 0 and p is 1.
    """
    aucs, cov = delong_covariance(y, score_a, score_b)
    delta = float(aucs[1] - aucs[0])
    var = float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    se = float(np.sqrt(max(var, 0.0)))
    zc = float(stats.norm.ppf(1 - alpha / 2))
    if se == 0.0:
        z, p = 0.0, 1.0 if delta == 0.0 else 0.0
    else:
        z = delta / se
        p = float(2 * stats.norm.sf(abs(z)))
    return DeLongResult(
        float(aucs[0]), float(aucs[1]), delta, se, delta - zc * se, delta + zc * se, z, p
    )
