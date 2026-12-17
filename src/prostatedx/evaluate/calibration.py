"""Calibration: reliability curve, calibration intercept and slope, Brier score.

Definitions (Van Calster et al. 2016, J Clin Epidemiol 74:167; Steyerberg 2019):

- **Calibration slope** ``b``: logistic regression ``logit P(y=1) = a + b * logit(p)``.
  Ideal 1; < 1 means predictions are too extreme.
- **Calibration intercept** (calibration-in-the-large) ``a``: the same model with the slope
  fixed at 1, i.e. ``logit(p)`` as an offset. Ideal 0; > 0 means risk is underestimated.
- **Brier score**: mean squared error of ``p``; reported with the prevalence, since it depends
  on it.

Fitted by unpenalized Newton-Raphson (IRLS) so that no library default penalty slips in.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

EPS = 1e-6


def _logit(p: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    p = np.clip(p, EPS, 1 - EPS)
    return np.asarray(np.log(p / (1 - p)), dtype=np.float64)


def logistic_fit(
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    offset: npt.NDArray[np.float64] | None = None,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> npt.NDArray[np.float64]:
    """Unpenalized logistic regression by damped Newton-Raphson (IRLS with step-halving on the
    log-likelihood). ``x`` must include an intercept column.

    Returns coefficients. Raises if the fit does not converge (e.g. perfect separation).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    off = np.zeros(len(y)) if offset is None else np.asarray(offset, dtype=float)

    def loglik(b: npt.NDArray[np.float64]) -> float:
        eta = x @ b + off
        return float(np.sum(y * eta - np.logaddexp(0.0, eta)))

    beta = np.zeros(x.shape[1])
    ll = loglik(beta)
    for _ in range(max_iter):
        mu = 1 / (1 + np.exp(-(x @ beta + off)))
        w = mu * (1 - mu)
        grad = x.T @ (y - mu)
        hess = x.T @ (x * w[:, None])
        step = np.linalg.solve(hess, grad)
        # Step-halving on the log-likelihood: a full Newton step can overshoot badly when
        # predictions sit near 0 or 1 (e.g. all p in {0.01, 0.99}).
        t = 1.0
        while t > 1e-10:
            cand = beta + t * step
            ll_cand = loglik(cand)
            if ll_cand >= ll - 1e-12:
                break
            t /= 2
        else:
            raise RuntimeError("logistic fit: no ascent step found")
        beta, ll = cand, ll_cand
        if np.max(np.abs(t * step)) < tol:
            return beta
    raise RuntimeError("logistic fit did not converge (separation?)")


def calibration_intercept_slope(y: npt.ArrayLike, prob: npt.ArrayLike) -> dict[str, float]:
    """Calibration-in-the-large (slope fixed at 1) and calibration slope."""
    y_arr = np.asarray(y, dtype=float)
    lp = _logit(np.asarray(prob, dtype=float))
    ones = np.ones((len(y_arr), 1))
    (intercept,) = logistic_fit(ones, y_arr, offset=lp)
    _, slope = logistic_fit(np.column_stack([ones, lp]), y_arr)
    return {"calibration_intercept": float(intercept), "calibration_slope": float(slope)}


def brier_score(y: npt.ArrayLike, prob: npt.ArrayLike) -> float:
    """Mean squared error between probability and outcome."""
    y_arr = np.asarray(y, dtype=float)
    return float(np.mean((np.asarray(prob, dtype=float) - y_arr) ** 2))


def calibration_report(y: npt.ArrayLike, prob: npt.ArrayLike) -> dict[str, float | bool]:
    """Intercept, slope, Brier score, mean predicted risk and observed prevalence.

    If the recalibration fit does not converge (e.g. perfectly separated toy data), intercept
    and slope are NaN and ``calibration_fit_converged`` is False; nothing is silently imputed.
    """
    y_arr = np.asarray(y, dtype=float)
    p = np.asarray(prob, dtype=float)
    try:
        fit: dict[str, float | bool] = {
            **calibration_intercept_slope(y_arr, p),
            "calibration_fit_converged": True,
        }
    except (RuntimeError, np.linalg.LinAlgError):
        fit = {
            "calibration_intercept": float("nan"),
            "calibration_slope": float("nan"),
            "calibration_fit_converged": False,
        }
    return {
        **fit,
        "brier": brier_score(y_arr, p),
        "mean_predicted": float(p.mean()),
        "observed_rate": float(y_arr.mean()),
        "n": len(y_arr),
    }


def reliability_curve(
    y: npt.ArrayLike, prob: npt.ArrayLike, n_bins: int = 10, strategy: str = "quantile"
) -> pd.DataFrame:
    """Binned mean predicted vs observed rate, with Wilson 95% intervals per bin.

    ``strategy="quantile"`` gives equal-count bins (the SAP default; PI-CAI prevalence is
    ~28%, so equal-width bins would leave the top bins nearly empty). Empty bins are dropped.
    """
    y_arr = np.asarray(y, dtype=float)
    p = np.asarray(prob, dtype=float)
    if strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
        if edges.size < 2:  # constant predictions: one bin holding every study
            edges = np.array([edges[0], edges[0]])
    elif strategy == "uniform":
        edges = np.linspace(0, 1, n_bins + 1)
    else:
        raise ValueError("strategy must be 'quantile' or 'uniform'")
    bins = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    rows: list[dict[str, Any]] = []
    for b in range(len(edges) - 1):
        m = bins == b
        n = int(m.sum())
        if n == 0:
            continue
        k = float(y_arr[m].sum())
        lo, hi = wilson_interval(k, n)
        rows.append(
            {
                "bin": b,
                "n": n,
                "mean_predicted": float(p[m].mean()),
                "observed_rate": k / n,
                "observed_lo": lo,
                "observed_hi": hi,
            }
        )
    return pd.DataFrame(rows)


def wilson_interval(k: float, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion ``k / n``."""
    if n == 0:
        return float("nan"), float("nan")
    phat = k / n
    denom = 1 + z**2 / n
    centre = (phat + z**2 / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, float(centre - half)), min(1.0, float(centre + half))
