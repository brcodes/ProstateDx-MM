"""Platt scaling of case logits: ``P(csPCa) = sigmoid(a * logit + b)``.

Fitted on **out-of-fold** development logits only (folds 0-3; PROJECT_PLAN §2.4, hard rule 2):
never on fold 4 or Prostate158. Maximum-likelihood logistic recalibration with two parameters,
solved by Newton's method in NumPy (no hidden regularization, unlike sklearn's default L2).
Optionally uses Platt's (1999) smoothed targets, which keep ``a`` finite on separable data.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt


class CalibrationError(ValueError):
    """Raised when calibration inputs are unusable."""


def _sigmoid(z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    out: npt.NDArray[np.float64] = 0.5 * (1.0 + np.tanh(0.5 * z))
    return out


def _nll(z: npt.NDArray[np.float64], t: npt.NDArray[np.float64]) -> float:
    """Binomial negative log-likelihood of logits ``z`` for (possibly soft) targets ``t``."""
    return float(np.sum(np.logaddexp(0.0, z) - t * z))


@dataclass(frozen=True)
class PlattCalibrator:
    """Fitted Platt parameters; ``a`` is the slope on the logit, ``b`` the intercept."""

    a: float
    b: float
    n: int
    n_pos: int
    smoothed_targets: bool
    fitted_on: str = "out-of-fold development predictions (folds 0-3)"

    @classmethod
    def fit(
        cls,
        logits: npt.ArrayLike,
        y: npt.ArrayLike,
        *,
        smoothed_targets: bool = False,
        max_iter: int = 200,
        tol: float = 1e-10,
    ) -> PlattCalibrator:
        """Fit by Newton-Raphson on the binomial log-likelihood.

        Newton steps are damped by backtracking on the log-likelihood. Raises
        :class:`CalibrationError` for non-finite logits, labels other than 0/1, a single-class
        sample, or a fit that does not converge (e.g. perfectly separable logits without
        ``smoothed_targets``).
        """
        x = np.asarray(logits, dtype=np.float64).ravel()
        t = np.asarray(y, dtype=np.float64).ravel()
        if x.shape != t.shape or x.size == 0:
            raise CalibrationError("logits and labels must be non-empty and the same length")
        if not np.all(np.isfinite(x)):
            raise CalibrationError("non-finite logits")
        if not np.all((t == 0) | (t == 1)):
            raise CalibrationError("labels must be 0/1")
        n_pos = int(t.sum())
        n_neg = int(t.size - n_pos)
        if n_pos == 0 or n_neg == 0:
            raise CalibrationError("need both classes to calibrate")
        separated = x[t == 0].max() <= x[t == 1].min() or x[t == 1].max() <= x[t == 0].min()
        if separated and not smoothed_targets:
            # 1-D logistic MLE does not exist under (quasi-)separation: the slope runs to infinity
            raise CalibrationError(
                "logits perfectly separate the classes, so the Platt fit does not converge; "
                "use smoothed_targets=True"
            )
        if smoothed_targets:
            t = np.where(t == 1, (n_pos + 1.0) / (n_pos + 2.0), 1.0 / (n_neg + 2.0))
        X = np.column_stack([x, np.ones_like(x)])  # noqa: N806
        w = np.array([1.0, 0.0])
        nll = _nll(X @ w, t)
        converged = False
        for _ in range(max_iter):
            p = _sigmoid(X @ w)
            grad = X.T @ (p - t)
            if float(np.max(np.abs(grad))) < tol * x.size:
                converged = True
                break
            h = X.T @ (X * (p * (1 - p))[:, None]) + 1e-9 * np.eye(2)
            step = np.linalg.solve(h, grad)
            # backtracking line search: a full Newton step can overshoot and diverge
            lr = 1.0
            while lr > 1e-10:
                w_new = w - lr * step
                nll_new = _nll(X @ w_new, t)
                if nll_new <= nll:
                    break
                lr *= 0.5
            else:
                break  # no decrease possible: stationary up to numerical precision
            w, nll = w_new, nll_new
        if not converged:
            p = _sigmoid(X @ w)
            converged = float(np.max(np.abs(X.T @ (p - t)))) < 1e-6 * x.size
        if not converged or not np.all(np.isfinite(w)):
            raise CalibrationError(
                "Platt fit did not converge (separable or degenerate data?); "
                "try smoothed_targets=True"
            )
        return cls(
            a=float(w[0]),
            b=float(w[1]),
            n=int(x.size),
            n_pos=n_pos,
            smoothed_targets=smoothed_targets,
        )

    def predict(self, logits: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Calibrated probabilities for raw case logits."""
        x = np.asarray(logits, dtype=np.float64)
        return _sigmoid(self.a * x + self.b)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dict."""
        return asdict(self)

    def save(self, path: Path) -> None:
        """Write the parameters as JSON."""
        path.write_text(json.dumps(self.to_dict(), indent=1, sort_keys=True) + "\n")

    @classmethod
    def load(cls, path: Path) -> PlattCalibrator:
        """Read parameters written by :meth:`save`."""
        return cls(**json.loads(path.read_text()))
