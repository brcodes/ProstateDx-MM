"""Decision curve analysis (Vickers & Elkin 2006, Med Decis Making 26:565).

Net benefit at threshold probability ``pt`` (the risk at which a man would opt for biopsy):

    NB(pt) = TP / n - FP / n * pt / (1 - pt)

- *Biopsy all*: NB = prevalence - (1 - prevalence) * pt / (1 - pt).
- *Biopsy none*: NB = 0.
- A binary rule (e.g. PSAD ≥ 0.15) has one TP/FP pair, so its NB is a curve in ``pt`` too.

Net benefit assumes calibrated probabilities: run DCA on the calibrated case probability.
The default range of biopsy thresholds is 5-30% (a proposal; the SAP fixes the final range
before unlock).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd

DEFAULT_THRESHOLDS = np.round(np.arange(0.05, 0.3001, 0.01), 4)


def net_benefit(y: npt.ArrayLike, called: npt.ArrayLike, pt: float) -> float:
    """Net benefit of calling ``called`` positive (biopsy) at threshold probability ``pt``."""
    if not 0 < pt < 1:
        raise ValueError("pt must be in (0, 1)")
    y_arr = np.asarray(y).astype(bool)
    c = np.asarray(called).astype(bool)
    n = len(y_arr)
    tp = int((y_arr & c).sum())
    fp = int((~y_arr & c).sum())
    return tp / n - fp / n * pt / (1 - pt)


def decision_curve(
    y: npt.ArrayLike,
    prob: npt.ArrayLike | None = None,
    rules: dict[str, npt.ArrayLike] | None = None,
    thresholds: npt.ArrayLike = DEFAULT_THRESHOLDS,
    model_name: str = "model",
) -> pd.DataFrame:
    """Long table ``(strategy, threshold, net_benefit)`` for a model, rules, biopsy-all/none.

    The model calls ``prob >= pt`` positive at each ``pt``. Rules are fixed binary calls.
    Also reports net reduction in interventions per 100 vs biopsy-all:
    ``(NB - NB_all) / (pt / (1 - pt)) * 100``.
    """
    y_arr = np.asarray(y).astype(bool)
    rows: list[dict[str, object]] = []
    for pt in np.asarray(thresholds, dtype=float):
        odds = pt / (1 - pt)
        nb_all = net_benefit(y_arr, np.ones_like(y_arr), pt)
        strategies: dict[str, float] = {"biopsy_all": nb_all, "biopsy_none": 0.0}
        if prob is not None:
            strategies[model_name] = net_benefit(y_arr, np.asarray(prob, dtype=float) >= pt, pt)
        for name, called in (rules or {}).items():
            strategies[name] = net_benefit(y_arr, called, pt)
        for name, nb in strategies.items():
            rows.append(
                {
                    "strategy": name,
                    "threshold": float(pt),
                    "net_benefit": nb,
                    "net_interventions_avoided_per_100": (nb - nb_all) / odds * 100,
                }
            )
    return pd.DataFrame(rows)
