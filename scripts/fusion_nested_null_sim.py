"""How often does ``fusion_nested`` read *gain* or *lower* when clinical data carry no signal?

Synthetic studies on the real development-fold sizes (no real values are read): a lesion-map
signal, and a PSA that is either unrelated to the label or shifted by 0.25 log units in
positives. Source of the rates quoted in ``docs/EVALUATION.md``. Takes about 25 minutes on a CPU.

Usage: ``python scripts/fusion_nested_null_sim.py`` (inside ``make shell``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from prostatedx.data.splits import dev_folds
from prostatedx.evaluate import fusion_nested as fn

DRAWS = 40
N_BOOT = 300
PSA_SHIFTS = (0.0, 0.25)


def _fold(fold: int, rng: np.random.Generator, shift: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = dev_folds()[fold]
    n = len(keys)
    y = (rng.random(n) < 0.29).astype(int)
    img = rng.normal(1.4 * y, 1.0)
    oof = pd.DataFrame(
        {
            "y": y,
            "case_logit": img,
            "gland_volume_ml": rng.uniform(25, 90, n),
            "lesion_max_prob": 1 / (1 + np.exp(-img)),
            "lesion_topk_prob": 1 / (1 + np.exp(-(img + rng.normal(0, 0.2, n)))),
            "lesion_volume_ml": np.clip(img, 0, None),
        },
        index=pd.Index(keys, name="study_key"),
    )
    oof.attrs["fold"] = fold
    marksheet = pd.DataFrame(
        {
            "patient_age": rng.normal(65, 7, n),
            "psa": np.exp(rng.normal(2.0 + shift * y, 0.6)),
            "case_csPCa": np.where(y == 1, "YES", "NO"),
        },
        index=oof.index,
    )
    return oof, marksheet


def main() -> None:
    """Print the mean difference and the count of each reading per PSA shift."""
    for shift in PSA_SHIFTS:
        deltas, readings = [], []
        for draw in range(DRAWS):
            rng = np.random.default_rng(1000 + draw)
            parts = [_fold(f, rng, shift) for f in fn.DEV_FOLDS]
            scores = fn.nested_scores(
                {f: p[0] for f, p in enumerate(parts)}, pd.concat([p[1] for p in parts])
            )
            out = fn.summarize(scores, np.random.default_rng(draw), n_boot=N_BOOT)
            primary = out["headline"]["delta_auroc"][out["primary"]]
            deltas.append(primary["delta"])
            readings.append(primary["reading"])
        counts = {r: readings.count(r) for r in ("gain", "lower", "undetermined")}
        print(f"PSA shift {shift}: mean difference {np.mean(deltas):+.4f}, readings {counts}")  # noqa: T201


if __name__ == "__main__":
    main()
