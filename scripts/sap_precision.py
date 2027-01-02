"""Expected precision and power on the locked test fold (docs/SAP.md, section 9).

Reads only published development aggregates (``results/fusion_nested/...``) and the fold-4
counts already in ``docs/LABELS.md``; no study data, no locked data. The standard error of each
quantity on folds 1-3 is taken as (interval width / 3.92) and scaled by sqrt(n_dev / n_test).
Normal approximation. It assumes that the test fold resembles folds 1-3, and it leaves out
training variation, so real power is lower.

Run: ``python scripts/sap_precision.py``
"""

from __future__ import annotations

import json
from math import sqrt
from pathlib import Path
from statistics import NormalDist

RUN = "fusion_nested/20270101T065551Z_6980f93"
N_TEST, N_TEST_POS = 296, 90
Z = NormalDist().inv_cdf(0.975)
TRUE_GAINS = (0.0, 0.014, 0.027)
MARGINS = (0.01, 0.02, 0.03, 0.05)


def scaled_se(lo: float, hi: float, n_dev: int, n_test: int = N_TEST) -> float:
    """Standard error on the test fold, from a 95 % interval on ``n_dev`` studies."""
    return (hi - lo) / (2 * Z) * sqrt(n_dev / n_test)


def power(true_delta: float, se: float, margin: float = 0.0) -> float:
    """Chance that the lower end of the 95 % interval lies above ``-margin``."""
    return NormalDist().cdf((true_delta + margin) / se - Z)


def wilson(p: float, n: int) -> tuple[float, float]:
    """95 % Wilson interval for an observed proportion ``p`` of ``n``."""
    mid = (p + Z**2 / (2 * n)) / (1 + Z**2 / n)
    half = Z * sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / (1 + Z**2 / n)
    return mid - half, mid + half


def main() -> None:
    """Print the figures quoted in docs/SAP.md."""
    root = Path(__file__).resolve().parents[1]
    doc = json.loads((root / "results" / RUN / "metrics.json").read_text())
    head = doc["headline"]
    n_dev = sum(doc["per_fold"][str(k)]["n_studies"] for k in head["folds"])
    print(f"source {RUN}, folds {head['folds']}, n = {n_dev}; test n = {N_TEST}")
    for name in ("image", "image_clinical_psad"):
        a = head["auroc"][name]
        se = scaled_se(a["lo"], a["hi"], n_dev)
        print(f"AUROC {name}: expected 95 % half-width {Z * se:.3f}")
    d = head["delta_auroc"]["image_clinical_psad_minus_image"]
    se = scaled_se(d["lo"], d["hi"], n_dev)
    print(f"multimodal minus image: SE {se:.4f}, half-width {Z * se:.3f}")
    for gain in TRUE_GAINS:
        cells = ", ".join(f"margin {m}: {power(gain, se, m):.0%}" for m in MARGINS)
        print(f"  true gain {gain}: superiority {power(gain, se):.0%}; non-inferiority {cells}")
    c = head["delta_auroc"]["image_minus_clinical"]
    se_c = scaled_se(c["lo"], c["hi"], n_dev)
    for gain in (0.05, 0.07, 0.10, 0.15):
        print(f"versus a clinical-only model (SE {se_c:.4f}), true {gain}: {power(gain, se_c):.0%}")
    for label, p, n in (
        ("sensitivity 0.90", 0.9, N_TEST_POS),
        ("specificity 0.50", 0.5, N_TEST - N_TEST_POS),
    ):
        lo, hi = wilson(p, n)
        print(f"{label}, n = {n}: 95 % interval {lo:.3f} to {hi:.3f}")


if __name__ == "__main__":
    main()
