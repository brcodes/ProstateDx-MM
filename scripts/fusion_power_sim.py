"""Idealized power of a paired AUROC comparison (source of the figures in docs/EVALUATION.md).

Binormal scores: an image score with AUROC 0.84 and independent clinical information that lifts
the combined AUROC by a chosen gain; the combination uses the true weights, so nothing is fitted
and real power is lower. Prevalence 29 %. Prints, for each gain and sample size, the standard
deviation of the paired difference over the draws and the share of draws in which the difference
exceeds 1.96 standard deviations. No project data is read.

Usage: ``python scripts/fusion_power_sim.py``
"""

from __future__ import annotations

import sys

import numpy as np
from scipy.stats import norm, rankdata

IMAGE_AUROC = 0.84
PREVALENCE = 0.29
DRAWS = 3000
SEED = 0


def auroc(y: np.ndarray, score: np.ndarray) -> float:
    """Mann-Whitney AUROC."""
    ranks = rankdata(score)
    n1 = int(y.sum())
    n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def d_prime(a: float) -> float:
    """Separation of two unit-variance normals with AUROC ``a``."""
    return float(np.sqrt(2) * norm.ppf(a))


def main() -> None:
    """Print the ceiling with independent information and the power table."""
    rng = np.random.default_rng(SEED)
    d_img = d_prime(IMAGE_AUROC)
    for name, a in (("age + PSA, 0.697", 0.697), ("report PSAD, 0.739", 0.739)):
        ceiling = norm.cdf(np.hypot(d_img, d_prime(a)) / np.sqrt(2))
        sys.stdout.write(f"ceiling with independent {name}: {ceiling:.3f}\n")
    for gain in (0.01, 0.02, 0.03, 0.04):
        d_add = np.sqrt(d_prime(IMAGE_AUROC + gain) ** 2 - d_img**2)
        for n in (300, 900, 1200):
            deltas = np.empty(DRAWS)
            for i in range(DRAWS):
                y = (rng.random(n) < PREVALENCE).astype(int)
                x_img = rng.normal(d_img * y, 1)
                x_add = rng.normal(d_add * y, 1)
                deltas[i] = auroc(y, d_img * x_img + d_add * x_add) - auroc(y, x_img)
            sd = deltas.std()
            power = float(np.mean(deltas / sd > 1.96))
            sys.stdout.write(f"gain {gain:.2f}  n {n:4d}  sd {sd:.4f}  power {power:.2f}\n")


if __name__ == "__main__":
    main()
