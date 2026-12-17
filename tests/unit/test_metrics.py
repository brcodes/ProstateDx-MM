"""Case-level metrics and patient-clustered bootstrap."""

from __future__ import annotations

import numpy as np
import pytest

from prostatedx.evaluate.metrics import (
    METRICS,
    calibration_summary,
    cluster_bootstrap_ci,
    rule_operating_point,
)


def test_bootstrap_ci_brackets_estimate_and_is_reproducible() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p = y * 0.5 + rng.random(300)
    groups = np.arange(300) // 2  # two studies per patient
    a = cluster_bootstrap_ci(y, p, groups, METRICS["auroc"], np.random.default_rng(1), 200)
    b = cluster_bootstrap_ci(y, p, groups, METRICS["auroc"], np.random.default_rng(1), 200)
    assert a == b
    assert a[1] <= a[0] <= a[2]


def test_perfect_score_has_degenerate_ci() -> None:
    y = np.array([0, 1] * 50)
    est, lo, hi = cluster_bootstrap_ci(
        y, y.astype(float), np.arange(100), METRICS["auroc"], np.random.default_rng(0), 100
    )
    assert est == lo == hi == 1.0


def test_calibration_of_true_probabilities() -> None:
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 20000)
    y = (rng.random(20000) < p).astype(int)
    c = calibration_summary(y, p)
    assert c["calibration_slope"] == pytest.approx(1.0, abs=0.08)
    assert c["calibration_intercept_joint"] == pytest.approx(0.0, abs=0.08)


def test_rule_operating_point() -> None:
    y = np.array([1, 1, 0, 0, 0])
    rule = np.array([1, 0, 1, 0, 0])
    r = rule_operating_point(y, rule)
    assert r["sensitivity"] == 0.5
    assert r["specificity"] == pytest.approx(2 / 3)
    assert r["biopsies_avoided"] == pytest.approx(3 / 5)
    assert r["missed_cspca"] == 1
