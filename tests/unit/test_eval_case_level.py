"""Operating points, calibration, decision curves, PSAD-rule comparison, case-level bundle."""

from __future__ import annotations

import numpy as np
import pytest

from prostatedx.evaluate.calibration import (
    brier_score,
    calibration_intercept_slope,
    calibration_report,
    reliability_curve,
    wilson_interval,
)
from prostatedx.evaluate.case_level import case_level_report, compare_models
from prostatedx.evaluate.clinical_utility import biopsies_avoided_vs_rule, threshold_matching_rule
from prostatedx.evaluate.decision_curve import decision_curve, net_benefit
from prostatedx.evaluate.operating_points import (
    evaluate_at_threshold,
    fix_operating_points,
    threshold_at_sensitivity,
)

# --- operating points -----------------------------------------------------------------------


def test_threshold_at_sensitivity_known_answer() -> None:
    y = np.array([1, 1, 1, 1, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.75, 0.3, 0.2])
    assert threshold_at_sensitivity(y, s, 0.75) == 0.7
    assert threshold_at_sensitivity(y, s, 0.76) == 0.6  # needs all 4
    assert threshold_at_sensitivity(y, s, 0.5) == 0.8
    assert threshold_at_sensitivity(y, s, 1.0) == 0.6


def test_fixed_threshold_meets_target_on_oof() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    s = y + rng.normal(size=500)
    thr = fix_operating_points(y, s)
    assert set(thr) == {"sens_0.90", "sens_0.95"}
    for key, t in thr.items():
        target = float(key.split("_")[1])
        assert np.mean(s[y == 1] >= t) >= target
    assert thr["sens_0.95"] <= thr["sens_0.90"]


def test_evaluate_at_threshold_counts_and_ci() -> None:
    y = np.array([1, 1, 0, 0, 0] * 20)
    s = np.array([0.9, 0.4, 0.8, 0.1, 0.2] * 20)
    r = evaluate_at_threshold(y, s, 0.5, np.arange(100), np.random.default_rng(0), 100)
    assert r["counts"]["sensitivity"] == 0.5
    assert r["counts"]["specificity"] == pytest.approx(2 / 3)
    assert r["sensitivity"]["lo"] <= 0.5 <= r["sensitivity"]["hi"]


# --- calibration ----------------------------------------------------------------------------


def _sim(a: float, b: float, n: int = 40000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Outcomes drawn from logit P = a + b * logit(p): known intercept/slope by design."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.02, 0.98, n)
    lp = np.log(p / (1 - p))
    y = (rng.random(n) < 1 / (1 + np.exp(-(a + b * lp)))).astype(int)
    return y, p


def test_perfect_calibration_has_slope_one_intercept_zero() -> None:
    y, p = _sim(0.0, 1.0)
    c = calibration_intercept_slope(y, p)
    assert c["calibration_slope"] == pytest.approx(1.0, abs=0.05)
    assert c["calibration_intercept"] == pytest.approx(0.0, abs=0.05)


def test_overconfident_model_has_slope_below_one() -> None:
    y, p = _sim(0.0, 0.5)
    assert calibration_intercept_slope(y, p)["calibration_slope"] == pytest.approx(0.5, abs=0.04)


def test_underestimated_risk_has_positive_intercept() -> None:
    y, p = _sim(0.5, 1.0)
    assert calibration_intercept_slope(y, p)["calibration_intercept"] == pytest.approx(
        0.5, abs=0.05
    )


def test_brier_known_answer() -> None:
    assert brier_score([1, 0, 1, 0], [1.0, 0.0, 0.5, 0.5]) == pytest.approx(0.125)
    sep = calibration_report([1, 0, 1, 0, 1], [0.6, 0.4, 0.7, 0.2, 0.9])  # separable: no fit
    assert sep["n"] == 5 and sep["calibration_fit_converged"] is False
    assert np.isnan(sep["calibration_slope"])


def test_reliability_curve_bins_and_wilson() -> None:
    y, p = _sim(0.0, 1.0, n=5000)
    t = reliability_curve(y, p, n_bins=10)
    assert len(t) == 10 and t["n"].sum() == 5000
    assert np.allclose(t["mean_predicted"], t["observed_rate"], atol=0.06)
    lo, hi = wilson_interval(5, 10)
    assert (lo, hi) == pytest.approx((0.2366, 0.7634), abs=1e-4)


# --- decision curve -------------------------------------------------------------------------


def test_net_benefit_known_answer() -> None:
    # 10 men, 3 csPCa; call 4 (3 TP, 1 FP) at pt = 0.2 (odds 0.25): 0.3 - 0.1 * 0.25 = 0.275
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    called = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    assert net_benefit(y, called, 0.2) == pytest.approx(0.275)


def test_decision_curve_reference_strategies() -> None:
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    prob = np.where(y == 1, 0.9, 0.05)
    d = decision_curve(y, prob, rules={"psad_ge_0.15": y}, thresholds=[0.1, 0.2])
    at = d.set_index(["strategy", "threshold"])["net_benefit"]
    assert at[("biopsy_none", 0.2)] == 0.0
    assert at[("biopsy_all", 0.2)] == pytest.approx(0.3 - 0.7 * 0.25)
    assert at[("model", 0.2)] == pytest.approx(0.3)  # perfect separation: NB = prevalence
    assert at[("psad_ge_0.15", 0.1)] == pytest.approx(0.3)
    nia = d.set_index(["strategy", "threshold"])["net_interventions_avoided_per_100"]
    assert nia[("model", 0.2)] == pytest.approx(70.0)  # all 7 unnecessary biopsies avoided


# --- PSAD rule ------------------------------------------------------------------------------


def test_biopsies_avoided_vs_rule_known_answer() -> None:
    # 10 men, 4 csPCa. Rule biopsies 8 (all 4 positives + 4 negatives): avoids 2/10.
    # Model at 0.5 biopsies the 4 positives + 1 negative: avoids 5/10, same sensitivity.
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    rule = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0])
    score = np.array([0.9, 0.8, 0.7, 0.6, 0.55, 0.3, 0.2, 0.1, 0.1, 0.0])
    r = biopsies_avoided_vs_rule(
        np.tile(y, 10),
        np.tile(score, 10),
        np.tile(rule, 10),
        0.5,
        np.arange(100),
        np.random.default_rng(0),
        200,
    )
    assert r["model"]["biopsies_avoided"] == pytest.approx(0.5)
    assert r["rule"]["biopsies_avoided"] == pytest.approx(0.2)
    assert r["model"]["biopsies_avoided_per_1000"] == pytest.approx(500)
    d = r["delta_model_minus_rule"]
    assert d["biopsies_avoided"]["delta"] == pytest.approx(0.3)
    assert d["sensitivity"]["delta"] == 0.0
    assert d["biopsies_avoided"]["lo"] > 0


def test_threshold_matching_rule_uses_rule_sensitivity() -> None:
    y = np.array([1, 1, 1, 1, 0, 0])
    rule = np.array([1, 1, 1, 0, 1, 0])  # sensitivity 0.75
    score = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.1])
    assert threshold_matching_rule(y, score, rule) == 0.7


# --- bundles --------------------------------------------------------------------------------


def test_case_level_report_and_compare_models() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    strong = 1 / (1 + np.exp(-(2 * y - 1 + rng.normal(size=300))))
    weak = 1 / (1 + np.exp(-(0.3 * y + rng.normal(size=300))))
    groups = np.arange(300) // 2
    rep = case_level_report(y, strong, groups, {"sens_0.90": 0.3}, np.random.default_rng(1), 100)
    assert rep["n_patients"] == 150
    assert rep["auroc"]["lo"] <= rep["auroc"]["estimate"] <= rep["auroc"]["hi"]
    assert "sens_0.90" in rep["operating_points"]
    comp = compare_models(y, {"image_only": weak, "multimodal": strong}, groups, rng, 100)
    assert comp[0]["a"] == "image_only" and comp[0]["b"] == "multimodal"
    assert comp[0]["paired_bootstrap"]["delta"] == pytest.approx(comp[0]["delong"]["delta"])
    assert comp[0]["paired_bootstrap"]["delta"] > 0


def test_calibration_fit_near_zero_and_one_converges() -> None:
    """Review finding: an undamped Newton step diverged here. Not separable, so the
    intercept is finite: 3.749 (with slope fixed at 1)."""
    p = np.r_[np.full(10, 0.99), np.full(10, 0.01)]
    y = np.r_[[1] * 7 + [0] * 3, [1] * 6 + [0] * 4]
    c = calibration_report(y, p)
    assert c["calibration_fit_converged"] is True
    assert c["calibration_intercept"] == pytest.approx(3.749, abs=1e-3)


def test_reliability_curve_constant_predictions_keep_one_bin() -> None:
    t = reliability_curve([0, 1], [0.5, 0.5])
    assert len(t) == 1 and t["n"].iloc[0] == 2 and t["observed_rate"].iloc[0] == 0.5
