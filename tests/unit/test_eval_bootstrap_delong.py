"""Patient-clustered bootstrap and DeLong: known answers on synthetic predictions."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from prostatedx.evaluate.bootstrap import (
    bootstrap_metric,
    bootstrap_p_value,
    bootstrap_statistic,
    cluster_members,
    cluster_resamples,
    paired_bootstrap_delta,
)
from prostatedx.evaluate.delong import delong_auc_ci, delong_covariance, delong_paired_test
from prostatedx.evaluate.metrics import METRICS, cluster_bootstrap_ci


def _synthetic(n: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    weak = y * 0.3 + rng.normal(size=n)
    strong = y * 1.5 + rng.normal(size=n)
    return y, weak, strong


def test_cluster_members_groups_rows_by_patient() -> None:
    members = cluster_members(np.array(["b", "a", "b", "c", "a"]))
    assert [m.tolist() for m in members] == [[1, 4], [0, 2], [3]]


def test_resamples_keep_patients_whole() -> None:
    groups = np.repeat(np.arange(50), 2)  # every patient has two studies: rows 2k, 2k+1
    for idx in cluster_resamples(groups, np.random.default_rng(0), 20):
        assert len(idx) == 100
        pairs = idx.reshape(-1, 2)
        assert np.all(groups[pairs[:, 0]] == groups[pairs[:, 1]])


def test_clustered_ci_is_wider_for_duplicated_patients() -> None:
    """Duplicating each study under one patient adds no information; the clustered CI must be
    as wide as for the original data (a naive study-level bootstrap would shrink it)."""
    y, _, s = _synthetic(200)
    once = bootstrap_metric(y, s, np.arange(200), METRICS["auroc"], np.random.default_rng(1), 200)
    y2, s2, g2 = np.repeat(y, 2), np.repeat(s, 2), np.repeat(np.arange(200), 2)
    twice = bootstrap_metric(y2, s2, g2, METRICS["auroc"], np.random.default_rng(1), 200)
    assert twice.estimate == pytest.approx(once.estimate)
    assert (twice.lo, twice.hi) == pytest.approx((once.lo, once.hi))  # same patients drawn
    naive = bootstrap_metric(
        y2, s2, np.arange(400), METRICS["auroc"], np.random.default_rng(1), 200
    )
    assert (naive.hi - naive.lo) < (twice.hi - twice.lo)


def test_legacy_wrapper_matches_new_api() -> None:
    y, _, s = _synthetic()
    g = np.arange(len(y)) // 2
    a = cluster_bootstrap_ci(y, s, g, METRICS["auroc"], np.random.default_rng(3), 100)
    b = bootstrap_metric(y, s, g, METRICS["auroc"], np.random.default_rng(3), 100)
    assert a == (b.estimate, b.lo, b.hi)


def test_paired_delta_identical_scores_is_zero_with_p_one() -> None:
    y, w, _ = _synthetic()
    d = paired_bootstrap_delta(
        y, w, w, np.arange(len(y)), METRICS["auroc"], np.random.default_rng(0), 200
    )
    assert d.delta == 0.0 and d.lo == 0.0 and d.hi == 0.0
    assert d.p_value == 1.0


def test_paired_delta_detects_clear_difference() -> None:
    y, w, s = _synthetic()
    d = paired_bootstrap_delta(
        y, w, s, np.arange(len(y)), METRICS["auroc"], np.random.default_rng(0), 300
    )
    assert d.delta == pytest.approx(roc_auc_score(y, s) - roc_auc_score(y, w))
    assert d.lo > 0 and d.p_value < 0.01


def test_bootstrap_p_value_known_answers() -> None:
    assert bootstrap_p_value([1, 2, 3, 4]) == 0.0
    assert bootstrap_p_value([-1, 1, 2, 3]) == 0.5  # 2 * min(1/4, 3/4)
    assert bootstrap_p_value([]) != bootstrap_p_value([])  # NaN


def test_bootstrap_statistic_mean_of_constant() -> None:
    v = np.full(30, 7.0)
    e = bootstrap_statistic(
        30, np.arange(30), lambda i: float(v[i].mean()), np.random.default_rng(0), 50
    )
    assert (e.estimate, e.lo, e.hi, e.n_used) == (7.0, 7.0, 7.0, 50)


# --- DeLong ---------------------------------------------------------------------------------


def _naive_delong(y: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    """O(m*n) DeLong structural components, straight from the 1988 paper."""
    x, z = s[y == 1], s[y == 0]
    psi = (x[:, None] > z[None, :]).astype(float) + 0.5 * (x[:, None] == z[None, :])
    v10, v01 = psi.mean(axis=1), psi.mean(axis=0)
    var = v10.var(ddof=1) / len(x) + v01.var(ddof=1) / len(z)
    return float(psi.mean()), float(var)


def test_delong_matches_naive_definition_with_ties() -> None:
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, 120)
    s = np.round(y * 0.8 + rng.normal(size=120), 1)  # rounding creates ties
    auc_naive, var_naive = _naive_delong(y, s)
    aucs, cov = delong_covariance(y, s)
    assert aucs[0] == pytest.approx(auc_naive)
    assert aucs[0] == pytest.approx(roc_auc_score(y, s))
    assert cov[0, 0] == pytest.approx(var_naive)


def test_delong_hand_example() -> None:
    """Positives [3, 2], negatives [1, 2]: psi = [[1, 1], [1, 0.5]] -> AUC 0.875.
    V10 = [1, 0.75] (var 0.03125), V01 = [1, 0.75] (var 0.03125); var = 0.03125/2 * 2."""
    aucs, cov = delong_covariance(np.array([1, 1, 0, 0]), np.array([3.0, 2.0, 1.0, 2.0]))
    assert aucs[0] == pytest.approx(0.875)
    assert cov[0, 0] == pytest.approx(0.03125)


def test_delong_paired_identical_and_ci() -> None:
    y, w, s = _synthetic()
    same = delong_paired_test(y, s, s)
    assert same.delta == 0.0 and same.p_value == 1.0
    diff = delong_paired_test(y, w, s)
    assert diff.p_value < 0.01 and diff.lo > 0
    ci = delong_auc_ci(y, s)
    assert ci["lo"] < ci["auroc"] < ci["hi"]


def test_delong_and_bootstrap_variances_agree_for_independent_studies() -> None:
    y, _, s = _synthetic(600, seed=2)
    _, cov = delong_covariance(y, s)
    e = bootstrap_metric(y, s, np.arange(600), METRICS["auroc"], np.random.default_rng(0), 500)
    boot_se = (e.hi - e.lo) / (2 * 1.96)
    assert boot_se == pytest.approx(np.sqrt(cov[0, 0]), rel=0.2)


def test_delong_needs_both_classes() -> None:
    with pytest.raises(ValueError):
        delong_covariance(np.ones(5), np.arange(5.0))


def test_delong_rejects_singleton_class() -> None:
    """One study in a class makes the covariance undefined, not zero."""
    with pytest.raises(ValueError):
        delong_paired_test(np.array([1, 0]), np.array([0.9, 0.1]), np.array([0.1, 0.9]))
    with pytest.raises(ValueError):
        delong_auc_ci(np.array([1, 0, 0, 0]), np.array([0.9, 0.1, 0.2, 0.3]))
