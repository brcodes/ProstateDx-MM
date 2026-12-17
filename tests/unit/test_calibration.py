"""Platt scaling: parameter recovery, input checks, persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from prostatedx.train.calibration import CalibrationError, PlattCalibrator


def _simulate(a: float, b: float, n: int = 20000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 2, n)
    p = 1 / (1 + np.exp(-(a * x + b)))
    return x, (rng.uniform(size=n) < p).astype(int)


def test_recovers_known_parameters() -> None:
    x, y = _simulate(0.5, -1.0)
    cal = PlattCalibrator.fit(x, y)
    assert cal.a == pytest.approx(0.5, abs=0.03)
    assert cal.b == pytest.approx(-1.0, abs=0.05)
    assert cal.n == len(x) and cal.n_pos == int(y.sum())


def test_calibrated_mean_matches_prevalence() -> None:
    x, y = _simulate(2.0, 0.5, seed=3)
    cal = PlattCalibrator.fit(x, y)
    assert cal.predict(x).mean() == pytest.approx(y.mean(), abs=1e-6)  # MLE score equation


def test_smoothed_targets_keep_separable_data_finite() -> None:
    x = np.array([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0])
    y = np.array([0, 0, 0, 1, 1, 1])
    cal = PlattCalibrator.fit(x, y, smoothed_targets=True)
    assert np.isfinite(cal.a) and 0 < cal.a < 50


@pytest.mark.parametrize(
    ("x", "y"),
    [([0.1, 0.2], [1, 1]), ([np.nan, 0.2], [0, 1]), ([0.1, 0.2], [0, 2]), ([], [])],
)
def test_rejects_bad_input(x: list[float], y: list[int]) -> None:
    with pytest.raises(CalibrationError):
        PlattCalibrator.fit(x, y)


def test_save_load_roundtrip(tmp_path: Path) -> None:
    x, y = _simulate(1.0, 0.0, n=500)
    cal = PlattCalibrator.fit(x, y)
    cal.save(tmp_path / "platt.json")
    assert PlattCalibrator.load(tmp_path / "platt.json") == cal


def test_damped_newton_converges_where_full_steps_diverge() -> None:
    # optimum is a = b = 0; undamped Newton runs away to a slope of ~3e5 here
    x = np.array([-6.0, -4.0, -2.0, 2.0, 4.0, 6.0])
    y = np.array([1, 0, 0, 1, 1, 0])
    cal = PlattCalibrator.fit(x, y)
    assert abs(cal.a) < 1e-6 and abs(cal.b) < 1e-6


def test_separable_data_without_smoothing_is_rejected() -> None:
    with pytest.raises(CalibrationError, match="converge"):
        PlattCalibrator.fit([-3.0, -1.0, 1.0, 3.0], [0, 0, 1, 1])
