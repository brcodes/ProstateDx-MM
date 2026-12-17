"""Clinical-only comparators: leakage guard, fold-4 lock, CV mechanics, PSAD rules."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from prostatedx.clinical.baseline import (
    MODELS,
    clinical_features,
    evaluate,
    psad_rule,
    run_cv,
)
from prostatedx.data.marksheet import LEAKAGE_COLUMNS, load_marksheet
from prostatedx.data.splits import CVSplit
from prostatedx.utils import test_lock
from prostatedx.utils.test_lock import TestSetLockedError


@pytest.fixture(autouse=True)
def _locked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(test_lock.UNLOCK_ENV, raising=False)


def _synthetic(n: int = 200, seed: int = 0) -> tuple[pd.DataFrame, pd.Series, list[CVSplit]]:
    """Synthetic cohort where PSAD carries signal; one study per patient; 4 folds."""
    rng = np.random.default_rng(seed)
    keys = [f"{80000 + i}_{90000 + i}" for i in range(n)]
    y = pd.Series(rng.integers(0, 2, n), index=keys, dtype="int8")
    vol = rng.uniform(25, 90, n)
    psa = np.exp(rng.normal(2.0 + 0.4 * y, 0.5))
    psad = psa / vol * rng.uniform(0.9, 1.1, n)
    psad[rng.random(n) < 0.3] = np.nan  # PSAD often missing, as in the marksheet
    psa[rng.random(n) < 0.05] = np.nan
    feats = pd.DataFrame(
        {
            "age": rng.normal(66, 7, n),
            "log_psa": np.log(psa),
            "log_psad": np.log(psad),
            "log_volume": np.log(vol),
            "psa": psa,
            "psad": psad,
        },
        index=keys,
    )
    folds = np.arange(n) % 4
    splits = [
        CVSplit(k, tuple(np.array(keys)[folds != k]), tuple(np.array(keys)[folds == k]))
        for k in range(4)
    ]
    return feats, y, splits


def test_features_pass_leakage_guard(synthetic_marksheet: Path) -> None:
    f = clinical_features(load_marksheet(synthetic_marksheet))
    assert list(f.columns) == ["age", "log_psa", "log_psad", "log_volume", "psa", "psad"]
    assert not set(f.columns) & LEAKAGE_COLUMNS
    assert np.isnan(f.loc["901_9001", "log_psa"])  # missing stays missing
    assert f.loc["900_9000", "log_psa"] == pytest.approx(np.log(5.0))


def test_features_floor_zero_values(synthetic_marksheet: Path) -> None:
    ms = load_marksheet(synthetic_marksheet)
    ms.loc["900_9000", "psa"] = 0.0
    assert np.isfinite(clinical_features(ms).loc["900_9000", "log_psa"])


def test_oof_covers_every_study_once_and_is_probability() -> None:
    feats, y, splits = _synthetic()
    oof = run_cv(feats, y, splits, MODELS)
    assert sorted(oof.index) == sorted(feats.index)
    for m in MODELS:
        assert oof[m.name].between(0, 1).all()
    assert (oof["y"] == y.loc[oof.index]).all()


def test_oof_prediction_does_not_depend_on_own_label() -> None:
    """Flipping a validation study's label must not change its own OOF prediction."""
    feats, y, splits = _synthetic()
    k = splits[0].val[0]
    a = run_cv(feats, y, splits, MODELS)
    y2 = y.copy()
    y2[k] = 1 - y2[k]
    b = run_cv(feats, y2, splits, MODELS)
    for m in MODELS:
        assert a.loc[k, m.name] == pytest.approx(b.loc[k, m.name])


def test_cv_refuses_locked_studies() -> None:
    feats, y, splits = _synthetic()
    locked_key = sorted(test_lock.locked_study_keys())[0]
    feats.loc[locked_key] = feats.iloc[0]
    y.loc[locked_key] = 0
    bad = [CVSplit(0, (*splits[0].train, locked_key), splits[0].val), *splits[1:]]
    with pytest.raises(TestSetLockedError):
        run_cv(feats, y, bad, MODELS)


def test_psad_rule_refers_missing() -> None:
    psad = pd.Series([0.05, 0.15, 0.30, np.nan])
    assert psad_rule(psad, 0.15).tolist() == [0, 1, 1, 1]


def test_evaluate_structure_and_signal() -> None:
    feats, y, splits = _synthetic(n=400)
    m = evaluate(run_cv(feats, y, splits, MODELS), np.random.default_rng(0), n_boot=50)
    rep = m["models"]["lr_report"]
    lo, hi = rep["auroc"]["ci95"]
    assert lo <= rep["auroc"]["estimate"] <= hi
    assert rep["auroc"]["estimate"] > 0.6  # synthetic PSA/PSAD signal is recovered
    assert set(rep["per_fold_auroc"]) == {0, 1, 2, 3}
    assert set(m["psad_rules"]) == {"psad_ge_0.10", "psad_ge_0.15", "psad_ge_0.20"}
    assert isinstance(m["gate1_sanity"]["all_pass"], bool)
