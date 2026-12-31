"""Exploratory fusion check: known answers, the pre-specified reading and the refusals."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from prostatedx.data.splits import dev_folds, patient_of
from prostatedx.evaluate import fusion_check as fc
from prostatedx.utils import test_lock
from prostatedx.utils.test_lock import TestSetLockedError


@pytest.fixture(autouse=True)
def _locked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(test_lock.UNLOCK_ENV, raising=False)


def _case(n: int = 240, clinical_signal: float = 2.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic out-of-fold table and marksheet on real fold-0 keys (no real values)."""
    rng = np.random.default_rng(3)
    keys = dev_folds()[0][:n]
    y = (rng.random(n) < 0.3).astype(int)
    img = rng.normal(1.2 * y, 1.0)
    oof = pd.DataFrame(
        {
            "y": y,
            "case_logit": img + rng.normal(0, 2.0, n),
            "gland_volume_ml": rng.uniform(25, 90, n),
            "lesion_max_prob": 1 / (1 + np.exp(-img)),
            "lesion_topk_prob": 1 / (1 + np.exp(-(img + rng.normal(0, 0.2, n)))),
            "lesion_volume_ml": np.clip(img, 0, None),
        },
        index=pd.Index(keys, name="study_key"),
    )
    oof.attrs["fold"] = 0
    psa = np.exp(rng.normal(2.0 + clinical_signal * y, 0.5))
    psa[:5] = np.nan
    ms = pd.DataFrame(
        {
            "patient_age": rng.normal(65, 7, n),
            "psa": psa,
            "psad": np.where(y == 1, 9.0, 0.01),  # would give the label away if it were read
            "prostate_volume": np.where(y == 1, 5.0, 500.0),
            "case_csPCa": np.where(y == 1, "YES", "NO"),
            "histopath_type": np.where((y == 1) | (rng.random(n) < 0.5), "MRBx", None),
        },
        index=oof.index,
    )
    return oof, ms


def test_ladder_finds_a_planted_clinical_gain() -> None:
    oof, ms = _case()
    out = fc.check_run(oof, ms, np.random.default_rng(0), n_boot=20, repeats=1)
    assert set(out["auroc"]) == {fc.CASE_HEAD, *(r.name for r in fc.LADDER)}
    primary = out["delta_auroc"][out["primary"]]
    assert out["primary"] == "image_clinical_psad_minus_image"
    assert primary["delta"] > 0.03
    assert primary["reading"] == "gain"
    assert out["auroc"]["image"]["estimate"] < 0.95  # the report columns were not read
    assert out["n_psa_missing"] == 5
    assert out["n_studies"] == 240
    sec = out["secondary_descriptive"]
    spec = sec["specificity_at_sensitivity"]
    assert spec["target_sensitivity"] == 0.90
    assert spec["estimate_b"] > spec["estimate_a"]
    hist = sec["histology_verified"]
    assert hist["n_pos"] == out["n_pos"]
    assert hist["n_studies"] < out["n_studies"]
    assert set(hist["auroc"]) == set(fc.SUBGROUP_RUNGS)
    assert sec["image_equivocal_third"]["n_studies"] == 80


def test_small_subgroup_is_skipped() -> None:
    y = np.array([1] * 3 + [0] * 30)
    scores = {name: np.linspace(0, 1, 33) for name in fc.SUBGROUP_RUNGS}
    out = fc.describe_subgroup(
        np.ones(33, bool), y, np.arange(33), scores, np.random.default_rng(0), 10
    )
    assert "skipped" in out
    assert "auroc" not in out


def test_specificity_at_target_known_answer() -> None:
    y = np.array([1] * 10 + [0] * 10)
    score = np.concatenate([np.arange(10, 20), np.arange(0, 10) + 2.5])
    # nine of ten positives must be called: threshold 11; negatives below 11 are 2.5 .. 10.5
    assert fc.specificity_at_target(y, score.astype(float)) == pytest.approx(0.9)


def test_no_planted_gain_is_not_read_as_gain() -> None:
    oof, ms = _case(clinical_signal=0.0)
    out = fc.check_run(oof, ms, np.random.default_rng(0), n_boot=20, repeats=1)
    assert out["delta_auroc"][out["primary"]]["reading"] != "gain"


def test_features_use_model_volume_and_never_the_report() -> None:
    oof, ms = _case()
    feats = fc.build_features(oof, ms)
    assert list(feats.columns) == [*fc.IMAGE, *fc.CLINICAL, *fc.DENSITY]
    k = feats.index[10]
    expect = np.log(ms.loc[k, "psa"] / oof.loc[k, "gland_volume_ml"])
    assert feats.loc[k, "log_psad_model"] == pytest.approx(expect)
    assert feats["log_psad_model"].isna().sum() == 5


def test_cross_fitting_is_deterministic_and_keeps_patients_together() -> None:
    oof, ms = _case()
    feats = fc.build_features(oof, ms)[list(fc.IMAGE)]
    y = oof["y"].to_numpy()
    groups = np.array([patient_of(k) for k in oof.index])
    a = fc.cross_fitted_scores(feats, y, groups, repeats=2)
    b = fc.cross_fitted_scores(feats, y, groups, repeats=2)
    assert np.array_equal(a, b)
    assert np.isfinite(a).all()


@pytest.mark.parametrize(
    ("lo", "hi", "reading"),
    [(0.005, 0.05, "gain"), (-0.01, 0.015, "undetermined"), (-0.05, -0.01, "undetermined")],
)
def test_reading_rule_has_no_no_gain_reading(lo: float, hi: float, reading: str) -> None:
    assert fc.read_delta(lo, hi) == reading


def test_only_the_primary_comparison_carries_a_reading() -> None:
    oof, ms = _case()
    out = fc.check_run(oof, ms, np.random.default_rng(0), n_boot=20, repeats=1)
    with_reading = [k for k, v in out["delta_auroc"].items() if "reading" in v]
    assert with_reading == [out["primary"]]


def test_label_mismatch_is_refused() -> None:
    oof, ms = _case()
    oof.loc[oof.index[0], "y"] = 1 - oof.loc[oof.index[0], "y"]
    with pytest.raises(ValueError, match="labels"):
        fc.check_run(oof, ms, np.random.default_rng(0), n_boot=10, repeats=1)


def _write(tmp_path: Path, oof: pd.DataFrame) -> Path:
    path = tmp_path / "oof.csv"
    oof.to_csv(path)
    return path


def test_read_oof_refuses_locked_and_mixed_folds(tmp_path: Path) -> None:
    oof, _ = _case(n=20)
    assert fc.read_oof(_write(tmp_path, oof)).attrs["fold"] == 0

    locked = oof.rename(index={oof.index[0]: sorted(test_lock.locked_study_keys())[0]})
    with pytest.raises(TestSetLockedError):
        fc.read_oof(_write(tmp_path, locked))

    mixed = oof.rename(index={oof.index[0]: dev_folds()[1][0]})
    with pytest.raises(ValueError, match="several folds"):
        fc.read_oof(_write(tmp_path, mixed))

    with pytest.raises(ValueError, match="missing columns"):
        fc.read_oof(_write(tmp_path, oof.drop(columns=["lesion_topk_prob"])))
