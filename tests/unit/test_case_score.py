"""The shared case score equals the fitted pipelines, the torch summary and the fusion features."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from prostatedx.clinical import baseline, case_score
from prostatedx.clinical.case_score import (
    FEATURES,
    IMAGE_EQUATION,
    MRI_ONLY,
    MULTIMODAL,
    MULTIMODAL_EQUATION,
    CaseScoreError,
    CaseScorer,
    Equation,
    NetworkNumbers,
    Scale,
)
from prostatedx.evaluate import fusion_check
from prostatedx.models.prostatedx_mm import ModelConfig, lesion_summary

RUNGS = {r.name: r.features for r in fusion_check.LADDER}


def _table(n: int = 200) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(0)
    y = (rng.random(n) < 0.35).astype(int)
    keys = pd.Index([f"{20000 + i}_{2000000 + i}" for i in range(n)], name="study_key")
    oof = pd.DataFrame(
        {
            "lesion_max_prob": rng.uniform(0.1, 0.9, n) * (0.5 + 0.5 * y),
            "lesion_topk_prob": rng.uniform(0.0, 0.8, n),
            "lesion_volume_ml": rng.exponential(0.5, n),
            "gland_volume_ml": np.r_[0.2, rng.uniform(20, 120, n - 1)],  # one below the floor
        },
        index=keys,
    )
    ms = pd.DataFrame(
        {"patient_age": rng.normal(66, 7, n), "psa": rng.lognormal(2, 0.6, n) * (1 + y)}, index=keys
    )
    ms.loc[keys[5:15], "psa"] = np.nan
    ms.loc[keys[20], "psa"] = 0.0
    return oof, ms, y


def _numbers(row: pd.Series) -> NetworkNumbers:
    return NetworkNumbers(
        *(float(row[c]) for c in ("lesion_max_prob", "lesion_topk_prob", "lesion_volume_ml")),
        float(row["gland_volume_ml"]),
    )


def _scorer() -> tuple[CaseScorer, dict[str, object], pd.DataFrame]:
    oof, ms, y = _table()
    x = fusion_check.build_features(oof, ms)
    models = {
        name: baseline.make_model().fit(x[list(RUNGS[name])], y)
        for name in (IMAGE_EQUATION, MULTIMODAL_EQUATION)
    }
    scorer = CaseScorer(
        equations={k: Equation.from_pipeline(m, RUNGS[k]) for k, m in models.items()},
        scales={
            MRI_ONLY: Scale(1.1, -0.2, {"sens_0.90": -1.0}),
            MULTIMODAL: Scale(0.9, 0.1, {"sens_0.90": -0.5}),
        },
        top_k_fraction=0.001,
        fitted_on={"n": len(y)},
    )
    return scorer, models, x


def test_constants_match_the_fitting_and_training_code() -> None:
    assert case_score.LOG_FLOOR == baseline.LOG_FLOOR
    assert case_score.VOLUME_FLOOR_ML == fusion_check.VOLUME_FLOOR_ML
    assert ModelConfig().top_k_fraction == case_score.TOP_K_FRACTION
    assert case_score.IMAGE_FEATURES == fusion_check.IMAGE
    assert set(FEATURES) == set(RUNGS[MULTIMODAL_EQUATION])


def test_same_scores_as_the_fitted_pipelines_including_missing_values() -> None:
    scorer, models, x = _scorer()
    oof, ms, _ = _table()
    expected = {k: m.decision_function(x[list(RUNGS[k])]) for k, m in models.items()}  # type: ignore[attr-defined]
    for i, key in enumerate(oof.index):
        psa = float(ms.loc[key, "psa"])
        got = scorer.score([_numbers(oof.loc[key])], float(ms.loc[key, "patient_age"]), psa)
        assert got[MRI_ONLY].logit == pytest.approx(expected[IMAGE_EQUATION][i], abs=1e-9)
        used = IMAGE_EQUATION if math.isnan(psa) else MULTIMODAL_EQUATION
        assert got[MULTIMODAL].equation == used
        assert got[MULTIMODAL].logit == pytest.approx(expected[used][i], abs=1e-9)


def test_missing_age_is_imputed_like_the_pipeline() -> None:
    scorer, models, x = _scorer()
    oof, ms, _ = _table()
    x = x.copy()
    x["age"] = np.nan  # never missing when fitted, so there is no flag for it
    want = models[MULTIMODAL_EQUATION].decision_function(x[list(RUNGS[MULTIMODAL_EQUATION])])[0]  # type: ignore[attr-defined]
    got = scorer.score([_numbers(oof.iloc[0])], None, float(ms["psa"].iloc[0]))
    assert got[MULTIMODAL].logit == pytest.approx(want, abs=1e-9)


def test_averaging_networks_is_averaging_their_log_odds() -> None:
    scorer, _, _ = _scorer()
    a, b = NetworkNumbers(0.9, 0.7, 2.0, 30.0), NetworkNumbers(0.2, 0.1, 0.0, 90.0)
    both = scorer.score([a, b], 66.0, 8.0)
    for name in (MRI_ONLY, MULTIMODAL):
        single = [scorer.score([n], 66.0, 8.0)[name].logit for n in (a, b)]
        assert both[name].logit == pytest.approx(np.mean(single), abs=1e-12)


def test_no_psa_uses_the_mri_log_odds_with_the_main_scores_calibration() -> None:
    scorer, _, _ = _scorer()
    n = [NetworkNumbers(0.6, 0.4, 1.0, 50.0)]
    for psa in (None, math.nan):
        got = scorer.score(n, 66.0, psa)
        assert got[MULTIMODAL].logit == got[MRI_ONLY].logit
        assert got[MULTIMODAL].probability == pytest.approx(
            1 / (1 + math.exp(-(0.9 * got[MRI_ONLY].logit + 0.1)))
        )


def test_lesion_summary_matches_the_network() -> None:
    prob = torch.rand(1, 1, 20, 64, 64, generator=torch.Generator().manual_seed(1)) ** 4
    want = lesion_summary(prob, 0.001, 0.00075)[0].numpy()
    got = case_score.summarize_lesion_map(prob[0, 0].numpy(), 0.00075)
    np.testing.assert_allclose(got, want, rtol=1e-4)
    assert case_score.summarize_lesion_map(np.full((2, 4, 4), 0.3), 1.0)[2] == 0.0


def test_file_round_trip_keeps_every_digit(tmp_path: Path) -> None:
    scorer, _, _ = _scorer()
    scorer.save(tmp_path / "equations.json")
    again = CaseScorer.load(tmp_path / "equations.json")
    n = [NetworkNumbers(0.6, 0.4, 1.0, 50.0)]
    assert again.score(n, 66.0, 8.0) == scorer.score(n, 66.0, 8.0)


def test_a_study_on_the_cutoff_is_called() -> None:
    scorer, _, _ = _scorer()
    n = [NetworkNumbers(0.6, 0.4, 1.0, 50.0)]
    logit = scorer.score(n, 66.0, 8.0)[MULTIMODAL].logit
    scales = {**scorer.scales, MULTIMODAL: Scale(1.0, 0.0, {"at": logit, "above": logit + 1e-9})}
    on = CaseScorer(scorer.equations, scales, 0.001, {})
    assert on.score(n, 66.0, 8.0)[MULTIMODAL].called == {"at": True, "above": False}


def test_unusable_inputs_are_refused() -> None:
    scorer, _, _ = _scorer()
    with pytest.raises(CaseScoreError):
        scorer.score([], 66.0, 8.0)
    with pytest.raises(CaseScoreError):
        scorer.score([NetworkNumbers(math.nan, 0.4, 1.0, 50.0)], 66.0, 8.0)
    with pytest.raises(CaseScoreError):
        Scale(-1.0, 0.0, {})
    with pytest.raises(CaseScoreError):
        CaseScorer.from_dict({**scorer.to_dict(), "schema": 99})
    with pytest.raises(CaseScoreError):  # PSA must never reach the MRI-only score
        CaseScorer(
            {**scorer.equations, IMAGE_EQUATION: scorer.equations[MULTIMODAL_EQUATION]},
            scorer.scales,
            0.001,
            {},
        )
