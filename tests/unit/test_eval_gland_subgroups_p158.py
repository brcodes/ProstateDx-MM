"""Gland metrics, subgroup analyses, Prostate158 rules (ADR-0007) and figure smoke tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from prostatedx.evaluate import plots
from prostatedx.evaluate.calibration import reliability_curve
from prostatedx.evaluate.decision_curve import decision_curve
from prostatedx.evaluate.gland import bland_altman, dice, hd95, segmentation_metrics, volume_ml
from prostatedx.evaluate.prostate158 import (
    CASE_TARGET_NAME,
    CaseLevelNotPermittedError,
    case_level_external,
    gland_external,
    inter_reader_ceiling,
    lesion_external,
    whole_gland_from_anatomy,
)
from prostatedx.evaluate.subgroups import (
    PSA_EDGES,
    band,
    descriptive_by,
    pirads3_delta_auroc,
    subgroup_auroc,
    subgroup_delta_auroc,
)

SPACING = (3.0, 0.5, 0.5)  # (z, y, x) mm


def _cube(shape: tuple[int, int, int] = (16, 40, 40), z0: int = 2, size: int = 8) -> np.ndarray:
    m = np.zeros(shape, dtype=bool)
    m[z0 : z0 + size, 10 : 10 + 2 * size, 10 : 10 + 2 * size] = True
    return m


# --- gland ----------------------------------------------------------------------------------


def test_volume_ml_known_answer() -> None:
    # 8 x 16 x 16 voxels of 3.0 x 0.5 x 0.5 mm = 2048 * 0.75 mm^3 = 1536 mm^3 = 1.536 mL
    assert volume_ml(_cube(), SPACING) == pytest.approx(1.536)


def test_dice_known_answers() -> None:
    a = _cube()
    assert dice(a, a) == 1.0
    assert dice(a, np.zeros_like(a)) == 0.0
    assert dice(np.zeros_like(a), np.zeros_like(a)) == 1.0
    b = _cube(z0=6)  # overlaps 4 of 8 slices
    assert dice(a, b) == pytest.approx(0.5)


def test_hd95_shift_along_z_is_slice_spacing() -> None:
    a, b = _cube(z0=2), _cube(z0=3)  # shifted by one slice = 3.0 mm
    assert hd95(a, a, SPACING) == 0.0
    assert hd95(a, b, SPACING) == pytest.approx(3.0)
    assert np.isnan(hd95(a, np.zeros_like(a), SPACING))


def test_segmentation_metrics_keys() -> None:
    m = segmentation_metrics(_cube(), _cube(), SPACING)
    assert m["dice"] == 1.0 and m["volume_pred_ml"] == m["volume_ref_ml"]


def test_bland_altman_known_answer() -> None:
    ref = np.array([30.0, 40.0, 50.0, 60.0, 70.0])
    method = ref + np.array([1.0, 3.0, 2.0, 4.0, 5.0])  # differences: mean 3, SD sqrt(2.5)
    ba = bland_altman(method, ref)
    sd = np.sqrt(2.5)
    assert ba["bias"] == pytest.approx(3.0)
    assert ba["sd"] == pytest.approx(sd)
    assert ba["loa_lower"] == pytest.approx(3.0 - 1.959964 * sd, abs=1e-5)
    assert ba["bias_lo"] == pytest.approx(3.0 - 2.776445 * sd / np.sqrt(5), abs=1e-5)
    assert ba["n"] == 5 and ba["n_dropped"] == 0


def test_bland_altman_log_scale_and_missing() -> None:
    ref = np.array([30.0, 40.0, np.nan, 60.0, 70.0])
    ba = bland_altman(ref * 1.1, ref, log=True)
    assert ba["bias_ratio"] == pytest.approx(1.1)
    assert ba["n_dropped"] == 1


# --- subgroups ------------------------------------------------------------------------------


def _frame(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    return pd.DataFrame(
        {
            "label": y,
            "patient_id": np.arange(n),
            "image_only": y * 0.5 + rng.normal(size=n),
            "multimodal": y * 1.5 + rng.normal(size=n),
            "pirads": rng.choice([1, 2, 3, 4, 5], n),
            "psa": np.where(rng.random(n) < 0.05, np.nan, rng.lognormal(2, 0.6, n)),
            "center": rng.choice(["A", "B"], n),
        }
    )


def test_band_labels() -> None:
    b = band(pd.Series([3.0, 4.0, 12.0, 25.0, np.nan]), PSA_EDGES)
    assert b.tolist() == ["<4", "4-<10", "10-<20", ">=20", "missing"]


def test_subgroup_auroc_and_small_strata() -> None:
    df = _frame()
    df.loc[:4, "center"] = "tiny"
    t = subgroup_auroc(df, "center", "multimodal", np.random.default_rng(0), n_boot=50)
    assert set(t["stratum"]) == {"A", "B", "tiny"}
    tiny = t.set_index("stratum").loc["tiny"]
    assert bool(tiny["too_small"]) and np.isnan(tiny["estimate"])
    a = t.set_index("stratum").loc["A"]
    assert a["lo"] <= a["estimate"] <= a["hi"]


def test_subgroup_delta_by_psa_availability() -> None:
    df = _frame()
    df["psa_available"] = df["psa"].notna()
    t = subgroup_delta_auroc(
        df, "psa_available", "image_only", "multimodal", np.random.default_rng(0), n_boot=50
    )
    row = t.set_index("stratum").loc[True]
    assert row["delta"] == pytest.approx(row["auroc_b"] - row["auroc_a"])


def test_pirads3_analysis_is_stratification_only() -> None:
    df = _frame(1500)
    r = pirads3_delta_auroc(df, "image_only", "multimodal", np.random.default_rng(0), n_boot=50)
    assert r["stratification_only"] is True
    assert r["n"] == int((df["pirads"] == 3).sum())
    assert r["delta"] > 0
    # PI-RADS is never used as a score: the result has no PI-RADS AUROC
    assert not any("pirads_auroc" in k for k in r)


def test_descriptive_by_has_no_auroc() -> None:
    df = _frame()
    df["histopath_type"] = np.where(df["label"] == 1, "MRBx", "none")
    t = descriptive_by(df, "histopath_type", "multimodal")
    assert t["descriptive_only"].all()
    assert not any("auroc" in c or c == "estimate" for c in t.columns)


# --- Prostate158 (ADR-0007) -----------------------------------------------------------------


def test_whole_gland_is_union_of_zones() -> None:
    anatomy = np.zeros((2, 4, 4), np.uint8)
    anatomy[0, :2] = 1
    anatomy[1, 2:] = 2
    assert whole_gland_from_anatomy(anatomy).sum() == 16


def test_gland_external_perfect_prediction() -> None:
    cube = _cube()
    anatomy = cube.astype(np.uint8)
    anatomy[cube & (np.indices(cube.shape)[2] < 18)] = 2
    cases = [(f"{i:03d}", cube, anatomy, SPACING) for i in range(5)]
    r = gland_external(cases, np.random.default_rng(0), n_boot=20)
    assert r["mean_dice"]["estimate"] == 1.0
    assert r["volume_bland_altman_ml"]["bias"] == 0.0


def test_lesion_external_and_reader_ceiling() -> None:
    les = np.zeros((6, 16, 16), np.uint8)
    les[1:3, 2:5, 2:5] = 1
    empty = np.zeros_like(les)
    det_hit = les.astype(np.float32) * 0.8
    r = lesion_external(
        [det_hit, empty.astype(np.float32)],
        [les, empty],
        ["020", "021"],
        np.random.default_rng(0),
        fp_per_case=(0.5,),
        n_boot=20,
    )
    assert r["target"] == "pirads4plus_lesion_detection"
    assert r["lesion_ap"]["estimate"] == pytest.approx(1.0)
    assert r["sens_at_0.5_fp"]["estimate"] == 1.0
    ceil = inter_reader_ceiling([les, empty], [les, empty], ["020", "021"])
    assert ceil["reader2_sensitivity_vs_reader1"] == 1.0
    assert ceil["reader2_fp_per_case_vs_reader1"] == 0.0


def test_case_level_external_requires_audit_gate() -> None:
    y = np.array([1, 0] * 20)
    p = np.where(y == 1, 0.8, 0.2)
    with pytest.raises(CaseLevelNotPermittedError):
        case_level_external(y, p, False, {"sens_0.90": 0.5}, np.random.default_rng(0), 20)
    r = case_level_external(y, p, True, {"sens_0.90": 0.5}, np.random.default_rng(0), 20)
    assert r["target"] == CASE_TARGET_NAME
    assert "cspca" not in r["target"].lower()
    assert r["auroc"]["estimate"] == 1.0


# --- figures (smoke) ------------------------------------------------------------------------


def test_figures_render(tmp_path: Path) -> None:
    df = _frame(300)
    y = df["label"].to_numpy()
    prob = 1 / (1 + np.exp(-df["multimodal"].to_numpy()))
    scores = {"image_only": df["image_only"].to_numpy(), "multimodal": df["multimodal"].to_numpy()}
    band_df = plots.roc_band(
        y, scores["multimodal"], df["patient_id"], np.random.default_rng(0), 30
    )
    outs = [
        plots.plot_roc(y, scores, tmp_path / "roc.png", bands={"multimodal": band_df}),
        plots.plot_pr(y, scores, tmp_path / "pr.png"),
        plots.plot_reliability({"multimodal": reliability_curve(y, prob)}, tmp_path / "rel.png"),
        plots.plot_decision_curve(decision_curve(y, prob), tmp_path / "dca.png"),
        plots.plot_forest(
            subgroup_auroc(df, "center", "multimodal", np.random.default_rng(0), n_boot=20),
            tmp_path / "forest.png",
            reference=0.5,
        ),
    ]
    ref = np.array([30.0, 40.0, 50.0, 60.0, 70.0])
    ba = bland_altman(ref + 2, ref)
    outs.append(plots.plot_bland_altman(ref + 2, ref, ba, tmp_path / "ba.png"))
    for o in outs:
        assert o.exists() and o.stat().st_size > 1000
    with pytest.raises(ValueError):
        plots.plot_roc(y, {k: prob for k in "abcd"}, tmp_path / "x.png")
