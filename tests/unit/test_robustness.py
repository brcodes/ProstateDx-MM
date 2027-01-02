"""Robustness checks: known answers on synthetic studies with real development keys."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from prostatedx.data.marksheet import EXPECTED_COLUMNS
from prostatedx.data.splits import dev_folds
from prostatedx.evaluate import robustness as rb
from prostatedx.utils import provenance, test_lock


@pytest.fixture(autouse=True)
def _locked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(test_lock.UNLOCK_ENV, raising=False)
    monkeypatch.setattr(rb, "NOISE_DRAWS", 8)  # speed; the rule's 200 draws are for real runs


def _fold(fold: int, n: int = 150) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(20 + fold)
    keys = dev_folds()[fold][:n]
    y = (rng.random(n) < 0.35).astype(int)
    img = rng.normal(1.2 * y, 1.0)
    oof = pd.DataFrame(
        {
            "y": y,
            "case_logit": img,
            "gland_volume_ml": rng.uniform(25, 90, n),
            "lesion_max_prob": 1 / (1 + np.exp(-img)),
            "lesion_topk_prob": 1 / (1 + np.exp(-(img + rng.normal(0, 0.2, n)))),
            "lesion_volume_ml": np.clip(img, 0, None),
        },
        index=pd.Index(keys, name="study_key"),
    )
    oof.attrs["fold"] = fold
    ms = pd.DataFrame(
        {
            "patient_age": rng.normal(65, 7, n),
            "psa": np.exp(rng.normal(2.0 + 1.0 * y, 0.5)),
            "case_csPCa": np.where(y == 1, "YES", "NO"),
            "case_ISUP": np.where(y == 1, rng.integers(2, 6, n), rng.integers(0, 2, n)),
            "center": rng.choice(["RUMC", "ZGT"], n),
            "histopath_type": np.where((y == 1) | (rng.random(n) < 0.4), "MRBx", None),
        },
        index=oof.index,
    )
    return oof, ms


def _data() -> tuple[dict[int, pd.DataFrame], pd.DataFrame]:
    parts = [_fold(f) for f in (0, 1, 2, 3)]
    return {int(o.attrs["fold"]): o for o, _ in parts}, pd.concat([m for _, m in parts])


def test_scale_input_moves_density_with_psa_and_against_volume() -> None:
    feats = pd.DataFrame(
        {"log_psa": [1.0, np.nan], "log_psad_model": [-2.0, np.nan], "log_volume_model": [3.0, 3.5]}
    )
    psa = rb.scale_input(feats, "psa", 2.0)
    assert psa["log_psa"][0] == pytest.approx(1.0 + np.log(2))
    assert psa["log_psad_model"][0] == pytest.approx(-2.0 + np.log(2))
    assert psa["log_volume_model"][0] == 3.0
    assert np.isnan(psa["log_psa"][1])
    vol = rb.scale_input(feats, "volume", 2.0)
    assert vol["log_volume_model"][0] == pytest.approx(3.0 + np.log(2))
    assert vol["log_psad_model"][0] == pytest.approx(-2.0 - np.log(2))
    assert vol["log_psa"][0] == 1.0
    assert feats["log_psa"][0] == 1.0  # the input frame is not changed
    with pytest.raises(ValueError, match="unknown input"):
        rb.scale_input(feats, "age", 2.0)


def test_cutoffs_come_from_the_other_folds_only() -> None:
    folds, ms = _data()
    fits = rb.fit_folds(folds, ms)
    flipped = {f: o.copy() for f, o in folds.items()}
    flipped[1]["y"] = 1 - flipped[1]["y"]
    ms2 = ms.copy()
    ms2.loc[flipped[1].index, "case_csPCa"] = np.where(flipped[1]["y"] == 1, "YES", "NO")
    again = rb.fit_folds(flipped, ms2)
    assert again[1].thresholds == fits[1].thresholds
    assert np.array_equal(again[1].score("image"), fits[1].score("image"))
    assert again[2].thresholds != fits[2].thresholds


def test_a_common_factor_cannot_change_the_auroc_but_moves_the_calls() -> None:
    folds, ms = _data()
    ms.loc[ms.index[::15], "psa"] = np.nan  # some studies without PSA, as in the real marksheet
    fits = {f: fit for f, fit in rb.fit_folds(folds, ms).items() if f in rb.HEADLINE_FOLDS}
    out = rb.systematic_error(fits)
    for which in rb.INPUTS:
        for factor in rb.FACTORS:
            assert out[which][str(factor)]["delta_auroc"] == pytest.approx(0.0, abs=1e-12)
    low, high = out["psa"]["0.8"], out["psa"]["1.2"]
    assert low["sensitivity"] <= high["sensitivity"]  # PSA is higher in positives here
    assert low["specificity"] >= high["specificity"]
    assert high["share_of_calls_flipped"] > 0
    noisy = rb.random_error(fits, np.random.default_rng(0))["psa"]["0.2"]
    assert noisy["share_of_calls_flipped"]["mean"] > 0


def test_cutoff_reaches_the_target_on_its_fitting_rows() -> None:
    folds, ms = _data()
    fit = rb.fit_folds(folds, ms)[1]
    others = [f for f in folds if f != 1]
    x = pd.concat([rb.build_features(folds[f], ms) for f in others])
    y = np.concatenate([folds[f]["y"].to_numpy() for f in others])
    for name in rb.SCORES:
        called = fit.score(name, x) >= fit.thresholds[name]
        assert called[y == 1].mean() >= rb.TARGET_SENSITIVITY


def test_small_groups_get_no_median_and_the_output_is_strict_json() -> None:
    folds, ms = _data()
    feats = rb.build_features(folds[1], ms)
    one = rb._medians(feats.iloc[:1])
    assert one["n"] == 1 and one["psa_ng_ml"] is None and one["lesion_max_prob"] is None
    assert rb._medians(feats.iloc[: rb.MIN_CELL])["psa_ng_ml"] is not None
    even = pd.DataFrame(
        {
            "log_psa": np.log([1.0, 2.0, 4.0, 16.0, 32.0, 64.0]),
            "log_volume_model": np.log([10.0, 20.0, 40.0, 60.0, 80.0, 100.0]),
            "lesion_max_prob": [0.1, 0.2, 0.3, 0.5, 0.6, 0.7],
        }
    )
    medians = rb._medians(even)  # in original units, not the geometric mean of the middle two
    assert medians["psa_ng_ml"] == pytest.approx(10.0)
    assert medians["model_volume_ml"] == pytest.approx(50.0)
    assert medians["lesion_max_prob"] == pytest.approx(0.4)
    assert rb._medians(feats.iloc[:0]) == {
        "n": 0, "n_with_psa": 0, "psa_ng_ml": None, "model_volume_ml": None, "lesion_max_prob": None
    }  # fmt: skip
    out = rb.strict_json({"a": float("nan"), "b": [1.0, float("inf")], "c": {"d": 2}})
    assert out == {"a": None, "b": [1.0, None], "c": {"d": 2}}
    json.dumps(rb.strict_json(rb.analyse(folds, ms, None, n_boot=5)), allow_nan=False)


def test_qc_table_reader_drops_every_non_development_row(tmp_path: Path) -> None:
    dev, locked = dev_folds()[1][0], sorted(test_lock.locked_study_keys())[0]
    rows = [
        {"study_key": dev, "fold4_locked": "False", "passed": "True", "warnings": "A;B"},
        {"study_key": locked, "fold4_locked": "True", "passed": "True", "warnings": "A"},
        {"study_key": "99999_9999999", "fold4_locked": "False", "passed": "True", "warnings": ""},
    ]
    path = tmp_path / "qc_table.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    qc = rb.read_qc_table(path)
    assert list(qc.index) == [dev]
    assert list(qc.columns) == ["warnings"]


def test_one_class_replicates_are_left_out_of_the_interval() -> None:
    folds, ms = _data()
    fits = {f: fit for f, fit in rb.fit_folds(folds, ms).items() if f in rb.HEADLINE_FOLDS}
    fit = fits[1]
    keep = np.r_[np.flatnonzero(fit.y == 1)[:1], np.flatnonzero(fit.y == 0)[:6]]
    fits[1] = rb.FoldFit(
        fit.y[keep], fit.groups[keep], fit.feats.iloc[keep], fit.models, fit.thresholds
    )
    sens = rb.cutoff_transfer(fits, np.random.default_rng(0), 80)["image"]["sensitivity"]
    assert sens["n_boot"] == 80 and 0 < sens["n_used"] < 80


def test_analyse_known_structure_and_counts() -> None:
    folds, ms = _data()
    qc = pd.DataFrame({"warnings": ""}, index=ms.index)
    qc.loc[qc.index[::2], "warnings"] = "CROP_TRUNCATES_GLAND;OBLIQUE_T2W"
    out = rb.analyse(folds, ms, qc, n_boot=20)
    assert out["folds"] == [1, 2, 3]
    assert out["n_studies"] == 450
    transfer = out["cutoff_transfer"]["image_clinical_psad"]["sensitivity"]
    assert transfer["lo"] <= transfer["mean_of_folds"] <= transfer["hi"]
    assert 0.75 < transfer["mean_of_folds"] <= 1.0  # the cut-off aims at 0.90 on other folds
    assert transfer["n_used"] == 20
    noise = out["random_input_error"]["psa"]
    assert (
        noise["0.2"]["share_of_calls_flipped"]["mean"]
        >= noise["0.1"]["share_of_calls_flipped"]["mean"]
    )
    groups = out["subgroups"]
    assert set(groups["center"]) == {"RUMC", "ZGT"}
    everyone = groups["all_studies"]["all"]
    assert everyone["n"] == 450 and everyone["folds_counted"] == 3
    assert everyone["difference"] == pytest.approx(
        everyone["image_clinical_psad"] - everyone["image"]
    )
    assert sum(v["n"] for v in groups["center"].values()) == 450
    assert groups["verification"]["mri_only"]["n_pos"] == 0
    assert groups["verification"]["mri_only"]["folds_counted"] == 0
    assert np.isnan(groups["verification"]["mri_only"]["image"])
    assert out["n_without_psa_left_out_of_input_error"] == 0
    assert set(groups["qc_OBLIQUE_T2W"]) == {"yes", "no"}
    missed = out["missed_cancers"]
    assert missed["positives"] == out["n_pos"]
    assert sum(v["positives"] for v in missed["by_isup"].values()) == missed["positives"]
    assert (
        sum(v["missed_by_image"] for v in missed["by_isup"].values()) == missed["missed_by_image"]
    )
    assert 0 <= missed["of_those_called_by_multimodal"] <= missed["missed_by_image"]
    assert json.dumps(rb.analyse(folds, ms, qc, n_boot=20)) == json.dumps(out)  # seeded


def test_refusals_name_no_study() -> None:
    folds, ms = _data()
    with pytest.raises(ValueError, match="3 studies of fold 2 are not in the marksheet") as err:
        rb.fit_folds(folds, ms.drop(index=folds[2].index[:3]))
    assert folds[2].index[0] not in str(err.value)
    with pytest.raises(ValueError, match="1 studies are not in the QC table"):
        rb.analyse(
            folds,
            ms,
            pd.DataFrame({"warnings": ""}, index=ms.index.drop(folds[1].index[0])),
            n_boot=5,
        )
    bad = {f: o.copy() for f, o in folds.items()}
    bad[3].loc[bad[3].index[0], "y"] = 1 - bad[3].loc[bad[3].index[0], "y"]
    with pytest.raises(ValueError, match="labels"):
        rb.fit_folds(bad, ms)


def test_main_writes_aggregates_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folds, ms = _data()
    dirs = []
    for f, oof in folds.items():
        d = tmp_path / f"img_fold{f}" / "r1"
        d.mkdir(parents=True)
        oof.to_csv(d / "oof.csv")
        dirs.append(str(d))
    full = pd.DataFrame({c: None for c in EXPECTED_COLUMNS}, index=range(len(ms)))
    full["patient_id"] = [k.split("_")[0] for k in ms.index]
    full["study_id"] = [k.split("_")[1] for k in ms.index]
    for col in ms.columns:
        full[col] = ms[col].to_numpy()
    full.to_csv(tmp_path / "marksheet.csv", index=False)
    qc = pd.DataFrame({"study_key": ms.index, "warnings": "OBLIQUE_T2W"})
    qc.to_csv(tmp_path / "qc_table.csv", index=False)
    args = ["--run-dir", *dirs, "--marksheet", str(tmp_path / "marksheet.csv")]
    args += ["--qc-table", str(tmp_path / "qc_table.csv"), "--n-boot", "5"]
    args += ["--out", str(tmp_path / "out")]
    monkeypatch.setattr(provenance, "require_clean_tree", lambda experiment: None)
    with pytest.raises(ValueError, match="fold 0 rows must come from"):  # not an official set
        rb.main(args)
    rb.main([*args, "--experiment", rb.SCRATCH])
    (out,) = (tmp_path / "out" / rb.SCRATCH).iterdir()
    assert sorted(p.name for p in out.iterdir()) == [rb.RESULT_FILE, "provenance.json"]
    text = (out / rb.RESULT_FILE).read_text()
    doc = json.loads(text)
    assert len(doc["rule"]["qc_table_sha256"]) == 64
    assert len(doc["rule"]["marksheet_sha256"]) == 64
    assert doc["subgroups"]["verification"]["mri_only"]["image"] is None  # strict JSON, no NaN
    assert "NaN" not in text
    assert not any(key in text for key in ms.index)
