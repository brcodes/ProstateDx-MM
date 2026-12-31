"""Across-folds case equations: known answers, fold separation and the refusals."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from prostatedx.data.splits import dev_folds
from prostatedx.evaluate import fusion_nested as fn
from prostatedx.evaluate.fusion_check import CASE_HEAD, LADDER
from prostatedx.utils import test_lock


@pytest.fixture(autouse=True)
def _locked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(test_lock.UNLOCK_ENV, raising=False)


def _fold(
    fold: int, n: int = 120, clinical_signal: float = 2.0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Synthetic out-of-fold table and marksheet rows on real keys of one fold."""
    rng = np.random.default_rng(10 + fold)
    keys = dev_folds()[fold][:n]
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
    oof.attrs["fold"] = fold
    ms = pd.DataFrame(
        {
            "patient_age": rng.normal(65, 7, n),
            "psa": np.exp(rng.normal(2.0 + clinical_signal * y, 0.5)),
            "psad": np.where(y == 1, 9.0, 0.01),  # would give the label away if it were read
            "prostate_volume": np.where(y == 1, 5.0, 500.0),
            "case_csPCa": np.where(y == 1, "YES", "NO"),
        },
        index=oof.index,
    )
    return oof, ms


def _three(clinical_signal: float = 2.0) -> tuple[dict[int, pd.DataFrame], pd.DataFrame]:
    parts = [_fold(f, clinical_signal=clinical_signal) for f in (1, 2, 3)]
    return {int(o.attrs["fold"]): o for o, _ in parts}, pd.concat([m for _, m in parts])


def test_planted_gain_is_found_across_folds() -> None:
    folds, ms = _three()
    out = fn.summarize(fn.nested_scores(folds, ms), np.random.default_rng(0), n_boot=30)
    assert out["folds"] == [1, 2, 3]
    assert set(out["auroc"]) == {CASE_HEAD, *(r.name for r in LADDER)}
    primary = out["delta_auroc"][out["primary"]]
    assert primary["delta"] > 0.03
    assert primary["reading"] == "gain"
    image = out["auroc"]["image"]
    assert image["mean_of_folds"] == pytest.approx(np.mean(list(image["per_fold"].values())))
    assert image["lo"] <= image["mean_of_folds"] <= image["hi"]
    assert image["mean_of_folds"] < 0.95  # the report columns were not read
    assert [k for k, v in out["delta_auroc"].items() if "reading" in v] == [out["primary"]]


def test_no_planted_gain_is_not_read_as_gain() -> None:
    folds, ms = _three(clinical_signal=0.0)
    out = fn.summarize(fn.nested_scores(folds, ms), np.random.default_rng(0), n_boot=30)
    assert out["delta_auroc"][out["primary"]]["reading"] == "undetermined"


def test_a_fold_never_fits_its_own_equation() -> None:
    """Flipping every label of fold 1 must not change fold 1's own scores."""
    folds, ms = _three()
    before = fn.nested_scores(folds, ms)[1][2]["image_clinical_psad"]
    flipped = {f: o.copy() for f, o in folds.items()}
    for f, o in folds.items():
        flipped[f].attrs["fold"] = o.attrs["fold"]
    flipped[1]["y"] = 1 - flipped[1]["y"]
    ms2 = ms.copy()
    ms2.loc[flipped[1].index, "case_csPCa"] = np.where(flipped[1]["y"] == 1, "YES", "NO")
    after = fn.nested_scores(flipped, ms2)
    assert np.array_equal(before, after[1][2]["image_clinical_psad"])
    assert not np.array_equal(
        fn.nested_scores(folds, ms)[2][2]["image_clinical_psad"], after[2][2]["image_clinical_psad"]
    )


def test_comparator_head_is_paired_by_study() -> None:
    folds, ms = _three()
    compare = {f: o.sample(frac=1.0, random_state=0) for f, o in folds.items()}
    out = fn.summarize(fn.nested_scores(folds, ms, compare), np.random.default_rng(0), n_boot=10)
    head, other = out["auroc"][CASE_HEAD], out["auroc"][fn.COMPARE_HEAD]
    assert other["mean_of_folds"] == pytest.approx(head["mean_of_folds"])
    assert f"image_minus_{fn.COMPARE_HEAD}" in out["delta_auroc"]

    del compare[3]
    with pytest.raises(ValueError, match="comparator run of fold 3"):
        fn.nested_scores(folds, ms, compare)


def _run(tmp_path: Path, name: str, oof: pd.DataFrame) -> Path:
    d = tmp_path / name
    d.mkdir()
    oof.to_csv(d / "oof.csv")
    return d


def test_load_folds_refusals(tmp_path: Path) -> None:
    a, _ = _fold(1, n=20)
    b, _ = _fold(2, n=20)
    assert list(fn.load_folds([_run(tmp_path, "b", b), _run(tmp_path, "a", a)])) == [1, 2]
    with pytest.raises(ValueError, match="more than once"):
        fn.load_folds([tmp_path / "a", _run(tmp_path, "a2", a)])
    with pytest.raises(ValueError, match="at least two"):
        fn.load_folds([tmp_path / "a"])


def test_label_mismatch_is_refused() -> None:
    folds, ms = _three()
    folds[2].loc[folds[2].index[0], "y"] = 1 - folds[2].loc[folds[2].index[0], "y"]
    with pytest.raises(ValueError, match="labels"):
        fn.nested_scores(folds, ms)
