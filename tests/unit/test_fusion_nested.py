"""Across-folds case equations: known answers, fold separation and the refusals."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from prostatedx.data.marksheet import EXPECTED_COLUMNS
from prostatedx.data.splits import dev_folds
from prostatedx.evaluate import fusion_nested as fn
from prostatedx.evaluate.fusion_check import CASE_HEAD, LADDER, PRIMARY_RUN
from prostatedx.utils import provenance, test_lock
from prostatedx.utils.logging import _JsonFormatter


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
    head = out["headline"]
    assert head["folds"] == [1, 2, 3]
    assert set(head["auroc"]) == {CASE_HEAD, fn.PSA_FALLBACK, *(r.name for r in LADDER)}
    primary = head["delta_auroc"][out["primary"]]
    assert primary["delta"] > 0.03
    assert primary["reading"] == "gain"
    image = head["auroc"]["image"]
    per_fold = [v["auroc"]["image"] for v in out["per_fold"].values()]
    assert image["mean_of_folds"] == pytest.approx(np.mean(per_fold))
    assert image["lo"] <= image["mean_of_folds"] <= image["hi"]
    assert image["mean_of_folds"] < 0.95  # the report columns were not read
    assert [k for k, v in head["delta_auroc"].items() if "reading" in v] == [out["primary"]]
    assert all("reading" not in v for v in out["all_folds_secondary"]["delta_auroc"].values())


def test_no_planted_gain_is_not_read_as_gain() -> None:
    """Without signal the larger equation can only lose: never ``gain`` (it may read ``lower``)."""
    folds, ms = _three(clinical_signal=0.0)
    out = fn.summarize(fn.nested_scores(folds, ms), np.random.default_rng(0), n_boot=30)
    assert out["headline"]["delta_auroc"][out["primary"]]["reading"] != "gain"


def test_reading_rule() -> None:
    assert fn.read_interval(0.001, 0.05) == "gain"
    assert fn.read_interval(-0.05, -0.001) == "lower"
    assert fn.read_interval(-0.01, 0.04) == "undetermined"
    assert fn.read_interval(0.0, 0.04) == "undetermined"
    assert fn.read_interval(float("nan"), float("nan")) == "undetermined"


def test_headline_leaves_fold_0_out_of_scoring_but_not_of_fitting() -> None:
    parts = [_fold(f) for f in (0, 1, 2, 3)]
    folds = {int(o.attrs["fold"]): o for o, _ in parts}
    ms = pd.concat([m for _, m in parts])
    data = fn.nested_scores(folds, ms)
    out = fn.summarize(data, np.random.default_rng(0), n_boot=10)
    assert out["headline"]["folds"] == [1, 2, 3]
    assert out["all_folds_secondary"]["folds"] == [0, 1, 2, 3]
    per_fold = [out["per_fold"][str(f)]["auroc"]["image"] for f in (1, 2, 3)]
    assert out["headline"]["auroc"]["image"]["mean_of_folds"] == pytest.approx(np.mean(per_fold))
    without = fn.nested_scores({f: folds[f] for f in (1, 2, 3)}, ms)
    assert not np.array_equal(data[1][2]["image"], without[1][2]["image"])  # fold 0 rows fit


def test_a_fold_never_fits_its_own_equation() -> None:
    """Flipping every label of fold 1 must not change fold 1's own scores."""
    folds, ms = _three()
    before = fn.nested_scores(folds, ms)
    flipped = {f: o.copy() for f, o in folds.items()}
    for f, o in folds.items():
        flipped[f].attrs["fold"] = o.attrs["fold"]
    flipped[1]["y"] = 1 - flipped[1]["y"]
    ms2 = ms.copy()
    ms2.loc[flipped[1].index, "case_csPCa"] = np.where(flipped[1]["y"] == 1, "YES", "NO")
    after = fn.nested_scores(flipped, ms2)
    rung = "image_clinical_psad"
    assert np.array_equal(before[1][2][rung], after[1][2][rung])
    assert not np.array_equal(before[2][2][rung], after[2][2][rung])


def test_intervals_do_not_depend_on_the_comparator() -> None:
    folds, ms = _three()
    alone = fn.summarize(fn.nested_scores(folds, ms), np.random.default_rng(3), n_boot=40)
    both = fn.summarize(fn.nested_scores(folds, ms, folds), np.random.default_rng(3), n_boot=40)
    key = alone["primary"]
    assert alone["headline"]["delta_auroc"][key] == both["headline"]["delta_auroc"][key]


def test_comparator_head_is_paired_by_study() -> None:
    folds, ms = _three()
    compare = {f: o.sample(frac=1.0, random_state=0) for f, o in folds.items()}
    out = fn.summarize(fn.nested_scores(folds, ms, compare), np.random.default_rng(0), n_boot=10)
    auroc = out["headline"]["auroc"]
    assert auroc[fn.COMPARE_HEAD]["mean_of_folds"] == pytest.approx(
        auroc[CASE_HEAD]["mean_of_folds"]
    )
    assert f"{fn.COMPARE_HEAD}_minus_image" in out["headline"]["delta_auroc"]

    with pytest.raises(ValueError, match="exactly the folds"):
        fn.nested_scores(folds, ms, {f: compare[f] for f in (1, 2)})
    short = dict(compare)
    short[3] = compare[3].iloc[1:]
    with pytest.raises(ValueError, match="other studies"):
        fn.nested_scores(folds, ms, short)


def test_missing_psa_falls_back_to_the_image_equation() -> None:
    folds, ms = _three()
    gone = folds[1].index[:15]
    ms.loc[gone, "psa"] = np.nan
    scores = fn.nested_scores(folds, ms)[1][2]
    at = folds[1].index.get_indexer(gone)
    rest = np.setdiff1d(np.arange(len(folds[1])), at)
    assert np.array_equal(scores[fn.PSA_FALLBACK][at], scores["image"][at])
    assert np.array_equal(scores[fn.PSA_FALLBACK][rest], scores["image_clinical_psad"][rest])


def test_single_class_replicates_are_dropped_not_counted() -> None:
    folds, ms = _three()
    data = fn.nested_scores(folds, ms)
    y, groups, scores = data[1]
    keep = np.r_[np.flatnonzero(y == 1)[:1], np.flatnonzero(y == 0)[:8]]
    data[1] = (y[keep], groups[keep], {n: s[keep] for n, s in scores.items()})
    out = fn.summarize(data, np.random.default_rng(0), n_boot=60)
    image = out["headline"]["auroc"]["image"]
    assert image["n_boot"] == 60
    assert 0 < image["n_used"] < 60


def _run(tmp_path: Path, name: str, oof: pd.DataFrame, clinical: bool | None = False) -> Path:
    d = tmp_path / name.split("/")[0] / name.split("/")[-1]
    d.mkdir(parents=True)
    oof.to_csv(d / "oof.csv")
    if clinical is not None:
        prov = {"git_sha": "a" * 40, "git_dirty": False, "seed": 1}
        prov["config"] = {"model": {"clinical": clinical}}
        (d / "provenance.json").write_text(json.dumps(prov))
    return d


def test_load_folds_refusals(tmp_path: Path) -> None:
    a, _ = _fold(1, n=20)
    b, _ = _fold(2, n=20)
    assert list(fn.load_folds([_run(tmp_path, "b", b), _run(tmp_path, "a", a)])) == [1, 2]
    with pytest.raises(ValueError, match="more than once"):
        fn.load_folds([tmp_path / "a" / "a", _run(tmp_path, "a2", a)])
    with pytest.raises(ValueError, match="at least two"):
        fn.load_folds([tmp_path / "a" / "a"])
    locked = a.rename(index={a.index[0]: sorted(test_lock.locked_study_keys())[0]})
    with pytest.raises(test_lock.TestSetLockedError):
        fn.load_folds([_run(tmp_path, "locked", locked), tmp_path / "a" / "a"])


def test_refusals_name_no_study() -> None:
    folds, ms = _three()
    with pytest.raises(ValueError, match="2 studies of fold 2 are not in the marksheet") as err:
        fn.nested_scores(folds, ms.drop(index=folds[2].index[:2]))
    assert folds[2].index[0] not in str(err.value)

    bad = {f: o.copy() for f, o in folds.items()}
    bad[2].loc[bad[2].index[0], "y"] = 1 - bad[2].loc[bad[2].index[0], "y"]
    with pytest.raises(ValueError, match="labels"):
        fn.nested_scores(bad, ms)

    twice = {f: o.copy() for f, o in folds.items()}
    patient = folds[1].index[0].split("_")[0]
    other = next(k for k in dev_folds()[1] if not k.startswith(patient))
    twice[2] = twice[2].rename(index={twice[2].index[0]: f"{patient}_{other.split('_')[1]}"})
    ms2 = pd.concat([ms, ms.iloc[[0]].set_axis(twice[2].index[:1])])
    ms2.loc[twice[2].index[0], "case_csPCa"] = "YES" if twice[2]["y"].iloc[0] == 1 else "NO"
    with pytest.raises(ValueError, match="more than one fold"):
        fn.nested_scores(twice, ms2)


def test_official_conditions() -> None:
    folds = dict.fromkeys(fn.DEV_FOLDS, pd.DataFrame())
    ok = {"git_dirty": False, "clinical_inputs": False}
    runs = [{"run": PRIMARY_RUN, **ok}, *({"run": f"img_fold{f}/r", **ok} for f in (1, 2, 3))]
    fn.check_official(runs, folds)
    with pytest.raises(ValueError, match="each of folds"):
        fn.check_official(runs, {f: folds[f] for f in (1, 2, 3)})
    with pytest.raises(ValueError, match="fold 0 rows must come from"):
        fn.check_official([{"run": "img_fold0/other", **ok}, *runs[1:]], folds)
    with pytest.raises(ValueError, match="not recorded as an image-only"):
        fn.check_official([*runs[:3], {"run": "mm_fold3/r", **ok, "clinical_inputs": True}], folds)
    with pytest.raises(ValueError, match="clean tree"):
        fn.check_official([*runs[:3], {"run": "img_fold3/r", **ok, "git_dirty": True}], folds)


def _marksheet_file(tmp_path: Path, ms: pd.DataFrame) -> Path:
    full = pd.DataFrame({c: None for c in EXPECTED_COLUMNS}, index=range(len(ms)))
    full["patient_id"] = [k.split("_")[0] for k in ms.index]
    full["study_id"] = [k.split("_")[1] for k in ms.index]
    for col in ("patient_age", "psa", "case_csPCa"):
        full[col] = ms[col].to_numpy()
    path = tmp_path / "marksheet.csv"
    full.to_csv(path, index=False)
    return path


def test_main_writes_aggregates_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lines: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            lines.append(self.format(record))

    handler = _Capture()
    handler.setFormatter(_JsonFormatter())
    monkeypatch.setattr(fn.log, "handlers", [*fn.log.handlers, handler])
    folds, ms = _three()
    dirs = [_run(tmp_path, f"img_fold{f}/r1", o) for f, o in folds.items()]
    args = ["--run-dir", *map(str, dirs), "--marksheet", str(_marksheet_file(tmp_path, ms))]
    args += ["--n-boot", "10", "--out", str(tmp_path / "out")]

    def dirty(experiment: str) -> None:
        if experiment != fn.SCRATCH:
            raise provenance.DirtyTreeError("uncommitted changes")

    monkeypatch.setattr(provenance, "require_clean_tree", dirty)
    with pytest.raises(provenance.DirtyTreeError):
        fn.main(args)
    monkeypatch.setattr(provenance, "require_clean_tree", lambda experiment: None)
    with pytest.raises(ValueError, match="each of folds"):  # official: all four folds
        fn.main(args)

    fn.main([*args, "--experiment", fn.SCRATCH])
    (out,) = (tmp_path / "out" / fn.SCRATCH).iterdir()
    assert sorted(p.name for p in out.iterdir()) == [fn.RESULT_FILE, "provenance.json"]
    text = (out / fn.RESULT_FILE).read_text()
    doc = json.loads(text)
    assert doc["headline"]["folds"] == [1, 2, 3]
    assert [r["run"] for r in doc["runs"]] == [f"img_fold{f}/r1" for f in (1, 2, 3)]
    assert all(len(r["oof_sha256"]) == 64 and r["clinical_inputs"] is False for r in doc["runs"])
    assert doc["per_fold"]["1"]["n_psa_missing"] == 0
    logged = "\n".join(lines)
    assert "fusion nested" in logged
    for key in folds[1].index[:5]:
        assert key not in text and key not in logged


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"clinical_inputs": False}, "multimodal"),
        ({"git_dirty": True}, "clean tree"),
        ({"run": "mm_fold0/other"}, "fold 0 comparator"),
    ],
)
def test_official_comparator_conditions(change: dict[str, object], message: str) -> None:
    ok = {"run": fn.COMPARE_RUN, "git_dirty": False, "clinical_inputs": True}
    fn.check_official_compare([ok])
    with pytest.raises(ValueError, match=message):
        fn.check_official_compare([{**ok, **change}])
