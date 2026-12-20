"""Automated QC (tier 1, ADR-0013): each check catches its injected fault and stays quiet on a
clean phantom; development folds only; label-blind."""

from __future__ import annotations

import ast
import csv
import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from prostatedx.data.marksheet import EXPECTED_COLUMNS, report_volumes
from prostatedx.data.splits import dev_study_keys
from prostatedx.io.synthetic import PhantomSpec, make_phantom, write_picai_layout
from prostatedx.preprocess import autoqc as aq
from prostatedx.preprocess.run import main as preprocess_main
from prostatedx.utils.test_lock import TestSetLockedError, locked_study_keys

DEV = dev_study_keys()
LOCKED_KEY = sorted(locked_study_keys())[0]
SPACING = (3.0, 0.5, 0.5)
THR = aq.Thresholds()


def ellipsoid(shape=(20, 96, 96), radii=(7.0, 30.0, 34.0), center=None) -> np.ndarray:
    """A smooth one-piece (z, y, x) bool blob, like a gland."""
    c = center or [(n - 1) / 2 for n in shape]
    z, y, x = np.ogrid[: shape[0], : shape[1], : shape[2]]
    return ((z - c[0]) / radii[0]) ** 2 + ((y - c[1]) / radii[1]) ** 2 + (
        (x - c[2]) / radii[2]
    ) ** 2 <= 1.0


def measured(mask: np.ndarray, **extra: object) -> dict:
    m = {"study_key": DEV[0], "shift_inplane_mm": 0.0, "fluid_share": None}
    m.update(aq.mask_form(mask, SPACING))
    if m["n_voxels"]:
        m.update(aq.slice_profile(mask, SPACING, THR.peak_prominence))
    m.update(extra)
    return m


def test_clean_blob_raises_no_flag_and_reports_its_size() -> None:
    mask = ellipsoid()
    m = measured(mask)
    assert aq.flags_for(m, THR) == []
    assert m["n_pieces"] == 1 and m["hole_share"] == 0 and m["n_gap_slices"] == 0
    assert m["n_peaks"] == 1 and m["touches_volume_edge"] == ""
    assert m["volume_ml"] == pytest.approx(mask.sum() * 0.75 / 1000)
    n_z, n_y, n_x = (int(mask.any(axis=ax).sum()) for ax in ((1, 2), (0, 2), (0, 1)))
    assert m["extent_cc_mm"] == n_z * 3.0 and m["extent_ap_mm"] == n_y * 0.5
    assert m["extent_lr_mm"] == n_x * 0.5


@pytest.mark.parametrize(
    ("fault", "flag"),
    [
        ("island", "MASK_FRAGMENTS"),
        ("hole", "MASK_HOLES"),
        ("gap", "MASK_SLICE_GAP"),
        ("edge", "MASK_TOUCHES_VOLUME_EDGE"),
        ("tiny", "VOLUME_IMPLAUSIBLE"),
        ("jump", "SLICE_AREA_JUMP"),
        ("two_peaks", "SLICE_PROFILE_MULTIPEAK"),
        ("step", "SLICE_CENTROID_STEP"),
        ("empty", "MASK_EMPTY"),
    ],
)
def test_each_mask_fault_raises_its_flag(fault: str, flag: str) -> None:
    mask = ellipsoid()
    if fault == "island":
        mask[9:11, 2:22, 2:22] = True  # a second piece, about 3 % of the mask
    elif fault == "hole":
        mask[8:11, 40:56, 40:56] = False  # enclosed
    elif fault == "gap":
        mask[10] = False
    elif fault == "edge":
        mask = ellipsoid(center=(3.0, 47.5, 47.5))
    elif fault == "tiny":
        mask = ellipsoid(radii=(2.0, 10.0, 10.0))
    elif fault == "jump":
        # from one slice to the next the outline shrinks to a fraction of its size
        mask[11:] &= ellipsoid(radii=(7.0, 8.0, 8.0))[9]
    elif fault == "two_peaks":
        mask[10, :, :] &= ellipsoid(radii=(7.0, 12.0, 12.0))[10]  # a waist
    elif fault == "step":
        wide = (20, 96, 160)  # the top slides 13 mm sideways, with room to do so
        mask = ellipsoid(wide, center=(9.5, 47.5, 60.0))
        mask[12:] = ellipsoid(wide, center=(9.5, 47.5, 86.0))[12:]
    elif fault == "empty":
        mask[:] = False
    assert flag in aq.flags_for(measured(mask), THR)


def test_a_sideways_step_across_a_slice_gap_still_counts() -> None:
    wide = (20, 96, 160)
    mask = ellipsoid(wide, center=(9.5, 47.5, 60.0))
    mask[12:] = ellipsoid(wide, center=(9.5, 47.5, 86.0))[12:]
    mask[11] = False
    flags = aq.flags_for(measured(mask), THR)
    assert {"MASK_SLICE_GAP", "SLICE_CENTROID_STEP"} <= set(flags)


def test_fluid_share_finds_a_leak_into_fluid_and_ignores_voxels_outside_the_dwi_fov() -> None:
    mask = ellipsoid()
    adc = np.full(mask.shape, 1300.0, dtype=np.float32)
    valid = np.ones(mask.shape, dtype=bool)
    clean = aq.fluid_shares(adc, mask, valid, THR.fluid_adc, THR.min_slice_voxels)
    assert clean["fluid_share"] == 0 and clean["max_slice_fluid_index"] is None
    assert clean["gland_adc_median"] == 1300
    assert aq.flags_for(measured(mask, **clean), THR) == []
    adc[13:] = 3400.0  # the top slices of the outline sit in urine
    leak = aq.fluid_shares(adc, mask, valid, THR.fluid_adc, THR.min_slice_voxels)
    assert leak["fluid_share"] > THR.max_fluid_share and leak["max_slice_fluid_share"] == 1.0
    assert leak["max_slice_fluid_index"] >= 13
    assert leak["fluid_share_by_slice"][10] == 0 and leak["fluid_share_by_slice"][0] is None
    assert {"FLUID_IN_MASK", "FLUID_IN_SLICE"} <= set(aq.flags_for(measured(mask, **leak), THR))
    valid[13:] = False  # same voxels, but outside the DWI field of view: not measured
    assert aq.fluid_shares(adc, mask, valid, THR.fluid_adc, 100)["fluid_share"] == 0
    wrong_units = aq.fluid_shares(adc * 0 + 90.0, mask, valid | True, THR.fluid_adc, 100)
    assert "GLAND_ADC_IMPLAUSIBLE" in aq.flags_for(measured(mask, **wrong_units), THR)


def test_flags_for_report_volume_fill_shift_and_errors() -> None:
    base = measured(ellipsoid())
    assert "VOLUME_VS_REPORT" in aq.flags_for({**base, "volume_vs_report": 2.4}, THR)
    assert "VOLUME_VS_REPORT" not in aq.flags_for({**base, "volume_vs_report": 1.2}, THR)
    assert "FILL_IN_GLAND" in aq.flags_for({**base, "gland_fill_share": 0.03}, THR)
    assert "DWI_SHIFT" in aq.flags_for({**base, "shift_inplane_mm": 3.5}, THR)
    assert "ALIGNMENT_NOT_ESTIMATED" in aq.flags_for({**base, "shift_inplane_mm": None}, THR)
    assert aq.flags_for({"study_key": DEV[0], "error": "boom"}, THR) == ["NOT_MEASURED"]
    assert set(aq.flags_for(base, THR)) <= set(aq.FLAG_HELP)


def test_cohort_outliers_use_median_and_mad() -> None:
    rng = np.random.default_rng(0)
    rows = [{"study_key": DEV[i], "volume_ml": 40 + float(rng.normal(0, 5))} for i in range(60)]
    rows.append({"study_key": DEV[60], "volume_ml": 140.0})
    rows.append({"study_key": DEV[61], "volume_ml": None})
    out = aq.cohort_outliers(rows, THR)
    assert out[DEV[60]] == ["OUTLIER:volume_ml"] and DEV[61] not in out and len(out) <= 2
    assert aq.cohort_outliers(rows[:10], THR) == {}  # too few studies
    same = [{"study_key": DEV[i], "volume_ml": 40.0} for i in range(40)]
    assert aq.cohort_outliers(same, THR) == {}  # MAD of zero
    assert "MAD is zero" in aq.outlier_metrics_skipped(same, THR)["volume_ml"]
    rows.append({"study_key": DEV[62], "volume_ml": float("nan")})  # ignored, not poisoning
    assert aq.cohort_outliers(rows, THR)[DEV[60]] == ["OUTLIER:volume_ml"]
    assert "volume_ml" not in aq.outlier_metrics_skipped(rows, THR)


@pytest.fixture(scope="module")
def archive(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("autoqc")
    img, gl, pre = root / "img", root / "gland", root / "pre"
    for i, key in enumerate((DEV[0], DEV[1], LOCKED_KEY)):
        write_picai_layout(make_phantom(PhantomSpec(key=key, seed=i)), img, gl)
    # a third development study whose HBV (only) has a field of view that cuts the gland
    cut = make_phantom(PhantomSpec(key=DEV[2], seed=7))
    assert cut.hbv is not None
    write_picai_layout(dataclasses.replace(cut, hbv=cut.hbv[:41, :, :]), img, gl)
    preprocess_main(
        ["--images-dir", str(img), "--gland-dir", str(gl), "--out-dir", str(pre), "--in-process"]
    )
    ms = root / "marksheet.csv"
    with ms.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=EXPECTED_COLUMNS)
        w.writeheader()
        for key, vol in ((DEV[0], 26.0), (DEV[1], 80.0), (DEV[2], 25.0), (LOCKED_KEY, 30.0)):
            pid, sid = key.split("_")
            w.writerow({"patient_id": pid, "study_id": sid, "prostate_volume": vol})
    return {"img": img, "gland": gl, "pre": pre, "root": root, "marksheet": ms}


def test_alignment_estimate_recovers_a_known_shift(archive: dict[str, Path]) -> None:
    from prostatedx.preprocess.spotcheck import PreprocessConfig, load_crop

    v = load_crop(archive["pre"], DEV[0], PreprocessConfig())
    t2w, adc = v.channels["t2w"], v.channels["adc"]
    still = aq.estimate_inplane_shift(t2w, adc, v.gland, v.spacing_zyx)
    assert still["shift_inplane_mm"] < 0.5
    moved = aq.estimate_inplane_shift(
        t2w, np.roll(adc, (-6, 8), axis=(1, 2)), v.gland, v.spacing_zyx
    )  # 8 voxels in x = 4 mm, -6 in y = -3 mm
    assert moved["shift_x_mm"] == pytest.approx(4.0, abs=0.5)
    assert moved["shift_y_mm"] == pytest.approx(-3.0, abs=0.5)
    assert moved["shift_inplane_mm"] > THR.max_shift_mm
    again = aq.estimate_inplane_shift(
        t2w, np.roll(adc, (-6, 8), axis=(1, 2)), v.gland, v.spacing_zyx
    )
    assert again == moved  # deterministic
    none = aq.estimate_inplane_shift(t2w, adc, np.zeros_like(v.gland), v.spacing_zyx)
    assert none["shift_inplane_mm"] is None


def test_run_measures_dev_studies_only_and_resumes(
    archive: dict[str, Path], tmp_path: Path
) -> None:
    out = tmp_path / "qc"
    args = [
        "--pre-dir", str(archive["pre"]), "--images-dir", str(archive["img"]),
        "--gland-dir", str(archive["gland"]), "--out-dir", str(out),
        "--marksheet", str(archive["marksheet"]),
    ]  # fmt: skip
    assert aq.main(args) == 0
    rows = {r["study_key"]: r for r in csv.DictReader((out / "qc_auto.csv").open())}
    assert set(rows) == {DEV[0], DEV[1], DEV[2]}  # the fold-4 study is never measured
    # HBV alone is cut: the fill check looks at both diffusion images
    assert rows[DEV[2]]["flags"] == "FILL_IN_GLAND"
    assert float(rows[DEV[2]]["gland_fill_share_adc"]) == 0
    assert float(rows[DEV[2]]["gland_fill_share_hbv"]) > THR.max_gland_fill_share
    assert rows[DEV[0]]["flags"] == "" and float(rows[DEV[0]]["volume_ml"]) == pytest.approx(
        25, abs=1
    )
    assert float(rows[DEV[0]]["volume_vs_report"]) == pytest.approx(25 / 26, abs=0.05)
    assert rows[DEV[1]]["flags"] == "VOLUME_VS_REPORT"  # the report says 80 mL
    assert 1000 < float(rows[DEV[0]]["gland_adc_median"]) < 1600
    summary = json.loads((out / "summary.json").read_text())
    assert summary["n_studies"] == 3
    assert summary["flag_counts"] == {"FILL_IN_GLAND": 1, "VOLUME_VS_REPORT": 1}
    assert summary["n_with_report_volume"] == 3 and summary["label_blind"] is True
    assert set(summary["outlier_metrics_skipped"]) == set(aq.OUTLIER_METRICS)  # 3 studies
    # the summary is the aggregate meant for git: no study key in it
    assert DEV[0] not in json.dumps(summary) and LOCKED_KEY not in (out / "index.html").read_text()
    assert not (out / "studies" / f"{LOCKED_KEY}.json").exists()
    page = (out / "index.html").read_text()
    assert "<script" not in page and "http://" not in page and "https://" not in page
    # resume: finished studies come from the cache
    cache = out / "studies" / f"{DEV[0]}.json"
    doc = json.loads(cache.read_text())
    doc["metrics"]["volume_ml"] = 999.0
    cache.write_text(json.dumps(doc))
    assert aq.main(args) == 0
    (row,) = [r for r in csv.DictReader((out / "qc_auto.csv").open()) if r["study_key"] == DEV[0]]
    assert float(row["volume_ml"]) == 999.0 and "VOLUME_IMPLAUSIBLE" in row["flags"]
    # the report volume is joined on every run, never taken from the cache
    assert aq.main([*args[:-2], "--no-report-volume", "--workers", "2"]) == 0  # spawn pool
    rows = {r["study_key"]: r for r in csv.DictReader((out / "qc_auto.csv").open())}
    assert rows[DEV[1]]["flags"] == "" and rows[DEV[1]]["volume_vs_report"] == ""
    assert aq.main(args) == 0
    rows = {r["study_key"]: r for r in csv.DictReader((out / "qc_auto.csv").open())}
    assert rows[DEV[1]]["flags"] == "VOLUME_VS_REPORT"
    # ... and the cache is not used when the thresholds differ
    new = aq.measure_cached(
        DEV[0], archive["pre"], archive["img"], archive["gland"], out,
        aq.Thresholds(fluid_adc=2600.0), None,
    )  # fmt: skip
    assert new["volume_ml"] == pytest.approx(25, abs=1)


def test_refusals(archive: dict[str, Path], tmp_path: Path) -> None:
    base = [
        "--pre-dir", str(archive["pre"]), "--images-dir", str(archive["img"]),
        "--gland-dir", str(archive["gland"]), "--no-report-volume",
    ]  # fmt: skip
    out = tmp_path / "x"
    assert aq.main([*base, "--out-dir", str(out), "--keys", LOCKED_KEY]) == 2
    assert aq.main([*base, "--out-dir", str(out), "--keys", "024"]) == 2
    assert aq.main([*base, "--out-dir", str(out), "--keys"]) == 2  # not "all studies"
    assert not out.exists()
    assert aq.main([*base, "--out-dir", str(aq.REPO_ROOT / "qc_auto_never")]) == 2
    with pytest.raises(TestSetLockedError):
        aq.measure_cached(
            LOCKED_KEY, archive["pre"], archive["img"], archive["gland"], out, THR, None
        )
    with pytest.raises(TestSetLockedError):
        report_volumes(archive["marksheet"], [DEV[0], LOCKED_KEY])
    # a study that cannot be measured is reported, not cached, and fails the run
    assert aq.main([*base, "--out-dir", str(out), "--images-dir", str(tmp_path / "none")]) == 1
    (summary,) = [json.loads((out / "summary.json").read_text())]
    assert summary["flag_counts"] == {"NOT_MEASURED": 3} and not (out / "studies").exists()


def test_report_volumes_reads_three_columns_only(tmp_path: Path) -> None:
    p = tmp_path / "m.csv"
    pid, sid = DEV[0].split("_")
    pid2, sid2 = DEV[1].split("_")
    # no label column at all: the reader must not need one
    p.write_text(
        f"patient_id,study_id,prostate_volume\n{pid},{sid},41.5\n{pid2},{sid2},\n900,9000,30\n"
    )
    assert report_volumes(p, [DEV[0], DEV[1]]) == {DEV[0]: 41.5}


def test_label_blind_by_construction() -> None:
    tree = ast.parse(Path(aq.__file__).read_text())
    names = {
        (n.module or "", a.name)
        for n in ast.walk(tree)
        if isinstance(n, ast.ImportFrom)
        for a in n.names
    }
    from_marksheet = {name for mod, name in names if mod == "prostatedx.data.marksheet"}
    assert from_marksheet == {"report_volumes"}
    banned = ("prostatedx.data.labels", "prostatedx.data.external", "prostatedx.train")
    assert not [mod for mod, _ in names if mod.startswith(banned)]
