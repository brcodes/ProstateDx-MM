"""PI-CAI MHA reader, fold-4 lock handling and the preprocessing CLI (synthetic archive)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from prostatedx.io.mha import discover_keys, read_gland_mask, read_picai_study
from prostatedx.io.synthetic import PhantomSpec, make_phantom, write_picai_layout
from prostatedx.preprocess.__main__ import main
from prostatedx.utils.test_lock import TestSetLockedError, locked_study_keys

LOCKED_KEY = sorted(locked_study_keys())[0]


def test_reader_roundtrip_and_discovery(tmp_path: Path) -> None:
    ph = make_phantom()
    write_picai_layout(ph, tmp_path / "img", tmp_path / "gland")
    assert discover_keys(tmp_path / "img") == [ph.spec.key]
    raw = read_picai_study(tmp_path / "img", ph.spec.key)
    assert raw.source == "mha" and raw.meta["hbv_source"] == "acquired"
    for seq in ("t2w", "adc", "hbv"):
        np.testing.assert_array_equal(
            sitk.GetArrayFromImage(getattr(raw, seq)), sitk.GetArrayFromImage(getattr(ph, seq))
        )
    gland = read_gland_mask(tmp_path / "gland", ph.spec.key)
    assert gland is not None
    np.testing.assert_array_equal(sitk.GetArrayFromImage(gland), sitk.GetArrayFromImage(ph.gland))


def test_missing_sequence_is_none(tmp_path: Path) -> None:
    ph = make_phantom(PhantomSpec(hbv_present=False))
    write_picai_layout(ph, tmp_path)
    raw = read_picai_study(tmp_path, ph.spec.key)
    assert raw.hbv is None and raw.meta["hbv_source"] == "missing"
    assert read_gland_mask(tmp_path, ph.spec.key) is None


def test_fold4_study_is_locked_except_for_the_label_blind_qc_run(
    tmp_path: Path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.delenv("PROSTATEDX_UNLOCK_TEST", raising=False)
    ph = make_phantom(PhantomSpec(key=LOCKED_KEY))
    write_picai_layout(ph, tmp_path / "img", tmp_path / "gland")
    with pytest.raises(TestSetLockedError):
        read_picai_study(tmp_path / "img", LOCKED_KEY)
    with pytest.raises(TestSetLockedError):
        read_gland_mask(tmp_path / "gland", LOCKED_KEY)
    assert read_picai_study(tmp_path / "img", LOCKED_KEY, allow_locked_for_qc=True).t2w is not None


def test_cli_writes_outputs_and_qc_table_and_resumes(tmp_path: Path) -> None:
    img, gl, out = tmp_path / "img", tmp_path / "gland", tmp_path / "out"
    good = make_phantom(PhantomSpec(key="999990_1999990"))
    no_mask = make_phantom(PhantomSpec(key="999991_1999991", seed=1))
    bad = make_phantom(PhantomSpec(key="999992_1999992", seed=2, t2w_tilt_x_deg=70.0))
    write_picai_layout(good, img, gl)
    write_picai_layout(no_mask, img)
    write_picai_layout(bad, img, gl)
    args = ["--images-dir", str(img), "--gland-dir", str(gl), "--out-dir", str(out)]
    main(args)
    rows = {r["study_key"]: r for r in csv.DictReader((out / "qc_table.csv").open())}
    assert rows["999990_1999990"]["passed"] == "True"
    assert rows["999991_1999991"]["errors"] == "GLAND_MASK_MISSING"
    assert rows["999992_1999992"]["errors"] == "NOT_AXIAL"
    assert all(r["fold4_locked"] == "False" for r in rows.values())
    assert (out / "999990_1999990_t2w.nii.gz").exists()
    assert not (out / "999992_1999992_t2w.nii.gz").exists()
    side = json.loads((out / "999990_1999990.json").read_text())
    assert side["qc"]["passed"] is True
    # resume: existing sidecars are reused, not recomputed
    mtime = (out / "999990_1999990_t2w.nii.gz").stat().st_mtime_ns
    main([*args, "--limit", "1"])
    assert (out / "999990_1999990_t2w.nii.gz").stat().st_mtime_ns == mtime
