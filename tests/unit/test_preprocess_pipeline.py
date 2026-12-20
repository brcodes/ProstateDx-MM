"""End-to-end preprocessing on synthetic studies: QC gate, crops, parity, sidecar."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
from scipy import ndimage

from prostatedx.io.dicom import load_dicom_study
from prostatedx.io.mha import read_picai_study
from prostatedx.io.sequence_map import load_sequence_map
from prostatedx.io.study import RawStudy
from prostatedx.io.synthetic import PhantomSpec, make_phantom, write_dicom_study, write_picai_layout
from prostatedx.preprocess.config import PreprocessConfig
from prostatedx.preprocess.pipeline import preprocess_study
from prostatedx.preprocess.sidecar import array_sha256, write_study

REPO = Path(__file__).resolve().parents[2]
OFF_CENTER = PhantomSpec(
    seed=7,
    gland_center_mm=(55.0, -10.0, 6.0),
    t2w_size_xyz=(320, 320, 24),
    dwi_size_xyz=(96, 96, 20),
)


def _oracle(gland: sitk.Image):  # type: ignore[no-untyped-def]
    def predict(_x: np.ndarray, ref: sitk.Image) -> np.ndarray:
        return sitk.GetArrayFromImage(
            sitk.Resample(gland, ref, sitk.Transform(), sitk.sitkNearestNeighbor)
        )

    return predict


def test_happy_path_shapes_sidecar_and_hashes() -> None:
    ph = make_phantom()
    res = preprocess_study(ph.raw(), gland_mask=ph.gland, extra_masks={"lesion": ph.lesion})
    assert res.passed, res.qc.to_dict()
    assert res.image is not None and res.image.shape == (3, 20, 256, 256)
    assert res.image.dtype == np.float32 and np.isfinite(res.image).all()
    for c in range(3):
        assert abs(float(res.image[c].mean())) < 1e-3 and abs(float(res.image[c].std()) - 1) < 1e-3
    assert res.reference is not None
    np.testing.assert_allclose(res.reference.GetSpacing(), (0.5, 0.5, 3.0))
    side = res.sidecar
    assert side["sha256"]["image"] == array_sha256(res.image)
    assert side["sha256"]["lesion"] == array_sha256(res.masks["lesion"])
    assert side["config"]["spacing_zyx"] == [3.0, 0.5, 0.5] or side["config"]["spacing_zyx"] == (
        3.0,
        0.5,
        0.5,
    )
    assert side["adc_units"]["detected"] == "1e-6 mm2/s"
    assert side["crop"]["gland_fraction_outside"] == 0.0
    assert {"git_sha", "git_dirty", "package_version"} <= set(side["code"])
    # gland volume survives resampling + crop within 3 %
    vol_ml = res.masks["gland"].sum() * 0.5 * 0.5 * 3.0 / 1000
    assert vol_ml == pytest.approx(ph.meta["gland_volume_ml"], rel=0.03)
    # one lesion stays one connected component
    assert ndimage.label(res.masks["lesion"])[1] == 1


def test_gland_crop_keeps_off_center_gland_while_center_crop_truncates_it() -> None:
    ph = make_phantom(OFF_CENTER)
    gland = preprocess_study(ph.raw(), gland_mask=ph.gland)
    center = preprocess_study(ph.raw(), crop="center", gland_mask=ph.gland)
    assert gland.passed and gland.sidecar["crop"]["gland_fraction_outside"] == 0.0
    assert "CROP_TRUNCATES_GLAND" in center.qc.warnings
    assert center.sidecar["crop"]["gland_fraction_outside"] > 0.05


def test_two_pass_with_a_perfect_gland_model_equals_gland_crop() -> None:
    ph = make_phantom(OFF_CENTER)
    a = preprocess_study(ph.raw(), gland_mask=ph.gland)
    b = preprocess_study(ph.raw(), crop="two_pass", gland_predictor=_oracle(ph.gland))
    assert a.image is not None and b.image is not None
    assert a.sidecar["crop"]["start_index_xyz"] == b.sidecar["crop"]["start_index_xyz"]
    np.testing.assert_array_equal(a.image, b.image)


def test_two_pass_falls_back_to_center_crop_when_no_gland_found() -> None:
    ph = make_phantom()
    res = preprocess_study(
        ph.raw(), crop="two_pass", gland_predictor=lambda x, ref: np.zeros(x.shape[1:])
    )
    center = preprocess_study(ph.raw(), crop="center")
    assert res.passed and "GLAND_NOT_FOUND" in res.qc.warnings
    assert res.sidecar["crop"]["start_index_xyz"] == center.sidecar["crop"]["start_index_xyz"]


@pytest.mark.parametrize("unit", ["1e-3 mm2/s", "mm2/s"])
def test_vendor_adc_units_give_the_same_tensor(unit: str) -> None:
    ref = make_phantom(PhantomSpec(seed=2))
    alt = make_phantom(PhantomSpec(seed=2, adc_units=unit))  # type: ignore[arg-type]
    a = preprocess_study(ref.raw(), gland_mask=ref.gland)
    b = preprocess_study(alt.raw(), gland_mask=alt.gland)
    assert a.image is not None and b.image is not None
    assert "ADC_UNITS_CONVERTED" in b.qc.warnings
    np.testing.assert_allclose(a.image, b.image, atol=1e-4)


def _raw_with(ph, **changes) -> RawStudy:  # type: ignore[no-untyped-def]
    raw = ph.raw()
    for k, v in changes.items():
        setattr(raw, k, v)
    return raw


@pytest.mark.parametrize(
    ("spec", "changes", "code"),
    [
        (PhantomSpec(), {"hbv": None}, "MISSING_HBV"),
        (PhantomSpec(), {"adc": None}, "MISSING_ADC"),
        (PhantomSpec(), {"t2w": None}, "MISSING_T2W"),
        (PhantomSpec(dwi_fov_scale=0.4, dwi_center_offset_mm=(40.0, 0.0, 0.0)), {}, "FOV_MISMATCH"),
        (PhantomSpec(t2w_tilt_x_deg=70.0), {}, "NOT_AXIAL"),
        (
            PhantomSpec(dwi_spacing_xyz=(2.0, 2.0, 6.5), dwi_size_xyz=(64, 64, 12)),
            {},
            "SLICE_TOO_THICK",
        ),
    ],
)
def test_qc_rejections(spec: PhantomSpec, changes: dict[str, object], code: str) -> None:
    ph = make_phantom(spec)
    res = preprocess_study(_raw_with(ph, **changes), gland_mask=ph.gland)
    assert not res.passed and code in res.qc.errors and res.image is None
    assert res.sidecar["qc"]["passed"] is False


@pytest.mark.parametrize("tilt", [38.0, 41.0, 55.0])
def test_steep_oblique_axial_t2w_is_kept_with_a_warning(tilt: float) -> None:
    """Oblique-axial T2W tilted like the 13 dev-fold studies v1.1.0 rejected (36.9-40.7 deg,
    about the left-right axis) is processed on its own grid: kept, gland in the crop."""
    ph = make_phantom(PhantomSpec(t2w_tilt_x_deg=tilt))
    res = preprocess_study(ph.raw(), gland_mask=ph.gland)
    assert res.passed, res.qc.errors
    assert "OBLIQUE_T2W" in res.qc.warnings and "NOT_AXIAL" not in res.qc.errors
    assert res.sidecar["crop"]["gland_fraction_outside"] <= PreprocessConfig().max_gland_truncation
    assert res.masks["gland"].sum() > 0


def test_steep_tilt_toward_left_right_is_not_axial() -> None:
    """45 deg tilted about the anterior-posterior axis (normal leans left/right) is not the
    oblique-axial planning seen in PI-CAI: rejected even inside the 37-60 deg band."""
    ph = make_phantom(PhantomSpec(t2w_rotation_z_deg=90.0, t2w_tilt_x_deg=45.0))
    res = preprocess_study(ph.raw(), gland_mask=ph.gland)
    assert "NOT_AXIAL" in res.qc.errors


def test_training_config_reads_the_current_versions() -> None:
    """configs/train.yaml paths must follow PREPROCESS_VERSION / TARGETS_VERSION."""
    import yaml

    from prostatedx.preprocess.config import PREPROCESS_VERSION
    from prostatedx.train.targets import TARGETS_VERSION

    cfg = yaml.safe_load((Path(__file__).parents[2] / "configs" / "train.yaml").read_text())
    assert cfg["data"]["preprocessed_dir"].endswith(f"/preprocessed/v{PREPROCESS_VERSION}")
    assert cfg["data"]["targets_dir"].endswith(f"/targets/v{TARGETS_VERSION}")


def test_axial_cutoffs_sit_at_60_and_37_degrees() -> None:
    import math

    cfg = PreprocessConfig()
    assert math.degrees(math.acos(cfg.min_axial_cosine)) == pytest.approx(60.0)
    assert math.degrees(math.acos(cfg.warn_axial_cosine)) == pytest.approx(36.87, abs=0.01)


def test_dwi_thicker_than_pirads_but_usable_is_kept_with_a_warning() -> None:
    ph = make_phantom(PhantomSpec(dwi_spacing_xyz=(2.0, 2.0, 5.0), dwi_size_xyz=(64, 64, 15)))
    res = preprocess_study(ph.raw(), gland_mask=ph.gland)
    assert res.passed, res.qc.errors
    assert "SLICE_THICKER_THAN_PIRADS" in res.qc.warnings


def test_partial_dwi_coverage_is_kept_and_filled_neutrally() -> None:
    """DWI misses the gland's lower ~7 %: kept with a warning; uncovered ADC/HBV voxels -> 0."""
    ph = make_phantom(PhantomSpec(dwi_center_offset_mm=(0.0, 0.0, 26.0)))
    res = preprocess_study(ph.raw(), gland_mask=ph.gland)
    assert res.passed and res.image is not None, res.qc.errors
    assert "PARTIAL_DWI_COVERAGE" in res.qc.warnings
    cov = res.sidecar["fov_coverage"]["adc"]
    assert 0.85 <= cov < 0.99
    filled = res.sidecar["dwi_fov_filled_fraction"]
    assert filled["adc"] > 0 and filled["hbv"] > 0
    # the lowest crop slices lie below the DWI field of view: inside the T2W field of view
    # (centre of the crop) ADC and HBV are exactly 0 there, T2W is not; covered slices keep
    # real contrast
    centre = (slice(None), 0, slice(100, 156), slice(100, 156))
    assert np.all(res.image[1:][centre] == 0.0)
    assert np.any(res.image[0][centre[1:]] != 0.0)
    assert res.image[1, -1].std() > 0.1
    # z-score statistics come from covered voxels only (no spike of fake "restricted diffusion")
    covered = res.image[1][res.image[1] != 0.0]
    assert abs(float(covered.mean())) < 0.05


def test_dwi_covering_too_little_of_the_gland_is_rejected() -> None:
    ph = make_phantom(PhantomSpec(dwi_center_offset_mm=(0.0, 0.0, 40.0)))
    res = preprocess_study(ph.raw(), gland_mask=ph.gland)
    assert "FOV_MISMATCH" in res.qc.errors


def test_qc_rejects_empty_gland_mask_nonfinite_and_unknown_adc_units() -> None:
    ph = make_phantom()
    empty = ph.gland * 0
    assert "GLAND_MASK_EMPTY" in preprocess_study(ph.raw(), gland_mask=empty).qc.errors
    arr = sitk.GetArrayFromImage(ph.t2w)
    arr[0, 0, 0] = np.nan
    bad = sitk.GetImageFromArray(arr)
    bad.CopyInformation(ph.t2w)
    assert "NON_FINITE" in preprocess_study(_raw_with(ph, t2w=bad), gland_mask=ph.gland).qc.errors
    weird = _raw_with(ph, adc=ph.adc * 1e5)
    assert "ADC_UNITS_UNKNOWN" in preprocess_study(weird, gland_mask=ph.gland).qc.errors


def test_qc_rejects_constant_sequence() -> None:
    ph = make_phantom()
    flat = ph.hbv * 0 + 5  # type: ignore[operator]
    assert (
        "CONSTANT_IMAGE" in preprocess_study(_raw_with(ph, hbv=flat), gland_mask=ph.gland).qc.errors
    )


def test_strategy_arguments_are_validated() -> None:
    ph = make_phantom()
    with pytest.raises(ValueError, match="gland_mask"):
        preprocess_study(ph.raw())
    with pytest.raises(ValueError, match="gland_predictor"):
        preprocess_study(ph.raw(), crop="two_pass")


def test_dicom_path_matches_mha_path(tmp_path: Path) -> None:
    """Train/serve parity: the same study via MHA and via DICOM gives the same tensor."""
    ph = make_phantom(PhantomSpec(seed=11, gland_center_mm=(12.0, 8.0, -3.0)))
    write_picai_layout(ph, tmp_path / "mha")
    write_dicom_study(ph, tmp_path / "dcm", shuffle=True)
    mha = read_picai_study(tmp_path / "mha", ph.spec.key)
    dcm = load_dicom_study(
        tmp_path / "dcm", load_sequence_map(REPO / "configs/sequence_maps/prostatex.yaml")
    )
    a = preprocess_study(mha, crop="two_pass", gland_predictor=_oracle(ph.gland))
    b = preprocess_study(dcm, crop="two_pass", gland_predictor=_oracle(ph.gland))
    assert a.image is not None and b.image is not None
    assert b.qc.warnings == []  # the ProstateX map is verified
    assert a.sidecar["crop"]["start_index_xyz"] == b.sidecar["crop"]["start_index_xyz"]
    np.testing.assert_allclose(a.image, b.image, atol=1e-3)


def test_computed_hbv_is_flagged(tmp_path: Path) -> None:
    ph = make_phantom(PhantomSpec(hbv_present=False))
    write_dicom_study(ph, tmp_path)
    raw = load_dicom_study(
        tmp_path, load_sequence_map(REPO / "configs/sequence_maps/prostatex.yaml")
    )
    res = preprocess_study(raw, gland_mask=ph.gland)
    assert res.passed and "HBV_COMPUTED" in res.qc.warnings


def test_write_study_outputs_and_sidecar(tmp_path: Path) -> None:
    ph = make_phantom()
    res = preprocess_study(ph.raw(), gland_mask=ph.gland)
    assert res.image is not None and res.reference is not None
    chans = {s: res.image[i] for i, s in enumerate(("t2w", "adc", "hbv"))}
    out = write_study(tmp_path, ph.spec.key, chans, res.masks, res.reference, res.sidecar)
    assert set(out) == {"t2w", "adc", "hbv", "gland", "sidecar"}
    back = sitk.ReadImage(str(out["adc"]))
    np.testing.assert_array_equal(sitk.GetArrayFromImage(back), res.image[1])
    np.testing.assert_allclose(back.GetOrigin(), res.reference.GetOrigin(), atol=1e-4)
    side = json.loads(out["sidecar"].read_text())
    assert side["sha256"]["adc"] == array_sha256(sitk.GetArrayFromImage(back))


def test_config_is_frozen_and_serializable() -> None:
    cfg = PreprocessConfig()
    with pytest.raises(AttributeError):
        cfg.crop_zyx = (1, 1, 1)  # type: ignore[misc]
    assert json.loads(json.dumps(cfg.to_dict()))["crop_zyx"] == [20, 256, 256]


def test_low_b_acquired_hbv_is_flagged() -> None:
    ph = make_phantom()
    raw = ph.raw()
    raw.meta["hbv_b_value"] = 1000.0
    res = preprocess_study(raw, gland_mask=ph.gland)
    assert res.passed and "HBV_LOW_B" in res.qc.warnings


@pytest.mark.parametrize(
    ("source", "n_t2w", "flagged"), [("dicom", 2, True), ("dicom", 1, False), ("mha", 2, False)]
)
def test_repeated_t2w_is_a_warning_on_dicom_only(source: str, n_t2w: int, flagged: bool) -> None:
    """Several T2W series fitting the map is flagged (ADR-0012: no header rule reproduces
    PI-CAI's pick), never rejected; MHA inputs carry no candidates and never get it."""
    from dataclasses import replace

    ph = make_phantom(PhantomSpec())
    raw = ph.raw()
    meta = {**raw.meta, "series_candidates": {"t2w": n_t2w, "adc": 1, "hbv": 1}}
    res = preprocess_study(replace(raw, source=source, meta=meta), gland_mask=ph.gland)  # type: ignore[arg-type]
    assert res.passed, res.qc.errors
    assert ("REPEATED_T2W" in res.qc.warnings) is flagged


def test_unverified_site_map_is_a_warning(tmp_path: Path) -> None:
    """A DICOM study read with a map that has not passed conformance is flagged, not rejected."""
    from dataclasses import replace

    ph = make_phantom(PhantomSpec(seed=12))
    write_dicom_study(ph, tmp_path / "dcm")
    seq_map = replace(
        load_sequence_map(REPO / "configs/sequence_maps/prostatex.yaml"), verified=False
    )
    res = preprocess_study(load_dicom_study(tmp_path / "dcm", seq_map), gland_mask=ph.gland)
    assert res.passed and "SEQUENCE_MAP_UNVERIFIED" in res.qc.warnings
