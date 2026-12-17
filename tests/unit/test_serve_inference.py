"""Serving inference core: shared preprocessing, QC rejection, lesion extraction, grid mapping."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from prostatedx.io.dicom import read_dicom_study
from prostatedx.io.sequence_map import load_sequence_map
from prostatedx.io.study import RawStudy
from prostatedx.io.synthetic import make_phantom
from prostatedx.serve.bundle import ModelBundle
from prostatedx.serve.inference import (
    QCRejectedError,
    analyze_study,
    extract_lesions,
    to_source_grid,
)
from prostatedx.utils.test_lock import REPO_ROOT

SEQ_MAP = load_sequence_map(REPO_ROOT / "configs" / "sequence_maps" / "prostatex.yaml")


@pytest.fixture(scope="module")
def bundle(tiny_bundle_dir: Path) -> ModelBundle:
    return ModelBundle.load(tiny_bundle_dir)


def _blob(
    shape: tuple[int, int, int], center: tuple[int, int, int], r: float, peak: float
) -> np.ndarray:
    zz, yy, xx = np.indices(shape)
    d2 = ((zz - center[0]) * 3) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2
    return np.where(d2 <= r**2, peak, 0.0)  # flat ball: one component, one confidence


def test_extract_lesions_ranks_by_confidence_with_volume_and_lps_centroid() -> None:
    shape = (16, 64, 64)
    prob = _blob(shape, (8, 20, 20), 4, 0.6) + _blob(shape, (8, 45, 45), 4, 0.9)
    ref = sitk.GetImageFromArray(np.zeros(shape, dtype=np.float32))
    ref.SetSpacing((0.5, 0.5, 3.0))
    ref.SetOrigin((-10.0, -20.0, 5.0))
    lesions, labels = extract_lesions(prob, ref, 0.00075, threshold="dynamic")
    assert [les.id for les in lesions] == [1, 2]
    assert lesions[0].confidence == pytest.approx(0.9, abs=1e-6)
    assert lesions[1].confidence == pytest.approx(0.6, abs=1e-6)
    assert labels[8, 45, 45] == 1 and labels[8, 20, 20] == 2
    assert lesions[0].volume_ml == pytest.approx(lesions[0].n_voxels * 0.00075)
    x, y, z = lesions[0].centroid_lps_mm
    assert (x, y, z) == pytest.approx((-10 + 45 * 0.5, -20 + 45 * 0.5, 5 + 8 * 3.0), abs=0.1)


def test_dicom_study_runs_through_the_shared_pipeline(
    bundle: ModelBundle, synthetic_dicom_dir: Path
) -> None:
    raw, chosen = read_dicom_study(synthetic_dicom_dir, SEQ_MAP)
    assert {"t2w", "adc", "hbv"} <= set(chosen)
    res = analyze_study(raw, bundle, age=66.0, psa_ng_ml=6.5)
    assert res.lesion_labels.shape == res.gland_mask.shape == bundle.preprocess.crop_zyx
    assert res.reference.GetSpacing() == pytest.approx(bundle.preprocess.spacing_zyx[::-1])
    assert "SEQUENCE_MAP_UNVERIFIED" in res.qc_warnings  # ProstateX map is not verified yet
    assert res.psad == pytest.approx(6.5 / max(res.gland_volume_ml, 1.0), rel=1e-4)
    assert res.probability == pytest.approx(res.uncalibrated_score)  # test bundle: a=1, b=0


def test_qc_gate_rejects_with_reason_codes(bundle: ModelBundle) -> None:
    ph = make_phantom()
    no_adc = RawStudy("k", ph.t2w, None, ph.hbv, "dicom", {"sequence_map_verified": True})
    with pytest.raises(QCRejectedError) as e:
        analyze_study(no_adc, bundle, age=None, psa_ng_ml=None)
    assert e.value.reasons == ["MISSING_ADC"]
    weird = RawStudy("k", ph.t2w, ph.adc * 1e5, ph.hbv, "dicom", {"sequence_map_verified": True})
    with pytest.raises(QCRejectedError) as e:
        analyze_study(weird, bundle, age=None, psa_ng_ml=None)
    assert "ADC_UNITS_UNKNOWN" in e.value.reasons


def test_to_source_grid_puts_labels_at_the_same_physical_point() -> None:
    ph = make_phantom()
    t2w = ph.t2w
    crop = sitk.Image(64, 64, 8, sitk.sitkFloat32)
    crop.SetSpacing((0.5, 0.5, 3.0))
    crop.SetDirection(t2w.GetDirection())
    center = t2w.TransformContinuousIndexToPhysicalPoint([(s - 1) / 2 for s in t2w.GetSize()])
    crop.SetOrigin(tuple(c - o for c, o in zip(center, (16.0, 16.0, 12.0), strict=True)))
    labels = np.zeros((8, 64, 64), dtype=np.int16)
    labels[3:6, 20:40, 20:40] = 2
    on_t2w = to_source_grid(labels, crop, t2w)
    assert on_t2w.shape == sitk.GetArrayViewFromImage(t2w).shape
    assert set(np.unique(on_t2w)) == {0, 2}
    k, j, i = np.argwhere(on_t2w == 2).mean(axis=0)
    p = t2w.TransformContinuousIndexToPhysicalPoint((float(i), float(j), float(k)))
    q = crop.TransformContinuousIndexToPhysicalPoint((29.5, 29.5, 4.0))
    assert p == pytest.approx(q, abs=1.5)
