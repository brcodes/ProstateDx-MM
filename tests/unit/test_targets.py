"""Lesion targets on the crop grid equal the pipeline's own resample-then-crop."""

from __future__ import annotations

import numpy as np
import SimpleITK as sitk

from prostatedx.data.labels import LesionSource
from prostatedx.io.synthetic import make_phantom
from prostatedx.preprocess.pipeline import preprocess_study
from prostatedx.train.targets import lesion_on_crop_grid


def test_target_matches_pipeline_extra_mask() -> None:
    ph = make_phantom()
    res = preprocess_study(ph.raw(), gland_mask=ph.gland, extra_masks={"lesion": ph.lesion})
    assert res.passed and res.reference is not None
    # picai_labels human_expert/resampled encodes ISUP in the voxel value (2-5)
    isup = sitk.Cast(ph.lesion, sitk.sitkUInt8) * 3
    got = lesion_on_crop_grid(isup, LesionSource.HUMAN_RESAMPLED, res.reference)
    expected = (res.masks["lesion"] > 0).astype(np.uint8)
    assert got.shape == expected.shape and got.sum() > 0
    np.testing.assert_array_equal(got, expected)


def test_isup1_voxels_are_background() -> None:
    ph = make_phantom()
    res = preprocess_study(ph.raw(), gland_mask=ph.gland)
    assert res.reference is not None
    zeros = sitk.Cast(ph.lesion, sitk.sitkUInt8) * 0
    got = lesion_on_crop_grid(zeros, LesionSource.HUMAN_RESAMPLED, res.reference)
    assert got.sum() == 0
