"""Property-based geometry tests (hypothesis) for prostatedx.preprocess.geometry.

Index order: SimpleITK (x, y, z); NumPy arrays (z, y, x). Units: mm.
"""

from __future__ import annotations

import numpy as np
import SimpleITK as sitk
from hypothesis import given, settings
from hypothesis import strategies as st
from picai_prep.preprocessing import crop_or_pad

from prostatedx.io.synthetic import PhantomSpec, centered_grid, make_phantom, rotation
from prostatedx.preprocess import geometry as geo
from prostatedx.preprocess.pipeline import _center_start

sizes = st.tuples(st.integers(3, 24), st.integers(3, 24), st.integers(2, 10))
spacings = st.tuples(st.floats(0.3, 2.0), st.floats(0.3, 2.0), st.floats(1.0, 5.0))
origins = st.tuples(*[st.floats(-200, 200)] * 3)
angles = st.floats(-180, 180)


def _random_image(size, spacing, origin, angle) -> sitk.Image:  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(0)
    arr = rng.normal(size=size[::-1]).astype(np.float32)
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing(spacing)
    img.SetOrigin(origin)
    img.SetDirection(rotation(angle))
    return img


@settings(max_examples=60, deadline=None)
@given(
    size=sizes,
    spacing=spacings,
    origin=origins,
    angle=angles,
    start=st.tuples(st.integers(-10, 25), st.integers(-10, 25), st.integers(-4, 10)),
    crop=st.tuples(st.integers(1, 6), st.integers(1, 12), st.integers(1, 12)),
)
def test_crop_at_preserves_physical_placement(size, spacing, origin, angle, start, crop) -> None:  # type: ignore[no-untyped-def]
    img = _random_image(size, spacing, origin, angle)
    out = geo.crop_at(img, start, crop)
    assert out.GetSize() == tuple(crop[::-1])
    np.testing.assert_allclose(out.GetSpacing(), img.GetSpacing())
    np.testing.assert_allclose(out.GetDirection(), img.GetDirection(), atol=1e-12)
    np.testing.assert_allclose(
        out.GetOrigin(), img.TransformIndexToPhysicalPoint([int(v) for v in start]), atol=1e-6
    )
    src = sitk.GetArrayViewFromImage(img)
    dst = sitk.GetArrayViewFromImage(out)
    for k in range(crop[0]):
        for j in (0, crop[1] - 1):
            for i in (0, crop[2] - 1):
                x, y, z = start[0] + i, start[1] + j, start[2] + k
                inside = 0 <= x < size[0] and 0 <= y < size[1] and 0 <= z < size[2]
                assert dst[k, j, i] == (src[z, y, x] if inside else 0.0)


@settings(max_examples=60, deadline=None)
@given(
    shape=st.tuples(st.integers(1, 30), st.integers(1, 30), st.integers(1, 30)),
    crop=st.tuples(st.integers(1, 30), st.integers(1, 30), st.integers(1, 30)),
)
def test_center_start_matches_picai_prep_center_crop(shape, crop) -> None:  # type: ignore[no-untyped-def]
    arr = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) + 1
    img = sitk.GetImageFromArray(arr)
    ours = sitk.GetArrayFromImage(geo.crop_at(img, _center_start(img, crop), crop))
    theirs = sitk.GetArrayFromImage(crop_or_pad(img, size=list(crop)))
    np.testing.assert_array_equal(ours, theirs)


@settings(max_examples=12, deadline=None)
@given(
    # the gland (radii 22, 18, 15 mm) must stay inside the smallest field of view (+-40 mm)
    center=st.tuples(st.floats(-15, 15), st.floats(-15, 15), st.floats(-10, 10)),
    angle=st.floats(-45, 45),
    spacing=st.tuples(st.floats(0.4, 0.8), st.floats(0.4, 0.8), st.floats(2.5, 3.6)),
)
def test_centroid_of_gland_mask_is_the_gland_centre(center, angle, spacing) -> None:  # type: ignore[no-untyped-def]
    spec = PhantomSpec(
        gland_center_mm=center,
        t2w_rotation_z_deg=angle,
        t2w_spacing_xyz=spacing,
        t2w_size_xyz=(200, 200, 24),
        lesion_radius_mm=0.0,
    )
    gland = make_phantom(spec).gland
    c = geo.centroid_physical(gland)
    assert c is not None
    # discretisation error of an ellipsoid centroid: well under one voxel
    assert np.linalg.norm(np.subtract(c, center)) < max(spacing)


def test_centroid_of_empty_mask_is_none() -> None:
    m = sitk.Image([4, 4, 4], sitk.sitkUInt8)
    assert geo.centroid_physical(m) is None


@settings(max_examples=40, deadline=None)
@given(
    size=sizes,
    spacing=spacings,
    origin=origins,
    angle=angles,
    target=st.tuples(st.floats(1.0, 4.0), st.floats(0.25, 1.5), st.floats(0.25, 1.5)),
)
def test_resample_to_spacing_keeps_frame_and_extent(size, spacing, origin, angle, target) -> None:  # type: ignore[no-untyped-def]
    img = _random_image(size, spacing, origin, angle)
    out = geo.resample_to_spacing(img, target)
    np.testing.assert_allclose(out.GetSpacing(), target[::-1])
    np.testing.assert_allclose(out.GetOrigin(), img.GetOrigin())
    np.testing.assert_allclose(out.GetDirection(), img.GetDirection())
    extent_in = np.multiply(img.GetSize(), img.GetSpacing())
    extent_out = np.multiply(out.GetSize(), out.GetSpacing())
    assert np.all(np.abs(extent_in - extent_out) <= np.asarray(target[::-1]) / 2 + 1e-6)


@settings(max_examples=40, deadline=None)
@given(
    point=st.tuples(st.floats(-40, 40), st.floats(-40, 40), st.floats(-20, 20)),
    angle=angles,
    crop=st.tuples(st.integers(2, 8), st.integers(2, 16), st.integers(2, 16)),
)
def test_crop_centred_on_a_point_contains_it_at_its_middle(point, angle, crop) -> None:  # type: ignore[no-untyped-def]
    img = centered_grid((0, 0, 0), (64, 64, 16), (1.0, 1.0, 3.0), rotation(angle)).empty()
    start = geo.crop_start_for_center(img, point, crop)
    out = geo.crop_at(img, start, crop)
    mid = [c // 2 for c in crop[::-1]]
    p = out.TransformIndexToPhysicalPoint(mid)
    # within half a voxel per axis of the requested centre
    d = np.asarray(img.GetDirection()).reshape(3, 3).T @ (np.asarray(p) - np.asarray(point))
    assert np.all(np.abs(d) <= np.asarray(img.GetSpacing()) / 2 + 1e-6)


def test_coverage_full_partial_and_roi() -> None:
    ref = centered_grid((0, 0, 0), (20, 20, 4), (1.0, 1.0, 3.0)).empty()
    half = centered_grid((5.0, 0, 0), (10, 20, 4), (1.0, 1.0, 3.0)).empty()
    assert geo.coverage(ref, ref) == 1.0
    assert abs(geo.coverage(half, ref) - 0.5) < 0.06
    roi = np.zeros((4, 20, 20), bool)
    roi[:, :, 15:] = True  # the covered side
    assert geo.coverage(half, ref, roi) == 1.0
