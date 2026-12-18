"""Resampling and cropping. Pure functions on ``SimpleITK.Image`` (LPS, mm).

Conventions: SimpleITK sizes/indices/spacings are (x, y, z); arguments named ``*_zyx`` are
(z, y, x) like NumPy arrays and picai_prep. Every function preserves physical placement: the
output's voxel ``i`` sits at the same LPS point as the input location it was taken from.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import SimpleITK as sitk
from picai_prep.preprocessing import crop_or_pad, resample_img

LINEAR = sitk.sitkLinear
NEAREST = sitk.sitkNearestNeighbor


def resample_to_reference(
    image: sitk.Image, reference: sitk.Image, interpolator: int = LINEAR, default: float = 0.0
) -> sitk.Image:
    """Resample ``image`` onto ``reference``'s grid (identity transform, physical space).

    Voxels of the reference grid outside ``image``'s field of view get ``default``.
    """
    f = sitk.ResampleImageFilter()
    f.SetReferenceImage(reference)
    f.SetInterpolator(interpolator)
    f.SetDefaultPixelValue(default)
    f.SetTransform(sitk.Transform())
    f.SetOutputPixelType(image.GetPixelID())
    return f.Execute(image)


def resample_to_spacing(
    image: sitk.Image, spacing_zyx: Sequence[float], interpolator: int = LINEAR
) -> sitk.Image:
    """Resample to ``spacing_zyx`` (mm) with picai_prep's ``resample_img``.

    Same origin and direction; size = round(size * old_spacing / new_spacing) per axis. We pass
    the interpolator explicitly (picai_prep's default for scans is B-spline; the plan uses
    linear for images, nearest for masks).
    """
    out: sitk.Image = resample_img(
        image, out_spacing=list(spacing_zyx), interpolation=interpolator, pad_value=0.0
    )
    return out


def center_crop(image: sitk.Image, crop_zyx: Sequence[int]) -> sitk.Image:
    """picai_prep's centre crop/pad (the baseline's strategy; used for the ablation and pass 1)."""
    out: sitk.Image = crop_or_pad(image, size=list(crop_zyx))
    return out


def centroid_physical(mask: sitk.Image) -> tuple[float, float, float] | None:
    """Physical (LPS, mm) centroid of the non-zero voxels of ``mask``; None if empty."""
    arr = sitk.GetArrayViewFromImage(mask)
    idx = np.argwhere(arr > 0)  # (n, 3) in z, y, x
    if idx.size == 0:
        return None
    c_zyx = idx.mean(axis=0)
    c_xyz = (float(c_zyx[2]), float(c_zyx[1]), float(c_zyx[0]))
    p = mask.TransformContinuousIndexToPhysicalPoint(c_xyz)
    return (float(p[0]), float(p[1]), float(p[2]))


def crop_start_for_center(
    image: sitk.Image, center_mm: Sequence[float], crop_zyx: Sequence[int]
) -> tuple[int, int, int]:
    """Start index (x, y, z) of a ``crop_zyx`` box centred on the physical point ``center_mm``.

    The centre voxel of an even-sized box is ``size // 2``; the start may be negative or run
    past the image (that part is zero-padded by :func:`crop_at`).
    """
    ci = image.TransformPhysicalPointToContinuousIndex([float(v) for v in center_mm])
    if not all(np.isfinite(ci)):
        raise ValueError("crop centre maps to a non-finite index (degenerate image direction?)")
    size_xyz = list(crop_zyx)[::-1]
    return (
        int(np.floor(ci[0] + 0.5)) - size_xyz[0] // 2,
        int(np.floor(ci[1] + 0.5)) - size_xyz[1] // 2,
        int(np.floor(ci[2] + 0.5)) - size_xyz[2] // 2,
    )


def crop_at(
    image: sitk.Image, start_xyz: Sequence[int], crop_zyx: Sequence[int], pad_value: float = 0.0
) -> sitk.Image:
    """Extract the box ``[start, start + size)`` (index space), zero-padding outside the image.

    Output voxel (0, 0, 0) is at the physical point of input index ``start_xyz``, even when that
    index lies outside the image.
    """
    size_xyz = list(crop_zyx)[::-1]
    in_size = image.GetSize()
    lo = [max(0, s) for s in start_xyz]
    hi = [min(n, s + w) for s, w, n in zip(start_xyz, size_xyz, in_size, strict=True)]
    if any(h <= low for low, h in zip(lo, hi, strict=True)):
        # box entirely outside the image: an all-pad image on the right grid
        out = sitk.Image(size_xyz, image.GetPixelID())
        if pad_value:
            out = out + pad_value
        out.SetSpacing(image.GetSpacing())
        out.SetDirection(image.GetDirection())
        out.SetOrigin(image.TransformIndexToPhysicalPoint([int(v) for v in start_xyz]))
        return out
    roi = sitk.RegionOfInterest(image, [h - low for low, h in zip(lo, hi, strict=True)], lo)
    pad_lo = [low - s for low, s in zip(lo, start_xyz, strict=True)]
    pad_hi = [s + w - h for s, w, h in zip(start_xyz, size_xyz, hi, strict=True)]
    if any(pad_lo) or any(pad_hi):
        roi = sitk.ConstantPad(roi, pad_lo, pad_hi, pad_value)
    return roi


def fraction_outside(
    mask_full: sitk.Image, start_xyz: Sequence[int], crop_zyx: Sequence[int]
) -> float:
    """Share of non-zero voxels of ``mask_full`` that fall outside the crop box."""
    arr = sitk.GetArrayViewFromImage(mask_full)
    total = int(np.count_nonzero(arr))
    if total == 0:
        return 0.0
    sz = list(crop_zyx)
    sx, sy, s_z = start_xyz
    z0, y0, x0 = max(0, s_z), max(0, sy), max(0, sx)
    inside = int(np.count_nonzero(arr[z0 : s_z + sz[0], y0 : sy + sz[1], x0 : sx + sz[2]]))
    return 1.0 - inside / total


def slice_normal_cosine(image: sitk.Image) -> float:
    """|cos| between the image's slice normal (third direction column) and patient z."""
    d = np.asarray(image.GetDirection()).reshape(3, 3)
    return float(abs(d[2, 2]))


def inside_fov(
    moving: sitk.Image, reference: sitk.Image, roi: np.ndarray | None = None
) -> np.ndarray:
    """Which ``reference`` voxel centres fall inside ``moving``'s field of view.

    A voxel is inside when its centre maps to a continuous index of ``moving`` within half a
    voxel (+1e-3 tolerance) of the image, per axis. ``roi`` (optional, (z, y, x) bool on the
    reference grid) restricts which voxels are tested. Returns a bool array: (z, y, x) on the
    reference grid when ``roi`` is None, else one entry per ``roi`` voxel in ``np.argwhere``
    order.
    """
    nx, ny, nz = reference.GetSize()
    full = roi is None
    if roi is None:
        roi = np.ones((nz, ny, nx), dtype=bool)
    idx_zyx = np.argwhere(roi)
    if idx_zyx.size == 0:
        return np.zeros((nz, ny, nx) if full else 0, dtype=bool)
    # reference voxel centres -> LPS -> moving continuous index (all x, y, z)
    d_ref = np.asarray(reference.GetDirection()).reshape(3, 3)
    pts = (
        np.asarray(reference.GetOrigin())
        + (idx_zyx[:, ::-1] * np.asarray(reference.GetSpacing())) @ d_ref.T
    )
    d_mov = np.asarray(moving.GetDirection()).reshape(3, 3)
    ci = ((pts - np.asarray(moving.GetOrigin())) @ d_mov) / np.asarray(moving.GetSpacing())
    tol = 1e-3
    inside = np.all((ci >= -0.5 - tol) & (ci <= np.asarray(moving.GetSize()) - 0.5 + tol), axis=1)
    return inside.reshape(nz, ny, nx) if full else inside


def coverage(moving: sitk.Image, reference: sitk.Image, roi: np.ndarray | None = None) -> float:
    """Share of ``reference`` voxels inside ``moving``'s field of view.

    ``roi`` (optional) is a (z, y, x) bool array on the reference grid restricting the count.
    """
    inside = inside_fov(moving, reference, roi)
    return float(inside.mean()) if inside.size else 0.0


def central_roi(reference: sitk.Image, fraction: float = 0.5) -> np.ndarray:
    """Boolean (z, y, x) box covering the central ``fraction`` of each in-plane axis, all slices."""
    nx, ny, nz = reference.GetSize()
    roi = np.zeros((nz, ny, nx), dtype=bool)
    mx, my = int(nx * (1 - fraction) / 2), int(ny * (1 - fraction) / 2)
    roi[:, my : ny - my, mx : nx - mx] = True
    return roi
