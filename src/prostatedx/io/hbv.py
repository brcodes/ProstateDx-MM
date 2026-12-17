"""High-b-value DWI ("HBV"): pick an acquired one or compute it from multi-b DWI.

Verified against picai_prep 2.1.13 (installed source, 17 Dec 2026): ``dcm2mha`` only maps and
converts series; it has **no** HBV computation. PI-CAI's HBV is the acquired or scanner-computed
high-b image (b >= 1400 s/mm^2 where available). Our documented convention (ADR-0009):

1. If any acquired b-value >= ``target_b`` exists, use the highest one as is.
2. Otherwise, fit a mono-exponential model ``ln S(b) = ln S0 - b * ADC`` per voxel by least
   squares over all acquired b-values >= ``min_fit_b`` (default 50 s/mm^2, which excludes
   b = 0 and so most of the perfusion component), and extrapolate to ``target_b``.

ADC is clamped to >= 0 before extrapolating so noise cannot make the computed signal grow
with b. At least two distinct b-values are needed for the fit.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk

DEFAULT_TARGET_B = 1400.0
DEFAULT_MIN_FIT_B = 50.0
_EPS = 1e-6


class HBVError(ValueError):
    """Raised when HBV cannot be resolved from the given DWI volumes."""


@dataclass(frozen=True)
class HBVResult:
    """HBV image plus how it was obtained (recorded in the provenance sidecar)."""

    image: sitk.Image
    source: str  # "acquired" | "computed"
    b_value: float  # b-value of the returned image (s/mm^2)
    fit_b_values: tuple[float, ...] = ()


def _check_same_grid(images: Mapping[float, sitk.Image]) -> sitk.Image:
    ref = next(iter(images.values()))
    for b, img in images.items():
        same = (
            img.GetSize() == ref.GetSize()
            and np.allclose(img.GetSpacing(), ref.GetSpacing(), atol=1e-4)
            and np.allclose(img.GetOrigin(), ref.GetOrigin(), atol=1e-3)
            and np.allclose(img.GetDirection(), ref.GetDirection(), atol=1e-4)
        )
        if not same:
            raise HBVError(f"DWI volume b={b:g} is not on the same grid as the others")
    return ref


def compute_hbv(
    dwi: Mapping[float, sitk.Image],
    target_b: float = DEFAULT_TARGET_B,
    min_fit_b: float = DEFAULT_MIN_FIT_B,
) -> HBVResult:
    """Return the HBV for one study from its DWI volumes keyed by b-value (s/mm^2).

    Args:
        dwi: ``{b_value: image}``; all images must share one grid.
        target_b: b-value to select (if acquired) or extrapolate to.
        min_fit_b: smallest b-value used in the mono-exponential fit.

    Returns:
        :class:`HBVResult` with a float32 image on the DWI grid.
    """
    if not dwi:
        raise HBVError("no DWI volumes")
    ref = _check_same_grid(dwi)
    high = sorted(b for b in dwi if b >= target_b)
    if high:
        b = high[-1]
        img = sitk.Cast(dwi[b], sitk.sitkFloat32)
        return HBVResult(image=img, source="acquired", b_value=float(b))

    fit_bs = sorted(b for b in dwi if b >= min_fit_b)
    if len(fit_bs) < 2:
        raise HBVError(f"need >= 2 b-values >= {min_fit_b:g} to compute HBV; have {sorted(dwi)}")
    b_arr = np.asarray(fit_bs, dtype=np.float64)
    # (n_b, n_vox) log-signal; clamp to avoid log(0) in the background.
    logs = np.stack(
        [
            np.log(np.maximum(sitk.GetArrayViewFromImage(dwi[b]).astype(np.float64), _EPS)).ravel()
            for b in fit_bs
        ]
    )
    b_mean = b_arr.mean()
    b_c = b_arr - b_mean
    slope = (b_c[:, None] * (logs - logs.mean(axis=0))).sum(axis=0) / (b_c**2).sum()
    adc = np.maximum(-slope, 0.0)  # mm^2/s, clamped >= 0
    log_s_mean = logs.mean(axis=0)
    log_target = log_s_mean - adc * (target_b - b_mean)
    out = np.exp(log_target).astype(np.float32)
    # Keep true background at zero: voxels with zero signal at every b stay zero.
    all_zero = np.all(logs <= np.log(_EPS) + 1e-9, axis=0)
    out[all_zero] = 0.0
    arr = out.reshape(sitk.GetArrayViewFromImage(ref).shape)
    img = sitk.GetImageFromArray(arr)
    img.CopyInformation(ref)
    return HBVResult(
        image=img, source="computed", b_value=float(target_b), fit_b_values=tuple(fit_bs)
    )
