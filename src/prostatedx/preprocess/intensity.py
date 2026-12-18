"""Intensity handling: ADC unit harmonization, percentile clip + z-score."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import SimpleITK as sitk

#: Canonical ADC unit is 1e-6 mm^2/s (PI-CAI MHA, Siemens). Detection bands use the median of
#: positive voxels; tissue ADC is ~300-3000 x 1e-6 mm^2/s, so the bands are decades apart.
ADC_UNIT_BANDS: tuple[tuple[str, float, float, float], ...] = (
    # (label, low, high, scale to canonical)
    ("1e-6 mm2/s", 100.0, 10_000.0, 1.0),
    ("1e-3 mm2/s", 0.1, 10.0, 1e3),
    ("mm2/s", 1e-4, 1e-2, 1e6),
)


class AdcUnitError(ValueError):
    """ADC values fit no known unit."""


@dataclass(frozen=True)
class AdcUnits:
    """Detected ADC unit and the factor applied to reach 1e-6 mm^2/s."""

    unit: str
    scale: float
    median_positive: float


def detect_adc_units(adc: sitk.Image) -> AdcUnits:
    """Detect the ADC unit from the median of positive voxels (background zeros excluded)."""
    arr = sitk.GetArrayViewFromImage(adc)
    pos = arr[arr > 0]
    if pos.size == 0:
        raise AdcUnitError("ADC has no positive voxels")
    med = float(np.median(pos))
    for unit, lo, hi, scale in ADC_UNIT_BANDS:
        if lo <= med <= hi:
            return AdcUnits(unit=unit, scale=scale, median_positive=med)
    raise AdcUnitError(f"ADC median {med:.3g} fits no known unit")


def harmonize_adc_units(adc: sitk.Image) -> tuple[sitk.Image, AdcUnits]:
    """Return the ADC in 1e-6 mm^2/s (float32) and the detected unit."""
    units = detect_adc_units(adc)
    out = sitk.Cast(adc, sitk.sitkFloat32)
    if units.scale != 1.0:
        out = out * units.scale
    return out, units


@dataclass(frozen=True)
class NormStats:
    """What :func:`clip_zscore` did (recorded in the sidecar)."""

    p_low: float
    p_high: float
    mean: float
    std: float


def clip_zscore(
    arr: np.ndarray,
    percentiles: tuple[float, float] = (0.5, 99.5),
    valid: np.ndarray | None = None,
) -> tuple[np.ndarray, NormStats]:
    """Clip at the given percentiles, then z-score with the clipped mean and std (float32).

    ``valid`` (optional, bool, same shape) restricts the statistics to those voxels; voxels
    outside it are set to 0 (the neutral z-score) in the output. This is how ADC/HBV voxels
    outside the DWI field of view are filled (ADR-0011): a raw 0 would read as maximally
    restricted diffusion. With ``valid`` None (or all True) the result is bit-identical to the
    unmasked computation.

    Raises ValueError if the clipped array is constant (std == 0) or non-finite.
    """
    a = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise ValueError("non-finite values")
    if valid is not None and bool(np.all(valid)):
        valid = None
    sample = a if valid is None else a[valid]
    if sample.size == 0:
        raise ValueError("constant image")
    lo, hi = np.percentile(sample, percentiles)
    c = np.clip(a, lo, hi)
    cs = c if valid is None else c[valid]
    mean, std = float(cs.mean()), float(cs.std())
    if std <= 1e-8 * max(1.0, abs(mean)):
        raise ValueError("constant image")
    out = ((c - mean) / std).astype(np.float32)
    if valid is not None:
        out[~valid] = 0.0
    return out, NormStats(p_low=float(lo), p_high=float(hi), mean=mean, std=std)
