"""Gland head (B) evaluation: Dice, HD95, volume and Bland-Altman agreement.

Arrays are numpy (z, y, x); ``spacing`` is the physical voxel size in mm in the same
(z, y, x) order (e.g. ``(3.0, 0.5, 0.5)``). Volumes are in mL (1 mL = 1,000 mm³).

HD95 follows MONAI's ``compute_hausdorff_distance(percentile=95)``: the larger of the two
directed 95th-percentile surface distances. Surfaces are boundary voxels (mask minus its
6-connected erosion); distances are Euclidean in mm.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import ndimage, stats

Spacing = Sequence[float]


def dice(a: npt.ArrayLike, b: npt.ArrayLike) -> float:
    """Dice similarity of two binary masks. Both empty → 1.0 (perfect agreement)."""
    x = np.asarray(a).astype(bool)
    y = np.asarray(b).astype(bool)
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch {x.shape} vs {y.shape}")
    denom = int(x.sum() + y.sum())
    return 1.0 if denom == 0 else 2.0 * int((x & y).sum()) / denom


def volume_ml(mask: npt.ArrayLike, spacing: Spacing) -> float:
    """Mask volume in mL from voxel count x voxel volume (mm³) / 1,000."""
    return float(np.asarray(mask).astype(bool).sum() * float(np.prod(spacing)) / 1000.0)


def _surface(mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    eroded = ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(3, 1))
    return np.asarray(mask & ~eroded, dtype=bool)


def _directed(
    src: npt.NDArray[np.bool_], dst: npt.NDArray[np.bool_], spacing: Spacing, q: float
) -> float:
    dist_to_dst = ndimage.distance_transform_edt(~dst, sampling=tuple(spacing))
    return float(np.percentile(np.asarray(dist_to_dst)[src], q))


def hd95(a: npt.ArrayLike, b: npt.ArrayLike, spacing: Spacing, percentile: float = 95) -> float:
    """95th-percentile symmetric Hausdorff distance in mm. NaN if either mask is empty."""
    x = np.asarray(a).astype(bool)
    y = np.asarray(b).astype(bool)
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch {x.shape} vs {y.shape}")
    if not x.any() or not y.any():
        return float("nan")
    sx, sy = _surface(x), _surface(y)
    return max(_directed(sx, sy, spacing, percentile), _directed(sy, sx, spacing, percentile))


def segmentation_metrics(
    pred: npt.ArrayLike, ref: npt.ArrayLike, spacing: Spacing
) -> dict[str, float]:
    """Dice, HD95 (mm) and both volumes (mL) for one case."""
    return {
        "dice": dice(pred, ref),
        "hd95_mm": hd95(pred, ref, spacing),
        "volume_pred_ml": volume_ml(pred, spacing),
        "volume_ref_ml": volume_ml(ref, spacing),
    }


def bland_altman(
    method: npt.ArrayLike, reference: npt.ArrayLike, alpha: float = 0.05, log: bool = False
) -> dict[str, Any]:
    """Bland-Altman agreement of ``method`` vs ``reference`` (e.g. head-B volume vs reported).

    Differences are ``method - reference`` (or log-ratios if ``log``; then ``bias`` and limits
    are back-transformed ratios in ``*_ratio`` keys). Returns bias, SD, 95% limits of agreement,
    exact t CIs for the bias and approximate CIs for each limit (Bland & Altman 1999,
    SE(LoA) ≈ SD·sqrt(3/n)), and the proportional-bias slope of difference on mean.
    Pairs with a missing value are dropped and counted.
    """
    m = np.asarray(method, dtype=float)
    r = np.asarray(reference, dtype=float)
    ok = np.isfinite(m) & np.isfinite(r)
    if log:
        ok &= (m > 0) & (r > 0)
    m, r = m[ok], r[ok]
    n = len(m)
    if n < 3:
        raise ValueError("Bland-Altman needs at least 3 complete pairs")
    diff = np.log(m) - np.log(r) if log else m - r
    mean = (m + r) / 2
    bias = float(diff.mean())
    sd = float(diff.std(ddof=1))
    z = float(stats.norm.ppf(1 - alpha / 2))
    t = float(stats.t.ppf(1 - alpha / 2, n - 1))
    se_bias = sd / np.sqrt(n)
    se_loa = sd * np.sqrt(3.0 / n)
    lower, upper = bias - z * sd, bias + z * sd
    flat = np.ptp(diff) == 0 or np.ptp(mean) == 0
    slope = 0.0 if flat else float(stats.linregress(mean, diff).slope)
    out: dict[str, Any] = {
        "n": n,
        "n_dropped": int((~ok).sum()),
        "scale": "log_ratio" if log else "difference",
        "bias": bias,
        "bias_lo": bias - t * se_bias,
        "bias_hi": bias + t * se_bias,
        "sd": sd,
        "loa_lower": lower,
        "loa_lower_lo": lower - t * se_loa,
        "loa_lower_hi": lower + t * se_loa,
        "loa_upper": upper,
        "loa_upper_lo": upper - t * se_loa,
        "loa_upper_hi": upper + t * se_loa,
        "proportional_bias_slope": slope,
    }
    if log:
        for k in ("bias", "loa_lower", "loa_upper"):
            out[f"{k}_ratio"] = float(np.exp(out[k]))
    return out
