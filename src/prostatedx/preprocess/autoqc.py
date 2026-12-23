"""Automated QC of preprocessed studies (tier 1 of ADR-0013): ``python -m
prostatedx.preprocess.autoqc`` (``make qc-auto``).

Measures every QC-passed **development-fold** study and raises *flags*: reasons for a person
to look at a study. It excludes nothing and changes no output; exclusion rules stay in
ADR-0011. Version 2 (ADR-0013 amendment 1) flags only what prostate MRI pipelines generally
check in spirit: simple integrity and size sanity checks of the whole-gland mask and of the
ADC inside it (the exact rules and thresholds are still this project's choices):

* **mask form** - not empty, one piece, no holes, no missing slice, not cut by the scan volume;
  since version 2.1 (amendment 3) the one-piece and no-hole checks are also made slice by
  slice, because an outline can be split within a slice and still be one body in 3-D;
* **mask size** - volume against a fixed plausible range and (QC only) the volume in the
  radiology report;
* **ADC units** - the gland's median ADC is in the physiological range;
* **fill** - how much of the outline is outside the ADC or HBV field of view (ADR-0011).

It also *measures*, without flagging, three things that describe the dataset: the in-plane
shift that best matches ADC to T2W around the gland, the share of outlined voxels with a
free-fluid ADC, and how the outlined area changes from slice to slice. These are in
``qc_auto.csv``, and their distributions are in ``summary.json`` and the overview. They were
flags in version 1 and were withdrawn: they are not routine checks elsewhere and are not
validated.

No check can show that the outline is on the prostate. Thresholds are fixed in
:class:`Thresholds` before the first real run and are not tuned on the data (ADR-0013).

Guards: development folds only (the allowlist of :func:`spotcheck.require_dev_keys`; fold-4
keys are refused outright), and label-blind: images, the whole-gland mask, the sidecar and, for
the size cross-check only, the report's ``prostate_volume`` column.

Outputs under ``$PROSTATEDX_DATA/qc_auto/v<version>/`` (per-study content: never committed):
``studies/<key>.json`` (resume cache), ``qc_auto.csv``, ``summary.json`` (aggregate counts and
the thresholds, no study key: the docs cite it by path and sha256) and ``index.html``.
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import json
import multiprocessing
import re
import shutil
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import SimpleITK as sitk
from scipy import ndimage, signal

from prostatedx.data.manifests import data_root, load_sources
from prostatedx.data.marksheet import report_volumes
from prostatedx.io.mha import read_gland_mask, read_picai_study
from prostatedx.preprocess import geometry as geo
from prostatedx.preprocess.config import PreprocessConfig
from prostatedx.preprocess.intensity import harmonize_adc_units
from prostatedx.preprocess.pipeline import outside_dwi_fov
from prostatedx.preprocess.run import GLAND_SUBDIR
from prostatedx.preprocess.sidecar import code_version, file_sha256, write_json_atomic
from prostatedx.preprocess.spotcheck import load_crop, read_qc_table, require_dev_keys
from prostatedx.utils.logging import get_logger, log_fields
from prostatedx.utils.test_lock import REPO_ROOT, TestSetLockedError

log = get_logger(__name__)

AUTOQC_VERSION = "2.1.0"
_SAMPLING_SEED = 20261220  # fixed: the regular sampler perturbs its points from a seed
MARKSHEET = Path("clinical_information/marksheet.csv")


@dataclass(frozen=True)
class Thresholds:
    """Flag thresholds (ADR-0013). Fixed before the first real run; a change is a new version.

    Lengths in mm, volumes in mL, ADC in 1e-6 mm^2/s, shares as fractions.
    """

    #: largest connected piece must hold at least this share of the mask
    min_largest_piece_share: float = 0.98
    #: enclosed holes (3-D) may be at most this share of the filled mask
    max_hole_share: float = 0.005
    #: plausible whole-gland volume (wider than the 15-199 mL of a reader-study cohort)
    volume_ml: tuple[float, float] = (10.0, 250.0)
    #: mask volume / report volume (the report uses an ellipsoid estimate)
    report_ratio: tuple[float, float] = (0.5, 2.0)
    #: a second peak in the area profile is counted if its prominence is this share of the
    #: largest slice (measurement only, no flag)
    peak_prominence: float = 0.15
    #: ADC at or above this is counted as free fluid (urine is reported near 3500);
    #: measurement only, no flag
    fluid_adc: float = 2500.0
    #: fewest valid outlined voxels for a slice's fluid share to be reported; also the fewest
    #: outlined voxels for a slice's pieces and holes to be judged (25 mm2 on the 0.5 mm grid)
    min_slice_voxels: int = 100
    #: plausible median ADC of the gland (catches unit and scaling errors)
    gland_adc: tuple[float, float] = (500.0, 2500.0)
    #: share of the outline that may lie outside the DWI field of view
    max_gland_fill_share: float = 0.01


#: Numbers whose distribution is reported in the summary and the overview. Only ``volume_ml``
#: and ``gland_adc_median`` carry a flag; the others describe the dataset.
DESCRIBE_MIN_N = 20
DESCRIBED_METRICS: tuple[str, ...] = (
    "volume_ml",
    "extent_lr_mm",
    "extent_ap_mm",
    "extent_cc_mm",
    "max_area_jump",
    "n_peaks",
    "max_centroid_step_mm",
    "fluid_share",
    "max_slice_fluid_share",
    "gland_adc_median",
    "shift_inplane_mm",
    "n_split_slices",
    "n_holed_slices",
)
FLAG_HELP: dict[str, str] = {
    "MASK_EMPTY": "the outline is empty",
    "MASK_FRAGMENTS": "the outline is in more than one piece",
    "MASK_HOLES": "the outline has enclosed holes",
    "SLICE_FRAGMENTS": "the outline is in more than one piece within a slice",
    "SLICE_HOLES": "the outline has an enclosed hole within a slice",
    "MASK_SLICE_GAP": "a slice between the first and last outlined slice has no outline",
    "MASK_TOUCHES_VOLUME_EDGE": "the outline reaches the edge of the scanned volume",
    "VOLUME_IMPLAUSIBLE": "the outlined volume is outside the plausible range",
    "VOLUME_VS_REPORT": "the outlined volume disagrees with the radiology report's volume",
    "GLAND_ADC_IMPLAUSIBLE": "the gland's median ADC is outside the physiological range",
    "FILL_IN_GLAND": "part of the outline lies outside the ADC or HBV field of view",
    "NOT_MEASURED": "the study could not be measured (see the error)",
}


# --------------------------------------------------------------------------- measurements


def mask_form(mask: np.ndarray, spacing_zyx: Sequence[float]) -> dict[str, Any]:
    """Shape facts of a (z, y, x) bool mask on a grid with ``spacing_zyx`` (mm).

    Returns pieces (26-connected), the largest piece's share, the share of enclosed 3-D holes,
    slices without mask between the first and last masked slice, contact with the array's
    faces, volume (mL) and bounding-box extents (mm; x = left-right, y = anterior-posterior,
    z = cranio-caudal for an axial grid).
    """
    n = int(mask.sum())
    if n == 0:
        return {"n_voxels": 0}
    labels, n_pieces = ndimage.label(mask, structure=np.ones((3, 3, 3), dtype=bool))
    sizes = np.bincount(labels.ravel())[1:]
    filled = ndimage.binary_fill_holes(mask)
    zs, ys, xs = np.nonzero(mask)
    z_any = mask.reshape(mask.shape[0], -1).any(axis=1)
    sz, sy, sx = (float(v) for v in spacing_zyx)
    faces = {
        "z": bool(zs.min() == 0 or zs.max() == mask.shape[0] - 1),
        "y": bool(ys.min() == 0 or ys.max() == mask.shape[1] - 1),
        "x": bool(xs.min() == 0 or xs.max() == mask.shape[2] - 1),
    }
    return {
        "n_voxels": n,
        "n_pieces": int(n_pieces),
        "largest_piece_share": float(sizes.max() / n),
        "hole_share": float((int(filled.sum()) - n) / int(filled.sum())),
        "n_slices": int(z_any.sum()),
        "n_gap_slices": int((~z_any[zs.min() : zs.max() + 1]).sum()),
        "touches_volume_edge": "".join(a for a, hit in faces.items() if hit),
        "volume_ml": float(n * sz * sy * sx / 1000.0),
        "extent_lr_mm": float((xs.max() - xs.min() + 1) * sx),
        "extent_ap_mm": float((ys.max() - ys.min() + 1) * sy),
        "extent_cc_mm": float((zs.max() - zs.min() + 1) * sz),
    }


def slice_form(mask: np.ndarray, min_slice_voxels: int) -> dict[str, Any]:
    """Pieces and holes of each axial slice of a (z, y, x) bool mask (ADR-0013 amendment 3).

    The 2-D counterpart of the piece and hole numbers of :func:`mask_form`: an outline can be
    two islands in one slice, or a ring, and still be one body without a cavity in 3-D. Per
    slice with at least ``min_slice_voxels`` outlined voxels: the share of the slice's outline
    in its largest 8-connected piece, and enclosed holes (background not 4-connected to the
    slice border) as a share of the filled slice outline. Returns the lowest piece share
    (``min_slice_piece_share``), the highest hole share (``max_slice_hole_share``), both None
    when no slice is large enough, and the full-grid z indexes of slices that are in more than
    one piece (``split_slices``) or have a hole (``holed_slices``): among the slices judged,
    however small the second piece or the hole (the flags use the two shares, these lists only
    say where to look).
    """
    eight = np.ones((3, 3), dtype=bool)
    piece_shares: list[float] = []
    hole_shares: list[float] = []
    split: list[int] = []
    holed: list[int] = []
    for z in range(mask.shape[0]):
        sl = mask[z]
        n = int(sl.sum())
        if n < max(1, min_slice_voxels):
            continue
        labels, n_pieces = ndimage.label(sl, structure=eight)
        n_filled = int(ndimage.binary_fill_holes(sl).sum())
        piece_shares.append(float(np.bincount(labels.ravel())[1:].max() / n))
        hole_shares.append(float((n_filled - n) / n_filled))
        if n_pieces > 1:
            split.append(z)
        if n_filled > n:
            holed.append(z)
    return {
        "min_slice_piece_share": min(piece_shares) if piece_shares else None,
        "max_slice_hole_share": max(hole_shares) if hole_shares else None,
        "n_split_slices": len(split),
        "n_holed_slices": len(holed),
        "split_slices": split,
        "holed_slices": holed,
    }


def slice_profile(
    mask: np.ndarray, spacing_zyx: Sequence[float], peak_prominence: float
) -> dict[str, Any]:
    """How the outline changes from slice to slice of a (z, y, x) bool mask.

    ``areas_mm2`` per slice; ``max_area_jump`` = largest change between neighbouring slices as
    a share of the largest slice, between the first and last outlined slice (the two end slices
    are not compared with their empty neighbours); ``n_peaks`` = peaks of the area profile
    with a prominence of at least ``peak_prominence`` of the largest slice;
    ``max_centroid_step_mm`` = largest in-plane move of the outline's centre between
    consecutive outlined slices (a slice without outline in between is skipped, so a sideways
    jump across a gap still counts).
    """
    _, sy, sx = (float(v) for v in spacing_zyx)
    areas = mask.reshape(mask.shape[0], -1).sum(axis=1).astype(np.float64) * sy * sx
    if areas.max() == 0:
        return {"areas_mm2": [0.0] * len(areas)}
    idx = np.flatnonzero(areas)
    inner = areas[idx[0] : idx[-1] + 1]
    jump = float(np.abs(np.diff(inner)).max() / areas.max()) if inner.size > 1 else 0.0
    padded = np.concatenate([[0.0], inner, [0.0]])
    peaks, _ = signal.find_peaks(padded, prominence=peak_prominence * areas.max())
    cents = []
    for z in idx:
        ys, xs = np.nonzero(mask[z])
        cents.append((ys.mean() * sy, xs.mean() * sx))
    steps = np.zeros(0)
    if len(cents) > 1:
        steps = np.linalg.norm(np.diff(np.asarray(cents), axis=0), axis=1)
    return {
        "areas_mm2": [round(float(a), 1) for a in areas],
        "max_area_jump": jump,
        "n_peaks": len(peaks),
        "max_centroid_step_mm": float(steps.max()) if steps.size else 0.0,
    }


def fluid_shares(
    adc: np.ndarray, mask: np.ndarray, valid: np.ndarray, fluid_adc: float, min_slice_voxels: int
) -> dict[str, Any]:
    """Share of outlined voxels whose ADC reads as free fluid.

    ``adc`` is in 1e-6 mm^2/s on the mask's (z, y, x) grid; ``valid`` marks voxels inside the
    DWI field of view (others are ignored). Returns the overall share, the per-slice shares
    (None for slices with fewer than ``min_slice_voxels`` valid outlined voxels), the largest
    per-slice share with its slice index, and the gland's median ADC.
    """
    inside = mask & valid
    n = int(inside.sum())
    if n == 0:
        return {"fluid_share": None, "gland_adc_median": None}
    fluid = inside & (adc >= fluid_adc)
    per_slice: list[float | None] = []
    for z in range(mask.shape[0]):
        nz = int(inside[z].sum())
        per_slice.append(round(float(fluid[z].sum() / nz), 4) if nz >= min_slice_voxels else None)
    measured = [(v, z) for z, v in enumerate(per_slice) if v is not None]
    worst: tuple[float | None, int | None] = max(measured) if measured else (None, None)
    if not worst[0]:
        worst = (worst[0], None)
    return {
        "fluid_share": float(fluid.sum() / n),
        "fluid_share_by_slice": per_slice,
        "max_slice_fluid_share": worst[0],
        "max_slice_fluid_index": worst[1],
        "gland_adc_median": float(np.median(adc[inside])),
    }


def _plain(arr: np.ndarray, spacing_zyx: Sequence[float], pixel: int) -> sitk.Image:
    """An image with identity direction and zero origin, so transform axes = array axes."""
    img = sitk.GetImageFromArray(arr)
    img = sitk.Cast(img, pixel)
    img.SetSpacing([float(v) for v in spacing_zyx][::-1])
    return img


def estimate_inplane_shift(
    fixed: np.ndarray,
    moving: np.ndarray,
    mask: np.ndarray,
    spacing_zyx: Sequence[float],
    moving_valid: np.ndarray | None = None,
    margin_mm: float = 10.0,
) -> dict[str, Any]:
    """In-plane translation (mm) that best aligns ``moving`` (ADC) to ``fixed`` (T2W).

    Translation-only registration on Mattes mutual information (SimpleITK), evaluated in the
    outline grown by ``margin_mm`` in-plane, regular sampling (deterministic), two resolution
    levels. Only x and y move: with 3 mm slices a through-plane shift is not estimated. Arrays
    are (z, y, x) on one grid; the result is the displacement of ``moving`` relative to
    ``fixed`` along array x and y, and its length. A zero shift means the stored images are
    already at the best match. This is an estimate that can itself fail; it only raises a flag.
    """
    _, sy, sx = (float(v) for v in spacing_zyx)
    if not mask.any():
        return {"shift_inplane_mm": None, "shift_note": "empty mask"}
    grow = np.zeros((1, 2 * round(margin_mm / sy) + 1, 2 * round(margin_mm / sx) + 1), bool)
    grow[:] = True
    region = ndimage.binary_dilation(mask, structure=grow)
    f = _plain(fixed, spacing_zyx, sitk.sitkFloat32)
    m = _plain(moving, spacing_zyx, sitk.sitkFloat32)
    reg = sitk.ImageRegistrationMethod()
    reg.SetNumberOfThreads(1)
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    reg.SetMetricSamplingStrategy(reg.REGULAR)
    reg.SetMetricSamplingPercentage(0.5, _SAMPLING_SEED)
    reg.SetMetricFixedMask(_plain(region.astype(np.uint8), spacing_zyx, sitk.sitkUInt8))
    if moving_valid is not None and not moving_valid.all():
        reg.SetMetricMovingMask(_plain(moving_valid.astype(np.uint8), spacing_zyx, sitk.sitkUInt8))
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.0, minStep=0.01, numberOfIterations=200, relaxationFactor=0.5
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetOptimizerWeights([1.0, 1.0, 0.0])
    reg.SetShrinkFactorsPerLevel([2, 1])
    reg.SetSmoothingSigmasPerLevel([1.0, 0.0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInitialTransform(sitk.TranslationTransform(3), inPlace=False)
    try:
        tx = reg.Execute(f, m)
    except RuntimeError as e:
        return {"shift_inplane_mm": None, "shift_note": str(e).strip().splitlines()[-1][:120]}
    # the transform maps fixed points to moving points: moving content sits at +t
    # rounded to a micrometre: the last float bits vary between runs, the estimate does not
    dx, dy, _ = (round(float(v), 3) for v in tx.GetParameters())
    return {
        "shift_x_mm": dx,
        "shift_y_mm": dy,
        "shift_inplane_mm": round(float(np.hypot(dx, dy)), 3),
        "shift_note": reg.GetOptimizerStopConditionDescription()[:120],
    }


def flags_for(m: Mapping[str, Any], thr: Thresholds) -> list[str]:
    """Flags raised by one study's measurements (integrity and size only; see the module text)."""
    if m.get("error"):
        return ["NOT_MEASURED"]
    if not m.get("n_voxels"):
        return ["MASK_EMPTY"]
    out: list[str] = []

    def flag(name: str, cond: bool) -> None:
        if cond:
            out.append(name)

    flag("MASK_FRAGMENTS", m["largest_piece_share"] < thr.min_largest_piece_share)
    flag("MASK_HOLES", m["hole_share"] > thr.max_hole_share)
    piece = m.get("min_slice_piece_share")
    flag("SLICE_FRAGMENTS", piece is not None and piece < thr.min_largest_piece_share)
    hole = m.get("max_slice_hole_share")
    flag("SLICE_HOLES", hole is not None and hole > thr.max_hole_share)
    flag("MASK_SLICE_GAP", m["n_gap_slices"] > 0)
    flag("MASK_TOUCHES_VOLUME_EDGE", bool(m["touches_volume_edge"]))
    flag("VOLUME_IMPLAUSIBLE", not thr.volume_ml[0] <= m["volume_ml"] <= thr.volume_ml[1])
    ratio = m.get("volume_vs_report")
    flag(
        "VOLUME_VS_REPORT",
        ratio is not None and not thr.report_ratio[0] <= ratio <= thr.report_ratio[1],
    )
    adc = m.get("gland_adc_median")
    flag(
        "GLAND_ADC_IMPLAUSIBLE",
        adc is not None and not thr.gland_adc[0] <= adc <= thr.gland_adc[1],
    )
    fill = m.get("gland_fill_share")
    flag("FILL_IN_GLAND", fill is not None and fill > thr.max_gland_fill_share)
    return out


def describe(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    """Distribution of each of :data:`DESCRIBED_METRICS` over the measured studies.

    ``{metric: {n, p05, median, p95}}`` over finite values. A metric with fewer than
    :data:`DESCRIBE_MIN_N` values is left out, so that a small run (``--limit 3``, ``--keys``)
    cannot put single studies' measurements into ``summary.json``; no study key and no
    extreme value is reported. Takes the measured rows, not rows read back from the CSV.
    """
    out: dict[str, dict[str, float]] = {}
    for metric in DESCRIBED_METRICS:
        vals = [r.get(metric) for r in rows]
        x = np.asarray([float(v) for v in vals if v is not None and np.isfinite(float(v))])
        if x.size >= DESCRIBE_MIN_N:
            p05, med, p95 = (float(v) for v in np.percentile(x, [5, 50, 95]))
            out[metric] = {
                "n": int(x.size),
                "p05": round(p05, 3),
                "median": round(med, 3),
                "p95": round(p95, 3),
            }
    return out


# --------------------------------------------------------------------------- one study


def measure_study(
    key: str,
    pre_dir: Path,
    images_dir: Path,
    gland_dir: Path,
    thr: Thresholds,
) -> dict[str, Any]:
    """All image-derived tier 1 numbers of one development-fold study (no flags yet).

    The whole-gland mask and the ADC are re-derived on the full resampled T2W grid with the
    pipeline's own functions (hard rule 8), so a gland cut by the crop is still measured whole
    and ADC is in physical units. Alignment and fill are measured on the stored crop.
    """
    cfg = PreprocessConfig()
    view = load_crop(pre_dir, key, cfg)  # dev-only guard + hash check of the stored outputs
    raw = read_picai_study(images_dir, key)
    gland = read_gland_mask(gland_dir, key)
    if raw.t2w is None or raw.adc is None or raw.hbv is None or gland is None:
        raise ValueError(f"{key}: raw T2W/ADC/HBV or gland mask not found")
    t2w = sitk.Cast(raw.t2w, sitk.sitkFloat32)
    grid = geo.resample_to_spacing(t2w, cfg.spacing_zyx, geo.LINEAR)
    gland_t2 = geo.resample_to_reference(sitk.Cast(gland > 0, sitk.sitkUInt8), t2w, geo.NEAREST, 0)
    mask = sitk.GetArrayFromImage(geo.resample_to_spacing(gland_t2, cfg.spacing_zyx, geo.NEAREST))
    mask = mask > 0
    adc_img, _ = harmonize_adc_units(sitk.Cast(raw.adc, sitk.sitkFloat32))
    adc = sitk.GetArrayFromImage(
        geo.resample_to_spacing(
            geo.resample_to_reference(adc_img, t2w, geo.LINEAR), cfg.spacing_zyx, geo.LINEAR
        )
    )
    outside = sitk.GetArrayFromImage(outside_dwi_fov(adc_img, t2w, grid)) > 0
    # HBV is its own file on its own grid and is filled separately by the pipeline
    outside_hbv = (
        sitk.GetArrayFromImage(outside_dwi_fov(sitk.Cast(raw.hbv, sitk.sitkFloat32), t2w, grid)) > 0
    )
    m: dict[str, Any] = {"study_key": key}
    m.update(mask_form(mask, cfg.spacing_zyx))
    if not m["n_voxels"]:
        return m
    m.update(slice_form(mask, thr.min_slice_voxels))
    m.update(slice_profile(mask, cfg.spacing_zyx, thr.peak_prominence))
    m.update(fluid_shares(adc, mask, ~outside, thr.fluid_adc, thr.min_slice_voxels))
    m["gland_fill_share_adc"] = float((mask & outside).sum() / mask.sum())
    m["gland_fill_share_hbv"] = float((mask & outside_hbv).sum() / mask.sum())
    m["gland_fill_share"] = float((mask & (outside | outside_hbv)).sum() / mask.sum())
    start = view.start_xyz
    fill = sitk.GetArrayFromImage(
        geo.crop_at(sitk.GetImageFromArray(outside.astype(np.uint8)), start, cfg.crop_zyx)
    )
    m.update(
        estimate_inplane_shift(
            view.channels["t2w"], view.channels["adc"], view.gland, view.spacing_zyx, fill == 0
        )
    )
    m["gland_fraction_outside_crop"] = view.sidecar.get("crop", {}).get("gland_fraction_outside")
    m["qc_warnings"] = ";".join(dict.fromkeys(view.sidecar.get("qc", {}).get("warnings", [])))
    return m


def _cache_tag(thr: Thresholds) -> dict[str, Any]:
    return {
        "autoqc_version": AUTOQC_VERSION,
        "preprocess_version": PreprocessConfig().version,
        "thresholds": json.loads(json.dumps(asdict(thr))),
    }


def measure_cached(
    key: str,
    pre_dir: Path,
    images_dir: Path,
    gland_dir: Path,
    out_dir: Path,
    thr: Thresholds,
    report_volume_ml: float | None,
) -> dict[str, Any]:
    """:func:`measure_study` with a per-study JSON cache; a failure becomes an ``error`` row.

    The cache entry is reused only for the same tool version, preprocessing version,
    thresholds and sidecar file hash (the sidecar holds the hashes of the stored images). The
    report volume is not cached: it is joined on every run, so a changed marksheet or
    ``--no-report-volume`` takes effect. Fold-4 keys always raise.
    """
    require_dev_keys([key])
    cache = out_dir / "studies" / f"{key}.json"
    tag = _cache_tag(thr)
    side_hash = file_sha256(pre_dir / f"{key}.json") if (pre_dir / f"{key}.json").exists() else ""
    if cache.exists():
        try:
            old = json.loads(cache.read_text())
        except ValueError:
            old = {}
        if old.get("tag") == tag and old.get("sidecar_sha256") == side_hash and "metrics" in old:
            return _with_report(old["metrics"], report_volume_ml)
    try:
        metrics = measure_study(key, pre_dir, images_dir, gland_dir, thr)
    except TestSetLockedError:
        raise
    except Exception as e:  # one study must not stop the run (as in preprocess.run)
        # not cached: the next run tries this study again
        return {"study_key": key, "error": f"{type(e).__name__}: {e}"[:300]}
    cache.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(cache, {"tag": tag, "sidecar_sha256": side_hash, "metrics": metrics})
    return _with_report(metrics, report_volume_ml)


def _with_report(metrics: Mapping[str, Any], report_volume_ml: float | None) -> dict[str, Any]:
    """The cached, image-derived metrics plus the comparison with the report's volume."""
    m = dict(metrics)
    m["report_volume_ml"] = report_volume_ml
    vol = m.get("volume_ml")
    m["volume_vs_report"] = vol / report_volume_ml if vol and report_volume_ml else None
    return m


# --------------------------------------------------------------------------- run and report

CSV_SKIP = ("areas_mm2", "fluid_share_by_slice")


def keep_previous_outputs(out_dir: Path) -> Path | None:
    """Keep the table, summary and overview of another tool version before they are replaced.

    Reviews are drawn from one version's ``qc_auto.csv`` and record its sha256, so a run of a
    new version copies the old files to ``out_dir/previous/autoqc-v<old>/`` first (once; an
    existing copy is never overwritten). Returns that folder, or None if nothing was copied.
    """
    summary = out_dir / "summary.json"
    if not summary.is_file():
        return None
    try:
        old = str(json.loads(summary.read_text()).get("autoqc_version", ""))
    except (OSError, ValueError):
        return None
    if not old or old == AUTOQC_VERSION or not re.fullmatch(r"[0-9A-Za-z.+-]+", old):
        return None
    dest = out_dir / "previous" / f"autoqc-v{old}"
    if dest.exists():
        return None
    dest.mkdir(parents=True)
    for name in ("qc_auto.csv", "summary.json", "index.html"):
        if (out_dir / name).is_file():
            shutil.copy2(out_dir / name, dest / name)
    return dest


def _work(args: tuple[Any, ...]) -> dict[str, Any]:
    return measure_cached(*args)


def _one_thread() -> None:
    # each worker is one process on one core; SimpleITK would otherwise use every core
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)


def _hist_png(values: Sequence[float], title: str, lines: Sequence[float]) -> str:
    fig, ax = plt.subplots(figsize=(4.2, 2.4), dpi=100)
    ax.hist(values, bins=40, color="#257de0")
    for v in lines:
        ax.axvline(v, color="#b3261e", linewidth=1, linestyle="--")
    ax.set_title(title, fontsize=9, loc="left")
    ax.tick_params(labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def write_overview(
    path: Path, summary: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]
) -> None:
    """Self-contained HTML overview: flag counts, flagged studies per flag, distributions."""
    e = html.escape
    thr = summary["thresholds"]
    limits: dict[str, Sequence[float]] = {
        "volume_ml": thr["volume_ml"],
        "gland_adc_median": thr["gland_adc"],
    }
    by_flag: dict[str, list[str]] = {}
    for r in rows:
        for f in str(r.get("flags", "")).split(";"):
            if f:
                by_flag.setdefault(f, []).append(str(r["study_key"]))
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Automated QC</title>",
        "<style>body{font:15px/1.5 -apple-system,'Segoe UI',Helvetica,Arial,sans-serif;"
        "max-width:1100px;margin:0 auto;padding:24px;color:#191919}table{border-collapse:"
        "collapse;font-size:13px}th,td{border-bottom:1px solid #e3e3e3;padding:4px 10px;"
        "text-align:left;vertical-align:top}th{background:#f5f5f5}.small{color:#555;font-size:13px}"
        ".notice{border-left:4px solid #b26a00;background:#fff7e6;padding:8px 14px}"
        "code{background:#f3f3f3;padding:1px 4px}img{border:1px solid #ddd;margin:4px}</style>",
        "</head><body><h1>Automated QC (tier 1)</h1>",
        f"<p class='small'>Preprocessing v{e(str(summary['preprocess_version']))} &middot; tool "
        f"v{e(str(summary['autoqc_version']))} &middot; code "
        f"<code>{e(str(summary['code'].get('git_sha'))[:12])}</code> &middot; "
        f"{summary['n_studies']} development-fold studies, {summary['n_flagged']} with at least "
        f"one flag, {summary['n_not_measured']} not measured</p>",
        "<p class='notice'>Research use only. A flag is a reason to look at a study, not a "
        "verdict, and no check shows that an outline is on the prostate. Development folds "
        "only; label-blind. Contains per-study content: do not commit or share.</p>",
        "<h2>Flags</h2><table><tr><th>Flag</th><th>Studies</th><th>Meaning</th></tr>",
    ]
    for f, n in sorted(summary["flag_counts"].items(), key=lambda kv: (-kv[1], kv[0])):
        meaning = FLAG_HELP.get(f, "")
        parts.append(f"<tr><td><code>{e(f)}</code></td><td>{n}</td><td>{e(meaning)}</td></tr>")
    parts.append(
        "</table><h2>Distributions</h2><p class='small'>Dashed lines: thresholds, where a flag "
        "uses the number. Shift, fluid share and the slice numbers carry no flag: they describe "
        "the dataset.</p>"
    )
    for metric in DESCRIBED_METRICS:
        vals = [float(r[metric]) for r in rows if r.get(metric) not in (None, "")]
        if len(vals) >= 2:
            png = _hist_png(vals, metric, limits.get(metric, ()))
            parts.append(f"<img alt='{e(metric)} histogram' src='data:image/png;base64,{png}'>")
    parts.append("<h2>Flagged studies</h2>")
    for f in sorted(by_flag):
        keys = sorted(by_flag[f])
        parts.append(f"<p><code>{e(f)}</code> ({len(keys)}): {e(', '.join(keys))}</p>")
    parts.append("</body></html>\n")
    path.write_text("".join(parts), encoding="utf-8")


def run_autoqc(
    pre_dir: Path,
    images_dir: Path,
    gland_dir: Path,
    out_dir: Path,
    *,
    marksheet: Path | None = None,
    keys: Sequence[str] | None = None,
    limit: int | None = None,
    workers: int = 1,
    thr: Thresholds | None = None,
) -> dict[str, Any]:
    """Measure, flag and report; returns the summary (also ``summary.json``).

    ``keys`` = None takes every QC-passed development study of ``pre_dir/qc_table.csv`` (in key
    order; ``limit`` keeps the first N). ``marksheet`` = None skips the report-volume check.
    Finished studies are cached under ``out_dir/studies`` and reused on the next run.
    """
    thr = thr or Thresholds()
    if out_dir.resolve().is_relative_to(REPO_ROOT.resolve()):
        raise ValueError(f"{out_dir} is inside the repository (hard rule 1); use $PROSTATEDX_DATA")
    table = pre_dir / "qc_table.csv"
    passed = [
        r["study_key"]
        for r in read_qc_table(table)
        if str(r.get("passed", "")).strip().lower() == "true"
    ]
    if keys is not None and not keys:
        raise ValueError("--keys was given without a study key")
    todo = list(dict.fromkeys(require_dev_keys(keys))) if keys else passed
    missing = sorted(set(todo) - set(passed))
    if missing:
        raise ValueError(f"not QC-passed development studies: {', '.join(missing[:5])}")
    if limit is not None:
        todo = todo[: max(0, limit)]
    if not todo:
        raise ValueError("no studies to measure")
    volumes = report_volumes(marksheet, todo) if marksheet is not None else {}
    jobs = [(k, pre_dir, images_dir, gland_dir, out_dir, thr, volumes.get(k)) for k in todo]
    out_dir.mkdir(parents=True, exist_ok=True)
    keep_previous_outputs(out_dir)
    results: list[dict[str, Any]] = []
    if workers > 1:
        # spawn, not fork (SimpleITK runs threads; see preprocess.run._run_pool), and no
        # max_tasks_per_child (it hangs on Python 3.12). If a worker dies, the studies not yet
        # returned become NOT_MEASURED rows; finished ones are cached, so a rerun resumes.
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(workers, mp_context=ctx, initializer=_one_thread) as pool:
            try:
                for n, m in enumerate(pool.map(_work, jobs, chunksize=1), 1):
                    results.append(m)
                    if n % 25 == 0 or n == len(jobs):
                        log.info("qc-auto progress", extra=log_fields(done=n, n=len(jobs)))
            except BrokenProcessPool:
                log.error("qc-auto worker died", extra=log_fields(done=len(results), n=len(jobs)))
                results += [
                    {"study_key": j[0], "error": "worker process died; run again to resume"}
                    for j in jobs[len(results) :]
                ]
    else:
        for n, job in enumerate(jobs, 1):
            results.append(_work(job))
            if n % 25 == 0 or n == len(jobs):
                log.info("qc-auto progress", extra=log_fields(done=n, n=len(jobs)))
    rows: list[dict[str, Any]] = []
    for m in results:
        flags = flags_for(m, thr)
        row = {
            k: " ".join(str(i) for i in v) if isinstance(v, list) else v
            for k, v in m.items()
            if k not in CSV_SKIP
        }
        row["flags"] = ";".join(flags)
        row["n_flags"] = len(flags)
        rows.append(row)
    columns = list(dict.fromkeys(["study_key", "n_flags", "flags"] + [k for r in rows for k in r]))
    with (out_dir / "qc_auto.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)
    counts = Counter(f for r in rows for f in r["flags"].split(";") if f)
    summary: dict[str, Any] = {
        "schema": 2,
        "autoqc_version": AUTOQC_VERSION,
        "preprocess_version": PreprocessConfig().version,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "code": code_version(),
        "cohort": "PI-CAI development folds 0-3, QC-passed (fold 4 and Prostate158 never read)",
        "label_blind": True,
        "qc_table_sha256": file_sha256(table),
        "thresholds": json.loads(json.dumps(asdict(thr))),
        "n_studies": len(rows),
        "n_flagged": sum(1 for r in rows if r["n_flags"]),
        "n_not_measured": counts.get("NOT_MEASURED", 0),
        "n_with_report_volume": sum(1 for r in rows if r.get("report_volume_ml")),
        "flag_counts": dict(sorted(counts.items())),
        "described": describe(results),
        "n_shift_not_estimated": sum(
            1 for r in rows if not r.get("error") and r.get("shift_inplane_mm") is None
        ),
    }
    write_json_atomic(out_dir / "summary.json", summary)
    write_overview(out_dir / "index.html", summary, rows)
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; exit 0 = every study measured, 1 = some not measured, 2 = refused."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--pre-dir", type=Path, default=None, help="default: $DATA/preprocessed/v<ver>")
    ap.add_argument("--images-dir", type=Path, default=None, help="default: $DATA/picai/images")
    ap.add_argument("--gland-dir", type=Path, default=None, help="default: picai_labels Bosma22b")
    ap.add_argument("--marksheet", type=Path, default=None, help="default: picai_labels marksheet")
    ap.add_argument(
        "--no-report-volume",
        action="store_true",
        help="skip the comparison with the radiology report's prostate volume",
    )
    ap.add_argument("--out-dir", type=Path, default=None, help="default: $DATA/qc_auto/v<ver>")
    ap.add_argument("--keys", nargs="*", default=None, help="only these development-fold studies")
    ap.add_argument(
        "--limit", type=int, default=None, help="first N studies (3, then 30, then all)"
    )
    ap.add_argument("--workers", type=int, default=1, help="worker processes")
    args = ap.parse_args(argv)
    cfg = PreprocessConfig()
    explicit = (args.pre_dir, args.images_dir, args.gland_dir, args.out_dir)
    need_root = None in explicit or (args.marksheet is None and not args.no_report_volume)
    root = data_root() if need_root else Path()
    sources = load_sources()
    labels_dir = root / sources["picai_labels"]["local_dir"]
    marksheet = None if args.no_report_volume else args.marksheet or labels_dir / MARKSHEET
    out = args.out_dir or root / "qc_auto" / f"v{cfg.version}"
    try:
        summary = run_autoqc(
            args.pre_dir or root / "preprocessed" / f"v{cfg.version}",
            args.images_dir or root / sources["zenodo"]["picai_images"]["local_dir"],
            args.gland_dir or labels_dir / GLAND_SUBDIR,
            out,
            marksheet=marksheet,
            keys=args.keys,
            limit=args.limit,
            workers=args.workers,
        )
    except (TestSetLockedError, ValueError, FileNotFoundError) as e:
        sys.stderr.write(f"qc-auto refused: {e}\n")
        return 2
    sys.stdout.write(
        f"{summary['n_studies']} studies measured, {summary['n_flagged']} flagged, "
        f"{summary['n_not_measured']} not measured\n"
        + "".join(f"  {n:5d}  {f}\n" for f, n in summary["flag_counts"].items())
        + f"overview: {out / 'index.html'}\ntable:    {out / 'qc_auto.csv'}\n"
        f"summary:  {out / 'summary.json'}\n"
    )
    return 1 if summary["n_not_measured"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
