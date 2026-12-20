"""The one preprocessing path (CLAUDE.md hard rule 8): RawStudy -> QC -> tensors + sidecar.

Steps (PROJECT_PLAN §2.5):

1. Sequence QC: required sequences present, 3-D, axial T2W, slice thickness, finite values,
   ADC units detected and harmonized to 1e-6 mm^2/s, ADC/HBV cover the region of interest.
2. Resample ADC and HBV onto the T2W grid (linear; masks nearest), then everything to
   3.0 x 0.5 x 0.5 mm (z, y, x).
3. Crop 20 x 256 x 256 (z, y, x): ``gland`` = centred on the whole-gland mask centroid
   (training); ``two_pass`` = centre crop -> gland predictor -> recentre (inference); ``center``
   = picai_prep-compatible centre crop (ablation).
4. Per-sequence percentile clip (0.5-99.5) and z-score over the crop.
5. Sidecar with provenance and sha256 of every output array.

Training (MHA) and serving (DICOM) call exactly this function.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import SimpleITK as sitk

from prostatedx.io.study import SEQUENCES, RawStudy
from prostatedx.preprocess import geometry as geo
from prostatedx.preprocess.config import CropStrategy, PreprocessConfig
from prostatedx.preprocess.intensity import (
    AdcUnitError,
    NormStats,
    clip_zscore,
    harmonize_adc_units,
)
from prostatedx.preprocess.qc import QCReport, Reason
from prostatedx.preprocess.sidecar import SIDECAR_SCHEMA, array_sha256, code_version, geometry

#: Pass-1 gland predictor for ``two_pass`` cropping: takes the normalized (3, z, y, x) float32
#: centre crop and an image carrying that crop's geometry, and returns a (z, y, x) mask
#: (non-zero = gland) on the same grid.
GlandPredictor = Callable[[np.ndarray, sitk.Image], np.ndarray]

_IO_CODES = {r.value for r in Reason}


@dataclass
class PreprocessedStudy:
    """Output of :func:`preprocess_study`.

    ``image`` is (3, z, y, x) float32 with channels (t2w, adc, hbv), or None if QC failed.
    ``masks`` are uint8 (z, y, x) on the same crop grid. ``reference`` is a float32 image that
    carries the crop grid's geometry (for writing NIfTI and mapping predictions back).
    """

    key: str
    image: np.ndarray | None
    masks: dict[str, np.ndarray]
    reference: sitk.Image | None
    qc: QCReport
    sidecar: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.qc.passed


def _center_start(image: sitk.Image, crop_zyx: tuple[int, int, int]) -> tuple[int, int, int]:
    """Start index (x, y, z) matching picai_prep ``crop_or_pad`` (crop floor, pad floor-low)."""
    out = []
    for n, w in zip(image.GetSize(), crop_zyx[::-1], strict=True):
        out.append((n - w) // 2 if n >= w else -((w - n) // 2))
    return (out[0], out[1], out[2])


def outside_dwi_fov(dwi: sitk.Image, t2w: sitk.Image, grid: sitk.Image) -> sitk.Image:
    """uint8 mask on ``grid`` (resampled T2W): 1 inside T2W's field of view where ``dwi`` values
    are not fully real.

    An all-ones image on the DWI grid goes through the same two linear resamplings as ADC/HBV
    (onto T2W with 0 outside, then to the target spacing); a voxel is valid only where that
    stays ~1. So voxels outside the DWI field of view *and* the boundary band whose values are
    blended with the zero fill are both excluded and filled neutrally (ADR-0011). Voxels
    outside T2W's own field of view are 0 here: they are padding in every channel alike.
    """
    ones = sitk.Image(dwi.GetSize(), sitk.sitkFloat32) + 1.0
    ones.CopyInformation(dwi)
    w = geo.resample_to_spacing(
        geo.resample_to_reference(ones, t2w, geo.LINEAR, 0.0), grid_spacing_zyx(grid), geo.LINEAR
    )
    w_arr = sitk.GetArrayFromImage(w)
    if w_arr.shape != sitk.GetArrayViewFromImage(grid).shape:
        raise ValueError(f"DWI FOV weight grid {w_arr.shape} != image grid")
    out = geo.inside_fov(t2w, grid) & (w_arr < 1.0 - 1e-3)
    img = sitk.GetImageFromArray(out.astype(np.uint8))
    img.CopyInformation(grid)
    return img


def grid_spacing_zyx(img: sitk.Image) -> tuple[float, float, float]:
    """Spacing in (z, y, x) mm order."""
    sx, sy, sz = img.GetSpacing()
    return (sz, sy, sx)


def _input_qc(raw: RawStudy, cfg: PreprocessConfig, qc: QCReport) -> dict[str, sitk.Image]:
    for code in raw.meta.get("io_issues", []):
        if code in _IO_CODES:
            qc.add(code, "reader")
    if raw.source == "dicom" and not raw.meta.get("sequence_map_verified", False):
        qc.add(Reason.SEQUENCE_MAP_UNVERIFIED, str(raw.meta.get("sequence_map", "")))
    n_t2w = int(raw.meta.get("series_candidates", {}).get("t2w", 0))
    if raw.source == "dicom" and n_t2w > 1:
        # several T2W series fit the map (a repeated acquisition) and the reader's tie-breakers
        # chose one; no header rule reproduces PI-CAI's curated pick (ADR-0012), so the
        # reader should confirm which series was analysed
        qc.add(Reason.REPEATED_T2W, f"{n_t2w} T2W series fit the site map; one chosen by rule")
    if raw.meta.get("hbv_source") == "computed":
        qc.add(Reason.HBV_COMPUTED, f"b={raw.meta.get('hbv_b_value')}")
    hbv_b = raw.meta.get("hbv_b_value")
    if hbv_b is not None and float(hbv_b) < cfg.hbv_target_b:
        # e.g. some ProstateX CALC_BVAL series are b=1000; kept as acquired, but flagged
        qc.add(Reason.HBV_LOW_B, f"b={float(hbv_b):g} < {cfg.hbv_target_b:g}")
    present: dict[str, sitk.Image] = {}
    for seq, img in raw.images().items():
        if img is None:
            if not any(i.code == Reason.HBV_NOT_COMPUTABLE for i in qc.issues) or seq != "hbv":
                qc.add(f"MISSING_{seq.upper()}")
            continue
        if img.GetDimension() != 3 or min(img.GetSize()) < 2:
            qc.add(Reason.NOT_3D, seq)
            continue
        arr = sitk.GetArrayViewFromImage(img)
        if not np.all(np.isfinite(arr)):
            qc.add(Reason.NON_FINITE, seq)
            continue
        dz = img.GetSpacing()[2]
        if dz > cfg.max_slice_thickness_mm + 1e-6:
            qc.add(Reason.SLICE_TOO_THICK, f"{seq}: {dz:.2f} mm")
        else:
            pirads = cfg.pirads_t2w_thickness_mm if seq == "t2w" else cfg.pirads_dwi_thickness_mm
            if dz > pirads + 0.05:  # tolerance for rounded DICOM spacing
                qc.add(Reason.SLICE_THICKER_THAN_PIRADS, f"{seq}: {dz:.2f} mm")
        if float(arr.max()) == float(arr.min()):
            qc.add(Reason.CONSTANT_IMAGE, seq)
        present[seq] = sitk.Cast(img, sitk.sitkFloat32)
    t2w = present.get("t2w")
    if t2w is not None:
        cos = geo.slice_normal_cosine(t2w)
        tilt = float(np.degrees(np.arccos(min(1.0, cos))))
        if cos < cfg.min_axial_cosine:
            qc.add(Reason.NOT_AXIAL, f"|cos|={cos:.3f} (tilt {tilt:.1f} deg)")
        elif cos < cfg.warn_axial_cosine:
            # slice normal = third direction column (SimpleITK, row-major 3x3), LPS
            n_lr = abs(float(np.asarray(t2w.GetDirection()).reshape(3, 3)[0, 2]))
            detail = f"|cos|={cos:.3f} (tilt {tilt:.1f} deg, normal L-R component {n_lr:.2f})"
            if n_lr > cfg.max_oblique_lr_component:
                qc.add(Reason.NOT_AXIAL, detail + ": not tilted about the left-right axis")
            else:
                qc.add(Reason.OBLIQUE_T2W, detail)
    return present


def preprocess_study(
    raw: RawStudy,
    cfg: PreprocessConfig | None = None,
    *,
    crop: CropStrategy = "gland",
    gland_mask: sitk.Image | None = None,
    extra_masks: Mapping[str, sitk.Image] | None = None,
    gland_predictor: GlandPredictor | None = None,
) -> PreprocessedStudy:
    """Run QC, resampling, cropping and normalization on one study.

    Args:
        raw: the study from :mod:`prostatedx.io.mha` or :mod:`prostatedx.io.dicom`.
        cfg: settings (default :class:`PreprocessConfig`).
        crop: ``gland`` (needs ``gland_mask``), ``two_pass`` (needs ``gland_predictor``) or
            ``center``.
        gland_mask: whole-gland mask (any grid; resampled nearest onto T2W). Also used for the
            FOV-coverage ROI and the crop-truncation check when given.
        extra_masks: other label maps (e.g. lesion annotations) to carry through with nearest
            interpolation and the same crop. Values are preserved (no binarization here).
        gland_predictor: pass-1 model for ``two_pass``.
    """
    cfg = cfg or PreprocessConfig()
    qc = QCReport()
    present = _input_qc(raw, cfg, qc)
    side: dict[str, Any] = {
        "schema": SIDECAR_SCHEMA,
        "study_key": raw.key,
        "source_format": raw.source,
        "config": cfg.to_dict(),
        "crop_strategy": crop,
        "code": code_version(),
        "inputs": {seq: geometry(img) for seq, img in present.items()},
        "reader_meta": {k: v for k, v in raw.meta.items() if k not in ("io_issues",)},
    }

    def done(
        image: np.ndarray | None = None,
        masks: dict[str, np.ndarray] | None = None,
        ref: sitk.Image | None = None,
    ) -> PreprocessedStudy:
        side["qc"] = qc.to_dict()
        return PreprocessedStudy(raw.key, image, masks or {}, ref, qc, side)

    if crop == "gland" and gland_mask is None:
        raise ValueError("crop='gland' needs gland_mask")
    if crop == "two_pass" and gland_predictor is None:
        raise ValueError("crop='two_pass' needs gland_predictor")
    if not qc.passed:
        return done()

    t2w = present["t2w"]
    # ADC units
    try:
        adc, units = harmonize_adc_units(present["adc"])
    except AdcUnitError as e:
        qc.add(Reason.ADC_UNITS_UNKNOWN, str(e))
        return done()
    side["adc_units"] = {
        "detected": units.unit,
        "scale_to_1e-6_mm2_s": units.scale,
        "median_positive": round(units.median_positive, 6),
    }
    if units.scale != 1.0:
        qc.add(Reason.ADC_UNITS_CONVERTED, units.unit)
    hbv = present["hbv"]

    # masks onto the T2W grid
    masks_t2: dict[str, sitk.Image] = {}
    if gland_mask is not None:
        masks_t2["gland"] = geo.resample_to_reference(
            sitk.Cast(gland_mask > 0, sitk.sitkUInt8), t2w, geo.NEAREST, 0
        )
    for name, m in (extra_masks or {}).items():
        masks_t2[name] = geo.resample_to_reference(
            sitk.Cast(m, sitk.sitkUInt8), t2w, geo.NEAREST, 0
        )
    gland_arr = sitk.GetArrayViewFromImage(masks_t2["gland"]) > 0 if "gland" in masks_t2 else None
    if gland_arr is not None and not gland_arr.any():
        if crop == "gland":
            qc.add(Reason.GLAND_MASK_EMPTY)
        gland_arr = None

    # field-of-view coverage of ADC/HBV over the ROI (gland if known, else central box)
    roi = gland_arr if gland_arr is not None else geo.central_roi(t2w)
    side["fov_coverage"] = {}
    for seq, img in (("adc", adc), ("hbv", hbv)):
        cov = geo.coverage(img, t2w, roi)
        side["fov_coverage"][seq] = round(cov, 4)
        if cov < cfg.min_fov_coverage:
            qc.add(Reason.FOV_MISMATCH, f"{seq}: {cov:.3f}")
        elif cov < cfg.warn_fov_coverage:
            qc.add(Reason.PARTIAL_DWI_COVERAGE, f"{seq}: {cov:.3f}")
    if not qc.passed:
        return done()

    # resample: ADC/HBV -> T2W grid -> target spacing
    vols = {
        "t2w": t2w,
        "adc": geo.resample_to_reference(adc, t2w, geo.LINEAR),
        "hbv": geo.resample_to_reference(hbv, t2w, geo.LINEAR),
    }
    vols = {k: geo.resample_to_spacing(v, cfg.spacing_zyx, geo.LINEAR) for k, v in vols.items()}
    masks_rs = {
        k: geo.resample_to_spacing(m, cfg.spacing_zyx, geo.NEAREST) for k, m in masks_t2.items()
    }
    grid = vols["t2w"]
    # voxels inside the T2W field of view but outside ADC/HBV's: filled neutrally (ADR-0011)
    outside_dwi = {
        seq: outside_dwi_fov(src, t2w, grid) for seq, src in (("adc", adc), ("hbv", hbv))
    }

    def crop_all(start: tuple[int, int, int]) -> tuple[np.ndarray, list[NormStats]]:
        chans, stats = [], []
        for seq in SEQUENCES:
            arr = sitk.GetArrayFromImage(geo.crop_at(vols[seq], start, cfg.crop_zyx))
            valid = None
            if seq in outside_dwi:
                # GetArrayFromImage (a copy): a view of a temporary image would dangle
                valid = (
                    sitk.GetArrayFromImage(geo.crop_at(outside_dwi[seq], start, cfg.crop_zyx)) == 0
                )
            z, st = clip_zscore(arr, cfg.clip_percentiles, valid)
            chans.append(z)
            stats.append(st)
        return np.stack(chans), stats

    # crop
    start = _center_start(grid, cfg.crop_zyx)
    center_mm: tuple[float, float, float] | None = None
    if crop == "gland" and "gland" in masks_rs:
        center_mm = geo.centroid_physical(masks_rs["gland"])
    elif crop == "two_pass" and gland_predictor is not None:
        # Pass 1 on the centre crop, then re-centre on the predicted gland. If the first crop
        # cut the gland off, its centroid is biased toward the crop, so repeat (at most
        # cfg.max_gland_passes predictions) until the crop stops moving.
        n_pred = 0
        while n_pred < cfg.max_gland_passes:
            try:
                x, _ = crop_all(start)
            except ValueError as e:
                qc.add(Reason.CONSTANT_IMAGE, f"gland pass {n_pred + 1}: {e}")
                return done()
            ref_i = geo.crop_at(grid, start, cfg.crop_zyx)
            pred = np.asarray(gland_predictor(x, ref_i))
            n_pred += 1
            if pred.shape != x.shape[1:]:
                raise ValueError(f"gland predictor returned {pred.shape}, expected {x.shape[1:]}")
            pred_img = sitk.GetImageFromArray((pred > 0).astype(np.uint8))
            pred_img.CopyInformation(ref_i)
            c = geo.centroid_physical(pred_img)
            if c is None:
                if center_mm is None:
                    qc.add(Reason.GLAND_NOT_FOUND, "pass 1 empty; centre crop kept")
                break
            center_mm = c
            new_start = geo.crop_start_for_center(grid, c, cfg.crop_zyx)
            if new_start == start:
                break
            start = new_start
        side["gland_predictions"] = n_pred
    if center_mm is not None:
        start = geo.crop_start_for_center(grid, center_mm, cfg.crop_zyx)
    side["crop"] = {
        "start_index_xyz": list(start),
        "center_lps_mm": None if center_mm is None else [round(v, 3) for v in center_mm],
        "size_zyx": list(cfg.crop_zyx),
        "resampled_size_xyz": list(grid.GetSize()),
    }
    if "gland" in masks_rs:
        out_frac = geo.fraction_outside(masks_rs["gland"], start, cfg.crop_zyx)
        side["crop"]["gland_fraction_outside"] = round(out_frac, 5)
        if out_frac > cfg.max_gland_truncation:
            qc.add(Reason.CROP_TRUNCATES_GLAND, f"{out_frac:.3f}")

    try:
        image, stats = crop_all(start)
    except ValueError as e:
        qc.add(Reason.CONSTANT_IMAGE, str(e))
        return done()
    ref = geo.crop_at(grid, start, cfg.crop_zyx)
    side["dwi_fov_filled_fraction"] = {
        seq: round(float(sitk.GetArrayFromImage(geo.crop_at(m, start, cfg.crop_zyx)).mean()), 5)
        for seq, m in outside_dwi.items()
    }
    masks = {
        k: sitk.GetArrayFromImage(geo.crop_at(m, start, cfg.crop_zyx)).astype(np.uint8)
        for k, m in masks_rs.items()
    }
    side["normalization"] = {
        seq: {k: round(v, 6) for k, v in vars(st).items()}
        for seq, st in zip(SEQUENCES, stats, strict=True)
    }
    side["output_geometry"] = geometry(ref)
    side["sha256"] = {
        **{seq: array_sha256(image[i]) for i, seq in enumerate(SEQUENCES)},
        **{k: array_sha256(v) for k, v in masks.items()},
        "image": array_sha256(image),
    }
    return done(image, masks, ref)
