"""Prostate158 external-test metrics, exactly as ADR-0007 allows (and nothing more).

1. **Gland segmentation (primary):** head-B mask vs whole gland = union of reader-1 zonal
   labels (``t2_anatomy_reader1``: any non-zero label). Dice, HD95, volume Bland-Altman.
2. **PI-RADS ≥ 4 lesion detection (primary):** detection maps vs reader-1 ADC tumor masks via
   ``picai_eval``; reader 2 as a secondary reference and an inter-reader ceiling. AP and
   sensitivity at pre-specified FP/case. Never called csPCa detection.
3. **Case level (secondary, conditional):** only if the WS0 audit found exactly 102 cases with a
   non-empty reader-1 tumor mask. Target is named
   ``any_grade_pca_with_pirads4plus_lesion_vs_control``. Operating points come from PI-CAI.

Deliberately absent: threshold fitting, recalibration and anything that compares these numbers
with PI-CAI fold 4. Pixel data reaches this module only through
``prostatedx.data.external.load_case``, which enforces the test-set unlock; the functions here
take arrays so that they can be tested on synthetic data.

One study per patient in Prostate158, so the bootstrap clusters are the cases themselves.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from prostatedx.evaluate.bootstrap import N_BOOT_DEFAULT, bootstrap_metric, bootstrap_statistic
from prostatedx.evaluate.detection import (
    DEFAULT_FP_PER_CASE,
    bootstrap_detection,
    evaluate_detection,
    lesion_sensitivity_at_fp,
)
from prostatedx.evaluate.gland import bland_altman, segmentation_metrics
from prostatedx.evaluate.metrics import METRICS
from prostatedx.evaluate.operating_points import evaluate_operating_points

CASE_TARGET_NAME = "any_grade_pca_with_pirads4plus_lesion_vs_control"
LESION_TARGET_NAME = "pirads4plus_lesion_detection"
GLAND_TARGET_NAME = "whole_gland_segmentation_vs_reader1"


class CaseLevelNotPermittedError(RuntimeError):
    """Raised when the ADR-0007 audit gate (exactly 102 reader-1 tumor masks) did not pass."""


def whole_gland_from_anatomy(anatomy: npt.ArrayLike) -> npt.NDArray[np.bool_]:
    """Whole-gland reference: union of all non-zero reader-1 zonal labels."""
    return np.asarray(anatomy) > 0


def gland_external(
    cases: Sequence[tuple[Hashable, npt.ArrayLike, npt.ArrayLike, Sequence[float]]],
    rng: np.random.Generator,
    n_boot: int = N_BOOT_DEFAULT,
) -> dict[str, Any]:
    """Per-case gland metrics and summaries with bootstrap CIs.

    ``cases``: ``(case_id, predicted_gland_mask, reader1_anatomy, spacing_zyx_mm)``.
    Returns ``per_case`` (DataFrame), mean Dice and median HD95 with CIs, and Bland-Altman of
    predicted vs reference volume (mL).
    """
    rows = []
    for cid, pred, anatomy, spacing in cases:
        m = segmentation_metrics(pred, whole_gland_from_anatomy(anatomy), spacing)
        rows.append({"case_id": cid, **m})
    df = pd.DataFrame(rows)
    groups = np.arange(len(df))
    dice_v = df["dice"].to_numpy()
    hd_v = df["hd95_mm"].to_numpy()
    return {
        "target": GLAND_TARGET_NAME,
        "per_case": df,
        "mean_dice": bootstrap_statistic(
            len(df), groups, lambda i: float(np.mean(dice_v[i])), rng, n_boot
        ).as_dict(),
        "median_hd95_mm": bootstrap_statistic(
            len(df), groups, lambda i: float(np.nanmedian(hd_v[i])), rng, n_boot
        ).as_dict(),
        "volume_bland_altman_ml": bland_altman(df["volume_pred_ml"], df["volume_ref_ml"]),
    }


def lesion_external(
    detection_maps: Sequence[npt.NDArray[Any]],
    tumor_masks: Sequence[npt.NDArray[Any]],
    case_ids: Sequence[Hashable],
    rng: np.random.Generator,
    fp_per_case: Sequence[float] = DEFAULT_FP_PER_CASE,
    n_boot: int = N_BOOT_DEFAULT,
    reference: str = "reader1",
) -> dict[str, Any]:
    """Detection of annotated PI-RADS ≥ 4 lesions (``picai_eval``), with bootstrap CIs.

    Pass reader-1 ADC masks for the primary analysis, or the reader-2 subset with
    ``reference="reader2"`` for the secondary one. Masks are binarized (> 0).
    """
    masks = [(np.asarray(m) > 0).astype(np.int32) for m in tumor_masks]
    metrics = evaluate_detection(detection_maps, masks, case_ids)
    ci = bootstrap_detection(
        metrics, {c: c for c in case_ids}, rng, n_boot=n_boot, fp_per_case=fp_per_case
    )
    return {
        "target": LESION_TARGET_NAME,
        "reference": reference,
        "lesion_ap": ci["lesion_ap"].as_dict(),
        **{k: v.as_dict() for k, v in ci.items() if k.startswith("sens_at_")},
        "num_cases": int(metrics.num_cases),
        "num_lesions": int(metrics.num_lesions),
    }


def inter_reader_ceiling(
    reader1: Sequence[npt.NDArray[Any]],
    reader2: Sequence[npt.NDArray[Any]],
    case_ids: Sequence[Hashable],
) -> dict[str, Any]:
    """Reader 2 scored as a 'detector' against reader 1 (confidence 1 for every lesion).

    Gives reader-2 lesion sensitivity and false positives per case against reader 1: a
    ceiling for how well any detector can agree with reader 1 on these cases.
    """
    det = [(np.asarray(m) > 0).astype(np.float32) for m in reader2]
    ref = [(np.asarray(m) > 0).astype(np.int32) for m in reader1]
    metrics = evaluate_detection(det, ref, case_ids)
    flat = metrics.lesion_results_flat
    n_fp = sum(1 for is_lesion, conf, _ in flat if not is_lesion and conf > 0)
    return {
        "reader2_sensitivity_vs_reader1": lesion_sensitivity_at_fp(
            flat, metrics.num_cases, float("inf")
        ),
        "reader2_fp_per_case_vs_reader1": n_fp / metrics.num_cases,
        "num_cases": int(metrics.num_cases),
        "num_lesions_reader1": int(metrics.num_lesions),
    }


def case_level_external(
    has_reader1_tumor: npt.ArrayLike,
    prob: npt.ArrayLike,
    audit_gate_passed: bool,
    picai_thresholds: dict[str, float],
    rng: np.random.Generator,
    n_boot: int = N_BOOT_DEFAULT,
) -> dict[str, Any]:
    """Secondary case-level analysis (ADR-0007 §3), only if the audit gate passed.

    ``has_reader1_tumor`` is 1 for a case with a non-empty reader-1 tumor mask, else 0 (a
    control). ``picai_thresholds`` are the operating points frozen on PI-CAI OOF predictions;
    they are applied unchanged.
    """
    if not audit_gate_passed:
        raise CaseLevelNotPermittedError(
            "ADR-0007: the audit did not find exactly 102 non-empty reader-1 tumor masks; "
            "no case-level external metric is reported"
        )
    y = np.asarray(has_reader1_tumor).astype(int)
    p = np.asarray(prob, dtype=float)
    groups = np.arange(len(y))
    return {
        "target": CASE_TARGET_NAME,
        "auroc": bootstrap_metric(y, p, groups, METRICS["auroc"], rng, n_boot).as_dict(),
        "operating_points_fixed_on_picai": evaluate_operating_points(
            y, p, picai_thresholds, groups, rng, n_boot
        ),
        "n": len(y),
        "n_pos": int(y.sum()),
    }
