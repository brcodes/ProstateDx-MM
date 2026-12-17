"""Lesion-level evaluation through ``picai_eval`` (the PI-CAI reference implementation).

Verified against the installed sources (picai-eval 1.4.13, report-guided-annotation 0.3.4):

- ``picai_eval.evaluate(y_det, y_true, sample_weight, subject_list, min_overlap=0.10,
  overlap_func="IoU", case_confidence_func="max", ...)`` returns a ``Metrics`` object.
  A detection map must hold non-overlapping connected components with **one confidence per
  component** (``parse_detection_map`` raises on softmax input). Lesion hits need IoU ≥ 0.10.
- ``Metrics.calc_AP(subject_list)`` / ``calc_auroc(subject_list)`` accept a subject list with
  repeats, so a bootstrap can resample subjects. ``Metrics.score`` is ``(AUROC + AP) / 2``.
- ``Metrics.lesion_TPR_at_FPR(f)`` is lesion sensitivity at ``f`` false positives per case.
- ``picai_eval.statistical_helper.perform_permutation_test(scores_baseline,
  scores_alternative, method=None, iterations=1_000_000)`` is a **one-sided** test that the
  alternative is better, on per-run scores (one score per independently trained model);
  exact when the two lists hold ≤ 20 runs in total.
- ``report_guided_annotation.extract_lesion_candidates(softmax, threshold="dynamic-fast",
  ...)`` returns ``(detection_map, confidences, indexed_blobs)``. The picai_baseline nnU-Net
  evaluation (pinned commit 2f31d8e7) passes ``threshold="dynamic"``; we do the same.
- Both packages ``print`` a banner on import; we import them with stdout redirected.

Case-level AUROC: ``picai_eval`` derives the case score from the detection map (max) by
default. Our model has a case head, so :func:`evaluate_detection` can replace ``case_pred``
with the case-head probability, and the case label with the study label; the ranking score
then uses that AUROC. Which case score is used is recorded in the summary.
"""

from __future__ import annotations

import contextlib
import importlib
import io
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from functools import cache
from typing import Any

import numpy as np
import numpy.typing as npt

from prostatedx.evaluate.bootstrap import (
    N_BOOT_DEFAULT,
    Estimate,
    cluster_members,
    percentile_ci,
)

DEFAULT_FP_PER_CASE: tuple[float, ...] = (0.25, 0.5, 1.0)
EXTRACTION_THRESHOLD = "dynamic"  # as in picai_baseline nnunet/eval.py @ 2f31d8e7
MIN_OVERLAP = 0.10  # picai_eval default (IoU), used by PI-CAI


@cache
def _quiet_import(name: str) -> Any:
    """Import a module whose import prints a banner to stdout, without the banner."""
    with contextlib.redirect_stdout(io.StringIO()):
        return importlib.import_module(name)


def detection_map_from_softmax(
    softmax: npt.NDArray[np.floating[Any]], threshold: str | float = EXTRACTION_THRESHOLD
) -> npt.NDArray[np.float64]:
    """Convert a lesion softmax volume into a ``picai_eval`` detection map.

    Uses ``report_guided_annotation.extract_lesion_candidates`` (the PI-CAI convention), so
    each connected component carries a single confidence. Axis order is unchanged (z, y, x).
    """
    rga = _quiet_import("report_guided_annotation")
    det, _, _ = rga.extract_lesion_candidates(np.asarray(softmax), threshold=threshold)
    return np.asarray(det, dtype=np.float64)


def evaluate_detection(
    y_det: Iterable[npt.NDArray[Any]],
    y_true: Iterable[npt.NDArray[Any]],
    subject_ids: Sequence[Hashable],
    case_scores: Mapping[Hashable, float] | None = None,
    case_labels: Mapping[Hashable, int] | None = None,
    min_overlap: float = MIN_OVERLAP,
    num_parallel_calls: int = 1,
) -> Any:
    """Run ``picai_eval.evaluate`` and return its ``Metrics`` object.

    ``y_true`` must be binary lesion masks (ISUP ≥ 2 already binarized by
    ``prostatedx.data.labels``). ``case_scores`` / ``case_labels``, keyed by subject ID,
    replace picai_eval's detection-map-derived case score and label.
    """
    pe = _quiet_import("picai_eval")
    subjects = list(subject_ids)
    dets, trues = list(y_det), list(y_true)
    if len(set(subjects)) != len(subjects):
        raise ValueError("subject_ids must be unique")
    if not (len(dets) == len(trues) == len(subjects)):
        # picai_eval zips its inputs and would silently drop studies past the shortest one
        raise ValueError(
            f"count mismatch: {len(dets)} detection maps, {len(trues)} labels, "
            f"{len(subjects)} subject IDs"
        )
    metrics = pe.evaluate(
        y_det=dets,
        y_true=trues,
        subject_list=subjects,
        min_overlap=min_overlap,
        num_parallel_calls=num_parallel_calls,
        verbose=0,
    )
    if case_scores is not None:
        metrics.case_pred = {s: float(case_scores[s]) for s in metrics.subject_list}
    if case_labels is not None:
        metrics.case_target = {s: int(case_labels[s]) for s in metrics.subject_list}
    return metrics


def lesion_sensitivity_at_fp(
    lesion_results: Iterable[tuple[int, float, float]], n_cases: int, fp_per_case: float
) -> float:
    """Lesion sensitivity at ≤ ``fp_per_case`` false positives per case.

    Unmatched ground-truth lesions enter ``picai_eval``'s lesion list with confidence 0 and
    are never counted as detected. This equals ``Metrics.lesion_TPR_at_FPR`` whenever the list
    holds a confidence-0 entry (any missed lesion), which is the realistic case. When every
    lesion is hit, ``picai_eval``'s ``calculate_counts`` overwrites its lowest-threshold point
    ("extend curve to infinity") and under-reports sensitivity there; we count that point.
    Tests pin both behaviours.
    """
    arr = np.asarray(list(lesion_results), dtype=float).reshape(-1, 3)
    is_lesion, conf = arr[:, 0].astype(bool), arr[:, 1]
    n_lesions = int(is_lesion.sum())
    if n_lesions == 0 or n_cases == 0:
        return float("nan")
    # Sort once (descending); evaluate only at the last row of each tied-confidence block.
    keep = conf > 0
    c, les = conf[keep], is_lesion[keep]
    order = np.argsort(-c, kind="stable")
    c, les = c[order], les[order]
    tp = np.cumsum(les)
    fp = np.cumsum(~les)
    block_end = np.r_[c[1:] != c[:-1], True] if c.size else np.zeros(0, dtype=bool)
    ok = block_end & (fp / n_cases <= fp_per_case)
    best = float(tp[ok].max()) / n_lesions if ok.any() else 0.0
    return best


@dataclass(frozen=True)
class DetectionSummary:
    """Point estimates from one ``Metrics`` object."""

    lesion_ap: float
    case_auroc: float
    ranking_score: float
    sensitivity_at_fp: dict[float, float]
    num_cases: int
    num_lesions: int
    case_score_source: str = field(default="detection_map_max")

    def as_dict(self) -> dict[str, Any]:
        """Plain dict for JSON output (FP keys as strings)."""
        d = asdict(self)
        d["sensitivity_at_fp"] = {str(k): v for k, v in self.sensitivity_at_fp.items()}
        return d


def summarize(
    metrics: Any,
    fp_per_case: Sequence[float] = DEFAULT_FP_PER_CASE,
    case_score_source: str = "detection_map_max",
) -> DetectionSummary:
    """AP, case AUROC, ranking score and lesion sensitivity at fixed FP/case."""
    flat = metrics.lesion_results_flat
    return DetectionSummary(
        lesion_ap=float(metrics.AP),
        case_auroc=float(metrics.auroc),
        ranking_score=float(metrics.score),
        sensitivity_at_fp={
            f: lesion_sensitivity_at_fp(flat, metrics.num_cases, f) for f in fp_per_case
        },
        num_cases=int(metrics.num_cases),
        num_lesions=int(metrics.num_lesions),
        case_score_source=case_score_source,
    )


def bootstrap_detection(
    metrics: Any,
    patient_of: Mapping[Hashable, Hashable],
    rng: np.random.Generator,
    n_boot: int = N_BOOT_DEFAULT,
    alpha: float = 0.05,
    fp_per_case: Sequence[float] = DEFAULT_FP_PER_CASE,
) -> dict[str, Estimate]:
    """Patient-clustered bootstrap CIs for lesion AP, case AUROC, ranking score and
    sensitivity at each FP/case. ``patient_of`` maps subject (study) ID to patient ID.

    (``Metrics.bootstrap_score_ci`` resamples studies, not patients, so it is not used.)
    """
    subjects = list(metrics.subject_list)
    members = cluster_members(np.asarray([str(patient_of[s]) for s in subjects]))
    names = ["lesion_ap", "case_auroc", "ranking_score"] + [f"sens_at_{f}_fp" for f in fp_per_case]
    reps: dict[str, list[float]] = {k: [] for k in names}
    for _ in range(n_boot):
        pick = rng.integers(0, len(members), size=len(members))
        sample = [subjects[i] for g in pick for i in members[g]]
        targets = {metrics.case_target[s] for s in sample}
        flat = metrics.get_lesion_results_flat(subject_list=sample)
        has_lesion = any(is_lesion for is_lesion, _, _ in flat)
        ap = float(metrics.calc_AP(subject_list=sample)) if has_lesion else float("nan")
        if np.isfinite(ap):
            reps["lesion_ap"].append(ap)
        if len(targets) == 2:
            auc = float(metrics.calc_auroc(subject_list=sample))
            reps["case_auroc"].append(auc)
            if np.isfinite(ap):
                reps["ranking_score"].append((auc + ap) / 2)
        for f in fp_per_case:
            v = lesion_sensitivity_at_fp(flat, len(sample), f)
            if np.isfinite(v):
                reps[f"sens_at_{f}_fp"].append(v)
    point = summarize(metrics, fp_per_case)
    points = {
        "lesion_ap": point.lesion_ap,
        "case_auroc": point.case_auroc,
        "ranking_score": point.ranking_score,
        **{f"sens_at_{f}_fp": point.sensitivity_at_fp[f] for f in fp_per_case},
    }
    out: dict[str, Estimate] = {}
    for k in names:
        lo, hi = percentile_ci(reps[k], alpha)
        out[k] = Estimate(points[k], lo, hi, n_boot, len(reps[k]))
    return out


def permutation_test(
    scores_baseline: Sequence[float],
    scores_alternative: Sequence[float],
    iterations: int = 1_000_000,
    method: str | None = None,
) -> float:
    """``picai_eval`` permutation test across independently trained instances.

    One-sided p-value for "alternative is better than baseline", from per-run scores (e.g. the
    ranking score of each of 3 seeds x 4 folds). Exact when ≤ 20 runs in total.
    """
    sh = _quiet_import("picai_eval.statistical_helper")
    return float(
        sh.perform_permutation_test(
            scores_baseline=list(scores_baseline),
            scores_alternative=list(scores_alternative),
            method=method,
            iterations=iterations,
        )
    )
