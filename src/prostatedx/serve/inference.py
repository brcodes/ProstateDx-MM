"""One study through the model: RawStudy -> preprocessing (shared path) -> ONNX -> outputs.

Preprocessing is :func:`prostatedx.preprocess.pipeline.preprocess_study` with
``crop="two_pass"`` and the bundle's gland head as the pass-1 predictor; it is never
re-implemented here (CLAUDE.md hard rule 8). A failed QC gate raises :class:`QCRejectedError`,
which the API turns into HTTP 422 with the reason codes.

Geometry: model outputs live on the crop grid (spacing ``bundle.preprocess.spacing_zyx`` mm,
numpy z, y, x). :func:`to_source_grid` maps a label map back onto the original T2W grid
(nearest neighbour) for DICOM SEG.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import SimpleITK as sitk

from prostatedx.evaluate.detection import EXTRACTION_THRESHOLD, _quiet_import
from prostatedx.io.study import RawStudy
from prostatedx.preprocess import geometry as geo
from prostatedx.preprocess.pipeline import preprocess_study
from prostatedx.serve.bundle import GLAND_THRESHOLD, ModelBundle, stable_sigmoid
from prostatedx.utils.logging import get_logger, log_fields

log = get_logger(__name__)


class QCRejectedError(Exception):
    """The input QC gate rejected the study (reason codes from ``preprocess.qc.Reason``)."""

    def __init__(self, reasons: list[str], details: list[str]) -> None:
        super().__init__(", ".join(reasons))
        self.reasons = reasons
        self.details = details


@dataclass(frozen=True)
class LesionCandidate:
    """One connected component of the detection map (crop grid)."""

    id: int
    confidence: float
    n_voxels: int
    volume_ml: float
    centroid_lps_mm: tuple[float, float, float]


@dataclass
class StudyResult:
    """Everything the API and the DICOM writers need. Arrays are (z, y, x) on the crop grid."""

    case_logit: float
    probability: float | None
    uncalibrated_score: float
    gland_volume_ml: float
    psad: float | None
    lesions: list[LesionCandidate]
    lesion_labels: np.ndarray  # int16; 0 = background, k = lesion id k
    gland_mask: np.ndarray  # uint8
    reference: sitk.Image  # carries the crop grid's geometry
    qc_warnings: list[str]
    qc_details: list[str]
    reader_meta: dict[str, Any] = field(default_factory=dict)


def extract_lesions(
    lesion_prob: np.ndarray,
    reference: sitk.Image,
    voxel_volume_ml: float,
    threshold: str | float = EXTRACTION_THRESHOLD,
) -> tuple[list[LesionCandidate], np.ndarray]:
    """Detection map -> lesion candidates, with the PI-CAI extraction convention.

    ``report_guided_annotation.extract_lesion_candidates``; the default threshold is the
    evaluation code's (``evaluate.detection.EXTRACTION_THRESHOLD``), so served lesions are the
    lesions that were scored. Lesions are renumbered 1.. by descending confidence.
    """
    rga = _quiet_import("report_guided_annotation")
    _det, confidences, labels = rga.extract_lesion_candidates(
        lesion_prob.astype(np.float64), threshold=threshold
    )
    labels = np.asarray(labels)
    out_labels = np.zeros(labels.shape, dtype=np.int16)
    lesions: list[LesionCandidate] = []
    ranked = sorted(confidences, key=lambda t: -float(t[1]))
    for new_id, (comp_id, conf) in enumerate(ranked, start=1):
        comp = labels == comp_id
        n = int(comp.sum())
        if n == 0:
            continue
        out_labels[comp] = new_id
        zyx = np.argwhere(comp).mean(axis=0)
        lps = reference.TransformContinuousIndexToPhysicalPoint(
            (float(zyx[2]), float(zyx[1]), float(zyx[0]))
        )
        lesions.append(
            LesionCandidate(
                id=new_id,
                confidence=float(conf),
                n_voxels=n,
                volume_ml=n * voxel_volume_ml,
                centroid_lps_mm=(
                    round(lps[0], 2),
                    round(lps[1], 2),
                    round(lps[2], 2),
                ),
            )
        )
    return lesions, out_labels


def analyze_study(
    raw: RawStudy, bundle: ModelBundle, *, age: float | None, psa_ng_ml: float | None
) -> StudyResult:
    """Run the shared preprocessing, the model and lesion extraction on one study.

    Raises:
        QCRejectedError: the QC gate failed (missing/unmappable sequences, non-axial T2W, FOV
            mismatch, unknown ADC units, ...).
    """
    pre = preprocess_study(
        raw, bundle.preprocess, crop="two_pass", gland_predictor=bundle.gland_predictor
    )
    details = [f"{i.code}: {i.detail}" for i in pre.qc.issues if i.detail]
    if not pre.passed or pre.image is None or pre.reference is None:
        raise QCRejectedError(pre.qc.errors, details)
    out = bundle.run(pre.image, age, psa_ng_ml)
    lesions, labels = extract_lesions(
        out.lesion_prob, pre.reference, bundle.voxel_volume_ml, bundle.lesion_threshold
    )
    score = stable_sigmoid(out.case_logit)
    log.info(
        "study analysed",
        extra=log_fields(
            study=raw.key,
            n_lesions=len(lesions),
            warnings=pre.qc.warnings,
            gland_passes=pre.sidecar.get("gland_predictions"),
        ),
    )
    return StudyResult(
        case_logit=out.case_logit,
        probability=bundle.calibrate(out.case_logit),
        uncalibrated_score=score,
        gland_volume_ml=out.gland_volume_ml,
        psad=out.psad,
        lesions=lesions,
        lesion_labels=labels,
        gland_mask=(out.gland_prob > GLAND_THRESHOLD).astype(np.uint8),
        reference=pre.reference,
        qc_warnings=pre.qc.warnings,
        qc_details=details,
        reader_meta=dict(raw.meta),
    )


def to_source_grid(labels: np.ndarray, reference: sitk.Image, t2w: sitk.Image) -> np.ndarray:
    """Map a (z, y, x) label array on the crop grid onto the T2W grid (nearest; 0 outside).

    Returns a (z, y, x) array with the T2W image's size, in its index order.
    """
    img = sitk.GetImageFromArray(labels.astype(np.int16))
    img.CopyInformation(reference)
    out = geo.resample_to_reference(img, t2w, geo.NEAREST, 0)
    return np.asarray(sitk.GetArrayFromImage(out))
