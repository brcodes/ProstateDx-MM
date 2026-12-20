"""DICOM SEG (gland + lesion candidates) and DICOM SR (TID 1500) with highdicom.

Built against highdicom 0.29.1 (signatures checked in the installed package, 17 Dec 2026).

**SEG** (BINARY, one frame per referenced T2W instance): segment 1 = prostate gland (model head
B), segments 2.. = lesion candidates in descending confidence (lesion ``k`` -> segment
``k + 1``). Frames are aligned to the source T2W instances by ImagePositionPatient, so the SEG
overlays the T2W series in any viewer.

**SR** (Comprehensive 3D SR, TID 1500 Measurement Report), evidence = the T2W instances + the
SEG:

* case group (TID 1501): calibrated probability of cancer (DCM 111047), or the uncalibrated
  score under a private code when the bundle has no calibration; model PSAD; a text item with
  the research-use disclaimer; one text item per input QC warning code (private code
  ``QCWARN``, e.g. ``REPEATED_T2W``), so a reader in the PACS sees what the HTTP response says.
* gland group (TID 1411, volumetric ROI -> SEG segment 1): volume (SCT 118565006), mL.
* one group per lesion (TID 1411 -> its SEG segment): volume, mL, and detection confidence.

Codes without a standard equivalent use the private scheme ``99PDX`` (DICOM PS3.16 allows
private coding schemes starting with ``99``).

PHI: highdicom copies the Patient and General Study modules from the source images so the
results file under the same patient and study; nothing else is copied, and nothing here is
logged except salted tokens.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import highdicom as hd
import numpy as np
import pydicom
import SimpleITK as sitk
from highdicom.sr import CodedConcept
from pydicom.dataelem import DataElement
from pydicom.sr.codedict import codes
from pydicom.uid import generate_uid

from prostatedx import __version__ as PACKAGE_VERSION  # noqa: N812
from prostatedx.serve.inference import StudyResult, to_source_grid
from prostatedx.utils.logging import get_logger, log_fields, safe_id

log = get_logger(__name__)

MANUFACTURER = "ProstateDx-MM (research use only)"
DEVICE_NAME = "ProstateDx-MM"
PRIVATE_SCHEME = "99PDX"
UCUM_ML = CodedConcept("mL", "UCUM", "milliliter")
UCUM_ONE = CodedConcept("1", "UCUM", "no units")
UCUM_PSAD = CodedConcept("ng/mL/mL", "UCUM", "nanogram per milliliter per milliliter")
CODE_PSAD = CodedConcept("PSAD", PRIVATE_SCHEME, "PSA density (model gland volume)")
CODE_UNCAL = CodedConcept("UNCALSCORE", PRIVATE_SCHEME, "Uncalibrated csPCa score")
CODE_LESION_CONF = CodedConcept("LESIONCONF", PRIVATE_SCHEME, "Lesion detection confidence")
CODE_DISCLAIMER = CodedConcept("DISCLAIMER", PRIVATE_SCHEME, "Disclaimer")
#: one text item per input QC warning code (e.g. REPEATED_T2W), so a PACS reader sees it too
CODE_QC_WARNING = CodedConcept("QCWARN", PRIVATE_SCHEME, "Input QC warning")
CODE_CSPCA = CodedConcept("CSPCA", PRIVATE_SCHEME, "Clinically significant prostate cancer")
#: SCT 719178004 "Multiparametric magnetic resonance imaging of prostate (procedure)"; the
#: meaning is shortened because DICOM caps CodeMeaning at 64 characters.
PROCEDURE_MPMRI_PROSTATE = CodedConcept("719178004", "SCT", "Multiparametric MRI of prostate")
GLAND_SEGMENT = 1


@dataclass(frozen=True)
class OutputInfo:
    """Model facts written into the outputs."""

    model_name: str
    model_version: str  # e.g. onnx sha256 prefix
    trained: bool
    disclaimer: str

    @property
    def label_suffix(self) -> str:
        return "RESEARCH ONLY" + ("" if self.trained else ", UNTRAINED")


#: Kept from the source study so the results file under the right patient and study.
LINKING_ATTRIBUTES: frozenset[str] = frozenset(
    {"PatientID", "IssuerOfPatientID", "StudyInstanceUID", "AccessionNumber", "StudyID"}
)
#: Type 2 attributes of the Patient / General Study modules: must be present, may be empty.
BLANKED_TYPE2: tuple[str, ...] = (
    "PatientName",
    "PatientBirthDate",
    "PatientSex",
    "StudyDate",
    "StudyTime",
    "ReferringPhysicianName",
)
#: Study-level people/place attributes highdicom may copy from the General Study module;
#: removed (outside the Patient group, which is filtered by allowlist instead).
REMOVED_STUDY: tuple[str, ...] = (
    "StudyDescription",
    "ReferringPhysicianIdentificationSequence",
    "ReferringPhysicianAddress",
    "ReferringPhysicianTelephoneNumbers",
    "PhysiciansOfRecord",
    "PhysiciansOfRecordIdentificationSequence",
    "NameOfPhysiciansReadingStudy",
    "PhysiciansReadingStudyIdentificationSequence",
    "RequestingPhysician",
    "InstitutionName",
    "InstitutionAddress",
    "InstitutionalDepartmentName",
    "AdmittingDiagnosesDescription",
    "AdmittingDiagnosesCodeSequence",
    "IssuerOfAccessionNumberSequence",
    "ReferencedStudySequence",
    "ProcedureCodeSequence",
)
_PATIENT_GROUP = 0x0010
_PATIENT_KEEP: frozenset[str] = frozenset(
    {"PatientID", "IssuerOfPatientID", *("PatientName", "PatientBirthDate", "PatientSex")}
)


def minimize_identifiers(ds: pydicom.Dataset) -> pydicom.Dataset:
    """Keep only the identifiers that link a result to its source study (CLAUDE.md rule 9).

    highdicom copies the whole Patient and General Study modules from the source images. Here:

    * every top-level Patient-group (0010,xxxx) element not in an allowlist is removed (other
      names, mother's birth name, address, comments, age, ...);
    * required Type 2 attributes (:data:`BLANKED_TYPE2`) are emptied;
    * study-level people/place attributes (:data:`REMOVED_STUDY`) are removed;
    * linking attributes (:data:`LINKING_ATTRIBUTES`) stay.

    Modifies and returns ``ds``.
    """
    for elem in list(ds):
        if elem.tag.group == _PATIENT_GROUP and elem.keyword not in _PATIENT_KEEP:
            del ds[elem.tag]
    for kw in BLANKED_TYPE2:
        if kw in ds:
            # a new element, not ``setattr``: highdicom shares DataElement objects with the
            # source datasets, so assigning the value would blank the sources too
            elem = ds[kw]
            ds[elem.tag] = DataElement(elem.tag, elem.VR, "")
    for kw in REMOVED_STUDY:
        if kw in ds:
            delattr(ds, kw)
    return ds


def read_source_instances(files: Sequence[object]) -> list[pydicom.Dataset]:
    """Read the T2W source instances (full datasets; highdicom needs their attributes)."""
    return [pydicom.dcmread(str(f)) for f in files]


def _algorithm(info: OutputInfo) -> hd.AlgorithmIdentificationSequence:
    return hd.AlgorithmIdentificationSequence(
        name=DEVICE_NAME,
        family=codes.DCM.ArtificialIntelligence,
        version=f"{info.model_name}:{info.model_version}",
    )


def frames_for_sources(
    labels_t2w: np.ndarray, t2w: sitk.Image, sources: Sequence[pydicom.Dataset]
) -> np.ndarray:
    """Pick the label slice for each source instance by its ImagePositionPatient.

    ``labels_t2w`` is (z, y, x) on the T2W grid; returns (n_sources, rows, cols) in the order of
    ``sources``. Raises if an instance does not sit on a T2W slice (wrong series).
    """
    out = np.zeros((len(sources), *labels_t2w.shape[1:]), dtype=labels_t2w.dtype)
    nz = labels_t2w.shape[0]
    for i, ds in enumerate(sources):
        ipp = tuple(float(v) for v in ds.ImagePositionPatient)
        idx = t2w.TransformPhysicalPointToContinuousIndex(ipp)
        k = round(idx[2])
        if abs(idx[2] - k) > 0.05 or abs(idx[0]) > 0.05 or abs(idx[1]) > 0.05 or not 0 <= k < nz:
            raise ValueError("source instance is not a slice of the T2W image")
        if (int(ds.Rows), int(ds.Columns)) != labels_t2w.shape[1:]:
            raise ValueError("source instance size differs from the T2W image")
        out[i] = labels_t2w[k]
    return out


def build_seg(
    result: StudyResult,
    t2w: sitk.Image,
    sources: Sequence[pydicom.Dataset],
    info: OutputInfo,
) -> hd.seg.Segmentation:
    """DICOM SEG with the gland (segment 1) and lesion candidates (segments 2..)."""
    gland = to_source_grid(result.gland_mask, result.reference, t2w) > 0
    lesions = to_source_grid(result.lesion_labels, result.reference, t2w)
    # one binary plane per segment (frames, rows, cols, segments): segments may overlap, so a
    # lesion inside the gland does not punch a hole in the gland mask
    planes = [gland, *[lesions == lesion.id for lesion in result.lesions]]
    pixel_array = np.stack(
        [frames_for_sources(m.astype(np.uint8), t2w, sources) for m in planes], axis=-1
    ).astype(bool)
    algo = _algorithm(info)
    descriptions = [
        hd.seg.SegmentDescription(
            segment_number=GLAND_SEGMENT,
            segment_label="Prostate gland (model)",
            segmented_property_category=codes.SCT.AnatomicalStructure,
            segmented_property_type=codes.SCT.Prostate,
            algorithm_type=hd.seg.SegmentAlgorithmTypeValues.AUTOMATIC,
            algorithm_identification=algo,
            tracking_uid=hd.UID(),
            tracking_id="gland",
        )
    ]
    for lesion in result.lesions:
        descriptions.append(
            hd.seg.SegmentDescription(
                segment_number=lesion.id + 1,
                segment_label=f"Lesion candidate {lesion.id} (conf {lesion.confidence:.2f})",
                segmented_property_category=codes.SCT.MorphologicallyAbnormalStructure,
                segmented_property_type=codes.SCT.Lesion,
                algorithm_type=hd.seg.SegmentAlgorithmTypeValues.AUTOMATIC,
                algorithm_identification=algo,
                tracking_uid=hd.UID(),
                tracking_id=f"lesion-{lesion.id}",
                anatomic_regions=[codes.SCT.Prostate],
            )
        )
    seg = hd.seg.Segmentation(
        source_images=list(sources),
        pixel_array=pixel_array,
        segmentation_type=hd.seg.SegmentationTypeValues.BINARY,
        segment_descriptions=descriptions,
        series_instance_uid=hd.UID(),
        series_number=9901,
        sop_instance_uid=hd.UID(),
        instance_number=1,
        manufacturer=MANUFACTURER,
        manufacturer_model_name=info.model_name[:64],
        software_versions=f"prostatedx {PACKAGE_VERSION}",
        device_serial_number=info.model_version[:16],
        content_label="PDXSEG",
        content_description=f"ProstateDx-MM gland + lesions ({info.label_suffix})"[:64],
        omit_empty_frames=False,
    )
    minimize_identifiers(seg)
    seg.SeriesDescription = f"ProstateDx-MM SEG ({info.label_suffix})"[:64]
    log.info(
        "seg built",
        extra=log_fields(
            series=safe_id(seg.SeriesInstanceUID), n_segments=len(descriptions), frames=len(sources)
        ),
    )
    return seg


def _segment_ref(
    seg: hd.seg.Segmentation, number: int, sources: Sequence[pydicom.Dataset]
) -> hd.sr.ReferencedSegment:
    """Reference one SEG segment and its source series.

    Built by hand: ``ReferencedSegment.from_segmentation`` (highdicom 0.29.1) reads the
    per-frame SegmentIdentificationSequence, which a one-segment SEG keeps in the shared
    functional groups instead, so it fails exactly when no lesion was found.
    """
    return hd.sr.ReferencedSegment(
        sop_class_uid=str(seg.SOPClassUID),
        sop_instance_uid=str(seg.SOPInstanceUID),
        segment_number=number,
        source_series=hd.sr.SourceSeriesForSegmentation(str(sources[0].SeriesInstanceUID)),
    )


def build_sr(
    result: StudyResult,
    seg: hd.seg.Segmentation,
    sources: Sequence[pydicom.Dataset],
    info: OutputInfo,
) -> hd.sr.Comprehensive3DSR:
    """TID 1500 measurement report referencing the SEG (see module docstring)."""
    algo = hd.sr.AlgorithmIdentification(
        name=DEVICE_NAME, version=f"{info.model_name}:{info.model_version}"
    )
    device = hd.sr.ObserverContext(
        observer_type=codes.DCM.Device,
        observer_identifying_attributes=hd.sr.DeviceObserverIdentifyingAttributes(
            uid=str(generate_uid(entropy_srcs=[DEVICE_NAME, info.model_version])),
            name=DEVICE_NAME,
            manufacturer_name=MANUFACTURER,
            model_name=info.model_name[:64],
        ),
    )
    context = hd.sr.ObservationContext(observer_device_context=device)
    prostate_site = [hd.sr.FindingSite(anatomic_location=codes.SCT.Prostate)]

    case_measurements: list[hd.sr.Measurement] = []
    if result.probability is not None:
        case_measurements.append(
            hd.sr.Measurement(
                name=codes.DCM.ProbabilityOfCancer,
                value=round(result.probability, 6),
                unit=UCUM_ONE,
                algorithm_id=algo,
                finding_sites=prostate_site,
            )
        )
    else:
        case_measurements.append(
            hd.sr.Measurement(
                name=CODE_UNCAL,
                value=round(result.uncalibrated_score, 6),
                unit=UCUM_ONE,
                algorithm_id=algo,
            )
        )
    if result.psad is not None:
        case_measurements.append(
            hd.sr.Measurement(
                name=CODE_PSAD, value=round(result.psad, 6), unit=UCUM_PSAD, algorithm_id=algo
            )
        )
    groups: list[
        hd.sr.MeasurementsAndQualitativeEvaluations
        | hd.sr.VolumetricROIMeasurementsAndQualitativeEvaluations
    ] = [
        hd.sr.MeasurementsAndQualitativeEvaluations(
            tracking_identifier=hd.sr.TrackingIdentifier(uid=hd.UID(), identifier="case"),
            finding_type=CODE_CSPCA,
            algorithm_id=algo,
            finding_sites=prostate_site,
            measurements=case_measurements,
            text_evaluations=[
                hd.sr.TextEvaluation(name=CODE_DISCLAIMER, value=info.disclaimer),
                # codes only (fixed strings); the details stay in the HTTP response
                *(hd.sr.TextEvaluation(name=CODE_QC_WARNING, value=w) for w in result.qc_warnings),
            ],
        ),
        hd.sr.VolumetricROIMeasurementsAndQualitativeEvaluations(
            tracking_identifier=hd.sr.TrackingIdentifier(uid=hd.UID(), identifier="gland"),
            referenced_segment=_segment_ref(seg, GLAND_SEGMENT, sources),
            finding_type=codes.SCT.Prostate,
            algorithm_id=algo,
            measurements=[
                hd.sr.Measurement(
                    name=codes.SCT.Volume,
                    value=round(result.gland_volume_ml, 3),
                    unit=UCUM_ML,
                    algorithm_id=algo,
                )
            ],
        ),
    ]
    for lesion in result.lesions:
        groups.append(
            hd.sr.VolumetricROIMeasurementsAndQualitativeEvaluations(
                tracking_identifier=hd.sr.TrackingIdentifier(
                    uid=hd.UID(), identifier=f"lesion-{lesion.id}"
                ),
                referenced_segment=_segment_ref(seg, lesion.id + 1, sources),
                finding_type=codes.SCT.Lesion,
                algorithm_id=algo,
                finding_sites=prostate_site,
                measurements=[
                    hd.sr.Measurement(
                        name=codes.SCT.Volume,
                        value=round(lesion.volume_ml, 4),
                        unit=UCUM_ML,
                        algorithm_id=algo,
                    ),
                    hd.sr.Measurement(
                        name=CODE_LESION_CONF,
                        value=round(lesion.confidence, 6),
                        unit=UCUM_ONE,
                        algorithm_id=algo,
                    ),
                ],
            )
        )
    report = hd.sr.MeasurementReport(
        observation_context=context,
        procedure_reported=PROCEDURE_MPMRI_PROSTATE,
        imaging_measurements=groups,
        referenced_images=list(sources),
    )
    sr = hd.sr.Comprehensive3DSR(
        evidence=[*sources, seg],
        content=report,
        series_instance_uid=hd.UID(),
        series_number=9902,
        sop_instance_uid=hd.UID(),
        instance_number=1,
        manufacturer=MANUFACTURER,
        is_complete=True,
        is_final=False,
        is_verified=False,
    )
    minimize_identifiers(sr)
    sr.SeriesDescription = f"ProstateDx-MM SR ({info.label_suffix})"[:64]
    log.info(
        "sr built",
        extra=log_fields(series=safe_id(sr.SeriesInstanceUID), n_groups=len(groups)),
    )
    return sr
