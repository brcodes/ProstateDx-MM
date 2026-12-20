"""DICOM SEG + SR (TID 1500): frame alignment with the source T2W, content, identifiers."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import highdicom as hd
import numpy as np
import pydicom
import pytest

from prostatedx.io.dicom import read_dicom_study
from prostatedx.io.sequence_map import load_sequence_map
from prostatedx.serve.bundle import ModelBundle
from prostatedx.serve.dicom_out import (
    CODE_DISCLAIMER,
    CODE_QC_WARNING,
    CODE_UNCAL,
    OutputInfo,
    build_seg,
    build_sr,
    frames_for_sources,
    read_source_instances,
)
from prostatedx.serve.inference import LesionCandidate, StudyResult, analyze_study, to_source_grid
from prostatedx.utils.test_lock import REPO_ROOT

SEQ_MAP = load_sequence_map(REPO_ROOT / "configs" / "sequence_maps" / "prostatex.yaml")
INFO = OutputInfo("tiny-untrained", "abcdef012345", False, "Research use only.")


@pytest.fixture(scope="module")
def case(tiny_bundle_dir: Path, synthetic_dicom_dir: Path) -> dict[str, Any]:
    bundle = ModelBundle.load(tiny_bundle_dir)
    raw, chosen = read_dicom_study(synthetic_dicom_dir, SEQ_MAP)
    res = analyze_study(raw, bundle, age=70.0, psa_ng_ml=9.0)
    # replace the untrained model's lesions with two known cubes
    labels = np.zeros_like(res.lesion_labels)
    labels[6:9, 50:60, 50:60] = 1
    labels[6:8, 70:76, 70:76] = 2
    lesions = [
        LesionCandidate(1, 0.8, int((labels == 1).sum()), 0.5, (0.0, 0.0, 0.0)),
        LesionCandidate(2, 0.4, int((labels == 2).sum()), 0.2, (0.0, 0.0, 0.0)),
    ]
    res = dataclasses.replace(res, lesion_labels=labels, lesions=lesions)
    sources = read_source_instances(chosen["t2w"].files)
    for ds in sources:  # extra identifiers a real PACS study may carry
        ds.OtherPatientNames = "Alias^Someone"
        ds.PatientMotherBirthName = "Mother^Maiden"
        ds.PatientAddress = "1 Example Street"
        ds.ReferringPhysicianName = "Ref^Doctor"
        ref = pydicom.Dataset()
        ref.PersonTelephoneNumbers = "555-0100"
        ds.ReferringPhysicianIdentificationSequence = [ref]
    return {"res": res, "t2w": raw.t2w, "sources": sources}


def _walk(items: Any) -> list[pydicom.Dataset]:
    out: list[pydicom.Dataset] = []
    for it in items or []:
        out.append(it)
        out.extend(_walk(getattr(it, "ContentSequence", None)))
    return out


def test_seg_frames_align_with_source_t2w_instances(case: dict[str, Any], tmp_path: Path) -> None:
    res: StudyResult = case["res"]
    seg = build_seg(res, case["t2w"], case["sources"], INFO)
    seg.save_as(tmp_path / "seg.dcm")
    back = hd.seg.segread(tmp_path / "seg.dcm")
    assert back.number_of_segments == 3  # gland + 2 lesions
    uids = [str(s.SOPInstanceUID) for s in case["sources"]]
    got = back.get_pixels_by_source_instance(uids)  # (frames, rows, cols, segments)
    gland = to_source_grid(res.gland_mask, res.reference, case["t2w"]) > 0
    lesions = to_source_grid(res.lesion_labels, res.reference, case["t2w"])
    for seg_no, mask in ((1, gland), (2, lesions == 1), (3, lesions == 2)):
        exp = frames_for_sources(mask.astype(np.uint8), case["t2w"], case["sources"])
        np.testing.assert_array_equal(got[..., seg_no - 1], exp)
        assert exp.sum() > 0
    # segments are independent: a lesion inside the gland leaves the gland mask whole
    both = gland & (lesions > 0)
    assert both.any()
    assert "UNTRAINED" in back.SeriesDescription and "RESEARCH" in back.SeriesDescription
    src = case["sources"][0]
    assert back.StudyInstanceUID == src.StudyInstanceUID
    assert back.FrameOfReferenceUID == src.FrameOfReferenceUID
    assert back.PatientID == src.PatientID  # linking identifier kept
    assert back.PatientName == "" and back.StudyDate == ""  # Type 2, emptied
    assert "PatientAge" not in back
    assert str(src.PatientName) == "Synthetic^Phantom"  # the source datasets are untouched
    for leaked in ("Synthetic", "Alias", "Mother", "Example Street", "Ref^Doctor", "555-0100"):
        assert leaked not in str(back), leaked
    assert str(src.OtherPatientNames) == "Alias^Someone"  # sources untouched


def test_frames_for_sources_refuses_instances_off_the_grid(case: dict[str, Any]) -> None:
    ds = pydicom.Dataset()
    ds.ImagePositionPatient = [999.0, 999.0, 999.0]
    ds.Rows, ds.Columns = 192, 192
    arr = np.zeros((24, 192, 192), dtype=np.uint8)
    with pytest.raises(ValueError, match="not a slice"):
        frames_for_sources(arr, case["t2w"], [ds])


def test_sr_tid1500_carries_case_gland_and_lesion_measurements(
    case: dict[str, Any], tmp_path: Path
) -> None:
    res: StudyResult = case["res"]
    seg = build_seg(res, case["t2w"], case["sources"], INFO)
    sr = build_sr(res, seg, case["sources"], INFO)
    sr.save_as(tmp_path / "sr.dcm")
    back = hd.sr.srread(tmp_path / "sr.dcm")
    assert back.ContentTemplateSequence[0].TemplateIdentifier == "1500"
    items = _walk(back.ContentSequence)
    names = [
        i.ConceptNameCodeSequence[0].CodeValue for i in items if "ConceptNameCodeSequence" in i
    ]
    assert "111047" in names  # Probability of cancer (calibrated bundle)
    assert names.count("118565006") == 3  # Volume: gland + 2 lesions
    assert "PSAD" in names and CODE_DISCLAIMER.value in names
    text = [i.TextValue for i in items if getattr(i, "ValueType", "") == "TEXT"]
    assert "Research use only." in text
    refs = [i for i in items if getattr(i, "ValueType", "") == "IMAGE"]
    assert any(
        r.ReferencedSOPSequence[0].ReferencedSOPInstanceUID == seg.SOPInstanceUID for r in refs
    )
    evidence = {
        s.ReferencedSOPInstanceUID
        for e in back.CurrentRequestedProcedureEvidenceSequence
        for se in e.ReferencedSeriesSequence
        for s in se.ReferencedSOPSequence
    }
    assert seg.SOPInstanceUID in evidence
    assert back.VerificationFlag == "UNVERIFIED" and back.CompletionFlag == "COMPLETE"
    assert back.PatientName == "" and "PatientAge" not in back
    assert back.PatientID == case["sources"][0].PatientID
    for leaked in ("Alias", "Mother", "Example Street", "Ref^Doctor", "555-0100"):
        assert leaked not in str(back), leaked


def test_sr_carries_qc_warning_codes(case: dict[str, Any]) -> None:
    """QC warnings reach the PACS reader as text items, codes only."""
    res = dataclasses.replace(case["res"], qc_warnings=["REPEATED_T2W", "SEQUENCE_MAP_UNVERIFIED"])
    seg = build_seg(res, case["t2w"], case["sources"], INFO)
    items = _walk(build_sr(res, seg, case["sources"], INFO).ContentSequence)
    warn = [
        i.TextValue
        for i in items
        if getattr(i, "ValueType", "") == "TEXT"
        and i.ConceptNameCodeSequence[0].CodeValue == CODE_QC_WARNING.value
    ]
    assert warn == ["REPEATED_T2W", "SEQUENCE_MAP_UNVERIFIED"]


def test_sr_without_calibration_reports_an_uncalibrated_score(case: dict[str, Any]) -> None:
    res = dataclasses.replace(case["res"], probability=None, psad=None, lesions=[])
    res.lesion_labels[:] = 0
    seg = build_seg(res, case["t2w"], case["sources"], INFO)
    sr = build_sr(res, seg, case["sources"], INFO)
    names = [
        i.ConceptNameCodeSequence[0].CodeValue
        for i in _walk(sr.ContentSequence)
        if "ConceptNameCodeSequence" in i
    ]
    assert CODE_UNCAL.value in names and "111047" not in names and "PSAD" not in names
    assert seg.NumberOfFrames > 0
