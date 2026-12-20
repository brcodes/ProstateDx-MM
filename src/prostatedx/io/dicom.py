"""DICOM reader for serving: a folder of mixed series -> :class:`RawStudy`.

Steps (one code path, CLAUDE.md hard rule 8):

1. :func:`scan_dicom_dir` reads headers only and groups files by SeriesInstanceUID. Matching
   metadata uses picai_prep's naming (SimpleITK/GDCM header read, as in
   ``DICOMImageReader._collect_metadata_sitk``).
2. :func:`prostatedx.io.sequence_map.rank_series` picks T2W, ADC, HBV and raw DWI series.
3. Each selected series (or each b-value group of a multi-b DWI series) is read with
   picai_prep's ``DICOMImageReader``, which sorts slices by position (so mis-ordered files are
   fine). The result is stripped of all DICOM metadata (PHI-safe).
4. If no HBV series is mapped, HBV is computed from the DWI b-values (:mod:`prostatedx.io.hbv`).

Logs carry only salted tokens (:func:`prostatedx.utils.logging.safe_id`), never UIDs.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pydicom
import SimpleITK as sitk
from picai_prep.dcm2mha import DICOMImageReader
from picai_prep.utilities import dicom_tags

from prostatedx.io.hbv import HBVError, compute_hbv
from prostatedx.io.sequence_map import SequenceMap, rank_series
from prostatedx.io.study import RawStudy
from prostatedx.utils.logging import get_logger, log_fields, safe_id

log = get_logger(__name__)

#: Where vendors put the diffusion b-value (s/mm^2), tried in order.
B_VALUE_TAGS: tuple[tuple[tuple[int, int], str], ...] = (
    ((0x0018, 0x9087), "standard"),  # DiffusionBValue
    ((0x0019, 0x100C), "siemens"),  # SIEMENS MR HEADER B_value
    ((0x0043, 0x1039), "ge"),  # GEMS_PARM_01 slop_int_6..9, first value = 1e9 + b
    ((0x2001, 0x1003), "philips"),  # Philips Imaging DD 001 diffusion b-factor
)
_SLICE_SPACING_RTOL = 0.02


class DicomReadError(RuntimeError):
    """A selected series could not be read into a consistent volume."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code


def read_b_value(ds: pydicom.Dataset) -> float | None:
    """Return the b-value of one DICOM slice, or None if no known tag carries it."""
    for tag, vendor in B_VALUE_TAGS:
        if tag not in ds:
            continue
        raw: Any = ds[tag].value
        if isinstance(raw, bytes):
            try:
                raw = raw.decode(errors="ignore").strip("\x00 ").split("\\")
            except (AttributeError, ValueError):
                continue
        if isinstance(raw, list | tuple | pydicom.multival.MultiValue):
            if not raw:
                continue
            raw = raw[0]
        try:
            b = float(raw)
        except (TypeError, ValueError):
            continue
        if vendor == "ge" and b >= 1e9:
            b -= 1e9
        return b
    return None


def _header_metadata(path: Path) -> dict[str, str]:
    """picai_prep-style metadata dict (all ``gggg|eeee`` tags plus named keys) for one file."""
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.LoadPrivateTagsOn()
    reader.ReadImageInformation()
    md = {k: reader.GetMetaData(k).strip() for k in reader.GetMetaDataKeys()}
    for name, key in dicom_tags.items():
        md[name] = reader.GetMetaData(key).strip() if reader.HasMetaDataKey(key) else ""
    return md


_SERIES_NUMBER = "0020|0011"
_SERIES_TIME = "0008|0031"


@dataclass(frozen=True)
class DicomSeries:
    """One DICOM series found on disk (headers only)."""

    uid_token: str  # safe_id(SeriesInstanceUID); never the raw UID
    files: tuple[Path, ...]
    b_values: tuple[float | None, ...]  # per file
    metadata: dict[str, str]  # for matching only; may contain PHI -> never log it
    pixel_area_mm2: float

    @property
    def n_files(self) -> int:
        return len(self.files)

    @property
    def acquisition_order(self) -> tuple[int, str]:
        """(SeriesNumber, SeriesTime): larger means acquired later; (-1, "") when absent."""
        try:
            number = int(self.metadata.get(_SERIES_NUMBER, "").strip())
        except ValueError:
            number = -1
        return number, self.metadata.get(_SERIES_TIME, "").strip()

    @property
    def sort_key(self) -> str:
        return self.uid_token

    @property
    def distinct_b_values(self) -> tuple[float, ...]:
        return tuple(sorted({b for b in self.b_values if b is not None}))


def scan_dicom_dir(root: Path) -> list[DicomSeries]:
    """Group every DICOM file under ``root`` by series (header-only reads)."""
    groups: dict[str, list[tuple[Path, float | None]]] = defaultdict(list)
    for dirpath, _dirs, files in os.walk(root):
        for fn in sorted(files):
            p = Path(dirpath) / fn
            try:
                ds = pydicom.dcmread(p, stop_before_pixels=True)
            except (pydicom.errors.InvalidDicomError, OSError):
                continue
            uid = getattr(ds, "SeriesInstanceUID", None)
            if uid is None or "ImagePositionPatient" not in ds:
                continue
            groups[str(uid)].append((p, read_b_value(ds)))
    out: list[DicomSeries] = []
    for uid, items in groups.items():
        items.sort(key=lambda t: str(t[0]))
        md = _header_metadata(items[0][0])
        try:
            sy, sx = (float(v) for v in md.get("pixelspacing", "").split("\\")[:2])
            area = sx * sy
        except ValueError:
            area = float("inf")
        out.append(
            DicomSeries(
                uid_token=safe_id(uid),
                files=tuple(p for p, _ in items),
                b_values=tuple(b for _, b in items),
                metadata=md,
                pixel_area_mm2=area,
            )
        )
    out.sort(key=lambda s: s.uid_token)
    return out


def _strip_metadata(img: sitk.Image) -> sitk.Image:
    for k in img.GetMetaDataKeys():
        img.EraseMetaData(k)
    return img


def _check_slice_spacing(files: tuple[Path, ...], what: str) -> None:
    """Raise if slice positions along the normal are not evenly spaced (missing slices)."""
    pos = []
    for p in files:
        ds = pydicom.dcmread(p, stop_before_pixels=True)
        iop = np.asarray([float(v) for v in ds.ImageOrientationPatient])
        normal = np.cross(iop[:3], iop[3:])
        pos.append(float(np.dot(normal, [float(v) for v in ds.ImagePositionPatient])))
    if len(pos) < 2:
        raise DicomReadError("NOT_3D", f"{what}: fewer than 2 slices")
    d = np.diff(np.sort(pos))
    if np.any(d <= 1e-6):
        raise DicomReadError("DUPLICATE_SLICES", f"{what}: duplicate slice positions")
    if np.max(np.abs(d - np.median(d))) > _SLICE_SPACING_RTOL * np.median(d):
        raise DicomReadError("NON_UNIFORM_SLICES", f"{what}: uneven slice spacing")


def read_volume(files: tuple[Path, ...], what: str = "series") -> sitk.Image:
    """Read same-position-free slices as one volume via picai_prep's ``DICOMImageReader``.

    Files are staged (symlinked) into a private temp folder, because ``DICOMImageReader`` reads
    a folder that holds exactly one series. GDCM sorts the slices by position.
    """
    _check_slice_spacing(files, what)
    with tempfile.TemporaryDirectory(prefix="pdx-dcm-") as tmp:
        for i, p in enumerate(files):
            dst = Path(tmp) / f"{i:05d}.dcm"
            try:
                dst.symlink_to(p.resolve())
            except OSError:
                shutil.copyfile(p, dst)
        img = DICOMImageReader(tmp, verify_dicom_filenames=False).image
    return _strip_metadata(sitk.Cast(img, sitk.sitkFloat32))


def read_series_by_b(series: DicomSeries) -> dict[float, sitk.Image]:
    """Read a DWI series into one volume per b-value (files without a b-value are dropped)."""
    groups: dict[float, list[Path]] = defaultdict(list)
    for p, b in zip(series.files, series.b_values, strict=True):
        if b is not None:
            groups[b].append(p)
    return {b: read_volume(tuple(fs), f"dwi b={b:g}") for b, fs in sorted(groups.items())}


def load_dicom_study(root: Path, seq_map: SequenceMap, key: str | None = None) -> RawStudy:
    """Read a DICOM study folder into a :class:`RawStudy` (sequence QC happens later).

    Missing or unreadable sequences become ``None`` with a reason code in
    ``meta["io_issues"]``; the preprocessing QC gate turns them into rejections.
    """
    return read_dicom_study(root, seq_map, key)[0]


def read_dicom_study(
    root: Path, seq_map: SequenceMap, key: str | None = None
) -> tuple[RawStudy, dict[str, DicomSeries]]:
    """Like :func:`load_dicom_study`, but also return the selected series (by mapping name).

    The service needs the T2W series' files to write DICOM SEG/SR that reference the source
    instances; everything else uses :func:`load_dicom_study`.
    """
    series = scan_dicom_dir(root)
    ranked = rank_series(series, seq_map)
    chosen = {name: hits[0] for name, hits in ranked.items()}
    issues: list[str] = []
    # every selected series must come from one study of one patient (an upload or a PACS pull
    # could mix them); compared in memory only, never logged
    for tag in ("studyinstanceuid", "patientid"):
        if len({s.metadata.get(tag, "") for s in chosen.values()}) > 1:
            issues.append("MIXED_STUDIES")
            break
    meta: dict[str, Any] = {
        "sequence_map": seq_map.site,
        "sequence_map_verified": seq_map.verified,
        "series_tokens": {k: v.uid_token for k, v in chosen.items()},
        "n_series_found": len(series),
        # > 1: several series fit the mapping and the tie-breakers chose (sequence_map.rank_series)
        "series_candidates": {k: len(v) for k, v in ranked.items()},
    }
    first = next(iter(chosen.values()), None)
    if first is not None:
        meta["manufacturer"] = first.metadata.get("manufacturer", "")
        meta["field_strength_t"] = first.metadata.get("magneticfieldstrength", "")
        study_uid = first.metadata.get("studyinstanceuid", "")
    else:
        study_uid = ""

    images: dict[str, sitk.Image | None] = {"t2w": None, "adc": None, "hbv": None}
    for name in ("t2w", "adc", "hbv"):
        s = chosen.get(name)
        if s is None:
            continue
        try:
            if name == "hbv" and len(s.distinct_b_values) > 1:
                by_b = read_series_by_b(s)
                b_top = max(by_b)
                images[name] = by_b[b_top]
                meta["hbv_b_value"] = b_top
            else:
                images[name] = read_volume(s.files, name)
                if name == "hbv" and s.distinct_b_values:
                    meta["hbv_b_value"] = s.distinct_b_values[0]
        except DicomReadError as e:
            issues.append(e.code)
            log.warning(
                "series unreadable", extra=log_fields(seq=name, code=e.code, series=s.uid_token)
            )
    if images["hbv"] is not None:
        meta["hbv_source"] = "acquired"
    elif "dwi" in chosen:
        try:
            res = compute_hbv(read_series_by_b(chosen["dwi"]), target_b=seq_map.hbv_target_b)
            images["hbv"] = res.image
            meta.update(
                hbv_source=res.source,
                hbv_b_value=res.b_value,
                hbv_fit_b_values=list(res.fit_b_values),
            )
        except (HBVError, DicomReadError) as e:
            issues.append(getattr(e, "code", "HBV_NOT_COMPUTABLE"))
    meta["io_issues"] = issues
    study_key = key or safe_id(study_uid or root)
    log.info(
        "dicom study read",
        extra=log_fields(study=study_key, mapped=sorted(chosen), issues=issues),
    )
    raw = RawStudy(
        key=study_key,
        t2w=images["t2w"],
        adc=images["adc"],
        hbv=images["hbv"],
        source="dicom",
        meta=meta,
    )
    return raw, chosen
