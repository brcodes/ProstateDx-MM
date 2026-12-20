"""Real-data conformance: ProstateX DICOM (serving path) vs PI-CAI MHA (training path).

GATE 2 asks that "the parity and conformance tests pass, or differences are explained and
bounded". The synthetic parity test proves the two readers agree on images we made ourselves;
this module checks them on real scanner DICOM. ProstateX is a subset of PI-CAI, so the same
acquisition exists as DICOM (IDC) and as the challenge's MHA conversion.

What is compared, per ProstateX study (``python -m prostatedx.io.conformance``, or
``make test-conformance``):

1. **Read** the DICOM study through the site sequence map (:func:`load_dicom_study`), exactly
   as the service does.
2. **Match** it to a PI-CAI study by T2W geometry (size, spacing, origin within 0.05 mm,
   direction; deliberately looser than the conformance tolerance in step 3, so a reader that
   is slightly off is compared and fails, not silently dropped as "no match").
   picai_labels does publish a ProstateX -> PI-CAI map
   (``additional_resources/ProstateX-mapping.json``, 328 studies: 267 development, 61 fold 4;
   found 20 Dec 2026), but matching does not use it yet. The candidates are
   **development-fold (0-3) studies
   only**: fold-4 keys are refused outright, whatever the unlock state, and only their T2W
   file *headers* of development studies are read to build the index. A ProstateX study with
   no development-fold match (it may be a fold-4 study, or not in PI-CAI) is counted as
   ``unmatched`` and nothing else is computed on it, with one diagnostic exception: when
   another of its T2W repeats matches a development-fold grid **and** the published ID map
   names that same development study, its repeats are compared with that study's MHA to
   score candidate pick rules (never a pass check). Studies the ID map names as fold 4 are
   refused from their headers, before any voxel is read. A reader that got the geometry wrong
   would also show up as "no match", so the share of unmatched studies is capped
   (``MAX_UNMATCHED_SHARE``), as is the share with no readable T2W.
3. **Compare raw images**: geometry and voxel values of T2W, ADC and HBV.
4. **Compare preprocessed tensors**: both go through the same
   :func:`~prostatedx.preprocess.pipeline.preprocess_study` with the same Bosma22b gland mask;
   QC verdict, crop position and the (3, z, y, x) tensor must agree.

A study **conforms** when all of that agrees. One kind of difference is classified separately
as **explained** rather than conforming: the two readers give grids that agree only to within
the tight grid tolerance (DICOM text vs MHA binary geometry differ in the last digits), and
nearest-neighbour resampling of the gland mask has exact ties when the spacing ratio is
rational (e.g. 3.6 -> 3.0 mm), so a 1e-7 mm difference can move the mask centroid by a
fraction of a voxel and the crop by one voxel. It counts as explained only if the crop moved by
at most ``MAX_EXPLAINED_CROP_SHIFT`` voxels per axis **and** the tensors agree once the DICOM
images are put on the MHA grid. Explained studies are reported separately and never hidden.

Tolerances are fixed here, before the first real run (see the constants). The per-study report
stays under ``$PROSTATEDX_DATA``; logs and the summary carry no patient identifiers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk

from prostatedx.io.dicom import DicomReadError, load_dicom_study, read_volume, scan_dicom_dir
from prostatedx.io.mha import read_gland_mask, read_picai_study, study_paths
from prostatedx.io.sequence_map import SequenceMap, load_sequence_map, rank_series
from prostatedx.io.study import SEQUENCES, RawStudy
from prostatedx.preprocess.config import PreprocessConfig
from prostatedx.preprocess.pipeline import preprocess_study
from prostatedx.preprocess.sidecar import code_version, write_json_atomic
from prostatedx.utils.logging import get_logger, log_fields, safe_id
from prostatedx.utils.test_lock import TestSetLockedError, locked_study_keys

log = get_logger(__name__)

# --- pre-specified tolerances (set 20 Dec 2026, before any real-data run) -------------------
#: Matching a DICOM T2W to an MHA T2W: same size, and spacing / origin / direction within these.
MATCH_SPACING_ATOL_MM = 1e-3
MATCH_ORIGIN_ATOL_MM = 0.05
MATCH_DIRECTION_ATOL = 1e-3
#: Conforming (as opposed to merely matching): the two readers' grids must agree this closely.
#: DICOM carries geometry as decimal text and MHA as doubles, so differences of ~1e-6 are
#: expected; anything near the matching tolerance would be a reader error and must fail.
GRID_ORIGIN_ATOL_MM = 1e-3
GRID_SPACING_ATOL_MM = 1e-5
GRID_DIRECTION_ATOL = 1e-5
#: Raw voxel values: largest absolute difference, as a fraction of the MHA image's robust
#: intensity range (0.5-99.5 percentile). Both come from the same DICOM, so this should be 0;
#: the tolerance only allows for float rounding in rescale slopes.
VOXEL_REL_TOL = 1e-3
#: Preprocessed (z-scored) tensors: largest absolute difference per channel. Same value as the
#: synthetic train/serve parity test.
TENSOR_ATOL = 1e-3
#: Largest crop displacement (voxels per axis) that can be "explained" by sub-tolerance grid
#: differences (see the module docstring); anything larger is a failure.
MAX_EXPLAINED_CROP_SHIFT = 1
#: Fewest studies whose preprocessed tensors were compared (conforming or explained) for the
#: run to count as evidence. Studies QC-rejected on both paths do not count.
MIN_COMPARED = 5
#: Largest share of the studies tried that the reader may fail to read a T2W from (or match
#: ambiguously). ProstateX has a few studies without ``t2_tse_tra`` (2 of 349 in IDC v26).
MAX_UNREADABLE_SHARE = 0.05
#: Largest share of the readable studies that may find no development-fold match. Expected
#: about a quarter (PI-CAI holds 328 of the 346 ProstateX patients and fold 4 is a fifth of
#: PI-CAI); far more means the DICOM reader's geometry is wrong, which also shows as "no
#: match", so it must fail the run rather than pass unnoticed.
MAX_UNMATCHED_SHARE = 0.40

# ADR-0012 (20 Dec 2026): studies whose public DICOM copy is itself defective, named one by
# one after the run that found them. Excluded from the pass count only while the observed
# failure is exactly the recorded one (the reader rejects the defective series with this code
# and that sequence is missing on the DICOM side); any other failure still fails.
KNOWN_INPUT_DEFECTS: dict[str, tuple[str, str, str]] = {
    # study key: (sequence, reader issue code, what is wrong with the public copy)
    "10655_1000671": (
        "adc",
        "NON_UNIFORM_SLICES",
        "IDC v26 ADC series has 18 of 19 slices (one 6 mm gap); checked 20 Dec 2026",
    ),
}
#: Default number of ProstateX studies to try (sorted by folder name; 0 = all).
DEFAULT_LIMIT = 40


@dataclass(frozen=True)
class Geometry:
    """Grid of an image: SimpleITK (x, y, z) order, mm, LPS."""

    size: tuple[int, ...]
    spacing: tuple[float, ...]
    origin: tuple[float, ...]
    direction: tuple[float, ...]

    @classmethod
    def of(cls, img: sitk.Image) -> Geometry:
        return cls(img.GetSize(), img.GetSpacing(), img.GetOrigin(), img.GetDirection())

    @classmethod
    def from_header(cls, path: Path) -> Geometry:
        """Read only the file header (no voxels)."""
        r = sitk.ImageFileReader()
        r.SetFileName(str(path))
        r.ReadImageInformation()
        return cls(r.GetSize(), r.GetSpacing(), r.GetOrigin(), r.GetDirection())

    def close_to(self, other: Geometry) -> bool:
        """Same grid within the (loose) matching tolerances."""
        d = self.deltas(other)
        return d is not None and (
            d["spacing_mm"] <= MATCH_SPACING_ATOL_MM
            and d["origin_mm"] <= MATCH_ORIGIN_ATOL_MM
            and d["direction"] <= MATCH_DIRECTION_ATOL
        )

    def deltas(self, other: Geometry) -> dict[str, float] | None:
        """Largest absolute difference in origin, spacing and direction; None if sizes differ."""
        if self.size != other.size or len(self.direction) != len(other.direction):
            return None
        return {
            "origin_mm": float(np.max(np.abs(np.subtract(self.origin, other.origin)))),
            "spacing_mm": float(np.max(np.abs(np.subtract(self.spacing, other.spacing)))),
            "direction": float(np.max(np.abs(np.subtract(self.direction, other.direction)))),
        }

    def conforms_to(self, other: Geometry) -> bool:
        """Same grid within the (tight) conformance tolerances."""
        d = self.deltas(other)
        return d is not None and (
            d["origin_mm"] <= GRID_ORIGIN_ATOL_MM
            and d["spacing_mm"] <= GRID_SPACING_ATOL_MM
            and d["direction"] <= GRID_DIRECTION_ATOL
        )


def refuse_locked(keys: Iterable[str]) -> list[str]:
    """Return ``keys`` as a list; raise if any is a fold-4 study.

    Stricter than :func:`prostatedx.utils.test_lock.assert_none_locked`: conformance never
    uses fold 4, even after the test set is unlocked.
    """
    keys = list(keys)
    locked = locked_study_keys()
    n_bad = sum(1 for k in keys if k in locked)
    if n_bad:
        raise TestSetLockedError(
            f"{n_bad} locked fold-4 studies were offered as conformance candidates; "
            "conformance matching may only use development folds 0-3 (CLAUDE.md hard rule 2)"
        )
    return keys


def geometry_index(images_dir: Path, keys: Iterable[str]) -> dict[str, Geometry]:
    """T2W grid of every candidate study that has a T2W file (header reads only).

    ``keys`` must be development-fold study keys; a fold-4 key raises.
    """
    out: dict[str, Geometry] = {}
    for k in refuse_locked(keys):
        p = study_paths(images_dir, k)["t2w"]
        if p.exists():
            out[k] = Geometry.from_header(p)
    return out


def find_matches(t2w: sitk.Image, index: dict[str, Geometry]) -> list[str]:
    """Keys in ``index`` whose T2W grid equals ``t2w``'s (sorted)."""
    g = Geometry.of(t2w)
    return sorted(k for k, other in index.items() if g.close_to(other))


def compare_images(dicom: sitk.Image | None, mha: sitk.Image | None) -> dict[str, Any]:
    """Geometry and voxel agreement of one sequence read both ways.

    Returns a JSON-ready dict; ``ok`` is True when the grids agree within the tight
    ``GRID_*`` tolerances and the largest absolute voxel difference is within
    ``VOXEL_REL_TOL`` of the MHA image's robust range.
    """
    if dicom is None or mha is None:
        return {"ok": False, "why": "missing in " + ("dicom" if dicom is None else "mha")}
    gd, gm = Geometry.of(dicom), Geometry.of(mha)
    out: dict[str, Any] = {"same_grid": gd.conforms_to(gm), "grid_delta": gd.deltas(gm)}
    if not gd.close_to(gm):
        out.update(
            ok=False,
            why="grid differs",
            dicom_size=list(gd.size),
            mha_size=list(gm.size),
            dicom_spacing=[round(v, 5) for v in gd.spacing],
            mha_spacing=[round(v, 5) for v in gm.spacing],
            origin_shift_mm=[round(a - b, 4) for a, b in zip(gd.origin, gm.origin, strict=False)],
        )
        return out
    a = sitk.GetArrayFromImage(dicom).astype(np.float64)
    b = sitk.GetArrayFromImage(mha).astype(np.float64)
    lo, hi = np.percentile(b, [0.5, 99.5])
    rng = float(hi - lo) or 1.0
    max_abs = float(np.max(np.abs(a - b)))
    # diagnostics for a failure: a pure rescale shows as corr ~ 1 with slope != 1
    sa, sb = float(a.std()), float(b.std())
    corr = float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) if sa > 0 and sb > 0 else float("nan")
    slope = float(np.dot(a.ravel(), b.ravel()) / np.dot(b.ravel(), b.ravel())) if sb > 0 else 0.0
    out.update(
        max_abs_diff=max_abs,
        robust_range=rng,
        rel_diff=max_abs / rng,
        correlation=round(corr, 6),
        dicom_over_mha_slope=round(slope, 6),
        ok=bool(out["same_grid"] and max_abs / rng <= VOXEL_REL_TOL),
    )
    if not out["same_grid"]:
        out["why"] = "grid differs beyond the conformance tolerance"
    elif not out["ok"]:
        out["why"] = "voxel values differ"
    return out


def compare_preprocessed(
    dicom: RawStudy, mha: RawStudy, gland: sitk.Image | None, cfg: PreprocessConfig
) -> dict[str, Any]:
    """Run both through the one preprocessing code path and compare the results."""
    crop = "gland" if gland is not None else "center"
    a = preprocess_study(dicom, cfg, crop=crop, gland_mask=gland)  # type: ignore[arg-type]
    b = preprocess_study(mha, cfg, crop=crop, gland_mask=gland)  # type: ignore[arg-type]
    out: dict[str, Any] = {
        "crop": crop,
        "dicom_qc_errors": a.qc.errors,
        "mha_qc_errors": b.qc.errors,
        "same_qc_errors": a.qc.errors == b.qc.errors,
    }
    if a.image is None or b.image is None:
        # both rejected for the same reasons is agreement, but no tensor was compared: it is
        # counted apart (``both_rejected``) and is not evidence. One-sided rejection fails.
        out["ok"] = a.image is None and b.image is None and out["same_qc_errors"]
        out["both_rejected"] = out["ok"]
        if not out["ok"]:
            out["why"] = "QC verdict differs"
        return out
    start_a = a.sidecar["crop"]["start_index_xyz"]
    start_b = b.sidecar["crop"]["start_index_xyz"]
    same_crop = start_a == start_b
    diffs = _tensor_diffs(a.image, b.image)
    out.update(
        same_crop=same_crop,
        max_abs_diff=diffs,
        ok=bool(same_crop and out["same_qc_errors"] and max(diffs.values()) <= TENSOR_ATOL),
    )
    if out["ok"]:
        return out
    out["why"] = "crop differs" if not same_crop else "tensor or QC differs"
    if not same_crop:
        # Is it only the sub-tolerance grid difference (module docstring)? Put the DICOM
        # images on the MHA grid, which compare_images showed to be the same grid within
        # tolerance, and see whether everything then agrees.
        shift = [int(x - y) for x, y in zip(start_a, start_b, strict=True)]
        snapped = _on_grid_of(dicom, mha)
        out["crop_shift_voxels_xyz"] = shift
        if snapped is not None and max(abs(v) for v in shift) <= MAX_EXPLAINED_CROP_SHIFT:
            c = preprocess_study(snapped, cfg, crop=crop, gland_mask=gland)  # type: ignore[arg-type]
            if c.image is not None:
                d2 = _tensor_diffs(c.image, b.image)
                out["max_abs_diff_on_mha_grid"] = d2
                out["explained"] = bool(
                    c.sidecar["crop"]["start_index_xyz"] == start_b
                    and c.qc.errors == b.qc.errors
                    and max(d2.values()) <= TENSOR_ATOL
                )
                if out["explained"]:
                    out["why"] = "crop moved by <= 1 voxel from sub-tolerance grid differences"
    return out


def _tensor_diffs(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Largest absolute difference per channel of two (3, z, y, x) tensors."""
    return {
        seq: float(np.max(np.abs(a[i].astype(np.float64) - b[i])))
        for i, seq in enumerate(SEQUENCES)
    }


def _on_grid_of(dicom: RawStudy, mha: RawStudy) -> RawStudy | None:
    """``dicom`` with each image's geometry replaced by the MHA image's.

    Only valid (and only done) when every sequence's two grids already agree within the tight
    conformance tolerance; returns None otherwise.
    """
    imgs: dict[str, sitk.Image] = {}
    for seq in SEQUENCES:
        d, m = dicom.images()[seq], mha.images()[seq]
        if d is None or m is None or not Geometry.of(d).conforms_to(Geometry.of(m)):
            return None
        img = sitk.Image(d)  # copy: the caller's image keeps its own geometry
        img.CopyInformation(m)
        imgs[seq] = img
    return RawStudy(
        key=dicom.key,
        t2w=imgs["t2w"],
        adc=imgs["adc"],
        hbv=imgs["hbv"],
        source=dicom.source,
        meta=dict(dicom.meta),
    )


def check_study(
    dicom_dir: Path,
    seq_map: SequenceMap,
    index: dict[str, Geometry],
    images_dir: Path,
    gland_dir: Path | None,
    cfg: PreprocessConfig | None = None,
    id_map: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Conformance of one ProstateX DICOM study folder; never raises for a study-level fault.

    With ``id_map`` (picai_labels' ProstateX -> PI-CAI map), a study the map names as a fold-4
    study is refused from its headers alone, before any voxel is read: it is reported as
    ``unmatched`` with ``refused_fold4`` (so the pass checks keep their meaning), and nothing
    is computed on it. A study whose map key can't be read from its headers is refused the
    same way (``id_map_unresolved``): it might be a fold-4 study. Both are reported as
    ``unmatched``: refused fold-4 studies matched no development-fold grid before the map was
    used either, so for them the pre-specified ``unmatched_share_ok`` check is unchanged; an
    unresolved study (none in ProstateX: every header-derived key resolves, checked against
    IDC v26) would be a new refusal and is counted in ``n_refused_id_map_unresolved``.
    For a compared study, ``id_map_agrees`` cross-checks the grid match.

    ``status``: ``no_t2w`` (the map found no readable T2W), ``unmatched`` (no development-fold
    study has this T2W grid; nothing more is computed), ``ambiguous`` (more than one does),
    ``error`` (an exception, recorded), or ``compared`` (with ``ok`` = conforms, and
    ``explained`` for the one-voxel crop shift described in the module docstring).
    """
    token = safe_id(dicom_dir.name)
    res: dict[str, Any] = {"dicom_token": token}
    try:
        mapped = None
        if id_map is not None:
            if "t2w" not in rank_series(scan_dicom_dir(dicom_dir), seq_map):
                # no T2W series at all (headers only): the same bucket as without the map
                res["status"] = "no_t2w"
                log.info("conformance study", extra=log_fields(study=token, status="no_t2w"))
                return res
            map_key = id_map_key(dicom_dir, seq_map)
            res["in_id_map"] = mapped_in = map_key is not None and map_key in id_map
            mapped = id_map[map_key] if mapped_in and map_key is not None else None
            # fail closed: a study whose map key can't be read could be a fold-4 study
            if map_key is None or (mapped is not None and mapped in locked_study_keys()):
                if map_key is None:
                    res["id_map_unresolved"] = True
                else:
                    res["refused_fold4"] = True
                res["status"] = "unmatched"
                log.info("conformance study", extra=log_fields(study=token, status="unmatched"))
                return res
        raw = load_dicom_study(dicom_dir, seq_map)
        res["io_issues"] = list(raw.meta.get("io_issues", []))
        res["hbv_source"] = raw.meta.get("hbv_source", "")
        res["series_candidates"] = dict(raw.meta.get("series_candidates", {}))
        res["hbv_b_value"] = raw.meta.get("hbv_b_value")
        if raw.t2w is None:
            return {**res, "status": "no_t2w"}
        matches = find_matches(raw.t2w, index)
        if len(matches) != 1:
            if not matches and res["series_candidates"].get("t2w", 0) > 1:
                _diagnose(
                    res,
                    "other_t2w_repeats_matching_a_dev_study",
                    lambda: count_other_repeats_matching(dicom_dir, seq_map, index),
                )
                if res.get("other_t2w_repeats_matching_a_dev_study", 0) > 0:
                    # score the pick rules on this study too, or they would only ever see
                    # studies where the reader's pick shares PI-CAI's grid (diagnostic only)
                    _diagnose(
                        res,
                        "other_grid",
                        lambda: _repeats_vs_other_grid(
                            dicom_dir, seq_map, index, images_dir, mapped
                        ),
                    )
                    other = res.pop("other_grid", None)
                    if other is not None:
                        res["t2w_repeats"], res["other_grid_key"] = other["rows"], other["key"]
                    elif "other_grid_error" in res:
                        res["t2w_repeats_error"] = res.pop("other_grid_error")
            takeover = None
            if not matches:
                try:
                    takeover = _other_grid_takeover(res, dicom_dir, seq_map, raw)
                except TestSetLockedError:
                    raise
                except Exception as e:  # the study stays unmatched; the fault is recorded
                    res["t2w_reference_error"] = _scrub(f"{type(e).__name__}: {e}")
            if takeover is None:
                return {**res, "status": "unmatched" if not matches else "ambiguous"}
            raw, matches = takeover
        key = refuse_locked(matches)[0]
        mha = read_picai_study(images_dir, key)  # the reader's own fold-4 guard applies too
        gland = read_gland_mask(gland_dir, key) if gland_dir is not None else None
        res["picai_key"] = key
        if id_map is not None:
            res["id_map_agrees"] = None if mapped is None else mapped == key
        res["raw"] = {
            seq: compare_images(raw.images()[seq], mha.images()[seq]) for seq in SEQUENCES
        }
        res["preprocessed"] = compare_preprocessed(raw, mha, gland, cfg or PreprocessConfig())
        raw_ok = all(r["ok"] for r in res["raw"].values())
        # the published map naming another study than the grid match is a failure in itself
        res["ok"] = bool(
            raw_ok and res["preprocessed"]["ok"] and res.get("id_map_agrees", True) is not False
        )
        res["explained"] = bool(
            not res["ok"]
            and raw_ok
            and res.get("id_map_agrees", True) is not False
            and res["preprocessed"].get("explained", False)
        )
        res["status"] = "compared"
        if res["series_candidates"].get("t2w", 0) > 1 and "judged_on" not in res:
            mha_t2w = mha.t2w
            _diagnose(res, "t2w_repeats", lambda: compare_t2w_repeats(dicom_dir, seq_map, mha_t2w))
            try:
                _judge_on_reference_series(res, dicom_dir, seq_map, raw, mha, gland, cfg)
            except TestSetLockedError:
                raise
            except Exception as e:  # the study keeps the reader's verdict; the fault is recorded
                res["t2w_reference_error"] = _scrub(f"{type(e).__name__}: {e}")
        defect = KNOWN_INPUT_DEFECTS.get(key)
        if defect is not None and not res["ok"] and _is_known_defect(res, defect):
            res.update(status="input_defect", input_defect=defect[2])
    except TestSetLockedError:
        raise  # never swallow a lock violation
    except Exception as e:  # one unreadable study must not hide the others
        res.update(status="error", error=_scrub(f"{type(e).__name__}: {e}"))
    log.info(
        "conformance study",
        extra=log_fields(study=token, status=res["status"], ok=res.get("ok")),
    )
    return res


def _seconds(dicom_time: str) -> float | None:
    """A DICOM TM value (``HHMMSS.ffffff``) as seconds since midnight; None if unparsable."""
    m = re.fullmatch(r"(\d{2})(\d{2})?(\d{2})?(\.\d+)?", dicom_time.strip())
    if m is None:
        return None
    h, mi, sec, frac = m.groups()
    return int(h) * 3600 + int(mi or 0) * 60 + int(sec or 0) + float(frac or 0.0)


def _diagnose(res: dict[str, Any], name: str, fn: Callable[[], Any]) -> None:
    """Store a diagnostic under ``name``; a fault in it is recorded as ``<name>_error`` and
    never changes the study's status or verdict (diagnostics decide nothing)."""
    try:
        value = fn()
        if value is not None:  # None = nothing to report
            res[name] = value
    except TestSetLockedError:
        raise
    except Exception as e:
        res[f"{name}_error"] = _scrub(f"{type(e).__name__}: {e}")


def count_other_repeats_matching(
    dicom_dir: Path, seq_map: SequenceMap, index: dict[str, Geometry]
) -> int:
    """For a study whose selected T2W matched no development-fold grid: how many of its other
    T2W series do match one (geometry only; ``index`` holds development folds only).

    Above zero means the study is unmatched only because the reader selected a repeat on a
    different grid from the one the MHA was made from (then, if the ID map confirms the study,
    :func:`_repeats_vs_other_grid` scores the pick rules on it; nothing else is computed).
    """
    n = 0
    for cand in rank_series(scan_dicom_dir(dicom_dir), seq_map).get("t2w", [])[1:]:
        try:
            n += bool(find_matches(read_volume(cand.files, "t2w"), index))
        except Exception:  # noqa: S112 - an unreadable repeat matches nothing
            continue
    return n


ID_MAP_RELPATH = Path("additional_resources") / "ProstateX-mapping.json"


# sha256 of additional_resources/ProstateX-mapping.json at the pinned picai_labels commit
# (ce4a4723, checked 20 Dec 2026); a different file stops the run
ID_MAP_SHA256 = "91bfc8b020f3c75999eca63a0ac92e79f15330f1bb13c94e493f0b5cebf3f4a5"


def load_id_map(path: Path, sha256: str | None = ID_MAP_SHA256) -> dict[str, str]:
    """picai_labels' ProstateX -> PI-CAI map: ``ProstateX-NNNN_MM-DD-YYYY`` -> study key.

    Raises if the file is missing (an incomplete picai_labels checkout) or differs from the
    pinned version (``sha256``; None skips the check, for synthetic tests).
    """
    if not path.is_file():
        raise FileNotFoundError(
            "ProstateX-mapping.json not found in the picai_labels checkout; "
            're-run `make data-fetch ARGS="--only picai_labels"`'
        )
    data = path.read_bytes()
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError("ProstateX-mapping.json differs from the pinned picai_labels version")
    doc = json.loads(data)
    if not isinstance(doc, dict) or not all(isinstance(v, str) for v in doc.values()):
        raise ValueError("unexpected ProstateX-mapping.json format")
    return dict(doc)


def id_map_key(dicom_dir: Path, seq_map: SequenceMap | None = None) -> str | None:
    """The study's key in the ProstateX -> PI-CAI map, from DICOM headers only (in memory;
    never logged): ``<PatientID>_<MM-DD-YYYY of StudyDate>``.

    Taken from the series the reader selects (one per mapping of ``seq_map``; all series if
    None), so an extra or repeated series without these tags doesn't matter. None if
    those series lack the tags or disagree.
    """
    series = scan_dicom_dir(dicom_dir)
    if seq_map is not None:
        series = [hits[0] for hits in rank_series(series, seq_map).values()]
    keys = set()
    for s in series:
        pid = s.metadata.get("patientid", "").strip()
        date = s.metadata.get("studydate", "").strip()
        if not pid or len(date) != 8 or not date.isdigit():
            return None
        keys.add(f"{pid}_{date[4:6]}-{date[6:8]}-{date[:4]}")
    return keys.pop() if len(keys) == 1 else None


MIN_ID_MAP_COVERAGE = 0.5  # ProstateX: 328 of 349 studies are in the map


def check_id_map_coverage(
    dirs: Sequence[Path],
    seq_map: SequenceMap,
    id_map: Mapping[str, str],
    known_keys: Iterable[str] | None = None,
) -> None:
    """Stop before any voxel is read if the header-derived keys mostly miss the map.

    The fold-4 refusal depends on the keys matching; if their format or the dates disagreed
    with the map, every fold-4 study would slip through unnoticed. Headers only. Every map
    value must also be a known PI-CAI key (``known_keys``: the development candidates plus
    fold 4), or a fold-4 entry could never be recognized.
    """
    if known_keys is not None:
        known = set(known_keys) | set(locked_study_keys())
        if any(v not in known for v in id_map.values()):
            raise RuntimeError("the ID map holds study keys that are not PI-CAI keys")
    hits = 0
    for d in dirs:
        try:
            k = id_map_key(d, seq_map)
        except Exception:  # noqa: S112 - an unreadable study counts as a miss; check_study records it
            continue
        hits += k is not None and k in id_map
    if dirs and hits < MIN_ID_MAP_COVERAGE * len(dirs):
        raise RuntimeError(
            f"only {hits} of {len(dirs)} ProstateX studies are in the ID map; "
            "refusing to run (fold-4 studies could not be recognized)"
        )


def _repeats_vs_other_grid(
    dicom_dir: Path,
    seq_map: SequenceMap,
    index: dict[str, Geometry],
    images_dir: Path,
    mapped: str | None,
) -> dict[str, Any] | None:
    """:func:`compare_t2w_repeats` for an unmatched study (``rows``, with the study ``key``),
    against the one development-fold study that one of its other T2W series matches. Only if
    the published ID map names that
    same study (``mapped``), so a study's voxels are never compared on a grid match alone;
    None otherwise."""
    keys: set[str] = set()
    for cand in rank_series(scan_dicom_dir(dicom_dir), seq_map).get("t2w", [])[1:]:
        try:
            keys.update(find_matches(read_volume(cand.files, "t2w"), index))
        except Exception:  # noqa: S112 - an unreadable repeat matches nothing
            continue
    if len(keys) != 1 or mapped not in keys:
        return None
    mha = read_picai_study(images_dir, refuse_locked(sorted(keys))[0])
    return {"key": mapped, "rows": compare_t2w_repeats(dicom_dir, seq_map, mha.t2w)}


def compare_t2w_repeats(
    dicom_dir: Path, seq_map: SequenceMap, mha_t2w: sitk.Image | None
) -> list[dict[str, Any]]:
    """Every T2W series that fits the sequence map, each compared with the MHA T2W.

    Diagnostic only (it decides nothing): when a study holds repeated T2W series, this shows
    which of them the PI-CAI MHA was made from. In the reader's rank order (the first entry is
    the series the reader selects). Per series: ``order`` by acquisition (0 = first acquired;
    None when a SeriesNumber is absent or two series tie, so the order is unknown),
    ``seconds_after_first`` (a difference of series times, never a time of day),
    ``image_type`` (e.g. whether a scanner filter such as NORM was applied), the slice count,
    and the voxel statistics of :func:`compare_images`. ``matches_mha`` means *exactly* equal
    (same grid, maximum absolute difference 0), which is how PI-CAI's series is identified
    (ADR-0012); ``within_tolerance`` is the looser pass criterion and is shown for
    information only, so a conversion error inside the tolerance cannot pick the reference
    series. No identifiers.
    """
    ranked = rank_series(scan_dicom_dir(dicom_dir), seq_map).get("t2w", [])
    by_time = sorted(ranked, key=lambda c: c.acquisition_order)
    keys = [c.acquisition_order for c in by_time]
    # the order is known only when every series has a SeriesNumber and no two tie
    known = len(set(keys)) == len(keys) and all(k[0] >= 0 for k in keys)
    times = [_seconds(c.acquisition_order[1]) for c in by_time]
    t0 = next((t for t in times if t is not None), None)
    out: list[dict[str, Any]] = []
    for i, cand in enumerate(ranked):
        at = by_time.index(cand)
        t = times[at]
        row: dict[str, Any] = {
            "selected": i == 0,
            "order": at if known else None,
            "seconds_after_first": None if t is None or t0 is None else round(t - t0, 1),
            "n_files": cand.n_files,
            "pixel_area_mm2": cand.pixel_area_mm2,  # unrounded: the rule keys compare it
            "series_number": cand.acquisition_order[0] if cand.acquisition_order[0] >= 0 else None,
            "image_type": cand.metadata.get("0008|0008", "").strip(),
        }
        try:
            cmp = compare_images(read_volume(cand.files, "t2w"), mha_t2w)
        except DicomReadError as e:
            row.update(matches_mha=False, why=e.code)
        except Exception as e:  # one unreadable repeat must not hide the others
            row.update(matches_mha=False, why=_scrub(f"unreadable: {type(e).__name__}: {e}"))
        else:
            row["matches_mha"] = bool(cmp["same_grid"] and cmp.get("max_abs_diff") == 0.0)
            row["within_tolerance"] = bool(cmp["ok"])
            for k in ("same_grid", "rel_diff", "correlation", "dicom_over_mha_slope", "why"):
                if k in cmp:
                    row[k] = cmp[k]
        out.append(row)
    return out


def _is_known_defect(res: Mapping[str, Any], defect: tuple[str, str, str]) -> bool:
    """True only if the study fails exactly as recorded in KNOWN_INPUT_DEFECTS: the reader
    rejects that sequence with that code, every other sequence conforms, the ID map does not
    disagree, and the only QC difference is the DICOM side's rejection of that sequence."""
    seq, code, _ = defect
    raw = res["raw"]
    pre = res.get("preprocessed", {})
    return (
        code in res.get("io_issues", [])
        and raw[seq].get("why") == "missing in dicom"
        and all(c["ok"] for s, c in raw.items() if s != seq)
        and res.get("id_map_agrees", True) is not False
        and not pre.get("mha_qc_errors")
        and set(pre.get("dicom_qc_errors", [])) <= {code, f"MISSING_{seq.upper()}"}
    )


def _with_reference_t2w(raw: RawStudy, dicom_dir: Path, seq_map: SequenceMap, i: int) -> RawStudy:
    """The DICOM study with the reader's T2W replaced by the i-th ranked T2W repeat (PI-CAI's
    series, ADR-0012). The reader's other checks are redone for that series: ``meta`` is a
    copy whose T2W series token names the reference, and MIXED_STUDIES is added if the
    reference comes from another study or patient than the other selected series (compared in
    memory only, never logged), so the QC gate rejects it as the reader would have; a flag
    that came only from the reader's own pick is dropped."""
    ranked = rank_series(scan_dicom_dir(dicom_dir), seq_map)
    ref = ranked["t2w"][i]
    chosen = {**{k: v[0] for k, v in ranked.items() if v}, "t2w": ref}
    meta = dict(raw.meta)
    meta["series_tokens"] = {**raw.meta.get("series_tokens", {}), "t2w": ref.uid_token}
    # recomputed for the new set of series: the reader's flag may have come from its own pick
    issues = [c for c in raw.meta.get("io_issues", []) if c != "MIXED_STUDIES"]
    if any(
        len({c.metadata.get(tag, "") for c in chosen.values()}) > 1
        for tag in ("studyinstanceuid", "patientid")
    ):
        issues.append("MIXED_STUDIES")
    meta["io_issues"] = issues
    return replace(raw, t2w=read_volume(ref.files, "t2w"), meta=meta)


def _other_grid_takeover(
    res: dict[str, Any], dicom_dir: Path, seq_map: SequenceMap, raw: RawStudy
) -> tuple[RawStudy, list[str]] | None:
    """ADR-0012 for a study left unmatched because the reader's T2W repeat sits on another
    grid than PI-CAI's: if the repeat diagnostic (run only when the ID map confirms the study)
    found exactly one repeat equal to the MHA, the study is compared on that repeat. The
    reader's own selection is recorded as a selection disagreement."""
    rows = res.get("t2w_repeats") or []
    hits = [i for i, c in enumerate(rows) if c["matches_mha"]]
    key = res.get("other_grid_key")
    if len(hits) != 1 or rows[hits[0]]["selected"] or key is None:
        return None
    ref_raw = _with_reference_t2w(raw, dicom_dir, seq_map, hits[0])
    res.update(
        io_issues=list(ref_raw.meta["io_issues"]),
        selection_agrees=False,
        judged_on="picai_series",
        selected_series={"ok": False, "why": "the reader's series is on another grid than the MHA"},
    )
    return ref_raw, [key]


def _judge_on_reference_series(
    res: dict[str, Any],
    dicom_dir: Path,
    seq_map: SequenceMap,
    raw: RawStudy,
    mha: RawStudy,
    gland: sitk.Image | None,
    cfg: PreprocessConfig | None,
) -> None:
    """ADR-0012: with repeated T2W series, conversion is judged on PI-CAI's series.

    PI-CAI's series is the one repeat whose voxels equal the MHA T2W exactly (``t2w_repeats``);
    an exact match on the wrong series cannot happen by chance. If the reader selected it,
    nothing changes (``selection_agrees``). If the reader selected another repeat, the study
    is re-compared with PI-CAI's series in place of the reader's: ``raw``, ``preprocessed``
    and ``ok`` then describe that comparison (``judged_on: "picai_series"``), and the
    reader's own comparison is kept under ``selected_series``. Selection agreement is
    reported apart and is never a pass condition. If no single repeat matches, nothing
    changes and the study is judged on the reader's selection.
    """
    rows = res.get("t2w_repeats") or []
    hits = [i for i, c in enumerate(rows) if c["matches_mha"]]
    if len(hits) != 1:
        return
    if rows[hits[0]]["selected"]:
        res.update(selection_agrees=True, judged_on="selected_series")
        return
    # everything is computed first and applied in one update, so a fault leaves res untouched
    ref_raw = _with_reference_t2w(raw, dicom_dir, seq_map, hits[0])
    new_raw = {seq: compare_images(ref_raw.images()[seq], mha.images()[seq]) for seq in SEQUENCES}
    new_pre = compare_preprocessed(ref_raw, mha, gland, cfg or PreprocessConfig())
    raw_ok = all(r["ok"] for r in new_raw.values())
    agrees = res.get("id_map_agrees", True) is not False
    ok = bool(raw_ok and new_pre["ok"] and agrees)
    res.update(
        selected_series={
            "raw_t2w": res["raw"]["t2w"],
            "preprocessed": res["preprocessed"],
            "ok": res["ok"],
        },
        io_issues=list(ref_raw.meta["io_issues"]),
        raw=new_raw,
        preprocessed=new_pre,
        ok=ok,
        explained=bool(not ok and raw_ok and agrees and new_pre.get("explained", False)),
        selection_agrees=False,
        judged_on="picai_series",
    )


def _scrub(text: str) -> str:
    """Remove file paths and DICOM UIDs from an error message (they name patient and study)."""
    text = re.sub(r"\S*[/\\]\S*", "<path>", text)
    text = re.sub(r"\b\d+(?:\.\d+){4,}\b", "<uid>", text)
    return text[:300]


def study_dirs(dicom_root: Path) -> list[Path]:
    """ProstateX study folders (``<PatientID>/<StudyInstanceUID>``), sorted."""
    return sorted(p for p in dicom_root.glob("*/*") if p.is_dir())


def _has_repeats(result: Mapping[str, Any]) -> bool:
    """More than one series fitted a mapping, so the tie-breakers chose (rank_series)."""
    return any(n > 1 for n in result.get("series_candidates", {}).values())


# Candidate rules for PI-CAI's choice among repeated T2W series, fixed on 20 Dec 2026 BEFORE the
# diagnostic run that shows which series PI-CAI used (docs/SEQUENCE_MAPPING.md). Each maps the
# per-series rows of one study to a sort key; the rule picks the smallest. A rule counts as
# PI-CAI's only if it picks the MHA's series in every study with an unambiguous answer.
def _picai_ties(c: Mapping[str, Any]) -> tuple[int, float]:
    return (-int(c["n_files"]), float(c["pixel_area_mm2"]))


PICK_RULES: dict[str, Callable[[Mapping[str, Any]], tuple[Any, ...]]] = {
    "first_acquired": lambda c: (c["order"],),
    "last_acquired": lambda c: (-c["order"],),
    "picai_tiebreaks_then_first": lambda c: (*_picai_ties(c), c["order"]),
    "picai_tiebreaks_then_last": lambda c: (*_picai_ties(c), -c["order"]),  # = our reader
    # picai_prep's last tie-breaker is the series folder path as a string; if the folders
    # started with the SeriesNumber, that is a lexicographic sort of the number (an assumption
    # about how the files were laid out, not a known fact)
    "picai_tiebreaks_then_series_number_as_text": lambda c: (
        *_picai_ties(c),
        str(c["series_number"]),
    ),
}


def _rule_agreement(rows: Sequence[Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """For each rule in PICK_RULES: in how many studies it picks the series the MHA was made
    from (``agree``), out of the studies it can decide (``n``). A study counts only if exactly
    one series matches the MHA and the acquisition order and series numbers are known
    (``n_decidable``), and for a rule only if that rule's smallest key is unique (a tie would
    otherwise fall back to the reader's own order and credit the rule with the reader's pick).
    """
    usable = [
        cands
        for cands in rows
        if sum(c["matches_mha"] for c in cands) == 1
        and all(c["order"] is not None and c.get("series_number") is not None for c in cands)
    ]
    scores: dict[str, dict[str, int]] = {}
    for name, key in PICK_RULES.items():
        agree = n = 0
        for cands in usable:
            keys = [key(c) for c in cands]
            best = min(keys)
            if keys.count(best) != 1:
                continue
            n += 1
            agree += bool(cands[keys.index(best)]["matches_mha"])
        scores[name] = {"agree": agree, "n": n}
    return {"n_decidable": len(usable), "rules": scores}


def _repeat_summary(
    compared: Sequence[Mapping[str, Any]], unmatched: Sequence[Mapping[str, Any]] = ()
) -> dict[str, Any]:
    """Which repeated T2W series the MHA files were made from (diagnostic, not a pass check).

    ``mha_series_position`` counts, over compared studies with repeated T2W series, where the
    series that matches the MHA sits in acquisition order: ``first``, ``last``, ``middle``,
    ``unknown_order``, or ``none`` (no series matches) / ``several`` (more than one does).
    ``n_without_diagnostic`` counts studies (compared or unmatched) whose repeat diagnostic
    itself failed. Positions cover compared studies, which since ADR-0012 include studies
    compared on PI-CAI's repeat on another grid; ``pick_rules`` also scores any remaining
    unmatched study with confirmed repeats.
    """
    pos: Counter[str] = Counter()
    selected = 0
    rows = [r["t2w_repeats"] for r in compared if r.get("t2w_repeats")]
    lost = sum(1 for r in [*compared, *unmatched] if "t2w_repeats_error" in r)
    other_grid = [r["t2w_repeats"] for r in unmatched if r.get("t2w_repeats")]
    for cands in rows:
        hits = [c for c in cands if c["matches_mha"]]
        selected += any(c["selected"] for c in hits)
        if len(hits) != 1:
            pos["none" if not hits else "several"] += 1
        elif hits[0]["order"] is None:
            pos["unknown_order"] += 1
        elif hits[0]["order"] == 0:
            pos["first"] += 1
        elif hits[0]["order"] == len(cands) - 1:
            pos["last"] += 1
        else:
            pos["middle"] += 1
    return {
        # compared studies, including (ADR-0012) those compared on PI-CAI's repeat because the
        # reader's repeat sits on another grid; a study whose other-grid repeat the ID map
        # can't confirm stays unmatched (n_unmatched_with_another_repeat_matching)
        "n_compared_with_t2w_repeats": len(rows) + lost,
        "n_without_diagnostic": lost,
        "n_reader_selected_the_mha_series": selected,
        "mha_series_position": dict(pos),
        # pick rules are scored over both: studies compared and studies left unmatched because
        # the reader's pick is on another grid than the MHA (n_scored_unmatched)
        "n_scored_unmatched": len(other_grid),
        "pick_rules": _rule_agreement([*rows, *other_grid]),
    }


def summarize(
    results: Sequence[dict[str, Any]], limit: int | None = None, expect_gland: bool = False
) -> dict[str, Any]:
    """Aggregate, identifier-free summary with the pass/fail verdict.

    The run passes only if every one of these holds (all fixed before the first real run):
    no study raised; at most ``MAX_UNREADABLE_SHARE`` of the studies tried had no readable T2W
    or an ambiguous match; at most ``MAX_UNMATCHED_SHARE`` of the readable ones found no
    development-fold match; no compared study failed (for repeated T2W series, judged on
    PI-CAI's series, ADR-0012; studies named in ``KNOWN_INPUT_DEFECTS`` that fail exactly as
    recorded are reported apart); at least ``MIN_COMPARED`` studies had
    their preprocessed tensors compared; and, when gland masks were supplied
    (``expect_gland``), every compared study used the gland-centred crop (a missing mask folder
    would otherwise fall back to the centre crop without exercising the centroid logic).
    """
    status = Counter(r["status"] for r in results)
    compared = [r for r in results if r["status"] == "compared"]
    explained = [r for r in compared if r.get("explained")]
    failed = [r for r in compared if not r["ok"] and not r.get("explained")]
    rejected = [r for r in compared if r["ok"] and r["preprocessed"].get("both_rejected")]
    conform = [r for r in compared if r["ok"] and not r["preprocessed"].get("both_rejected")]
    why: Counter[str] = Counter()
    for r in failed:
        for seq, c in r["raw"].items():
            if not c["ok"]:
                why[f"raw {seq}: {c.get('why', '')}"] += 1
        if not r["preprocessed"]["ok"]:
            why[f"preprocessed: {r['preprocessed'].get('why', '')}"] += 1
        if r.get("id_map_agrees") is False:
            why["ID map names another study than the grid match"] += 1

    def worst(rows: Sequence[dict[str, Any]], *path: str) -> float | None:
        vals = []
        for r in rows:
            v: Any = r
            for p in path:
                v = v.get(p, {}) if isinstance(v, dict) else {}
            if isinstance(v, int | float):
                vals.append(float(v))
        return max(vals) if vals else None

    crops = Counter(r["preprocessed"].get("crop", "") for r in compared)
    n_tried = len(results)
    n_unreadable = status.get("no_t2w", 0) + status.get("ambiguous", 0)
    n_readable = n_tried - n_unreadable - status.get("error", 0)
    n_unmatched = status.get("unmatched", 0)
    n_evidence = len(conform) + len(explained)
    checks = {
        "no_errors": not status.get("error"),
        "unreadable_share_ok": n_unreadable <= MAX_UNREADABLE_SHARE * n_tried,
        "unmatched_share_ok": n_unmatched <= MAX_UNMATCHED_SHARE * n_readable,
        "no_failed_study": not failed,
        "enough_compared": n_evidence >= MIN_COMPARED,
        "gland_crop_used": not expect_gland or set(crops) <= {"gland"},
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "limit": limit,
        "n_studies": n_tried,
        "status_counts": dict(status),
        "n_compared": len(compared),
        "n_conform": len(conform),
        "n_explained_crop_shift": len(explained),
        "n_both_rejected_by_qc": len(rejected),
        "n_failed": len(failed),
        "n_input_defect": status.get("input_defect", 0),
        "input_defects": sorted(
            {r["input_defect"] for r in results if r["status"] == "input_defect"}
        ),
        # ADR-0012: scan choice among repeated T2W series, reported apart (never a pass check)
        "selection": {
            "n_with_identified_picai_series": sum(1 for r in compared if "judged_on" in r),
            "n_reader_selected_picai_series": sum(
                1 for r in compared if r.get("selection_agrees") is True
            ),
            "n_judged_on_picai_series": sum(
                1 for r in compared if r.get("judged_on") == "picai_series"
            ),
        },
        "n_with_io_issues": sum(1 for r in results if r.get("io_issues")),
        "n_with_repeated_series": sum(1 for r in results if _has_repeats(r)),
        "n_failed_with_repeated_series": sum(1 for r in failed if _has_repeats(r)),
        "crop_counts": dict(crops),
        "worst_grid_delta": {
            k: worst(compared, "raw", "t2w", "grid_delta", k)
            for k in ("origin_mm", "spacing_mm", "direction")
        },
        "failure_reasons": dict(why),
        "worst_raw_rel_diff": {s: worst(compared, "raw", s, "rel_diff") for s in SEQUENCES},
        # same-crop studies only: a tensor difference across two crop positions is not a bound
        # over conforming studies only (how far inside the tolerance they are) ...
        "worst_tensor_abs_diff": {
            s: worst(conform, "preprocessed", "max_abs_diff", s) for s in SEQUENCES
        },
        # ... and over failed studies (how wrong a failure is)
        "worst_tensor_abs_diff_failed": {
            s: worst(failed, "preprocessed", "max_abs_diff", s) for s in SEQUENCES
        },
        "t2w_repeats": _repeat_summary(
            compared, [r for r in results if r["status"] == "unmatched"]
        ),
        "n_in_id_map": sum(1 for r in results if r.get("in_id_map")),
        "n_refused_fold4_by_id_map": sum(1 for r in results if r.get("refused_fold4")),
        "n_refused_id_map_unresolved": sum(1 for r in results if r.get("id_map_unresolved")),
        "n_id_map_disagrees": sum(1 for r in results if r.get("id_map_agrees") is False),
        # studies still unmatched; those the ADR-0012 takeover compared are in "selection"
        "n_unmatched_with_another_repeat_matching": sum(
            1
            for r in results
            if r["status"] == "unmatched" and r.get("other_t2w_repeats_matching_a_dev_study", 0) > 0
        ),
        "n_diagnostic_errors": sum(1 for r in results if any(k.endswith("_error") for k in r)),
        "worst_tensor_abs_diff_on_mha_grid_explained": {
            s: worst(explained, "preprocessed", "max_abs_diff_on_mha_grid", s) for s in SEQUENCES
        },
        "tolerances": {
            "voxel_rel_tol": VOXEL_REL_TOL,
            "tensor_atol": TENSOR_ATOL,
            "min_compared": MIN_COMPARED,
            "max_explained_crop_shift_voxels": MAX_EXPLAINED_CROP_SHIFT,
            "max_unreadable_share": MAX_UNREADABLE_SHARE,
            "max_unmatched_share": MAX_UNMATCHED_SHARE,
            "match_origin_atol_mm": MATCH_ORIGIN_ATOL_MM,
            "grid_origin_atol_mm": GRID_ORIGIN_ATOL_MM,
            "grid_spacing_atol_mm": GRID_SPACING_ATOL_MM,
            "grid_direction_atol": GRID_DIRECTION_ATOL,
        },
    }


def run(
    dicom_root: Path,
    images_dir: Path,
    gland_dir: Path | None,
    seq_map: SequenceMap,
    candidate_keys: Iterable[str],
    limit: int = DEFAULT_LIMIT,
    id_map: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Check the first ``limit`` ProstateX studies (0 = all); returns the full report."""
    candidate_keys = list(candidate_keys)
    index = geometry_index(images_dir, candidate_keys)
    dirs = study_dirs(dicom_root)
    if limit > 0:
        dirs = dirs[:limit]
    log.info("conformance start", extra=log_fields(studies=len(dirs), candidates=len(index)))
    if id_map is not None:
        check_id_map_coverage(dirs, seq_map, id_map, candidate_keys)
    results = [check_study(d, seq_map, index, images_dir, gland_dir, id_map=id_map) for d in dirs]
    return {
        "summary": summarize(results, limit, expect_gland=gland_dir is not None),
        "code": code_version(),
        "preprocess_config": PreprocessConfig().to_dict(),
        "sequence_map": {"site": seq_map.site, "verified": seq_map.verified},
        "n_candidates": len(index),
        "studies": results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: writes ``$DATA/conformance/prostatex/report.json``; exit 0 only if it passed."""
    from prostatedx.data.manifests import data_root, load_sources
    from prostatedx.data.prostatex import LOCAL_DIR, SEQUENCE_MAP
    from prostatedx.data.splits import dev_study_keys
    from prostatedx.preprocess.run import GLAND_SUBDIR

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="studies to try; 0 = all")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    root = data_root()
    src = load_sources()
    report = run(
        root / LOCAL_DIR / "dicom",
        root / src["zenodo"]["picai_images"]["local_dir"],
        root / src["picai_labels"]["local_dir"] / GLAND_SUBDIR,
        load_sequence_map(SEQUENCE_MAP),
        dev_study_keys(),
        limit=args.limit,
        id_map=load_id_map(root / src["picai_labels"]["local_dir"] / ID_MAP_RELPATH),
    )
    out = args.out or root / "conformance" / "prostatex" / "report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out, report)
    sys.stdout.write(json.dumps(report["summary"], indent=1) + f"\nreport: {out}\n")
    return 0 if report["summary"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
