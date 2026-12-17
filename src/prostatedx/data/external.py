"""Prostate158: the locked external test (CLAUDE.md hard rule 3, ADR-0006).

Layout (Prostate158 data article, Data in Brief 2022, PMC9679750): one folder per case
(``020``-``158``) under ``<split>/``, with ``t2.nii.gz``, ``adc.nii.gz``, ``dwi.nii.gz``
(b = 1000 s/mm^2 only), ``t2_anatomy_reader1.nii.gz``, ``t2_tumor_reader1.nii.gz``,
``adc_tumor_reader1.nii.gz`` and, where available, ``adc_tumor_reader2.nii.gz``. Tumor masks
exist only for PI-RADS >= 4 lesions; per-case Gleason grade groups are not published.

Access policy:

* :func:`audit_prostate158` is the ONE sanctioned pre-unlock reader. It returns case IDs and
  aggregate counts/metadata only (Phase 0 open items: license, label derivation, number of
  positives, b-values) and never per-case labels or pixel statistics.
* Everything else goes through :func:`load_case`, which requires the test-set unlock.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from prostatedx.data.manifests import MANIFEST_DIR
from prostatedx.utils.test_lock import assert_unlocked

DATASET = "prostate158"
SPLITS = ("train", "test")
IMAGE_FILES = ("t2.nii.gz", "adc.nii.gz", "dwi.nii.gz")
TUMOR_FILES = ("t2_tumor_reader1.nii.gz", "adc_tumor_reader1.nii.gz", "adc_tumor_reader2.nii.gz")
ANATOMY_FILE = "t2_anatomy_reader1.nii.gz"
#: Data article: 102 histologically verified PCa patients. ADR-0007 allows the secondary
#: case-level analysis only if the non-empty reader-1 tumor-mask count equals this exactly.
ARTICLE_N_PCA = 102
EXTERNAL_MANIFEST = MANIFEST_DIR / "external" / "prostate158.json"


@dataclass
class SplitAudit:
    """Aggregate, label-blind-except-for-counts facts about one Prostate158 split."""

    split: str
    n_cases: int = 0
    csv_files: dict[str, dict[str, Any]] = field(default_factory=dict)
    missing_images: dict[str, int] = field(default_factory=dict)
    tumor_file_present: dict[str, int] = field(default_factory=dict)
    n_any_tumor_reader1: int = 0  # cases with >= 1 non-empty reader-1 tumor mask
    n_tumor_reader1_and_reader2: int = 0
    n_anatomy_mask_nonempty: int = 0  # reader-1 zonal anatomy (gland-segmentation reference)
    dwi_ndim: dict[str, int] = field(default_factory=dict)  # 3 => single b-value volume
    spacing_mm: dict[str, dict[str, int]] = field(default_factory=dict)  # seq -> "x,y,z" -> n
    nifti_descrip: dict[str, int] = field(default_factory=dict)  # free-text header field
    other_files: dict[str, int] = field(default_factory=dict)


def _nii(path: Path) -> Any:
    import nibabel as nib

    return nib.load(path)


def find_split_dir(root: Path, split: str) -> Path | None:
    """Locate a split's case folders under ``root/prostate158/<split>`` (zip layout varies)."""
    base = root / DATASET / split
    if not base.exists():
        return None
    candidates = [base, *[p for p in base.rglob("*") if p.is_dir()]]
    for c in candidates:
        if any((d / "t2.nii.gz").exists() for d in c.iterdir() if d.is_dir()):
            return c
    return None


def case_dirs(split_dir: Path) -> list[Path]:
    """Case folders (those containing ``t2.nii.gz``), sorted by name."""
    return sorted(d for d in split_dir.iterdir() if d.is_dir() and (d / "t2.nii.gz").exists())


def audit_prostate158(root: Path) -> tuple[list[SplitAudit], dict[str, list[str]]]:
    """Phase 0 metadata audit. Returns (per-split aggregates, {split: case IDs}).

    Reads tumor masks only to count cases with any foreground voxel (the "number of
    positives" open item); reads image headers only (no pixel data) for b-value and spacing.
    """
    audits: list[SplitAudit] = []
    ids: dict[str, list[str]] = {}
    for split in SPLITS:
        a = SplitAudit(split=split)
        sd = find_split_dir(root, split)
        if sd is None:
            audits.append(a)
            continue
        for csv in sorted(sd.parent.rglob("*.csv")):
            df = pd.read_csv(csv, nrows=0)
            n = sum(1 for _ in csv.open()) - 1
            a.csv_files[csv.name] = {"rows": n, "columns": list(df.columns)}
        cases = case_dirs(sd)
        ids[split] = [c.name for c in cases]
        a.n_cases = len(cases)
        missing: Counter[str] = Counter()
        present: Counter[str] = Counter()
        dwi_ndim: Counter[str] = Counter()
        spacing: dict[str, Counter[str]] = {f: Counter() for f in IMAGE_FILES}
        descrip: Counter[str] = Counter()
        other: Counter[str] = Counter()
        known = set(IMAGE_FILES) | set(TUMOR_FILES) | {ANATOMY_FILE}
        for c in cases:
            for entry in c.iterdir():
                if entry.name not in known:
                    other[entry.name] += 1
            for f in IMAGE_FILES:
                p = c / f
                if not p.exists():
                    missing[f] += 1
                    continue
                hdr = _nii(p).header
                zooms = ",".join(f"{z:.3f}" for z in hdr.get_zooms()[:3])
                spacing[f][zooms] += 1
                desc = bytes(hdr["descrip"]).rstrip(b"\0").decode(errors="replace").strip()
                if desc:
                    descrip[f"{f}: {desc}"] += 1
                if f == "dwi.nii.gz":
                    dwi_ndim[str(len(hdr.get_data_shape()))] += 1
            anat = c / ANATOMY_FILE
            if anat.exists() and np.asarray(_nii(anat).dataobj).any():
                a.n_anatomy_mask_nonempty += 1
            r1 = r2 = False
            for f in TUMOR_FILES:
                p = c / f
                if p.exists():
                    present[f] += 1
                    nonempty = bool(np.asarray(_nii(p).dataobj).any())
                    if "reader1" in f:
                        r1 |= nonempty
                    else:
                        r2 |= nonempty
            a.n_any_tumor_reader1 += r1
            a.n_tumor_reader1_and_reader2 += r1 and r2
        a.missing_images = dict(missing)
        a.tumor_file_present = dict(present)
        a.dwi_ndim = dict(dwi_ndim)
        a.spacing_mm = {k: dict(v.most_common(5)) for k, v in spacing.items()}
        a.nifti_descrip = dict(descrip.most_common(5))
        a.other_files = dict(other.most_common(10))
        audits.append(a)
    return audits, ids


def case_level_eligible(audits: list[SplitAudit]) -> bool:
    """ADR-0007 gate for the secondary case-level analysis (counts only)."""
    return sum(a.n_any_tumor_reader1 for a in audits) == ARTICLE_N_PCA


def write_manifest(ids: dict[str, list[str]], license_info: dict[str, Any]) -> Path:
    """Commit-safe manifest: case IDs per split + Zenodo license fields (no labels)."""
    EXTERNAL_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "dataset": DATASET,
        "role": "locked external test (ADR-0006)",
        "zenodo_records": {"train": "6481141", "test": "6592345"},
        "license": license_info,
        "cases": {k: sorted(v) for k, v in ids.items()},
        "n_cases": {k: len(v) for k, v in ids.items()},
    }
    EXTERNAL_MANIFEST.write_text(json.dumps(doc, indent=1) + "\n")
    return EXTERNAL_MANIFEST


def audit_to_dict(a: SplitAudit) -> dict[str, Any]:
    """Plain-dict view of an audit."""
    return asdict(a)


def load_case(root: Path, split: str, case_id: str) -> dict[str, Path]:
    """Paths of one Prostate158 case. Requires the test-set unlock (rule 3)."""
    assert_unlocked(f"{DATASET} case {split}/{case_id}")
    sd = find_split_dir(root, split)
    if sd is None:
        raise FileNotFoundError(f"{DATASET}/{split} not downloaded")
    c = sd / case_id
    return {
        f.removesuffix(".nii.gz"): c / f for f in (*IMAGE_FILES, *TUMOR_FILES) if (c / f).exists()
    }
