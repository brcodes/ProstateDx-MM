"""Provenance sidecars and output files for preprocessed studies.

Each study gets compressed NIfTI files plus ``<key>.json``: study key, source format, input
geometry, ADC unit, HBV provenance, crop, normalization stats, QC result, preprocessing
config + version, code git SHA (and dirty flag) and the sha256 of every output array. DICOM
identifiers appear only as salted tokens (PHI-safe, CLAUDE.md hard rule 9).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk

from prostatedx import __version__ as PACKAGE_VERSION  # noqa: N812
from prostatedx.utils.test_lock import REPO_ROOT

SIDECAR_SCHEMA = 1


def array_sha256(arr: np.ndarray) -> str:
    """sha256 over dtype, shape and C-order bytes (reshaped or recast arrays hash differently)."""
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(f"{a.dtype.str}|{a.shape}|".encode())
    h.update(a.tobytes())
    return h.hexdigest()


@cache
def code_version(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Git SHA and dirty flag of the code that ran (``unknown`` outside a git checkout)."""

    def git(*args: str) -> str | None:
        try:
            out = subprocess.run(  # noqa: S603
                ["git", "-C", str(repo_root), *args],  # noqa: S607
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip()

    sha = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no")
    if sha is None and os.environ.get("PROSTATEDX_GIT_SHA"):
        # images built without .git (serve) record the SHA as a build arg
        return {
            "package_version": PACKAGE_VERSION,
            "git_sha": os.environ["PROSTATEDX_GIT_SHA"],
            "git_dirty": None,
        }
    return {
        "package_version": PACKAGE_VERSION,
        "git_sha": sha or "unknown",
        "git_dirty": None if status is None else bool(status),
    }


def geometry(img: sitk.Image) -> dict[str, Any]:
    """JSON-ready geometry of an image (SimpleITK x, y, z order; mm; LPS)."""
    return {
        "size_xyz": list(img.GetSize()),
        "spacing_xyz": [round(v, 6) for v in img.GetSpacing()],
        "origin_lps": [round(v, 4) for v in img.GetOrigin()],
        "direction": [round(v, 6) for v in img.GetDirection()],
    }


def write_study(
    out_dir: Path,
    key: str,
    channels: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    reference: sitk.Image,
    sidecar: dict[str, Any],
) -> dict[str, Path]:
    """Write ``<key>_<name>.nii.gz`` per channel/mask (crop-grid geometry) and ``<key>.json``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for name, arr in {**channels, **masks}.items():
        img = sitk.GetImageFromArray(arr)
        img.CopyInformation(reference)
        p = out_dir / f"{key}_{name}.nii.gz"
        sitk.WriteImage(img, str(p), useCompression=True)
        written[name] = p
    p = out_dir / f"{key}.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(sidecar, indent=1, sort_keys=True, default=str) + "\n")
    tmp.replace(p)
    written["sidecar"] = p
    return written
