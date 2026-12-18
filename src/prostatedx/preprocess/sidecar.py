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

SIDECAR_SCHEMA = 2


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


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    """sha256 of a file's bytes (streamed)."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    """``{"file": name, "bytes": size, "sha256": digest}`` for a written or input file."""
    return {"file": path.name, "bytes": path.stat().st_size, "sha256": file_sha256(path)}


def write_json_atomic(path: Path, obj: Any) -> None:
    """Write JSON via a temp file + fsync + rename, so readers never see a partial file."""
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with tmp.open("w") as f:
        f.write(json.dumps(obj, indent=1, sort_keys=True, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def write_study(
    out_dir: Path,
    key: str,
    channels: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
    reference: sitk.Image,
    sidecar: dict[str, Any],
) -> dict[str, Path]:
    """Write ``<key>_<name>.nii.gz`` per channel/mask (crop-grid geometry), then ``<key>.json``.

    Crash-safe (ADR-0011): each NIfTI is written to a temp name and renamed into place, its
    size and sha256 go into ``sidecar["files"]``, and the sidecar is written last, atomically.
    The sidecar is the commit marker: a study is complete only if its sidecar exists and every
    file it lists matches (:func:`verify_outputs`).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    files: dict[str, dict[str, Any]] = {}
    for name, arr in {**channels, **masks}.items():
        img = sitk.GetImageFromArray(arr)
        img.CopyInformation(reference)
        p = out_dir / f"{key}_{name}.nii.gz"
        tmp = out_dir / f".{key}_{name}.tmp-{os.getpid()}.nii.gz"
        sitk.WriteImage(img, str(tmp), useCompression=True)
        files[name] = {**file_record(tmp), "file": p.name}
        tmp.replace(p)
        written[name] = p
    sidecar["files"] = files
    p = out_dir / f"{key}.json"
    write_json_atomic(p, sidecar)
    written["sidecar"] = p
    return written


def verify_outputs(
    out_dir: Path, key: str, config: dict[str, Any], *, check_hash: bool = True
) -> tuple[bool, str]:
    """Is ``key`` completely and correctly preprocessed in ``out_dir`` with ``config``?

    Complete means: the sidecar parses, has the current schema and exactly this config (which
    includes the preprocessing version), and, for a QC-passed study, every file listed under
    ``files`` exists with the recorded size (and sha256 when ``check_hash``). A QC-failed study
    is complete with its sidecar alone. Returns ``(ok, reason)``.
    """
    p = out_dir / f"{key}.json"
    if not p.exists():
        return False, "no sidecar"
    try:
        side = json.loads(p.read_text())
    except (OSError, ValueError):
        return False, "unreadable sidecar"
    if side.get("schema") != SIDECAR_SCHEMA:
        return False, f"sidecar schema {side.get('schema')} != {SIDECAR_SCHEMA}"
    if side.get("config") != json.loads(json.dumps(config, default=str)):
        return False, "config or version changed"
    if not side.get("qc", {}).get("passed", False):
        return True, "qc failed (final)"
    files = side.get("files") or {}
    if not {"t2w", "adc", "hbv"} <= set(files):
        return False, "sidecar lists no output files"
    for name, rec in files.items():
        f = out_dir / rec["file"]
        if not f.exists():
            return False, f"missing {name}"
        if f.stat().st_size != rec["bytes"]:
            return False, f"size mismatch {name}"
        if check_hash and file_sha256(f) != rec["sha256"]:
            return False, f"sha256 mismatch {name}"
    return True, "complete"
