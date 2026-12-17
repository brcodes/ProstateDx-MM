"""Pre-commit + CI guard: refuse imaging data, arrays, weights and run artifacts (rule 1).

Usage: ``python scripts/check_no_data.py FILE...`` or ``--all`` to scan every tracked file.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

BLOCKED_SUFFIXES = (
    ".mha", ".mhd", ".raw", ".nii", ".nii.gz", ".dcm", ".npy", ".npz", ".h5", ".hdf5",
    ".pt", ".pth", ".ckpt", ".onnx", ".safetensors", ".zip", ".tar", ".tar.gz",
)  # fmt: skip
BLOCKED_DIRS = ("mlruns/", "mlartifacts/", "predictions/")
DICOM_MAGIC_OFFSET = 128
MAX_MANIFEST_BYTES = 5 * 1024 * 1024


def violations(paths: list[str]) -> list[str]:
    """Return a human-readable reason for every blocked path."""
    bad = []
    for name in paths:
        p = Path(name)
        low = name.lower()
        if low.endswith(BLOCKED_SUFFIXES):
            bad.append(f"{name}: blocked file type")
        elif any(d in low for d in BLOCKED_DIRS):
            bad.append(f"{name}: run artifact directory")
        elif p.is_file():
            with p.open("rb") as f:
                head = f.read(DICOM_MAGIC_OFFSET + 4)
            if head[DICOM_MAGIC_OFFSET:] == b"DICM":
                bad.append(f"{name}: DICOM content")
            elif name.startswith("data_manifests/") and p.stat().st_size > MAX_MANIFEST_BYTES:
                bad.append(f"{name}: manifest > 5 MB (should hold IDs/hashes only)")
    return bad


def main(argv: list[str]) -> int:
    """Exit 1 if any path is blocked."""
    if argv == ["--all"]:
        argv = subprocess.run(
            ["git", "ls-files"],  # noqa: S607
            capture_output=True, text=True, check=True,
        ).stdout.split()  # fmt: skip
    bad = violations(argv)
    for b in bad:
        print(f"no-data-in-git: {b}", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
