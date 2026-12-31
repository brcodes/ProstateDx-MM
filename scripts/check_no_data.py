"""Pre-commit + CI guard: refuse imaging data, arrays, weights and run artifacts (rule 1).

Under ``results/`` only published run summaries are allowed (aggregate JSON written by
``make publish-results``); per-case outputs such as ``oof.csv`` are refused there.

Usage: ``python scripts/check_no_data.py FILE...`` or ``--all`` to scan every tracked file.
"""

from __future__ import annotations

import json
import re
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
# results/ holds published run summaries only (prostatedx.publish): aggregates, never per-case.
# Kept in sync with prostatedx.publish (tests/unit/test_publish.py checks it); this script must
# run without the package installed (pre-commit runs it on the host).
RESULTS_DIR = "results/"
RESULTS_FILES = (
    "metrics.json", "provenance.json", "timing.json", "mlflow.json", "fusion_check.json",
    "PUBLISHED.json",
)  # fmt: skip
RESULTS_INDEX = "results/README.md"
MAX_RESULT_BYTES = 256 * 1024
STUDY_KEY = re.compile(r"(?<!\d)\d{5}_\d{7}(?!\d)")


def results_violation(name: str, p: Path) -> str | None:
    """Reason a path under results/ is not an allowed published aggregate, else None."""
    if name == RESULTS_INDEX:
        return None
    parts = name.split("/")
    if len(parts) != 4 or parts[3] not in RESULTS_FILES:
        return (
            f"{name}: results/ holds only results/<experiment>/<run_id>/ with "
            f"{', '.join(RESULTS_FILES)} (per-case outputs stay in $PROSTATEDX_DATA/runs; "
            "use make publish-results)"
        )
    if p.is_file():
        if p.stat().st_size > MAX_RESULT_BYTES:
            return f"{name}: published summary > 256 KB (per-case table?)"
        text = p.read_text(encoding="utf-8", errors="replace")
        if STUDY_KEY.search(text):
            return f"{name}: contains a PI-CAI study key (per-case content)"
        try:
            json.loads(text)
        except json.JSONDecodeError:
            return f"{name}: not valid JSON"
    return None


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
        elif name.startswith(RESULTS_DIR) and (why := results_violation(name, p)):
            bad.append(why)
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
