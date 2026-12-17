"""Run provenance: git SHA, dirty-tree guard, pinned data commits and manifest hashes.

Every run that produces a number records :func:`collect` in its output. MLflow logging is
added with the training stack (WS3); until then the provenance is written next to the
run's outputs (``provenance.json``), which hard rule 7 accepts as a citable output path.
"""

from __future__ import annotations

import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from prostatedx.data.manifests import REPO_ROOT, load_sources
from prostatedx.data.splits import splits_manifest_sha256

SCRATCH = "scratch"


class DirtyTreeError(RuntimeError):
    """Raised when a non-scratch run is launched from a dirty git tree."""


def _git(*args: str) -> str:
    try:
        out = subprocess.run(  # noqa: S603
            ["git", "-C", str(REPO_ROOT), *args],  # noqa: S607
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.strip()


def git_sha() -> str:
    """Current commit SHA (``"unknown"`` outside a git checkout)."""
    return _git("rev-parse", "HEAD") or "unknown"


def git_dirty() -> bool:
    """True if tracked files have uncommitted changes."""
    return bool(_git("status", "--porcelain", "--untracked-files=no"))


def require_clean_tree(experiment: str) -> None:
    """Refuse to run from a dirty tree unless ``experiment == "scratch"`` (CLAUDE.md)."""
    if experiment != SCRATCH and git_dirty():
        raise DirtyTreeError(
            "uncommitted changes: commit first, or run with experiment=scratch "
            "(scratch results are never cited)"
        )


def collect(experiment: str, seed: int, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Provenance record for a run."""
    sources = load_sources()
    return {
        "experiment": experiment,
        "seed": seed,
        "git_sha": git_sha(),
        "git_dirty": git_dirty(),
        "picai_labels_commit": sources["picai_labels"]["commit"],
        "picai_baseline_commit": sources["picai_baseline"]["commit"],
        "splits_manifest_sha256": splits_manifest_sha256(),
        "python": sys.version.split()[0],
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **(extra or {}),
    }


def run_dir(base: Path, name: str, sha: str) -> Path:
    """A fresh, timestamped run directory ``<base>/<name>/<UTC stamp>_<sha7>``."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    d = base / name / f"{stamp}_{sha[:7]}"
    d.mkdir(parents=True, exist_ok=False)
    return d
