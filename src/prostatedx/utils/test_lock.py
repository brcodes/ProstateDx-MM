"""Guard for the locked test sets (CLAUDE.md hard rules 2 and 3).

PI-CAI official fold 4 and all of Prostate158 are locked. Code that would load, preprocess
for training, embed, inspect or summarize locked studies must call :func:`assert_unlocked`
(or filter with :func:`drop_locked`) first. Unlocking requires BOTH:

* ``PROSTATEDX_UNLOCK_TEST=1`` in the environment, and
* the git tag ``sap-v1`` existing in the repository (the frozen statistical analysis plan).

Never mock or bypass this in non-test code.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Iterable
from functools import cache
from pathlib import Path

UNLOCK_ENV = "PROSTATEDX_UNLOCK_TEST"
SAP_TAG = "sap-v1"
LOCKED_FOLD = 4
REPO_ROOT = Path(__file__).resolve().parents[3]
SPLITS_MANIFEST = REPO_ROOT / "data_manifests" / "splits" / "picai_official_folds.json"


class TestSetLockedError(PermissionError):
    """Raised when locked test data is touched without a valid unlock."""

    __test__ = False  # not a pytest class


def _sap_tag_exists(repo_root: Path = REPO_ROOT) -> bool:
    try:
        out = subprocess.run(  # noqa: S603
            ["git", "-C", str(repo_root), "tag", "--list", SAP_TAG],  # noqa: S607
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return out.stdout.strip() == SAP_TAG


def is_unlocked() -> bool:
    """True only if the env flag is set AND the ``sap-v1`` tag exists."""
    return os.environ.get(UNLOCK_ENV) == "1" and _sap_tag_exists()


def assert_unlocked(what: str) -> None:
    """Raise :class:`TestSetLockedError` unless the locked sets are unlocked."""
    if not is_unlocked():
        raise TestSetLockedError(
            f"Refusing to access locked test data ({what}). Requires {UNLOCK_ENV}=1 and git "
            f"tag '{SAP_TAG}'. See CLAUDE.md hard rule 2."
        )


@cache
def locked_study_keys(manifest: Path = SPLITS_MANIFEST) -> frozenset[str]:
    """Return ``{patient_id}_{study_id}`` keys of PI-CAI fold 4 (IDs only; always allowed)."""
    doc = json.loads(manifest.read_text())
    return frozenset(doc["folds"][f"fold{LOCKED_FOLD}"])


def is_locked_study(key: str) -> bool:
    """True if ``key`` (``{patient_id}_{study_id}``) belongs to the locked internal test fold."""
    return key in locked_study_keys()


def assert_none_locked(keys: Iterable[str], what: str) -> None:
    """Raise :class:`TestSetLockedError` if any key is a locked fold-4 study (unless unlocked).

    Call this at the point where data enters fitting, tuning or summarizing code, as a
    second line of defence after :func:`drop_locked`.
    """
    if is_unlocked():
        return
    locked = locked_study_keys()
    n_bad = sum(1 for k in keys if k in locked)
    if n_bad:
        raise TestSetLockedError(
            f"{n_bad} locked fold-{LOCKED_FOLD} studies reached {what}. Requires {UNLOCK_ENV}=1 "
            f"and git tag '{SAP_TAG}'. See CLAUDE.md hard rule 2."
        )


def drop_locked(keys: Iterable[str]) -> list[str]:
    """Return ``keys`` without locked fold-4 studies (no-op filter when unlocked)."""
    if is_unlocked():
        return list(keys)
    locked = locked_study_keys()
    return [k for k in keys if k not in locked]
