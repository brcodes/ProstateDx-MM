"""Development cross-validation splits (CLAUDE.md hard rules 2 and 6).

The official PI-CAI folds (``data_manifests/splits/picai_official_folds.json``, copied from
``picai_baseline``) are patient-disjoint. Folds 0-3 are the development set and form a 4-fold
CV; fold 4 is the locked internal test and never appears in anything this module returns.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass

from prostatedx.data.facts import load_folds, patient_disjoint
from prostatedx.utils.test_lock import (
    LOCKED_FOLD,
    SPLITS_MANIFEST,
    assert_none_locked,
)

DEV_FOLDS: tuple[int, ...] = (0, 1, 2, 3)


def patient_of(study_key: str) -> str:
    """Patient ID of a ``{patient_id}_{study_id}`` study key."""
    return study_key.split("_", 1)[0]


def splits_manifest_sha256() -> str:
    """sha256 of the committed split manifest (logged with every run for provenance)."""
    return hashlib.sha256(SPLITS_MANIFEST.read_bytes()).hexdigest()


def dev_folds() -> dict[int, list[str]]:
    """Development folds 0-3 -> study keys. Validates disjointness and the lock.

    Raises ``ValueError`` if the manifest is not patient-disjoint, and
    :class:`~prostatedx.utils.test_lock.TestSetLockedError` if a locked study appears in a
    development fold (it never should; this catches a corrupted manifest).
    """
    folds = load_folds()
    overlap = patient_disjoint(folds)
    if any(overlap.values()):
        raise ValueError(f"official folds are not patient-disjoint: {overlap}")
    dev = {f: list(folds[f]) for f in DEV_FOLDS}
    if LOCKED_FOLD in dev:  # pragma: no cover - guards an edit to DEV_FOLDS
        raise ValueError("the locked fold cannot be a development fold")
    assert_none_locked((k for keys in dev.values() for k in keys), "development folds")
    return dev


def dev_study_keys() -> list[str]:
    """All development study keys (folds 0-3), in manifest order."""
    return [k for keys in dev_folds().values() for k in keys]


@dataclass(frozen=True)
class CVSplit:
    """One CV split: fit on ``train``, predict ``val`` (out-of-fold)."""

    val_fold: int
    train: tuple[str, ...]
    val: tuple[str, ...]


def cv_splits() -> Iterator[CVSplit]:
    """Yield the 4 development CV splits (validate on fold k, train on the other three).

    Every split is patient-disjoint by construction (the official folds are), and this is
    re-checked here so a derived split can never silently mix a patient across train/val.
    """
    folds = dev_folds()
    for k in DEV_FOLDS:
        train = tuple(key for f in DEV_FOLDS if f != k for key in folds[f])
        val = tuple(folds[k])
        shared = {patient_of(x) for x in train} & {patient_of(x) for x in val}
        if shared:
            raise ValueError(f"split {k}: {len(shared)} patients in both train and val")
        yield CVSplit(val_fold=k, train=train, val=val)
