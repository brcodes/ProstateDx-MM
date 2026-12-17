"""Development CV splits (hard rules 2 and 6)."""

from __future__ import annotations

import pytest

from prostatedx.data import splits
from prostatedx.data.splits import cv_splits, dev_folds, dev_study_keys, patient_of
from prostatedx.utils import test_lock
from prostatedx.utils.test_lock import TestSetLockedError


@pytest.fixture(autouse=True)
def _locked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(test_lock.UNLOCK_ENV, raising=False)


def test_dev_folds_exclude_locked_fold() -> None:
    keys = dev_study_keys()
    assert len(keys) == 1500 - 296
    assert not set(keys) & test_lock.locked_study_keys()
    assert sorted(dev_folds()) == [0, 1, 2, 3]


def test_four_patient_disjoint_splits_cover_dev_once() -> None:
    sps = list(cv_splits())
    assert [s.val_fold for s in sps] == [0, 1, 2, 3]
    seen: list[str] = []
    for s in sps:
        assert not {patient_of(k) for k in s.train} & {patient_of(k) for k in s.val}
        assert not set(s.train) & set(s.val)
        assert len(s.train) + len(s.val) == 1204
        seen.extend(s.val)
    assert sorted(seen) == sorted(dev_study_keys())


def test_corrupted_manifest_with_locked_study_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    real = splits.load_folds()
    leaked = {**real, 0: [*real[0], real[4][0]]}
    leaked[4] = real[4][1:]
    monkeypatch.setattr(splits, "load_folds", lambda: leaked)
    with pytest.raises(TestSetLockedError):
        dev_folds()


def test_non_disjoint_manifest_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    real = splits.load_folds()
    pat = patient_of(real[1][0])
    bad = {**real, 0: [*real[0], f"{pat}_9999999"]}
    monkeypatch.setattr(splits, "load_folds", lambda: bad)
    with pytest.raises(ValueError, match="patient-disjoint"):
        dev_folds()


def test_splits_manifest_hash_is_stable() -> None:
    h = splits.splits_manifest_sha256()
    assert len(h) == 64 and h == splits.splits_manifest_sha256()
