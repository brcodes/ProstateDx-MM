"""Test-set lock (CLAUDE.md hard rule 2). Mocking is allowed here, in tests only."""

from __future__ import annotations

import pytest

from prostatedx.utils import test_lock
from prostatedx.utils.test_lock import TestSetLockedError


def test_manifest_has_296_locked_studies() -> None:
    assert len(test_lock.locked_study_keys()) == 296


def test_locked_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(test_lock.UNLOCK_ENV, raising=False)
    with pytest.raises(TestSetLockedError):
        test_lock.assert_unlocked("unit test")


def test_env_alone_is_not_enough(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(test_lock.UNLOCK_ENV, "1")
    monkeypatch.setattr(test_lock, "_sap_tag_exists", lambda *a, **k: False)
    assert not test_lock.is_unlocked()


def test_tag_alone_is_not_enough(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(test_lock.UNLOCK_ENV, raising=False)
    monkeypatch.setattr(test_lock, "_sap_tag_exists", lambda *a, **k: True)
    assert not test_lock.is_unlocked()


def test_env_and_tag_unlock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(test_lock.UNLOCK_ENV, "1")
    monkeypatch.setattr(test_lock, "_sap_tag_exists", lambda *a, **k: True)
    test_lock.assert_unlocked("unit test")


def test_drop_locked_filters_fold4(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(test_lock.UNLOCK_ENV, raising=False)
    locked = next(iter(test_lock.locked_study_keys()))
    assert test_lock.drop_locked([locked, "x_y"]) == ["x_y"]
