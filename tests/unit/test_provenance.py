"""Run provenance and the dirty-tree guard."""

from __future__ import annotations

from pathlib import Path

import pytest

from prostatedx.utils import provenance


def test_collect_has_pins_and_hashes() -> None:
    p = provenance.collect("unit", 7)
    assert p["seed"] == 7
    assert len(p["picai_labels_commit"]) == 40
    assert len(p["splits_manifest_sha256"]) == 64


def test_dirty_tree_refused_unless_scratch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(provenance, "git_dirty", lambda: True)
    with pytest.raises(provenance.DirtyTreeError):
        provenance.require_clean_tree("clinical_baseline")
    provenance.require_clean_tree(provenance.SCRATCH)


def test_run_dir_is_fresh(tmp_path: Path) -> None:
    d = provenance.run_dir(tmp_path, "exp", "abcdef1234")
    assert d.is_dir() and d.name.endswith("_abcdef1")


def test_no_checkout_needs_sha_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(provenance, "_git", lambda *a: "")
    monkeypatch.delenv(provenance.GIT_SHA_ENV, raising=False)
    assert provenance.git_sha() == "unknown"
    with pytest.raises(provenance.DirtyTreeError, match="commit"):
        provenance.require_clean_tree("mm_fold0")
    monkeypatch.setenv(provenance.GIT_SHA_ENV, "a" * 40)
    assert provenance.git_sha() == "a" * 40
    provenance.require_clean_tree("mm_fold0")
