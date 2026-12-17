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
