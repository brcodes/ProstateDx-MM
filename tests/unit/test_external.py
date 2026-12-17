"""Prostate158 external-test lock and Phase 0 audit (synthetic NIfTI, no real data)."""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from prostatedx.data import external
from prostatedx.utils import test_lock
from prostatedx.utils.test_lock import TestSetLockedError


def _nii(path: Path, data: np.ndarray, zooms: tuple[float, ...] = (0.5, 0.5, 3.0)) -> None:
    img = nib.Nifti1Image(data, np.eye(4))
    img.header.set_zooms(zooms)
    nib.save(img, path)


def _make_case(split_dir: Path, case: str, tumor: bool, reader2: bool = False) -> None:
    d = split_dir / case
    d.mkdir(parents=True)
    vol = np.zeros((4, 4, 2), dtype=np.float32)
    for f in external.IMAGE_FILES:
        _nii(d / f, vol)
    _nii(d / "t2_anatomy_reader1.nii.gz", vol.astype(np.uint8))
    mask = np.zeros((4, 4, 2), dtype=np.uint8)
    if tumor:
        mask[1, 1, 1] = 1
    _nii(d / "adc_tumor_reader1.nii.gz", mask)
    _nii(d / "t2_tumor_reader1.nii.gz", np.zeros_like(mask))
    if reader2:
        _nii(d / "adc_tumor_reader2.nii.gz", mask)


@pytest.fixture
def p158_root(tmp_path: Path) -> Path:
    # nested layout like the Zenodo zip: prostate158/train/prostate158_train/train/<case>
    train = tmp_path / "prostate158" / "train" / "prostate158_train" / "train"
    test = tmp_path / "prostate158" / "test" / "prostate158_test" / "test"
    _make_case(train, "020", tumor=True, reader2=True)
    _make_case(train, "021", tumor=False)
    _make_case(train, "022", tumor=True)
    _make_case(test, "150", tumor=False)
    (train.parent / "train.csv").write_text("ID,t2,adc\n020,a,b\n021,a,b\n022,a,b\n")
    return tmp_path


def test_audit_counts_only(p158_root: Path) -> None:
    audits, ids = external.audit_prostate158(p158_root)
    tr, te = audits
    assert ids == {"train": ["020", "021", "022"], "test": ["150"]}
    assert (tr.n_cases, tr.n_any_tumor_reader1, tr.n_tumor_reader1_and_reader2) == (3, 2, 1)
    assert tr.n_anatomy_mask_nonempty == 0  # synthetic anatomy masks are all zero
    assert not external.case_level_eligible(audits)
    assert te.n_any_tumor_reader1 == 0
    assert tr.dwi_ndim == {"3": 3}
    assert tr.csv_files["train.csv"] == {"rows": 3, "columns": ["ID", "t2", "adc"]}
    # no per-case labels anywhere in the audit
    assert "020" not in json.dumps(external.audit_to_dict(tr))


def test_manifest_has_ids_but_no_labels(
    p158_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(external, "EXTERNAL_MANIFEST", tmp_path / "m" / "p158.json")
    _, ids = external.audit_prostate158(p158_root)
    doc = json.loads(external.write_manifest(ids, {"6481141": None}).read_text())
    assert doc["n_cases"] == {"train": 3, "test": 1}
    assert "tumor" not in json.dumps(doc)


def test_load_case_locked(p158_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(test_lock.UNLOCK_ENV, raising=False)
    with pytest.raises(TestSetLockedError):
        external.load_case(p158_root, "train", "020")


def test_load_case_unlocked(p158_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(test_lock.UNLOCK_ENV, "1")
    monkeypatch.setattr(test_lock, "_sap_tag_exists", lambda *a, **k: True)
    paths = external.load_case(p158_root, "train", "020")
    assert set(paths) >= {"t2", "adc", "dwi", "adc_tumor_reader1"}


def test_missing_split_is_empty(tmp_path: Path) -> None:
    audits, ids = external.audit_prostate158(tmp_path)
    assert ids == {}
    assert all(a.n_cases == 0 for a in audits)


def test_case_level_gate_requires_exact_article_count() -> None:
    a = external.SplitAudit(split="train", n_any_tumor_reader1=90)
    b = external.SplitAudit(split="test", n_any_tumor_reader1=12)
    assert external.case_level_eligible([a, b])
    b.n_any_tumor_reader1 = 11
    assert not external.case_level_eligible([a, b])
