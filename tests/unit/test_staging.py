"""Modal upload staging never includes fold-4 files or marksheet rows."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from prostatedx.data.marksheet import EXPECTED_COLUMNS
from prostatedx.train.staging import dev_files, dev_marksheet_bytes
from prostatedx.utils.test_lock import locked_study_keys

DEV = "10000_1000000"


def test_only_dev_fold_files_are_staged(tmp_path: Path) -> None:
    locked = sorted(locked_study_keys())[0]
    pre, tgt = tmp_path / "pre", tmp_path / "tgt"
    pre.mkdir()
    tgt.mkdir()
    for k in (DEV, locked):
        (pre / f"{k}_t2w.nii.gz").write_bytes(b"x")
        (pre / f"{k}.json").write_text("{}")
    (tgt / f"{DEV}_lesion.nii.gz").write_bytes(b"x")
    (tgt / "lesion_targets.csv").write_text("study_key\n")
    staged = dev_files(pre, tgt, "/pre", "/tgt")
    names = {str(r) for _, r in staged}
    assert names == {
        f"/pre/{DEV}_t2w.nii.gz",
        f"/pre/{DEV}.json",
        f"/tgt/{DEV}_lesion.nii.gz",
        "/tgt/lesion_targets.csv",
    }
    assert not any(locked in n for n in names)


def test_dev_marksheet_drops_fold4_rows(tmp_path: Path) -> None:
    locked = sorted(locked_study_keys())[0]
    rows = [
        [*k.split("_"), "2020-01-01", 60, 5.0, 0.1, 40, None, "2", None, None, 0, "NO", "RUMC"]
        for k in (DEV, locked)
    ]
    p = tmp_path / "m.csv"
    pd.DataFrame(rows, columns=list(EXPECTED_COLUMNS)).to_csv(p, index=False)
    out = pd.read_csv(dev_marksheet_bytes(p), dtype=str)
    assert list(out.columns) == list(EXPECTED_COLUMNS)
    assert [f"{a}_{b}" for a, b in zip(out.patient_id, out.study_id, strict=True)] == [DEV]
