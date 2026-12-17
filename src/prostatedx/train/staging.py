"""Which files go to the Modal training Volume: development folds 0-3 only (hard rule 2).

``make preprocess`` writes every study, fold 4 included (the label-blind QC run). The training
Volume must not hold fold-4 images or labels, so uploads are staged from an explicit list of
development-fold files, and the marksheet is uploaded with fold-4 rows removed.
"""

from __future__ import annotations

import io
from pathlib import Path, PurePosixPath

import pandas as pd

from prostatedx.data.splits import dev_study_keys
from prostatedx.utils.test_lock import assert_none_locked

MARKSHEET_REL = PurePosixPath("picai_labels/clinical_information/marksheet.csv")


def dev_files(
    preprocessed: Path, targets: Path, remote_pre: str, remote_tgt: str
) -> list[tuple[Path, PurePosixPath]]:
    """(local, remote) pairs for every existing development-fold file in the two folders."""
    keys = dev_study_keys()
    assert_none_locked(keys, "Modal upload")
    out: list[tuple[Path, PurePosixPath]] = []
    for folder, remote in ((preprocessed, remote_pre), (targets, remote_tgt)):
        for k in keys:
            for p in sorted(folder.glob(f"{k}_*.nii.gz")) + sorted(folder.glob(f"{k}.json")):
                out.append((p, PurePosixPath(remote) / p.name))
        for extra in ("lesion_targets.csv",):
            if (folder / extra).exists():
                out.append((folder / extra, PurePosixPath(remote) / extra))
    return out


def dev_marksheet_bytes(marksheet: Path) -> io.BytesIO:
    """The marksheet CSV with only development-fold rows (same columns, same order)."""
    df = pd.read_csv(marksheet, dtype={"patient_id": str, "study_id": str})
    keys = set(dev_study_keys())
    mask = [f"{p}_{s}" in keys for p, s in zip(df.patient_id, df.study_id, strict=True)]
    return io.BytesIO(df.loc[mask].to_csv(index=False).encode())
