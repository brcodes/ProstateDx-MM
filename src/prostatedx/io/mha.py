"""PI-CAI MHA archive reader (training path).

Layout (Zenodo 6624726, verified in WS0 ``data-facts``):
``<images>/<patient_id>/<patient_id>_<study_id>_<seq>.mha`` with seq in t2w, adc, hbv (plus
sagittal/coronal T2W, which we don't use). Whole-gland masks (Bosma22b, picai_labels):
``<gland_dir>/<patient_id>_<study_id>.nii.gz``.

Locked fold 4 (hard rule 2): reading a locked study raises unless the test set is unlocked or
the caller declares the label-blind generic QC run (``allow_locked_for_qc=True``), which treats
every study identically and never looks at labels.
"""

from __future__ import annotations

from pathlib import Path

import SimpleITK as sitk

from prostatedx.io.study import SEQUENCES, RawStudy
from prostatedx.utils.test_lock import assert_unlocked, is_locked_study


def study_paths(images_dir: Path, key: str) -> dict[str, Path]:
    """Expected MHA path per sequence for ``key`` = ``{patient_id}_{study_id}``."""
    pid = key.split("_")[0]
    return {seq: images_dir / pid / f"{key}_{seq}.mha" for seq in SEQUENCES}


def discover_keys(images_dir: Path) -> list[str]:
    """All study keys with a T2W image under ``images_dir`` (sorted)."""
    return sorted(p.name[: -len("_t2w.mha")] for p in images_dir.glob("*/*_t2w.mha"))


def _guard(key: str, allow_locked_for_qc: bool) -> None:
    if is_locked_study(key) and not allow_locked_for_qc:
        assert_unlocked(f"PI-CAI fold-4 study {key}")


def read_picai_study(images_dir: Path, key: str, *, allow_locked_for_qc: bool = False) -> RawStudy:
    """Read the T2W, ADC and HBV MHA images of one PI-CAI study (missing ones are None)."""
    _guard(key, allow_locked_for_qc)
    imgs: dict[str, sitk.Image | None] = {}
    for seq, p in study_paths(images_dir, key).items():
        imgs[seq] = sitk.ReadImage(str(p), sitk.sitkFloat32) if p.exists() else None
    return RawStudy(
        key=key,
        t2w=imgs["t2w"],
        adc=imgs["adc"],
        hbv=imgs["hbv"],
        source="mha",
        meta={"hbv_source": "acquired" if imgs["hbv"] is not None else "missing", "io_issues": []},
    )


def read_gland_mask(
    gland_dir: Path, key: str, *, allow_locked_for_qc: bool = False
) -> sitk.Image | None:
    """Read the Bosma22b whole-gland mask for ``key`` as uint8 (None if absent)."""
    _guard(key, allow_locked_for_qc)
    p = gland_dir / f"{key}.nii.gz"
    if not p.exists():
        return None
    return sitk.Cast(sitk.ReadImage(str(p)) > 0, sitk.sitkUInt8)
