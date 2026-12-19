"""Lesion training targets on the preprocessed crop grid: ``python -m prostatedx.train.targets``.

``make preprocess`` is label-blind by design (it runs on every study, fold 4 included). Lesion
targets are therefore made here, for **development-fold studies only** (hard rule 2): the
picai_labels lesion mask (on the T2W grid) is binarized at ISUP >= 2
(:func:`prostatedx.data.labels.binarize_lesion_mask`) and resampled nearest-neighbour straight
onto the crop grid stored in ``<key>_t2w.nii.gz``, with the same
:func:`prostatedx.preprocess.geometry.resample_to_reference` the pipeline uses (hard rule 8).
The crop grid is an index subset of the 3.0 x 0.5 x 0.5 mm grid, so one nearest-neighbour
resample gives the same voxels as the pipeline's resample-then-crop (``extra_masks``); a unit
test asserts this on a phantom.

Outputs in ``--out-dir``: ``<key>_lesion.nii.gz`` and ``lesion_targets.csv`` (study key, lesion
source or empty, whether the target is usable for the lesion loss, voxel count). Rule for
usability: a human annotation (``human_expert/resampled`` or ``Pooch25``) is used when present;
a negative case with no annotation file gets an all-zero target (its reference standard says no
csPCa); a positive case with no human annotation gets ``lesion_valid = 0`` (AI masks are not
used as targets unless ``--allow-ai``).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk

from prostatedx.data.labels import (
    LESION_DIR,
    LesionSource,
    binarize_lesion_mask,
    lesion_source_table,
)
from prostatedx.data.manifests import data_root, load_sources
from prostatedx.data.marksheet import labels, load_marksheet
from prostatedx.data.splits import dev_study_keys
from prostatedx.preprocess import geometry as geo
from prostatedx.preprocess.config import PreprocessConfig
from prostatedx.utils.logging import get_logger, log_fields
from prostatedx.utils.test_lock import assert_none_locked

log = get_logger(__name__)
# 1.1.0: records the preprocessing version; 1.2.0: built on preprocessing 1.2.0 (new folder)
TARGETS_VERSION = "1.2.0"
CSV_COLUMNS = (
    "study_key",
    "source",
    "lesion_valid",
    "lesion_voxels",
    "preprocess_version",
    "image_sha256",
)


def lesion_on_crop_grid(
    lesion: sitk.Image, source: LesionSource, reference: sitk.Image
) -> np.ndarray:
    """Binarize ``lesion`` (any grid) and resample it nearest onto ``reference``.

    Returns a uint8 (z, y, x) array on the reference (crop) grid.
    """
    arr = binarize_lesion_mask(sitk.GetArrayFromImage(lesion), source)
    binary = sitk.GetImageFromArray(arr)
    binary.CopyInformation(lesion)
    out = geo.resample_to_reference(binary, reference, geo.NEAREST, 0)
    res: np.ndarray = sitk.GetArrayFromImage(out).astype(np.uint8)
    return res


def make_target(
    key: str,
    y: int,
    source: str | None,
    labels_dir: Path,
    preprocessed: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Write ``<key>_lesion.nii.gz`` (if usable) and return its CSV row."""
    ref_path = preprocessed / f"{key}_t2w.nii.gz"
    row: dict[str, Any] = {
        "study_key": key,
        "source": source or "",
        "lesion_valid": 0,
        "lesion_voxels": "",
        "preprocess_version": "",
        "image_sha256": "",
    }
    if not ref_path.exists():
        return row  # failed QC or not preprocessed: no image, so no target
    side_path = preprocessed / f"{key}.json"
    if side_path.exists():
        # ties the target to this exact preprocessed crop (checked by train.data.build_records)
        side = json.loads(side_path.read_text())
        row["preprocess_version"] = side.get("config", {}).get("version", "")
        row["image_sha256"] = side.get("sha256", {}).get("image", "")
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(ref_path))
    reader.ReadImageInformation()
    ref = sitk.Image(reader.GetSize(), sitk.sitkUInt8)
    ref.SetOrigin(reader.GetOrigin())
    ref.SetSpacing(reader.GetSpacing())
    ref.SetDirection(reader.GetDirection())
    if source is not None:
        src = LesionSource(source)
        lesion = sitk.ReadImage(str(labels_dir / LESION_DIR / src.value / f"{key}.nii.gz"))
        arr = lesion_on_crop_grid(lesion, src, ref)
    elif y == 0:
        arr = np.zeros(sitk.GetArrayViewFromImage(ref).shape, dtype=np.uint8)
    else:
        return row  # positive without a usable annotation
    img = sitk.GetImageFromArray(arr)
    img.CopyInformation(ref)
    out_dir.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(out_dir / f"{key}_lesion.nii.gz"), useCompression=True)
    row.update(lesion_valid=1, lesion_voxels=int(arr.sum()))
    return row


def main(argv: list[str] | None = None) -> None:
    """CLI entry point (development folds 0-3 only)."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--preprocessed", type=Path, default=None, help="default: $DATA/preprocessed/v<ver>"
    )
    ap.add_argument("--out-dir", type=Path, default=None, help="default: $DATA/targets/v<ver>")
    ap.add_argument("--allow-ai", action="store_true", help="use Bosma22a AI lesion masks too")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)

    root = data_root()
    sources = load_sources()
    labels_dir = root / sources["picai_labels"]["local_dir"]
    pre = args.preprocessed or root / "preprocessed" / f"v{PreprocessConfig().version}"
    out = args.out_dir or root / "targets" / f"v{TARGETS_VERSION}"
    keys = dev_study_keys()
    assert_none_locked(keys, "lesion targets")
    if args.limit is not None:
        keys = keys[: args.limit]
    full = load_marksheet(labels_dir / "clinical_information" / "marksheet.csv")
    y = labels(full.loc[full.index.intersection(keys)])  # dev-fold rows only (hard rule 2)
    table = lesion_source_table(labels_dir, keys, allow_ai=args.allow_ai)
    chosen = {str(k): (None if pd.isna(v) else str(v)) for k, v in table["source"].items()}
    rows = [make_target(k, int(y[k]), chosen[k], labels_dir, pre, out) for k in keys]
    out.mkdir(parents=True, exist_ok=True)
    with (out / "lesion_targets.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    log.info(
        "lesion targets done",
        extra=log_fields(n=len(rows), usable=sum(r["lesion_valid"] for r in rows), out=str(out)),
    )


if __name__ == "__main__":
    main()
