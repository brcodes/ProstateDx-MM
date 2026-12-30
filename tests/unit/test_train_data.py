"""WS3 datasets: record filtering, the fold-4 lock, reading, cropping, augmentation."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import SimpleITK as sitk
import torch

from prostatedx.data.marksheet import EXPECTED_COLUMNS
from prostatedx.train.data import (
    AugmentConfig,
    CaseDataset,
    DataConfig,
    ProstateDataModule,
    SyntheticCaseDataset,
    SyntheticSpec,
    build_records,
    center_crop,
    copy_inputs,
    dataset_fingerprint,
    train_transform,
)
from prostatedx.utils.test_lock import TestSetLockedError, locked_study_keys

SHAPE = (4, 32, 32)
DEV_KEYS = ["10000_1000000", "10001_1000001", "10003_1000003"]  # fold 0 (IDs only)


def _write(path: Path, arr: np.ndarray) -> None:
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing((0.5, 0.5, 3.0))
    sitk.WriteImage(img, str(path), useCompression=True)


@pytest.fixture
def layout(tmp_path: Path) -> tuple[Path, Path, Path]:
    pre, tgt = tmp_path / "pre", tmp_path / "tgt"
    pre.mkdir()
    tgt.mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for i, k in enumerate(DEV_KEYS):
        passed = k != DEV_KEYS[2]
        (pre / f"{k}.json").write_text(
            json.dumps(
                {
                    "qc": {"passed": passed},
                    "sha256": {"image": f"h{i}"},
                    "config": {"version": "9.9.9"},
                }
            )
        )
        if passed:
            for s in ("t2w", "adc", "hbv"):
                _write(pre / f"{k}_{s}.nii.gz", rng.normal(size=SHAPE).astype(np.float32))
            g = np.zeros(SHAPE, np.uint8)
            g[1:3, 8:24, 8:24] = 1
            _write(pre / f"{k}_gland.nii.gz", g)
        p, s = k.split("_")
        rows.append(
            [
                p,
                s,
                "2020-01-01",
                60 + i,
                5.0 + i if i else None,
                0.1,
                40,
                None,
                "2",
                None,
                None,
                0,
                "YES" if i == 1 else "NO",
                "RUMC",
            ]
        )
    lesion = np.zeros(SHAPE, np.uint8)
    lesion[2, 12:16, 12:16] = 1
    _write(tgt / f"{DEV_KEYS[1]}_lesion.nii.gz", lesion)
    (tgt / "lesion_targets.csv").write_text(
        "study_key,source,lesion_valid,lesion_voxels,preprocess_version,image_sha256\n"
        f"{DEV_KEYS[0]},,1,0,9.9.9,h0\n{DEV_KEYS[1]},human_expert/resampled,1,16,9.9.9,h1\n"
    )
    ms = tmp_path / "marksheet.csv"
    pd.DataFrame(rows, columns=list(EXPECTED_COLUMNS)).to_csv(ms, index=False)
    return pre, tgt, ms


def test_build_records_filters_and_reads_clinical(layout: tuple[Path, Path, Path]) -> None:
    pre, tgt, ms = layout
    recs, excluded = build_records(DEV_KEYS, pre, tgt, ms)
    assert [r.key for r in recs] == DEV_KEYS[:2]
    assert excluded["qc_failed"] == 1
    r0, r1 = recs
    assert np.isnan(r0.psa) and r1.psa == 6.0 and r1.y == 1
    # key 0 is listed as valid but has no file on disk -> no lesion target
    assert r0.lesion_path is None and r1.lesion_path is not None


def test_targets_from_another_preprocessing_run_are_rejected(
    layout: tuple[Path, Path, Path],
) -> None:
    pre, tgt, ms = layout
    p = tgt / "lesion_targets.csv"
    original = p.read_text()
    p.write_text(original.replace(",h0", ",h0-old"))
    with pytest.raises(ValueError, match="different preprocessed image"):
        build_records(DEV_KEYS, pre, tgt, ms)
    # a QC-passed study with no row at all (e.g. newly passing after a QC change)
    p.write_text("\n".join(original.splitlines()[:2]) + "\n")
    with pytest.raises(ValueError, match="row missing"):
        build_records(DEV_KEYS, pre, tgt, ms)


def test_missing_target_manifest_is_rejected(layout: tuple[Path, Path, Path]) -> None:
    pre, tgt, ms = layout
    (tgt / "lesion_targets.csv").unlink()
    with pytest.raises(ValueError, match="manifest"):
        build_records(DEV_KEYS, pre, tgt, ms)
    assert build_records([], pre, tgt, ms) == ([], {})


def test_fingerprint_covers_clinical_values_and_masks(layout: tuple[Path, Path, Path]) -> None:
    from dataclasses import replace

    recs, _ = build_records(DEV_KEYS, *layout)
    base = dataset_fingerprint(recs)
    assert recs[1].lesion_sha256 and recs[1].lesion_source == "human_expert/resampled"
    for change in (
        {"psa": 99.0},
        {"age": 1.0},
        {"y": 0},
        {"gland_sha256": "x"},
        {"lesion_sha256": "x"},
        {"lesion_source": "human_expert/Pooch25"},
    ):
        assert dataset_fingerprint([recs[0], replace(recs[1], **change)]) != base


def test_build_records_refuses_locked_fold(layout: tuple[Path, Path, Path]) -> None:
    pre, tgt, ms = layout
    locked = sorted(locked_study_keys())[0]
    with pytest.raises(TestSetLockedError):
        build_records([*DEV_KEYS, locked], pre, tgt, ms)


def test_case_dataset_item(layout: tuple[Path, Path, Path]) -> None:
    pre, tgt, ms = layout
    recs, _ = build_records(DEV_KEYS, pre, tgt, ms)
    item = CaseDataset(recs)[1]
    assert item["image"].shape == (3, *SHAPE) and item["image"].dtype == torch.float32
    assert item["lesion"].sum() == 16 and item["lesion_valid"] == 1
    assert item["gland"].shape == (1, *SHAPE)
    first = CaseDataset(recs, crop_zyx=(2, 16, 16))[0]
    assert first["image"].shape == (3, 2, 16, 16) and first["lesion_valid"] == 0
    assert torch.isnan(first["psa"])


def test_fingerprint_is_order_invariant(layout: tuple[Path, Path, Path]) -> None:
    recs, _ = build_records(DEV_KEYS, *layout)
    assert dataset_fingerprint(recs) == dataset_fingerprint(recs[::-1])
    assert dataset_fingerprint(recs) != dataset_fingerprint(recs[:1])


def test_center_crop_floor_offset() -> None:
    a = np.arange(5 * 4 * 4).reshape(5, 4, 4)
    c = center_crop(a, (2, 2, 2))
    assert c.shape == (2, 2, 2) and c[0, 0, 0] == a[1, 1, 1]
    with pytest.raises(ValueError, match="larger"):
        center_crop(a, (6, 2, 2))


def test_augmentation_keeps_masks_binary_and_rotates_in_plane() -> None:
    cfg = AugmentConfig(flip_lr_prob=1.0, rotate_prob=1.0, gamma_prob=0.0)
    t = train_transform(cfg)
    assert t is not None
    t.set_random_state(seed=0)  # type: ignore[attr-defined]
    img = torch.zeros(3, 4, 32, 32)
    img[:, :, 8:24, 4:12] = 1.0  # identical in every slice
    mask = (img[:1] > 0).float()
    out = t({"image": img, "lesion": mask.clone(), "gland": mask.clone()})
    les = torch.as_tensor(np.asarray(out["lesion"]))
    assert set(np.unique(les.numpy())) <= {0.0, 1.0}
    im = torch.as_tensor(np.asarray(out["image"]))
    for z in range(1, 4):  # an in-plane rotation keeps slices identical
        torch.testing.assert_close(im[:, z], im[:, 0])
    assert not torch.equal(im, img)


def test_augmentation_disabled() -> None:
    assert train_transform(AugmentConfig(enabled=False)) is None


def test_synthetic_dataset_is_deterministic_and_balanced() -> None:
    ds = SyntheticCaseDataset(SyntheticSpec(n=10, shape_zyx=(4, 32, 32), seed=3))
    a, b = ds[1], ds[1]
    torch.testing.assert_close(a["image"], b["image"])
    assert sum(int(ds[i]["y"]) for i in range(10)) == 5
    assert torch.isnan(ds[4]["psa"]) and ds[1]["lesion"].sum() > 0 and ds[0]["lesion"].sum() == 0


def test_datamodule_synthetic_loaders() -> None:
    cfg = DataConfig.from_dict(
        {
            "source": "synthetic",
            "batch_size": 2,
            "synthetic": {"n": 4, "shape_zyx": [4, 32, 32]},
            "augment": {"gamma_range": [0.7, 1.5]},
        }
    )
    dm = ProstateDataModule(cfg, seed=1)
    dm.setup()
    batch = next(iter(dm.train_dataloader()))
    assert batch["image"].shape == (2, 3, 4, 32, 32) and len(batch["key"]) == 2


def test_datamodule_preprocessed_requires_paths() -> None:
    dm = ProstateDataModule(DataConfig(source="preprocessed"))
    with pytest.raises(ValueError, match="required"):
        dm.setup()


def test_local_copy_gives_the_same_records(layout: tuple[Path, Path, Path], tmp_path: Path) -> None:
    pre, tgt, ms = layout
    dest = tmp_path / "local"
    lpre, ltgt = copy_inputs(DEV_KEYS, pre, tgt, dest, threads=4)
    here, ex_here = build_records(DEV_KEYS, pre, tgt, ms)
    there, ex_there = build_records(DEV_KEYS, lpre, ltgt, ms)
    assert ex_here == ex_there and dataset_fingerprint(here) == dataset_fingerprint(there)
    assert all(p.parent == lpre for r in there for p in (*r.image_paths, r.gland_path))
    a, b = CaseDataset(here)[1], CaseDataset(there)[1]
    assert all(torch.equal(a[k], b[k]) for k in ("image", "lesion", "gland"))
    with pytest.raises(FileExistsError):  # an existing folder is never replaced
        copy_inputs(DEV_KEYS, pre, tgt, dest)


def test_local_copy_refuses_locked_fold(layout: tuple[Path, Path, Path], tmp_path: Path) -> None:
    pre, tgt, _ = layout
    with pytest.raises(TestSetLockedError):
        copy_inputs([sorted(locked_study_keys())[0]], pre, tgt, tmp_path / "local")
    assert not (tmp_path / "local").exists()


def test_datamodule_reads_from_the_local_copy(
    layout: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    pre, tgt, ms = layout
    root = tmp_path / "root"  # the data root itself: its folders have the names of the copy's
    (root / "targets").mkdir(parents=True)
    (root / "targets" / "keep").touch()
    dm = ProstateDataModule(
        DataConfig(
            source="preprocessed",
            batch_size=2,
            num_workers=2,
            preprocessed_dir=str(pre),
            targets_dir=str(tgt),
            marksheet=str(ms),
            val_fold=1,  # the fixture's studies are fold 0, so they train
            local_copy=str(root),
        )
    )
    # only the fixture's three studies are in this marksheet; the rest are counted, not read
    dm.setup()
    assert isinstance(dm.train_ds, CaseDataset) and len(dm.train_ds) == 2
    copy = dm.train_ds.records[0].gland_path.parents[1]
    assert copy.parent == root
    for _ in range(2):  # worker processes do not remove the copy
        assert len(next(iter(dm.train_dataloader()))["key"]) == 2
    assert copy.exists()
    assert dm.setup_seconds is not None and dm.setup_seconds > 0
    del dm
    gc.collect()
    assert not copy.exists() and (root / "targets" / "keep").exists()
