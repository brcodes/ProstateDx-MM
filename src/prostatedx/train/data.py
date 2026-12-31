"""Datasets and the Lightning datamodule for WS3 training.

Inputs come from WS2 (``make preprocess``: ``<key>_{t2w,adc,hbv,gland}.nii.gz`` + ``<key>.json``)
and from :mod:`prostatedx.train.targets` (``<key>_lesion.nii.gz`` + ``lesion_targets.csv``).
Clinical inputs are age and PSA only (``FeatureSet.PRIMARY``, hard rule 4); the model derives
volume and PSAD itself. Only development folds 0-3 are ever loaded (hard rule 2): keys come from
:func:`prostatedx.data.splits.cv_splits` and are re-checked with ``assert_none_locked``.

Arrays are (C, Z, Y, X) float32 for images and (1, Z, Y, X) float32 {0, 1} for masks; spacing is
the preprocessing spacing (default 3.0 x 0.5 x 0.5 mm).
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import tempfile
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import lightning as L  # noqa: N812
import numpy as np
import SimpleITK as sitk
import torch
from monai.data import DataLoader  # reseeds MONAI random transforms per worker
from monai.transforms import Compose, RandAdjustContrastd, RandAffined, RandFlipd
from torch.utils.data import Dataset

from prostatedx.data.marksheet import FeatureSet, feature_frame, labels, load_marksheet
from prostatedx.data.splits import cv_splits, dev_study_keys
from prostatedx.train.intensity import RandBaselineIntensityd
from prostatedx.utils.logging import get_logger, log_fields
from prostatedx.utils.test_lock import assert_none_locked

log = get_logger(__name__)
SEQUENCES = ("t2w", "adc", "hbv")
COPY_THREADS = 64  # threads only wait on the network; a Modal Volume is slow per file, not per byte
Item = dict[str, Any]


@dataclass(frozen=True)
class CaseRecord:
    """One development study ready for training (paths + primary clinical inputs + label)."""

    key: str
    image_paths: tuple[Path, Path, Path]
    gland_path: Path
    lesion_path: Path | None
    age: float  # years, NaN if missing
    psa: float  # ng/mL, NaN if missing
    y: int
    sha256: str  # of the stacked image array, from the WS2 sidecar
    gland_sha256: str = ""  # of the gland mask array, from the WS2 sidecar
    lesion_sha256: str = ""  # of the lesion target file bytes ("" if no usable target)
    lesion_source: str = ""  # picai_labels source of the lesion target ("" if none)


def build_records(
    keys: Sequence[str],
    preprocessed_dir: Path,
    targets_dir: Path,
    marksheet_path: Path,
) -> tuple[list[CaseRecord], dict[str, int]]:
    """Records for ``keys`` that passed preprocessing QC; returns ``(records, exclusion counts)``.

    Raises ``TestSetLockedError`` if any key is a locked fold-4 study, and ``ValueError`` if
    ``keys`` is non-empty and the lesion-target manifest (``lesion_targets.csv``, written by
    ``make train-targets``) is missing, or if a QC-passed study has no manifest row built on its
    exact preprocessed image (sha256), so a run can never silently lose lesion supervision.
    """
    assert_none_locked(keys, "training records")
    if not keys:
        return [], {}
    tpath = targets_dir / "lesion_targets.csv"
    if not tpath.exists():
        raise ValueError(f"missing lesion-target manifest {tpath}: run make train-targets")
    full = load_marksheet(marksheet_path)
    # rows for the requested (lock-checked) keys only, before any feature or label code
    ms = full.loc[full.index.intersection(list(keys))]
    clin = feature_frame(ms, FeatureSet.PRIMARY).astype(float)
    ages = {str(k): float(v) for k, v in clin["patient_age"].items()}
    psas = {str(k): float(v) for k, v in clin["psa"].items()}
    y = {str(k): int(v) for k, v in labels(ms).items()}
    with tpath.open() as f:
        manifest = {r["study_key"]: r for r in csv.DictReader(f)}
    excluded = {"not_in_marksheet": 0, "no_sidecar": 0, "qc_failed": 0, "missing_files": 0}
    out: list[CaseRecord] = []
    for k in keys:
        if k not in ms.index:
            excluded["not_in_marksheet"] += 1
            continue
        side_p = preprocessed_dir / f"{k}.json"
        if not side_p.exists():
            excluded["no_sidecar"] += 1
            continue
        side = json.loads(side_p.read_text())
        if not side.get("qc", {}).get("passed", False):
            excluded["qc_failed"] += 1
            continue
        imgs = tuple(preprocessed_dir / f"{k}_{s}.nii.gz" for s in SEQUENCES)
        gland = preprocessed_dir / f"{k}_gland.nii.gz"
        if not all(p.exists() for p in (*imgs, gland)):
            excluded["missing_files"] += 1
            continue
        lesion = targets_dir / f"{k}_lesion.nii.gz"
        row = manifest.get(k)
        image_sha = str(side.get("sha256", {}).get("image", ""))
        if row is None or row.get("image_sha256", "") != image_sha:
            # targets made from another preprocessing output (other version, or the study was
            # re-run, e.g. after a gland mask changed) would silently drop or misplace lesion
            # supervision (ADR-0011): refuse instead
            why = "row missing" if row is None else "built on a different preprocessed image"
            raise ValueError(
                f"lesion targets in {targets_dir} do not match this preprocessing output "
                f"(study {k}: {why}); rerun make train-targets"
            )
        lesion_ok = row.get("lesion_valid") == "1" and lesion.exists()
        sha = side.get("sha256", {})
        out.append(
            CaseRecord(
                key=k,
                image_paths=(imgs[0], imgs[1], imgs[2]),
                gland_path=gland,
                lesion_path=lesion if lesion_ok else None,
                age=float(ages[k]),
                psa=float(psas[k]),
                y=int(y[k]),
                sha256=str(sha.get("image", "")),
                gland_sha256=str(sha.get("gland", "")),
                lesion_sha256=hashlib.sha256(lesion.read_bytes()).hexdigest() if lesion_ok else "",
                lesion_source=str(row.get("source", "")) if lesion_ok else "",
            )
        )
    return out, excluded


def copy_inputs(
    keys: Sequence[str],
    preprocessed_dir: Path,
    targets_dir: Path,
    dest: Path,
    threads: int = COPY_THREADS,
) -> tuple[Path, Path]:
    """Copy the training files of ``keys`` into new folders in ``dest``; returns those folders.

    For jobs whose data is on a network Volume: opening one file there takes a sizeable part of a
    second, and training opens five per study and epoch. The files are copied unchanged, many at
    once, so everything downstream reads the same bytes. Files a study does not have are skipped
    (:func:`build_records` counts them); any other error is raised.
    """
    assert_none_locked(keys, "local training copy")
    pre, tgt = dest / "preprocessed", dest / "targets"
    names = [f"{s}.nii.gz" for s in (*SEQUENCES, "gland")]
    jobs = [(targets_dir / "lesion_targets.csv", tgt)]
    for k in keys:
        jobs += [(preprocessed_dir / f"{k}_{n}", pre) for n in names]
        jobs += [(preprocessed_dir / f"{k}.json", pre), (targets_dir / f"{k}_lesion.nii.gz", tgt)]
    for d in (pre, tgt):
        d.mkdir(parents=True)  # must be new: never delete or mix with what is already there

    def copy(job: tuple[Path, Path]) -> int:
        src, folder = job
        try:
            return Path(shutil.copyfile(src, folder / src.name)).stat().st_size
        except FileNotFoundError:
            return -1

    t0 = time.perf_counter()
    with ThreadPoolExecutor(threads) as pool:
        sizes = [n for n in pool.map(copy, jobs) if n >= 0]
    log.info(
        "training files copied to local disk",
        extra=log_fields(
            files=len(sizes),
            gb=round(sum(sizes) / 1e9, 2),
            seconds=round(time.perf_counter() - t0, 1),
        ),
    )
    return pre, tgt


def dataset_fingerprint(records: Sequence[CaseRecord]) -> str:
    """The data manifest hash: sha256 over every training input of every record, sorted by key.

    Covers the image and gland-mask array hashes (WS2 sidecar), the lesion-target file hash and
    source, age, PSA and the case label, so any change to what the model sees changes it.
    """
    h = hashlib.sha256()
    for r in sorted(records, key=lambda r: r.key):
        h.update(
            f"{r.key}|{r.sha256}|{r.gland_sha256}|{r.lesion_sha256}|{r.lesion_source}|"
            f"{r.age!r}|{r.psa!r}|{r.y}\n".encode()
        )
    return h.hexdigest()


def center_crop(arr: np.ndarray, size_zyx: Sequence[int] | None) -> np.ndarray:
    """Centre-crop the last three axes to ``size_zyx`` (no-op if ``None``); ``floor`` offset."""
    if size_zyx is None:
        return arr
    sl: list[Any] = [Ellipsis]
    for n, w in zip(arr.shape[-3:], size_zyx, strict=True):
        if w > n:
            raise ValueError(f"crop {tuple(size_zyx)} larger than array {arr.shape[-3:]}")
        s = (n - w) // 2
        sl.append(slice(s, s + w))
    out: np.ndarray = arr[tuple(sl)]
    return out


def _read(p: Path) -> np.ndarray:
    arr: np.ndarray = sitk.GetArrayFromImage(sitk.ReadImage(str(p)))
    return arr


@dataclass(frozen=True)
class AugmentConfig:
    """Training augmentation (Hydra ``data.augment``); ADR-0010 lists departures from PI-CAI.

    Angles in degrees; ``scale_range`` is a zoom factor range, ``None`` = off (default, because
    zoom changes the gland volume the model measures; ADR-0010). ``baseline_intensity`` applies all
    intensity changes of the PI-CAI baseline (:mod:`prostatedx.train.intensity`, fixed settings) and
    then replaces the gamma-only settings below it; off = the recipe of the first fold-0 runs.
    """

    enabled: bool = True
    flip_lr_prob: float = 0.5
    rotate_deg: float = 30.0
    rotate_prob: float = 0.2
    scale_range: tuple[float, float] | None = None
    scale_prob: float = 0.2
    gamma_range: tuple[float, float] = (0.7, 1.5)
    gamma_prob: float = 0.3
    baseline_intensity: bool = False


def train_transform(cfg: AugmentConfig) -> Callable[[Item], Item] | None:
    """MONAI dict transform over ``image`` (3, Z, Y, X), ``lesion`` and ``gland`` (1, Z, Y, X).

    Axis 0 of the spatial dims is z, so ``rotate_range[0]`` rotates within axial slices and
    flipping spatial axis 2 is a left-right flip.
    """
    if not cfg.enabled:
        return None
    keys = ["image", "lesion", "gland"]
    modes = ["bilinear", "nearest", "nearest"]
    ts: list[Any] = [RandFlipd(keys=keys, prob=cfg.flip_lr_prob, spatial_axis=2)]
    if cfg.rotate_prob > 0 and cfg.rotate_deg > 0:
        r = float(np.deg2rad(cfg.rotate_deg))
        ts.append(
            RandAffined(
                keys=keys,
                prob=cfg.rotate_prob,
                rotate_range=(r, 0.0, 0.0),
                mode=modes,
                padding_mode="zeros",
            )
        )
    if cfg.scale_range is not None and cfg.scale_prob > 0:
        lo, hi = cfg.scale_range
        ts.append(
            RandAffined(
                keys=keys,
                prob=cfg.scale_prob,
                scale_range=[(lo - 1.0, hi - 1.0)] * 3,
                mode=modes,
                padding_mode="zeros",
            )
        )
    if cfg.baseline_intensity:
        ts.append(RandBaselineIntensityd())
    elif cfg.gamma_prob > 0:
        ts.append(
            RandAdjustContrastd(
                keys=["image"], prob=cfg.gamma_prob, gamma=cfg.gamma_range, retain_stats=True
            )
        )
    return Compose(ts)


def _plain(t: Any) -> torch.Tensor:
    """MONAI MetaTensor -> plain float32 tensor."""
    if hasattr(t, "as_tensor"):
        t = t.as_tensor()
    return torch.as_tensor(
        np.asarray(t) if not isinstance(t, torch.Tensor) else t, dtype=torch.float32
    ).contiguous()


class CaseDataset(Dataset[Item]):
    """Reads preprocessed studies; one item per study."""

    def __init__(
        self,
        records: Sequence[CaseRecord],
        transform: Callable[[Item], Item] | None = None,
        crop_zyx: Sequence[int] | None = None,
    ) -> None:
        self.records = list(records)
        self.transform = transform
        self.crop_zyx = crop_zyx

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int) -> Item:
        r = self.records[i]
        image = np.stack([_read(p) for p in r.image_paths]).astype(np.float32)
        gland = (_read(r.gland_path) > 0).astype(np.float32)[None]
        if r.lesion_path is not None:
            lesion = (_read(r.lesion_path) > 0).astype(np.float32)[None]
        else:
            lesion = np.zeros_like(gland)
        return _finish(
            {"image": image, "lesion": lesion, "gland": gland},
            self.crop_zyx,
            self.transform,
            key=r.key,
            age=r.age,
            psa=r.psa,
            y=r.y,
            lesion_valid=r.lesion_path is not None,
        )


def _finish(
    arrays: dict[str, np.ndarray],
    crop: Sequence[int] | None,
    transform: Callable[[Item], Item] | None,
    *,
    key: str,
    age: float,
    psa: float,
    y: int,
    lesion_valid: bool,
) -> Item:
    item: Item = {
        k: torch.from_numpy(np.ascontiguousarray(center_crop(v, crop))) for k, v in arrays.items()
    }
    if transform is not None:
        item = transform(item)
    return {
        "image": _plain(item["image"]),
        "lesion": (_plain(item["lesion"]) > 0.5).float(),
        "gland": (_plain(item["gland"]) > 0.5).float(),
        "lesion_valid": torch.tensor(float(lesion_valid)),
        "age": torch.tensor(age, dtype=torch.float32),
        "psa": torch.tensor(psa, dtype=torch.float32),
        "y": torch.tensor(float(y)),
        "key": key,
    }


@dataclass(frozen=True)
class SyntheticSpec:
    """Shape and size of the synthetic dataset (CPU tests, Mac bring-up of the loop)."""

    n: int = 8
    shape_zyx: tuple[int, int, int] = (8, 64, 64)
    seed: int = 0


class SyntheticCaseDataset(Dataset[Item]):
    """Ellipsoid "gland" + spherical "lesion" in positives; deterministic per index and seed.

    Lesion intensity shifts T2W down and ADC down / HBV up, so the task is learnable. PSA is
    correlated with the label and missing for every fifth case; age is missing for every
    seventh. Keys are fake (``synthetic_<i>``) and never in any PI-CAI fold.
    """

    def __init__(
        self, spec: SyntheticSpec, transform: Callable[[Item], Item] | None = None
    ) -> None:
        self.spec = spec
        self.transform = transform

    def __len__(self) -> int:
        return self.spec.n

    def __getitem__(self, i: int) -> Item:
        s = self.spec
        rng = np.random.default_rng([s.seed, i])
        z, yy, xx = np.meshgrid(*(np.linspace(-1, 1, n) for n in s.shape_zyx), indexing="ij")
        r = rng.uniform(0.35, 0.6)
        gland = ((z / 0.8) ** 2 + (yy / r) ** 2 + (xx / r) ** 2 <= 1).astype(np.float32)
        y = i % 2
        lesion = np.zeros_like(gland)
        if y:
            c = rng.uniform(-0.15, 0.15, size=3)
            lesion = (
                ((z - c[0]) / 0.5) ** 2 + ((yy - c[1]) / 0.15) ** 2 + ((xx - c[2]) / 0.15) ** 2 <= 1
            ).astype(np.float32) * gland
        noise = rng.normal(0, 0.3, size=(3, *s.shape_zyx)).astype(np.float32)
        image = noise + np.stack(
            [gland - 1.5 * lesion, gland - 1.2 * lesion, 0.5 * gland + 2 * lesion]
        )
        age = float("nan") if i % 7 == 6 else float(rng.uniform(50, 80))
        psa = float("nan") if i % 5 == 4 else float(rng.lognormal(np.log(6 + 6 * y), 0.4))
        return _finish(
            {"image": image.astype(np.float32), "lesion": lesion[None], "gland": gland[None]},
            None,
            self.transform,
            key=f"synthetic_{i}",
            age=age,
            psa=psa,
            y=y,
            lesion_valid=True,
        )


@dataclass(frozen=True)
class DataConfig:
    """Hydra ``data`` group.

    Attributes:
        source: ``preprocessed`` (WS2 outputs) or ``synthetic``.
        preprocessed_dir / targets_dir / marksheet: paths (resolved by Hydra from
            ``$PROSTATEDX_DATA``).
        val_fold: development fold held out for out-of-fold prediction (0-3), or ``None`` to
            train on all four development folds (final refit; no validation).
        crop_zyx: optional centre sub-crop (bring-up on tiny crops); ``None`` = full crop.
        limit_train / limit_val: use only the first N records (bring-up).
        local_copy: folder on the machine's own disk; the files are copied to a new temporary
            subfolder of it before training (:func:`copy_inputs`), for data on a network Volume.
            Each run has its own copy, removed when the run ends. ``None`` = read in place.
    """

    source: str = "synthetic"
    preprocessed_dir: str | None = None
    targets_dir: str | None = None
    marksheet: str | None = None
    val_fold: int | None = 0
    batch_size: int = 2
    num_workers: int = 0
    crop_zyx: tuple[int, int, int] | None = None
    limit_train: int | None = None
    limit_val: int | None = None
    local_copy: str | None = None
    synthetic: SyntheticSpec = field(default_factory=SyntheticSpec)
    augment: AugmentConfig = field(default_factory=AugmentConfig)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DataConfig:
        """Build from a resolved Hydra dict."""
        kw = dict(d)
        syn = dict(kw.pop("synthetic", {}) or {})
        if "shape_zyx" in syn:
            syn["shape_zyx"] = tuple(syn["shape_zyx"])
        aug = dict(kw.pop("augment", {}) or {})
        for k in ("scale_range", "gamma_range"):
            if aug.get(k) is not None:
                aug[k] = tuple(aug[k])
        if kw.get("crop_zyx") is not None:
            kw["crop_zyx"] = tuple(kw["crop_zyx"])
        return cls(**kw, synthetic=SyntheticSpec(**syn), augment=AugmentConfig(**aug))


class ProstateDataModule(L.LightningDataModule):
    """Train / out-of-fold validation loaders for one development CV split."""

    def __init__(self, cfg: DataConfig, seed: int = 0) -> None:
        super().__init__()
        self.cfg = cfg
        self.seed = seed
        self.train_ds: Dataset[Item] | None = None
        self.val_ds: Dataset[Item] | None = None
        self.fingerprint = ""
        self.summary: dict[str, Any] = {}
        self.setup_seconds: float | None = None  # local copy + reading the records
        self._copy: tempfile.TemporaryDirectory[str] | None = None

    def setup(self, stage: str | None = None) -> None:
        """Build datasets (idempotent)."""
        if self.train_ds is not None:
            return
        c = self.cfg
        aug = train_transform(c.augment)
        if aug is not None:
            aug.set_random_state(seed=self.seed)  # type: ignore[attr-defined]
        if c.source == "synthetic":
            n = c.synthetic.n
            self.train_ds = SyntheticCaseDataset(c.synthetic, aug)
            self.val_ds = SyntheticCaseDataset(
                SyntheticSpec(
                    n=max(2, n // 2), shape_zyx=c.synthetic.shape_zyx, seed=c.synthetic.seed + 1
                )
            )
            self.fingerprint = hashlib.sha256(repr(c.synthetic).encode()).hexdigest()
            self.summary = {"source": "synthetic", "n_train": n}
            return
        if c.source != "preprocessed":
            raise ValueError(f"unknown data.source {c.source!r}")
        if not (c.preprocessed_dir and c.targets_dir and c.marksheet):
            raise ValueError(
                "data.preprocessed_dir, data.targets_dir and data.marksheet are required"
            )
        if c.val_fold is None:
            train_keys, val_keys = dev_study_keys(), []
        else:
            split = next(s for s in cv_splits() if s.val_fold == c.val_fold)
            train_keys, val_keys = list(split.train), list(split.val)
        pre, tgt, ms = Path(c.preprocessed_dir), Path(c.targets_dir), Path(c.marksheet)
        t0 = time.perf_counter()
        if c.local_copy:
            Path(c.local_copy).mkdir(parents=True, exist_ok=True)
            self._copy = tempfile.TemporaryDirectory(prefix="run-", dir=c.local_copy)
            pre, tgt = copy_inputs([*train_keys, *val_keys], pre, tgt, Path(self._copy.name))
        train, ex_t = build_records(train_keys, pre, tgt, ms)
        val, ex_v = build_records(val_keys, pre, tgt, ms)
        self.setup_seconds = time.perf_counter() - t0
        train = train[: c.limit_train] if c.limit_train else train
        val = val[: c.limit_val] if c.limit_val else val
        if not train:
            raise ValueError("no training records (run make preprocess and the targets step)")
        self.train_ds = CaseDataset(train, aug, c.crop_zyx)
        self.val_ds = CaseDataset(val, None, c.crop_zyx) if val else None
        self.fingerprint = dataset_fingerprint(train + val)
        self.summary = {
            "source": "preprocessed",
            "val_fold": c.val_fold,
            "n_train": len(train),
            "n_val": len(val),
            "n_train_pos": sum(r.y for r in train),
            "n_val_pos": sum(r.y for r in val),
            "n_train_lesion_targets": sum(r.lesion_path is not None for r in train),
            "excluded_train": ex_t,
            "excluded_val": ex_v,
        }
        log.info(
            "datamodule ready",
            extra=log_fields(
                **{k: v for k, v in self.summary.items() if not k.startswith("excluded")}
            ),
        )

    def train_dataloader(self) -> DataLoader:
        """Shuffled training loader (drops the last incomplete batch)."""
        assert self.train_ds is not None
        return DataLoader(
            self.train_ds,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=self.cfg.num_workers,
            drop_last=len(self.train_ds) > self.cfg.batch_size,  # type: ignore[arg-type]
            persistent_workers=self.cfg.num_workers > 0,
            pin_memory=torch.cuda.is_available(),
        )

    def val_dataloader(self) -> DataLoader | list[Any]:
        """Out-of-fold loader (empty list for a full refit)."""
        if self.val_ds is None:
            return []
        return DataLoader(
            self.val_ds,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            num_workers=self.cfg.num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    def predict_dataloader(self) -> DataLoader | list[Any]:
        """Same as validation: predictions on the held-out development fold."""
        return self.val_dataloader()
