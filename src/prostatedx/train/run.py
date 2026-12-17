"""One training run from a resolved Hydra config: fit, out-of-fold predictions, provenance.

Entry points: ``python -m prostatedx.train +experiment=<name>`` (local / inside Modal) and the
Modal launcher (``infra/modal_app.py``), which composes the same config to estimate cost.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any

import lightning as L  # noqa: N812
from hydra import compose, initialize_config_dir
from lightning.pytorch.callbacks import Callback, ModelCheckpoint
from omegaconf import DictConfig, OmegaConf

from prostatedx.data.manifests import REPO_ROOT
from prostatedx.data.splits import dev_folds
from prostatedx.train.cost import CostEstimate, estimate
from prostatedx.train.data import DataConfig, ProstateDataModule
from prostatedx.train.module import ProstateDxModule
from prostatedx.train.tracking import flatten, make_logger, run_provenance, write_json
from prostatedx.utils import provenance
from prostatedx.utils.logging import get_logger, log_fields
from prostatedx.utils.seeding import seed_everything

log = get_logger(__name__)
CONFIG_DIR = REPO_ROOT / "configs"
OOF_COLUMNS = (
    "study_key",
    "y",
    "case_logit",
    "gland_volume_ml",
    "psad_model",
    "lesion_max_prob",
    "lesion_topk_prob",
    "lesion_volume_ml",
    "psa_used",
)


def compose_config(experiment: str, overrides: list[str] | None = None) -> DictConfig:
    """Compose ``configs/train.yaml`` + ``experiment/<experiment>.yaml`` without running."""
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = compose("train", overrides=[f"+experiment={experiment}", *(overrides or [])])
    return cfg


class StepTimer(Callback):
    """Measures wall seconds per training step (excluding the first, warm-up step)."""

    def __init__(self) -> None:
        self.t0: float | None = None
        self.durations: list[float] = []

    def on_train_batch_start(
        self, trainer: L.Trainer, pl_module: L.LightningModule, batch: Any, batch_idx: int
    ) -> None:
        self.t0 = time.perf_counter()

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        if self.t0 is not None:
            self.durations.append(time.perf_counter() - self.t0)

    def summary(self) -> dict[str, Any]:
        """Median seconds per step after warm-up (None if fewer than 2 steps ran)."""
        d = sorted(self.durations[1:])
        return {
            "n_steps": len(self.durations),
            "sec_per_step_median": d[len(d) // 2] if d else None,
        }


def plan_cost(cfg: DictConfig) -> CostEstimate:
    """Dry-run cost estimate from the config and the committed split manifest (IDs only)."""
    folds = dev_folds()
    vf = cfg.data.val_fold
    n_val = len(folds[vf]) if vf is not None else 0
    n_train = sum(len(v) for v in folds.values()) - n_val
    if cfg.data.limit_train:
        n_train = min(n_train, int(cfg.data.limit_train))
    if cfg.data.limit_val:
        n_val = min(n_val, int(cfg.data.limit_val))
    return estimate(
        gpu=str(cfg.modal.gpu),
        n_train=n_train,
        n_val=n_val,
        epochs=int(cfg.trainer.max_epochs),
        batch_size=int(cfg.data.batch_size),
        sec_per_step=float(cfg.cost.sec_per_step),
        sec_per_step_measured=bool(cfg.cost.sec_per_step_measured),
        overhead_min=float(cfg.cost.overhead_min),
        val_every_n_epochs=int(cfg.trainer.check_val_every_n_epoch or 1),
    )


def _trainer_kwargs(cfg: DictConfig) -> dict[str, Any]:
    kw = OmegaConf.to_container(cfg.trainer, resolve=True)
    assert isinstance(kw, dict)
    return {str(k): v for k, v in kw.items() if v is not None}


def train(cfg: DictConfig, experiment: str) -> Path:
    """Fit one model; write checkpoints, ``oof.csv``, ``provenance.json`` and ``timing.json``.

    Returns the run directory ``<paths.runs>/train/<experiment>/<UTC stamp>_<sha7>``.
    """
    provenance.require_clean_tree(experiment)
    seed = int(cfg.seed)
    seed_everything(seed)
    container = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(container, dict)
    resolved: dict[str, Any] = {str(k): v for k, v in container.items() if k != "hydra"}

    dm = ProstateDataModule(DataConfig.from_dict(resolved["data"]), seed=seed)
    dm.setup("fit")
    module = ProstateDxModule(
        model=resolved["model"], loss=resolved["loss"], optim=resolved["optim"]
    )
    _check_shape(dm, module)

    prov = run_provenance(experiment, seed, resolved, dm.summary, dm.fingerprint)
    out = provenance.run_dir(Path(cfg.paths.runs) / "train", experiment, prov["git_sha"])
    write_json(out / "provenance.json", prov)

    logger: Any = False
    if cfg.tracking.enabled:
        uri = str(cfg.tracking.uri)
        if uri.startswith("sqlite:///"):
            Path(uri.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        logger = make_logger(uri, cfg.tracking.artifact_location, experiment, out.name, prov)
        logger.log_hyperparams(flatten({k: v for k, v in resolved.items() if k != "paths"}))

    timer = StepTimer()
    callbacks: list[Callback] = [timer]
    if not cfg.trainer.fast_dev_run:
        callbacks.append(
            ModelCheckpoint(
                dirpath=out / "checkpoints", save_last=True, save_top_k=0, every_n_epochs=1
            )
        )
    trainer = L.Trainer(
        **_trainer_kwargs(cfg), logger=logger, callbacks=callbacks, default_root_dir=str(out)
    )
    trainer.fit(module, datamodule=dm)

    rows: list[dict[str, Any]] = []
    if dm.val_ds is not None:
        batches = trainer.predict(module, datamodule=dm) or []
        rows = [r for b in batches for r in b]
        with (out / "oof.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=OOF_COLUMNS)
            w.writeheader()
            w.writerows(rows)
    write_json(out / "timing.json", timer.summary())
    if logger:
        run_id = logger.run_id
        for name in ("provenance.json", "timing.json", "oof.csv"):
            if (out / name).exists():
                logger.experiment.log_artifact(run_id, str(out / name))
        write_json(out / "mlflow.json", {"run_id": run_id, "tracking_uri": str(cfg.tracking.uri)})
    log.info(
        "training run done", extra=log_fields(out=str(out), n_oof=len(rows), **timer.summary())
    )
    return out


def _check_shape(dm: ProstateDataModule, module: ProstateDxModule) -> None:
    """Input spatial size must be divisible by the U-Net's total stride per axis."""
    assert dm.train_ds is not None
    shape = dm.train_ds[0]["image"].shape[1:]
    div = module.model_cfg.divisor_zyx
    bad = [f"{n} % {d}" for n, d in zip(shape, div, strict=True) if n % d]
    if bad:
        raise ValueError(f"input {tuple(shape)} not divisible by strides {div}: {bad}")
