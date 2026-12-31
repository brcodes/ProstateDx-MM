"""One training run from a resolved Hydra config: fit, out-of-fold predictions, provenance.

Entry points: ``python -m prostatedx.train +experiment=<name>`` (local / inside Modal) and the
Modal launcher (``infra/modal_app.py``), which composes the same config to estimate cost.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import lightning as L  # noqa: N812
import torch
from hydra import compose, initialize_config_dir
from lightning.fabric.plugins.io.torch_io import TorchCheckpointIO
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


class NonFiniteLossError(RuntimeError):
    """Training has diverged; the run is stopped instead of billed further."""


class StopOnNonFiniteLoss(Callback):
    """Stop a diverged run at the end of an epoch.

    A single overflowing batch is normal in mixed precision (the gradient scaler skips its
    update), so isolated ones are only logged. The run stops if a weight is NaN or infinite, or
    after ``max_consecutive`` batches in a row without a finite loss. Counting stays on the
    device, so it does not slow the steps down.
    """

    def __init__(self, max_consecutive: int = 20) -> None:
        self.max_consecutive = max_consecutive
        self._reset()

    def _reset(self) -> None:
        self.n_bad = self.streak = self.longest = torch.zeros((), dtype=torch.long)

    def on_train_epoch_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self._reset()

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        bad = (~torch.isfinite(outputs["loss"].detach())).long()
        self.n_bad = self.n_bad.to(bad.device) + bad
        self.streak = (self.streak.to(bad.device) + 1) * bad
        self.longest = torch.maximum(self.longest.to(bad.device), self.streak)

    def on_train_epoch_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        epoch = trainer.current_epoch
        n_bad, longest = int(self.n_bad), int(self.longest)
        if not all(bool(torch.isfinite(p).all()) for p in pl_module.parameters()):
            raise NonFiniteLossError(f"non-finite weights after epoch {epoch}")
        if longest >= self.max_consecutive:
            raise NonFiniteLossError(f"{longest} batches in a row without a finite loss, {epoch=}")
        if n_bad:
            log.warning("non-finite loss", extra=log_fields(epoch=epoch, n_batches=n_bad))


class ReplaceCheckpointIO(TorchCheckpointIO):
    """Write next to the target, then rename onto it.

    Lightning's own save moves a file from ``/tmp``; onto a Modal Volume that is a plain copy, so
    an interruption could leave ``last.ckpt``, the only restart point, truncated.
    """

    def save_checkpoint(
        self, checkpoint: dict[str, Any], path: Any, storage_options: Any | None = None
    ) -> None:
        """Save to ``<path>.tmp`` and rename."""
        tmp = Path(f"{path}.tmp")
        super().save_checkpoint(checkpoint, tmp, storage_options)
        tmp.replace(path)


class StepTimer(Callback):
    """Measures wall seconds per training step (excluding the first, warm-up step).

    ``sec_per_step_median`` times the step alone. ``sec_per_step_wall`` is the mean time from the
    end of one step to the end of the next within an epoch, so it includes waiting for data and
    is the number to use in cost estimates.
    """

    def __init__(self) -> None:
        self.t0: float | None = None
        self.durations: list[float] = []
        self.t_end: float | None = None
        self.intervals: list[float] = []

    def on_train_epoch_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self.t_end = None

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
            now = time.perf_counter()
            self.durations.append(now - self.t0)
            if self.t_end is not None:
                self.intervals.append(now - self.t_end)
            self.t_end = now

    def summary(self) -> dict[str, Any]:
        """Seconds per step after warm-up (None if fewer than 2 steps ran) and peak GPU memory."""
        d = sorted(self.durations[1:])
        cuda = torch.cuda.is_available()
        return {
            "n_steps": len(self.durations),
            "sec_per_step_median": d[len(d) // 2] if d else None,
            "sec_per_step_wall": sum(self.intervals) / len(self.intervals)
            if self.intervals
            else None,
            "device": torch.cuda.get_device_name() if cuda else "cpu",
            "peak_gpu_memory_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else None,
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
    on = cfg.cost.measured_on
    same_job = str(cfg.modal.gpu) == on.gpu and int(cfg.data.batch_size) == on.batch_size
    return estimate(
        gpu=str(cfg.modal.gpu),
        n_train=n_train,
        n_val=n_val,
        epochs=int(cfg.trainer.max_epochs),
        batch_size=int(cfg.data.batch_size),
        sec_per_step=float(cfg.cost.sec_per_step),
        sec_per_step_measured=bool(cfg.cost.sec_per_step_measured) and same_job,
        overhead_min=float(cfg.cost.overhead_min),
        val_every_n_epochs=int(cfg.trainer.check_val_every_n_epoch or 1),
    )


def _trainer_kwargs(cfg: DictConfig) -> dict[str, Any]:
    kw = OmegaConf.to_container(cfg.trainer, resolve=True)
    assert isinstance(kw, dict)
    return {str(k): v for k, v in kw.items() if v is not None}


def train(cfg: DictConfig, experiment: str) -> Path:
    """Fit one model; write checkpoints, ``oof.csv``, ``provenance.json`` and ``timing.json``.

    Returns the run directory ``<paths.runs>/train/<experiment>/<UTC stamp>_<sha7>`` (or
    ``.../<run_name>``). If ``run_name`` is set and that directory holds ``last.ckpt`` (a Modal
    job restarted after preemption), training continues from it; ``provenance.json`` then lists
    the restart under ``resumed``. A resumed run is not bit-identical to an uninterrupted one
    (shuffling and augmentation streams restart).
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
    out = provenance.run_dir(
        Path(cfg.paths.runs) / "train", experiment, prov["git_sha"], cfg.run_name
    )
    last = out / "checkpoints" / "last.ckpt"
    resume = last if last.exists() else None
    prov = _continue_provenance(out, prov, resume)
    write_json(out / "provenance.json", prov)

    logger: Any = False
    if cfg.tracking.enabled:
        uri = str(cfg.tracking.uri)
        if uri.startswith("sqlite:///"):
            Path(uri.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        mlflow_json = out / "mlflow.json"
        old_id = json.loads(mlflow_json.read_text())["run_id"] if mlflow_json.exists() else None
        logger = make_logger(
            uri, cfg.tracking.artifact_location, experiment, out.name, prov, run_id=old_id
        )
        write_json(mlflow_json, {"run_id": logger.run_id, "tracking_uri": uri})
        logger.log_hyperparams(flatten({k: v for k, v in resolved.items() if k != "paths"}))

    timer = StepTimer()
    callbacks: list[Callback] = [timer, StopOnNonFiniteLoss()]
    if not cfg.trainer.fast_dev_run:
        callbacks.append(
            # Keep one file, last.ckpt, overwritten every N epochs for restarts. (save_last=True
            # with save_top_k=0 writes only when training ends in Lightning 2.6, so a preempted
            # job would have nothing to continue from.)
            ModelCheckpoint(
                dirpath=last.parent,
                filename=last.stem,
                monitor=None,
                save_top_k=1,
                every_n_epochs=int(cfg.checkpoint.every_n_epochs),
                save_on_train_epoch_end=True,
                enable_version_counter=False,
            )
        )
    trainer = L.Trainer(
        **_trainer_kwargs(cfg),
        logger=logger,
        callbacks=callbacks,
        default_root_dir=str(out),
        plugins=[ReplaceCheckpointIO()],
    )
    trainer.fit(module, datamodule=dm, ckpt_path=str(resume) if resume else None)
    if not cfg.trainer.fast_dev_run:
        trainer.save_checkpoint(last)  # the fold model: always the final epoch (ADR-0010)
    # Before the predictions, which can be interrupted too. A restart that had no epochs left to
    # train keeps the earlier measurement; otherwise the numbers are those since the restart.
    if timer.durations or not (out / "timing.json").exists():
        write_json(out / "timing.json", {**timer.summary(), "data_setup_seconds": dm.setup_seconds})

    rows: list[dict[str, Any]] = []
    if dm.val_ds is not None:
        batches = trainer.predict(module, datamodule=dm) or []
        rows = [r for b in batches for r in b]
        with (out / "oof.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=OOF_COLUMNS)
            w.writeheader()
            w.writerows(rows)
    if logger:
        run_id = logger.run_id
        for name in ("provenance.json", "timing.json", "oof.csv"):
            if (out / name).exists():
                logger.experiment.log_artifact(run_id, str(out / name))
    log.info(
        "training run done",
        extra=log_fields(
            out=str(out),
            n_oof=len(rows),
            data_setup_seconds=dm.setup_seconds,
            **timer.summary(),
        ),
    )
    return out


def _continue_provenance(out: Path, prov: dict[str, Any], resume: Path | None) -> dict[str, Any]:
    """``prov`` with ``run_name`` and ``resumed`` (one entry per restart, ``[]`` for a fresh run).

    A restarted run keeps its first ``created_utc``. Refuses to continue a run directory made from
    other code, data or configuration.
    """
    prov = {**prov, "run_name": out.name, "resumed": []}
    path = out / "provenance.json"
    if not path.exists():
        return prov
    old = json.loads(path.read_text())
    now = json.loads(json.dumps(prov, default=str))
    changed = [k for k in ("git_sha", "seed", "dataset_fingerprint", "config") if old[k] != now[k]]
    if changed:
        raise ValueError(f"run directory {out} belongs to another run: {changed} differ")
    entry = {"at_utc": prov["created_utc"], "from_checkpoint": resume is not None}
    prov["resumed"] = [*old["resumed"], entry]
    prov["created_utc"] = old["created_utc"]
    return prov


def _check_shape(dm: ProstateDataModule, module: ProstateDxModule) -> None:
    """Input spatial size must be divisible by the U-Net's total stride per axis."""
    assert dm.train_ds is not None
    shape = dm.train_ds[0]["image"].shape[1:]
    div = module.model_cfg.divisor_zyx
    bad = [f"{n} % {d}" for n, d in zip(shape, div, strict=True) if n % d]
    if bad:
        raise ValueError(f"input {tuple(shape)} not divisible by strides {div}: {bad}")
