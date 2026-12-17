"""Lightning module for ProstateDx-MM (training, out-of-fold validation, prediction).

Checkpoint policy (ADR-0010): the validation fold is the out-of-fold set whose predictions feed
model selection and Platt calibration, so it is **not** used to pick an epoch. Training runs for
a fixed number of epochs and the last checkpoint is the fold's model; validation metrics are
logged for monitoring only.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import lightning as L  # noqa: N812
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import Tensor

from prostatedx.models.prostatedx_mm import GLAND_CH, LESION_CH, ModelConfig, ProstateDxMM
from prostatedx.train.losses import LossConfig, MultiTaskLoss

Batch = dict[str, Any]


@dataclass(frozen=True)
class OptimConfig:
    """Optimizer and schedule (Hydra ``optim`` group).

    Defaults follow the PI-CAI U-Net baseline: Adam (AMSGrad), lr 1e-3, polynomial decay with
    exponent 0.95 over ``max_epochs``. ``modality_dropout`` is the per-sample probability of
    hiding PSA (and so PSAD) during training (PROJECT_PLAN §2.4, p ~ 0.3).
    """

    lr: float = 1e-3
    weight_decay: float = 0.0
    amsgrad: bool = True
    poly_exponent: float = 0.95
    max_epochs: int = 100
    modality_dropout: float = 0.3


def dice(pred: Tensor, target: Tensor, eps: float = 1e-6) -> Tensor:
    """Batch-pooled Dice of binary tensors (1.0 if both are empty)."""
    inter = (pred * target).sum()
    denom = pred.sum() + target.sum()
    return (2 * inter + eps) / (denom + eps)


def hide_psa(psa: Tensor, p: float, generator: torch.Generator | None = None) -> Tensor:
    """Modality dropout: set PSA to NaN (missing) per sample with probability ``p``."""
    if p <= 0:
        return psa
    u = torch.rand(psa.shape, generator=generator, device="cpu").to(psa.device)
    return torch.where(u < p, torch.full_like(psa, float("nan")), psa)


class ProstateDxModule(L.LightningModule):
    """Wraps :class:`ProstateDxMM` with the multi-task loss and out-of-fold bookkeeping."""

    def __init__(
        self,
        model: dict[str, Any] | None = None,
        loss: dict[str, Any] | None = None,
        optim: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.model_cfg = ModelConfig.from_dict(model or {})
        self.loss_cfg = LossConfig(**(loss or {}))
        self.optim_cfg = OptimConfig(**(optim or {}))
        self.net = ProstateDxMM(self.model_cfg)
        self.criterion = MultiTaskLoss(self.loss_cfg)
        self._val: list[dict[str, Any]] = []

    def forward(self, image: Tensor, age: Tensor, psa: Tensor) -> Any:
        """Model forward (see :class:`ProstateDxMM`)."""
        return self.net(image, age, psa)

    def _step(self, batch: Batch, psa: Tensor) -> tuple[Any, dict[str, Tensor]]:
        out = self.net(batch["image"], batch["age"], psa)
        losses = self.criterion(
            out, batch["lesion"], batch["gland"], batch["lesion_valid"], batch["y"]
        )
        return out, losses

    def training_step(self, batch: Batch, batch_idx: int) -> Tensor:
        """One optimization step with modality dropout on PSA."""
        p = self.optim_cfg.modality_dropout if self.model_cfg.clinical else 0.0
        _, losses = self._step(batch, hide_psa(batch["psa"], p))
        bs = batch["image"].shape[0]
        self.log_dict(
            {f"train/{k}": v for k, v in losses.items()},
            batch_size=bs,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )
        return losses["loss"]

    def validation_step(self, batch: Batch, batch_idx: int) -> None:
        """Loss + per-case outputs on the held-out fold (no modality dropout)."""
        out, losses = self._step(batch, batch["psa"])
        bs = batch["image"].shape[0]
        self.log_dict(
            {f"val/{k}": v for k, v in losses.items()}, batch_size=bs, on_step=False, on_epoch=True
        )
        probs = torch.sigmoid(out.seg_logits)
        les = (probs[:, LESION_CH : LESION_CH + 1] > 0.5).float()
        ok = batch["lesion_valid"] > 0.5
        gl = (probs[:, GLAND_CH : GLAND_CH + 1] > 0.5).float()
        ref_vol = batch["gland"].flatten(1).sum(1) * self.model_cfg.voxel_volume_ml
        self._val.append(
            {
                "logit": out.case_logit.detach().float().cpu(),
                "y": batch["y"].detach().cpu(),
                "vol_pred": out.gland_volume_ml.detach().float().cpu(),
                "vol_ref": ref_vol.detach().float().cpu(),
                # lesion Dice only over samples with a usable lesion target
                "les_inter": float((les * batch["lesion"])[ok].sum()),
                "les_sum": float(les[ok].sum() + batch["lesion"][ok].sum()),
                "les_n": int(ok.sum()),
                "gl_dice": float(dice(gl, batch["gland"])),
            }
        )

    def on_validation_epoch_end(self) -> None:
        """Monitoring metrics: case AUROC, lesion/gland Dice, gland-volume error (mL)."""
        if not self._val:
            return
        logit = torch.cat([v["logit"] for v in self._val]).numpy()
        y = torch.cat([v["y"] for v in self._val]).numpy()
        vp = torch.cat([v["vol_pred"] for v in self._val]).numpy()
        vr = torch.cat([v["vol_ref"] for v in self._val]).numpy()
        les_sum = sum(v["les_sum"] for v in self._val)
        metrics = {
            "val/gland_dice": float(np.mean([v["gl_dice"] for v in self._val])),
            "val/gland_volume_mae_ml": float(np.mean(np.abs(vp - vr))),
        }
        if sum(v["les_n"] for v in self._val) > 0:  # omitted when no usable lesion target
            metrics["val/lesion_dice"] = (
                2 * sum(v["les_inter"] for v in self._val) / les_sum if les_sum > 0 else 1.0
            )
        if 0 < y.sum() < len(y):
            metrics["val/case_auroc"] = float(roc_auc_score(y, logit))
        self.log_dict(metrics)
        self._val.clear()

    def predict_step(self, batch: Batch, batch_idx: int) -> list[dict[str, Any]]:
        """Per-case out-of-fold outputs (uncalibrated logit, volume, PSAD, lesion summary)."""
        out = self.net(batch["image"], batch["age"], batch["psa"])
        rows = []
        for i, key in enumerate(batch["key"]):
            s = out.lesion_summary[i].float().cpu().numpy()
            rows.append(
                {
                    "study_key": key,
                    "y": int(batch["y"][i]),
                    "case_logit": float(out.case_logit[i]),
                    "gland_volume_ml": float(out.gland_volume_ml[i]),
                    "psad_model": float(out.psad[i]),
                    "lesion_max_prob": float(s[0]),
                    "lesion_topk_prob": float(s[1]),
                    "lesion_volume_ml": float(s[2]),
                    "psa_used": self.model_cfg.clinical and not bool(torch.isnan(batch["psa"][i])),
                }
            )
        return rows

    def configure_optimizers(self) -> Any:
        """Adam(AMSGrad) + per-epoch polynomial decay."""
        c = self.optim_cfg
        opt = torch.optim.Adam(
            self.parameters(), lr=c.lr, weight_decay=c.weight_decay, amsgrad=c.amsgrad
        )
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda e: max(0.0, 1 - e / max(1, c.max_epochs)) ** c.poly_exponent
        )
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "epoch"}}

    def config_dict(self) -> dict[str, Any]:
        """Resolved model/loss/optim configs (for provenance)."""
        return {
            "model": asdict(self.model_cfg),
            "loss": asdict(self.loss_cfg),
            "optim": asdict(self.optim_cfg),
        }
