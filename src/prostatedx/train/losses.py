"""Multi-task loss: lesion (Dice + focal), gland (Dice + BCE), case (BCE), with deep supervision.

Targets are binary voxel masks ``(B, 1, Z, Y, X)`` on the input grid. A sample whose lesion
target is unusable (positive case without a human lesion annotation) has
``lesion_valid = 0`` and contributes nothing to the lesion loss; it still trains the gland
and case heads. Dice is computed over the whole batch (``batch=True``) so the many empty
lesion masks of negative cases do not make the per-sample Dice undefined.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812
from monai.losses import DiceCELoss, DiceFocalLoss
from torch import Tensor, nn

from prostatedx.models.prostatedx_mm import GLAND_CH, LESION_CH, ModelOutput


@dataclass(frozen=True)
class LossConfig:
    """Loss weights and focal settings (Hydra ``loss`` group).

    ``focal_gamma`` 1.0 and ``focal_alpha`` 0.75 follow the PI-CAI U-Net baseline's focal loss
    (gamma 1, alpha = positive-class weight). ``deep_supervision_decay`` halves the weight of
    each coarser decoder level (nnU-Net).
    """

    lesion_weight: float = 1.0
    gland_weight: float = 0.5
    case_weight: float = 1.0
    focal_gamma: float = 1.0
    focal_alpha: float = 0.75
    case_pos_weight: float | None = None
    deep_supervision_decay: float = 0.5


def _down(target: Tensor, size: torch.Size) -> Tensor:
    """Nearest-neighbour target for a coarser deep-supervision output."""
    if target.shape[2:] == size:
        return target
    return F.interpolate(target, size=size, mode="nearest")


class MultiTaskLoss(nn.Module):
    """Weighted sum of lesion, gland and case losses; returns the total and its parts."""

    def __init__(self, cfg: LossConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or LossConfig()
        self.lesion = DiceFocalLoss(
            sigmoid=True,
            batch=True,
            gamma=self.cfg.focal_gamma,
            alpha=self.cfg.focal_alpha,
        )
        self.gland = DiceCELoss(sigmoid=True, batch=True)

    def _seg_terms(
        self, logits: Tensor, lesion: Tensor, gland: Tensor, lesion_valid: Tensor
    ) -> tuple[Tensor, Tensor]:
        les_logit = logits[:, LESION_CH : LESION_CH + 1]
        gl_logit = logits[:, GLAND_CH : GLAND_CH + 1]
        size = logits.shape[2:]
        lesion_t = _down(lesion, size)
        gland_t = _down(gland, size)
        valid = lesion_valid > 0.5
        if bool(valid.any()):
            l_les = self.lesion(les_logit[valid], lesion_t[valid])
        else:
            l_les = les_logit.sum() * 0.0
        l_gl = self.gland(gl_logit, gland_t)
        return l_les, l_gl

    def forward(
        self,
        out: ModelOutput,
        lesion: Tensor,
        gland: Tensor,
        lesion_valid: Tensor,
        y: Tensor,
    ) -> dict[str, Tensor]:
        """Return ``{"loss", "lesion", "gland", "case"}`` (scalars)."""
        c = self.cfg
        levels = [out.seg_logits, *out.deep_logits]
        weights = [c.deep_supervision_decay**i for i in range(len(levels))]
        norm = sum(weights)
        l_les = out.seg_logits.new_zeros(())
        l_gl = out.seg_logits.new_zeros(())
        for w, logits in zip(weights, levels, strict=True):
            a, b = self._seg_terms(logits, lesion, gland, lesion_valid)
            l_les = l_les + (w / norm) * a
            l_gl = l_gl + (w / norm) * b
        pos_weight = (
            None if c.case_pos_weight is None else out.case_logit.new_tensor(c.case_pos_weight)
        )
        l_case = F.binary_cross_entropy_with_logits(out.case_logit, y, pos_weight=pos_weight)
        total = c.lesion_weight * l_les + c.gland_weight * l_gl + c.case_weight * l_case
        return {"loss": total, "lesion": l_les, "gland": l_gl, "case": l_case}
