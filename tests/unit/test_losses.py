"""Multi-task loss: masking of unusable lesion targets, deep supervision, gradients."""

from __future__ import annotations

import torch

from prostatedx.models.prostatedx_mm import ModelConfig, ProstateDxMM
from prostatedx.train.losses import LossConfig, MultiTaskLoss

TINY = ModelConfig(filters=(4, 8, 8, 8, 8, 8), clinical_hidden=8, img_embed=8, fusion_hidden=8)


def _batch() -> dict[str, torch.Tensor]:
    torch.manual_seed(1)
    gland = torch.zeros(2, 1, 8, 64, 64)
    gland[:, :, 2:6, 16:48, 16:48] = 1
    lesion = torch.zeros_like(gland)
    lesion[1, :, 3:5, 24:32, 24:32] = 1
    return {
        "image": torch.randn(2, 3, 8, 64, 64),
        "gland": gland,
        "lesion": lesion,
        "y": torch.tensor([0.0, 1.0]),
        "age": torch.tensor([60.0, 70.0]),
        "psa": torch.tensor([5.0, float("nan")]),
    }


def test_loss_parts_finite_and_backward() -> None:
    b = _batch()
    net = ProstateDxMM(TINY).train()
    out = net(b["image"], b["age"], b["psa"])
    losses = MultiTaskLoss()(out, b["lesion"], b["gland"], torch.ones(2), b["y"])
    assert set(losses) == {"loss", "lesion", "gland", "case"}
    assert all(torch.isfinite(v) for v in losses.values())
    losses["loss"].backward()
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_invalid_lesion_targets_contribute_nothing() -> None:
    b = _batch()
    net = ProstateDxMM(TINY).train()
    out = net(b["image"], b["age"], b["psa"])
    losses = MultiTaskLoss()(out, b["lesion"], b["gland"], torch.zeros(2), b["y"])
    assert losses["lesion"].item() == 0.0
    # garbage in the masked lesion target must not change the loss
    junk = torch.ones_like(b["lesion"])
    again = MultiTaskLoss()(out, junk, b["gland"], torch.zeros(2), b["y"])
    assert again["loss"].item() == losses["loss"].item()


def test_weights_scale_the_total() -> None:
    b = _batch()
    net = ProstateDxMM(TINY).eval()
    with torch.no_grad():
        out = net(b["image"], b["age"], b["psa"])
    cfg = LossConfig(lesion_weight=0.0, gland_weight=0.0, case_weight=1.0)
    losses = MultiTaskLoss(cfg)(out, b["lesion"], b["gland"], torch.ones(2), b["y"])
    torch.testing.assert_close(losses["loss"], losses["case"])
