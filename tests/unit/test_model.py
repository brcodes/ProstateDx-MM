"""ProstateDx-MM network: DynUNet parity, heads, in-graph PSAD, image-only variant."""

from __future__ import annotations

import math

import pytest
import torch

from prostatedx.models.prostatedx_mm import (
    CLINICAL_FEATURES,
    GLAND_CH,
    VOLUME_FLOOR_ML,
    ModelConfig,
    ProstateDxMM,
    clinical_vector,
    lesion_summary,
    unet_forward,
)

TINY = ModelConfig(filters=(4, 8, 8, 8, 8, 8), clinical_hidden=8, img_embed=8, fusion_hidden=8)
SHAPE = (2, 3, 8, 64, 64)  # (B, C, Z, Y, X); 2x the TINY divisor (4, 32, 32), bottleneck 2x2x2


def _net(cfg: ModelConfig = TINY) -> ProstateDxMM:
    torch.manual_seed(0)
    return ProstateDxMM(cfg)


def test_divisor_matches_default_plan() -> None:
    assert ModelConfig().divisor_zyx == (4, 32, 32)
    assert TINY.divisor_zyx == (4, 32, 32)
    assert math.isclose(ModelConfig().voxel_volume_ml, 0.00075)


def test_unet_forward_equals_dynunet_forward_in_eval() -> None:
    net = _net().eval()
    x = torch.randn(SHAPE)
    with torch.no_grad():
        ref = net.unet(x)
        out, bott, deep = unet_forward(net.unet, x)
    assert torch.equal(ref, out)
    assert bott.shape[:2] == (2, TINY.filters[-1])
    assert len(deep) == TINY.deep_supr_num


def test_forward_shapes_and_deep_supervision_only_in_training() -> None:
    net = _net().train()
    o = net(torch.randn(SHAPE), torch.tensor([60.0, 70.0]), torch.tensor([5.0, 10.0]))
    assert o.seg_logits.shape == (2, 2, 8, 64, 64)
    assert [d.shape[-1] for d in o.deep_logits] == [32, 16]  # finest first
    assert o.case_logit.shape == (2,) and o.lesion_summary.shape == (2, 3)
    assert o.clinical_features.shape == (2, len(CLINICAL_FEATURES))
    net.eval()
    with torch.no_grad():
        assert net(torch.randn(SHAPE), torch.ones(2), torch.ones(2)).deep_logits == []


def test_gland_volume_is_soft_voxel_sum_and_psad_is_psa_over_volume() -> None:
    net = _net().eval()
    with torch.no_grad():
        o = net(torch.randn(SHAPE), torch.tensor([60.0, 60.0]), torch.tensor([6.0, 9.0]))
        expect = torch.sigmoid(o.seg_logits[:, GLAND_CH]).flatten(1).sum(1) * TINY.voxel_volume_ml
    torch.testing.assert_close(o.gland_volume_ml, expect)
    vol = o.gland_volume_ml.clamp(min=VOLUME_FLOOR_ML)
    torch.testing.assert_close(o.psad, torch.tensor([6.0, 9.0]) / vol)


def test_clinical_vector_missing_values_and_flags() -> None:
    age = torch.tensor([65.0, float("nan")])
    psa = torch.tensor([8.0, float("nan")])
    vol = torch.tensor([50.0, 40.0])
    f, psad = clinical_vector(age, psa, vol)
    assert torch.isfinite(f).all()
    assert psad[0].item() == pytest.approx(8.0 / 50.0)
    assert torch.isnan(psad[1])
    # age 65, PSA 8, volume 50 sit at the scaling centres -> 0
    assert f[0, :2].abs().max() < 1e-6 and f[0, 3].abs() < 1e-6
    assert f[0, 4:].tolist() == [0.0, 0.0] and f[1, 4:].tolist() == [1.0, 1.0]
    assert f[1, :3].tolist() == [0.0, 0.0, 0.0]


def test_psad_volume_floor_guards_empty_gland() -> None:
    _, psad = clinical_vector(torch.tensor([60.0]), torch.tensor([5.0]), torch.tensor([0.0]))
    assert psad.item() == pytest.approx(5.0 / VOLUME_FLOOR_ML)


def test_detached_volume_keeps_case_gradients_out_of_psad() -> None:
    net = _net().train()
    o = net(torch.randn(SHAPE), torch.tensor([60.0, 70.0]), torch.tensor([5.0, 10.0]))
    assert o.gland_volume_ml.requires_grad
    assert not o.clinical_features.requires_grad
    cfg = ModelConfig(**{**TINY.__dict__, "detach_volume": False})
    o2 = _net(cfg).train()(torch.randn(SHAPE), torch.ones(2) * 60, torch.ones(2) * 5)
    assert o2.clinical_features.requires_grad


@pytest.mark.parametrize("clinical", [True, False])
@pytest.mark.parametrize("detach", [True, False])
def test_detached_image_features_keep_case_loss_out_of_the_unet(
    clinical: bool, detach: bool
) -> None:
    cfg = ModelConfig(**{**TINY.__dict__, "clinical": clinical, "detach_image_features": detach})
    net = _net(cfg).train()
    out = net(torch.randn(SHAPE), torch.tensor([60.0, 70.0]), torch.tensor([5.0, 10.0]))
    out.case_logit.sum().backward()
    unet_grads = [p.grad for p in net.unet.parameters() if p.grad is not None]
    reached = any(bool(g.abs().sum() > 0) for g in unet_grads)
    assert reached is not detach
    assert all(p.grad is not None for p in net.img_proj.parameters())


def test_image_only_model_ignores_clinical_inputs() -> None:
    cfg = ModelConfig(**{**TINY.__dict__, "clinical": False})
    net = _net(cfg).eval()
    assert net.clinical_mlp is None
    x = torch.randn(SHAPE)
    with torch.no_grad():
        a = net(x, torch.tensor([50.0, 60.0]), torch.tensor([1.0, 2.0])).case_logit
        b = net(x, torch.tensor([float("nan")] * 2), torch.tensor([90.0, 0.5])).case_logit
    torch.testing.assert_close(a, b)


def test_multimodal_case_logit_depends_on_psa() -> None:
    net = _net().eval()
    x = torch.randn(SHAPE)
    with torch.no_grad():
        a = net(x, torch.ones(2) * 60, torch.tensor([1.0, 1.0])).case_logit
        b = net(x, torch.ones(2) * 60, torch.tensor([40.0, 40.0])).case_logit
    assert not torch.allclose(a, b)


def test_lesion_summary_known_map() -> None:
    p = torch.zeros(1, 1, 2, 10, 10)
    p[0, 0, 0, :2, :2] = 0.9  # 4 voxels
    p[0, 0, 1, 0, 0] = 0.4
    s = lesion_summary(p, top_k_fraction=0.02, voxel_volume_ml=0.5)  # k = 4
    assert s[0, 0].item() == pytest.approx(0.9)
    assert s[0, 1].item() == pytest.approx(0.9)
    assert s[0, 2].item() == pytest.approx(4 * 0.9 * 0.5)


def test_from_dict_converts_lists() -> None:
    cfg = ModelConfig.from_dict(
        {
            "filters": [4, 8, 8, 8, 8, 8],
            "spacing_zyx": [3, 0.5, 0.5],
            "kernels": [[1, 3, 3]] * 6,
            "strides": [[1, 1, 1]] * 6,
        }
    )
    assert cfg.filters == (4, 8, 8, 8, 8, 8) and cfg.kernels[0] == (1, 3, 3)
