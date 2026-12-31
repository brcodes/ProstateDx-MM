"""ProstateDx-MM: one 3D U-Net with a lesion head, a gland head and a fusion case head.

PROJECT_PLAN §2.4, ADR-0003, ADR-0010.

Tensor layout: ``image`` is ``(B, 3, Z, Y, X)`` (channels T2W, ADC, HBV; NumPy/torch axis order
z, y, x) on the preprocessing grid, physical spacing ``spacing_zyx`` mm (default 3.0 x 0.5 x
0.5). Clinical inputs are raw values with ``NaN`` for missing: ``age`` in years and ``psa`` in
ng/mL, each shaped ``(B,)``. All clinical transforms (log, scaling, missing flags, PSAD) happen
in the graph, so training and serving share them (hard rule 8).

Heads:

* **A, lesion:** channel 0 of the U-Net output, a csPCa voxel logit.
* **B, gland:** channel 1 of the U-Net output, a whole-gland voxel logit. Its soft volume
  ``sum(sigmoid) * voxel volume`` (mL) is the model's gland volume, and
  ``PSAD = PSA / volume`` (ng/mL^2) is a fixed, parameter-free division, so both are
  inspectable numbers.
* **C, case:** pooled bottleneck features + a lesion-map summary (``z_img``) are concatenated
  with a small clinical MLP's embedding (``z_clin``) and mapped to one case logit. Calibration
  (Platt) is applied after training on out-of-fold logits (:mod:`prostatedx.train.calibration`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
from monai.networks.nets import DynUNet
from monai.networks.nets.dynunet import DynUNetSkipLayer
from torch import Tensor, nn

#: Output channels of the shared decoder.
LESION_CH = 0
GLAND_CH = 1

#: Fixed scaling constants for the clinical features. They are round, literature-scale numbers
#: chosen so that features are O(1); they are NOT fitted on PI-CAI data (no fold leakage).
#: Units: age years; PSA ng/mL; volume mL; PSAD ng/mL^2.
CLINICAL_SCALING: dict[str, tuple[float, float]] = {
    "age": (65.0, 8.0),  # (centre, scale): (age - 65) / 8
    "log_psa": (math.log(8.0), 1.0),  # (ln PSA - ln 8) / 1
    "log_psad": (math.log(0.15), 1.0),  # 0.15 = common PSAD biopsy threshold
    "log_volume": (math.log(50.0), 0.5),
}
#: Names of the clinical feature vector, in order (``ClinicalEncoder`` input).
CLINICAL_FEATURES: tuple[str, ...] = (
    "age",
    "log_psa",
    "log_psad",
    "log_volume",
    "age_missing",
    "psa_missing",
)
PSA_FLOOR = 0.01  # ng/mL; PSA <= 0 is treated as the floor before log
VOLUME_FLOOR_ML = 1.0  # mL; guards PSAD against an empty gland prediction


@dataclass(frozen=True)
class ModelConfig:
    """Architecture settings (Hydra ``model`` group).

    Attributes:
        in_channels: input sequences (T2W, ADC, HBV).
        kernels / strides: per-level DynUNet settings in (z, y, x). The default is an
            nnU-Net-style plan for 3.0 x 0.5 x 0.5 mm voxels: in-plane-only downsampling until
            the voxels are roughly isotropic, then 3D.
        filters: channels per level (nnU-Net caps at 320).
        deep_supervision / deep_supr_num: nnU-Net deep supervision on the decoder.
        spacing_zyx: voxel spacing in mm; sets the gland-volume scale.
        clinical: False builds the image-only comparator (no clinical branch).
        clinical_hidden / fusion_hidden / img_embed: widths of the small MLPs.
        top_k_fraction: share of voxels averaged for the lesion-map "top-k mean" summary.
        detach_volume: stop case-loss gradients from reaching the gland head through PSAD, so
            volume stays a measurement supervised only by gland masks (ADR-0010).
        detach_lesion_summary: same for the lesion-map summary and the lesion head.
        detach_image_features: same for the pooled bottleneck features and the encoder. The case
            head then reads features trained by the segmentation losses only (ADR-0010
            amendment 2, proposed).
        dropout: dropout in the fusion MLP.
    """

    in_channels: int = 3
    kernels: tuple[tuple[int, int, int], ...] = (
        (1, 3, 3),
        (1, 3, 3),
        (3, 3, 3),
        (3, 3, 3),
        (3, 3, 3),
        (3, 3, 3),
    )
    strides: tuple[tuple[int, int, int], ...] = (
        (1, 1, 1),
        (1, 2, 2),
        (1, 2, 2),
        (2, 2, 2),
        (2, 2, 2),
        (1, 2, 2),
    )
    filters: tuple[int, ...] = (32, 64, 128, 256, 320, 320)
    deep_supervision: bool = True
    deep_supr_num: int = 2
    spacing_zyx: tuple[float, float, float] = (3.0, 0.5, 0.5)
    clinical: bool = True
    clinical_hidden: int = 32
    img_embed: int = 64
    fusion_hidden: int = 64
    top_k_fraction: float = 0.001
    detach_volume: bool = True
    detach_lesion_summary: bool = True
    detach_image_features: bool = False
    dropout: float = 0.2

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ModelConfig:
        """Build from a (Hydra/OmegaConf-resolved) dict, converting lists to tuples."""
        kw = dict(d)
        for k in ("kernels", "strides"):
            if k in kw:
                kw[k] = tuple(tuple(int(v) for v in row) for row in kw[k])
        if "filters" in kw:
            kw["filters"] = tuple(int(v) for v in kw["filters"])
        if "spacing_zyx" in kw:
            kw["spacing_zyx"] = tuple(float(v) for v in kw["spacing_zyx"])
        return cls(**kw)

    @property
    def voxel_volume_ml(self) -> float:
        """Volume of one voxel in mL (mm^3 / 1000)."""
        z, y, x = self.spacing_zyx
        return z * y * x / 1000.0

    @property
    def divisor_zyx(self) -> tuple[int, int, int]:
        """Input sizes must be multiples of this (product of strides per axis)."""
        out = [1, 1, 1]
        for s in self.strides:
            for i in range(3):
                out[i] *= s[i]
        return (out[0], out[1], out[2])


@dataclass
class ModelOutput:
    """Everything the model returns. Shapes use B = batch, Z/Y/X = input grid.

    Attributes:
        seg_logits: ``(B, 2, Z, Y, X)``; channel 0 lesion, 1 gland.
        deep_logits: deep-supervision logits, each ``(B, 2, Z', Y', X')`` at its own (coarser)
            resolution; empty in eval mode or without deep supervision.
        gland_volume_ml: ``(B,)`` soft gland volume, mL.
        psad: ``(B,)`` model PSAD, ng/mL^2 (NaN where PSA is missing).
        lesion_summary: ``(B, 3)`` [max prob, top-k mean prob, soft suspicious volume mL].
        case_logit: ``(B,)`` uncalibrated case logit.
        clinical_features: ``(B, 6)`` the clinical vector (``CLINICAL_FEATURES``); zeros and
            no clinical branch in the image-only model.
    """

    seg_logits: Tensor
    deep_logits: list[Tensor]
    gland_volume_ml: Tensor
    psad: Tensor
    lesion_summary: Tensor
    case_logit: Tensor
    clinical_features: Tensor
    extras: dict[str, Tensor] = field(default_factory=dict)


def unet_forward(unet: DynUNet, x: Tensor) -> tuple[Tensor, Tensor, list[Tensor]]:
    """Run a MONAI DynUNet and also return its bottleneck features and deep-supervision maps.

    Walks the same modules as ``DynUNet.forward`` (``skip_layers`` chain -> ``bottleneck`` ->
    ``upsample`` -> ``output_block``); a unit test asserts identical output to
    ``DynUNet.forward`` in eval mode, so a MONAI change that breaks this is caught.

    Returns:
        (decoder output logits, bottleneck features, deep-supervision logits ordered from
        the finest to the coarsest decoder level, each at its own resolution).
    """
    layers: list[DynUNetSkipLayer] = []
    node: nn.Module = unet.skip_layers
    while isinstance(node, DynUNetSkipLayer):
        layers.append(node)
        node = node.next_layer
    skips: list[Tensor] = []
    h = x
    for layer in layers:
        h = layer.downsample(h)
        skips.append(h)
    bottleneck = node(h)
    h = bottleneck
    deep: dict[int, Tensor] = {}
    for layer, skip in zip(reversed(layers), reversed(skips), strict=True):
        h = layer.upsample(h, skip)
        if layer.super_head is not None and layer.index > 0:
            deep[layer.index] = layer.super_head(h)
    out = unet.output_block(h)
    return out, bottleneck, [deep[i] for i in sorted(deep)]


def clinical_vector(age: Tensor, psa: Tensor, volume_ml: Tensor) -> tuple[Tensor, Tensor]:
    """Clinical feature vector and PSAD from raw values (NaN = missing).

    Args:
        age: ``(B,)`` years. psa: ``(B,)`` ng/mL. volume_ml: ``(B,)`` model gland volume, mL.

    Returns:
        ``(features (B, 6) in CLINICAL_FEATURES order, psad (B,) ng/mL^2 with NaN where PSA is
        missing)``. Missing values become 0 after scaling, with a 1 in the matching flag.
    """
    age_missing = torch.isnan(age)
    psa_missing = torch.isnan(psa)
    vol = volume_ml.clamp(min=VOLUME_FLOOR_ML)
    psa_safe = torch.where(psa_missing, torch.ones_like(psa), psa.clamp(min=PSA_FLOOR))
    psad_safe = psa_safe / vol  # the non-trainable division (ADR-0003)
    psad = torch.where(psa_missing, torch.full_like(psa, float("nan")), psad_safe)

    def scale(name: str, v: Tensor) -> Tensor:
        c, s = CLINICAL_SCALING[name]
        return (v - c) / s

    zero = torch.zeros_like(psa)
    f_age = torch.where(age_missing, zero, scale("age", torch.nan_to_num(age)))
    f_psa = torch.where(psa_missing, zero, scale("log_psa", torch.log(psa_safe)))
    f_psad = torch.where(psa_missing, zero, scale("log_psad", torch.log(psad_safe)))
    f_vol = scale("log_volume", torch.log(vol))
    feats = torch.stack(
        [f_age, f_psa, f_psad, f_vol, age_missing.to(psa.dtype), psa_missing.to(psa.dtype)],
        dim=1,
    )
    return feats, psad


def lesion_summary(lesion_prob: Tensor, top_k_fraction: float, voxel_volume_ml: float) -> Tensor:
    """Differentiable summary of a lesion probability map ``(B, 1, Z, Y, X)`` -> ``(B, 3)``.

    Columns: max probability; mean of the top ``top_k_fraction`` voxels; soft suspicious volume
    in mL (sum of probabilities above 0.5, times voxel volume). Connected-component counts are
    left to detection-map extraction (``picai_eval``), which is not differentiable.
    """
    flat = lesion_prob.flatten(1)
    k = max(1, int(flat.shape[1] * top_k_fraction))
    top = flat.topk(k, dim=1).values.mean(dim=1)
    mx = flat.max(dim=1).values
    vol = (flat * (flat > 0.5).to(flat.dtype)).sum(dim=1) * voxel_volume_ml
    return torch.stack([mx, top, vol], dim=1)


class ProstateDxMM(nn.Module):
    """The multimodal network (see module docstring)."""

    def __init__(self, cfg: ModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ModelConfig()
        c = self.cfg
        self.unet = DynUNet(
            spatial_dims=3,
            in_channels=c.in_channels,
            out_channels=2,
            kernel_size=[list(k) for k in c.kernels],
            strides=[list(s) for s in c.strides],
            upsample_kernel_size=[list(s) for s in c.strides[1:]],
            filters=list(c.filters),
            norm_name=("INSTANCE", {"affine": True}),
            act_name=("leakyrelu", {"inplace": True, "negative_slope": 0.01}),
            deep_supervision=c.deep_supervision,
            deep_supr_num=c.deep_supr_num,
            res_block=False,
        )
        bott = c.filters[-1]
        self.img_proj = nn.Sequential(nn.Linear(2 * bott, c.img_embed), nn.LeakyReLU(0.01))
        n_summary = 3
        self.clinical_mlp: nn.Module | None = None
        clin_dim = 0
        if c.clinical:
            self.clinical_mlp = nn.Sequential(
                nn.Linear(len(CLINICAL_FEATURES), c.clinical_hidden),
                nn.LeakyReLU(0.01),
                nn.Linear(c.clinical_hidden, c.clinical_hidden),
                nn.LeakyReLU(0.01),
            )
            clin_dim = c.clinical_hidden
        self.fusion = nn.Sequential(
            nn.Linear(c.img_embed + n_summary + clin_dim, c.fusion_hidden),
            nn.LeakyReLU(0.01),
            nn.Dropout(c.dropout),
            nn.Linear(c.fusion_hidden, 1),
        )

    def forward(self, image: Tensor, age: Tensor, psa: Tensor) -> ModelOutput:
        """Run all three heads. ``image`` (B, 3, Z, Y, X); ``age``, ``psa`` (B,), NaN = missing."""
        c = self.cfg
        seg, bottleneck, deep = unet_forward(self.unet, image)
        probs = torch.sigmoid(seg)
        volume = probs[:, GLAND_CH].flatten(1).sum(dim=1) * c.voxel_volume_ml
        summary = lesion_summary(
            probs[:, LESION_CH : LESION_CH + 1], c.top_k_fraction, c.voxel_volume_ml
        )
        if c.detach_lesion_summary:
            summary = summary.detach()
        vol_in = volume.detach() if c.detach_volume else volume
        feats, psad = clinical_vector(age.to(seg.dtype), psa.to(seg.dtype), vol_in)
        pooled = torch.cat([bottleneck.mean(dim=(2, 3, 4)), bottleneck.amax(dim=(2, 3, 4))], dim=1)
        if c.detach_image_features:
            pooled = pooled.detach()
        parts = [self.img_proj(pooled), summary]
        if self.clinical_mlp is not None:
            parts.append(self.clinical_mlp(feats))
        else:
            feats = torch.zeros_like(feats)
        case_logit = self.fusion(torch.cat(parts, dim=1)).squeeze(1)
        return ModelOutput(
            seg_logits=seg,
            deep_logits=deep if (self.training and c.deep_supervision) else [],
            gland_volume_ml=volume,
            psad=psad,
            lesion_summary=summary,
            case_logit=case_logit,
            clinical_features=feats,
        )
