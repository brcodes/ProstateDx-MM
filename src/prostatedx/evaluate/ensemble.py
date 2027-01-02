"""Score one raw study with one or more trained networks, on the crop the networks find themselves.

The one scoring path of the development rescoring and the locked evaluation (``docs/SAP.md`` §4),
and the same steps as the service:

1. ``preprocess_study(crop="two_pass")``: centre crop, gland, re-centre, at most three predictions.
   With several networks the gland at each step is their **mean** gland map above 0.5, so all
   networks see one crop.
2. Every network scores that crop. Its own four numbers (:class:`NetworkNumbers`) go to
   :mod:`prostatedx.clinical.case_score`, which averages them in the equations' form.
3. The mean lesion map is the detection map's input; the mean gland map gives the reported volume.

**QC.** ``gland_mask`` (the supplied whole-gland mask) never touches the crop here. If it is given,
it decides the field-of-view check, as in the governing v1.2.0 run, and measures how much of the
gland the crop misses. The service has no such mask and checks a central box instead:
:func:`service_fov_issues` reports what it would have said, without stopping the scoring.

Image-only networks only: age and PSA never reach a network here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

from prostatedx.clinical.case_score import NetworkNumbers, summarize_lesion_map
from prostatedx.io.study import RawStudy
from prostatedx.models.prostatedx_mm import GLAND_CH, LESION_CH
from prostatedx.preprocess import geometry as geo
from prostatedx.preprocess.config import CropStrategy, PreprocessConfig
from prostatedx.preprocess.pipeline import PreprocessedStudy, preprocess_study
from prostatedx.preprocess.qc import Reason
from prostatedx.train.module import ProstateDxModule

GLAND_THRESHOLD = 0.5


@dataclass(frozen=True)
class EnsembleOutput:
    """All networks on one crop. Maps are (z, y, x) float32 probabilities, mean over networks."""

    numbers: tuple[NetworkNumbers, ...]  # one per network, in the order given
    case_logits: tuple[float, ...]  # learned heads, kept for traceability only
    lesion_prob: np.ndarray
    gland_prob: np.ndarray
    gland_volume_ml: float  # of the mean gland map: for reporting, not for the equations


class NetworkEnsemble:
    """One or more image-only networks used together."""

    def __init__(self, modules: Sequence[ProstateDxModule]) -> None:
        if not modules:
            raise ValueError("no networks")
        for m in modules:
            if m.model_cfg.clinical:
                raise ValueError("only image-only networks can be scored here (ADR-0015)")
        first = modules[0].model_cfg
        if any(
            (m.model_cfg.spacing_zyx, m.model_cfg.top_k_fraction)
            != (first.spacing_zyx, first.top_k_fraction)
            for m in modules
        ):
            raise ValueError("the networks differ in voxel size or lesion summary")
        self.modules = [m.eval() for m in modules]
        self.voxel_volume_ml = first.voxel_volume_ml
        self.top_k_fraction = first.top_k_fraction
        self._last: tuple[np.ndarray, EnsembleOutput] | None = None

    @classmethod
    def load(cls, checkpoints: Sequence[Path]) -> NetworkEnsemble:
        """Load checkpoints on the CPU."""
        return cls(
            [ProstateDxModule.load_from_checkpoint(str(p), map_location="cpu") for p in checkpoints]
        )

    @torch.no_grad()
    def predict(self, image: np.ndarray) -> EnsembleOutput:
        """Score one normalized (3, z, y, x) crop.

        The last crop is remembered: when the gland search stops moving, its last prediction is
        the final one and is not computed twice.
        """
        if self._last is not None and np.array_equal(self._last[0], image):
            return self._last[1]
        x = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))[None]
        unknown = torch.full((1,), float("nan"))
        numbers, logits = [], []
        lesion = np.zeros(image.shape[1:], np.float64)
        gland = np.zeros(image.shape[1:], np.float64)
        for m in self.modules:
            out = m(x, unknown, unknown)
            prob = torch.sigmoid(out.seg_logits[0]).float().numpy()
            top = summarize_lesion_map(prob[LESION_CH], self.voxel_volume_ml, self.top_k_fraction)
            numbers.append(NetworkNumbers(*top, float(out.gland_volume_ml[0])))
            logits.append(float(out.case_logit[0]))
            lesion += prob[LESION_CH] / len(self.modules)
            gland += prob[GLAND_CH] / len(self.modules)
        res = EnsembleOutput(
            tuple(numbers),
            tuple(logits),
            lesion.astype(np.float32),
            gland.astype(np.float32),
            float(gland.sum() * self.voxel_volume_ml),
        )
        self._last = (image.copy(), res)
        return res

    def gland_predictor(self, x: np.ndarray, reference: sitk.Image) -> np.ndarray:
        """Gland mask of the mean map, for the two-pass crop."""
        del reference
        return (self.predict(x).gland_prob > GLAND_THRESHOLD).astype(np.uint8)


def score_raw_study(
    raw: RawStudy,
    networks: NetworkEnsemble,
    cfg: PreprocessConfig | None = None,
    *,
    crop: CropStrategy = "two_pass",
    gland_mask: sitk.Image | None = None,
) -> tuple[PreprocessedStudy, EnsembleOutput | None]:
    """Preprocess and score one study; the output is None if QC refused it.

    ``crop="gland"`` reproduces the training crop and is used only to check that a checkpoint
    gives the numbers in its own out-of-fold file.
    """
    pre = preprocess_study(
        raw, cfg, crop=crop, gland_mask=gland_mask, gland_predictor=networks.gland_predictor
    )
    if not pre.passed or pre.image is None:
        return pre, None
    return pre, networks.predict(pre.image)


def service_fov_issues(raw: RawStudy, cfg: PreprocessConfig | None = None) -> list[str]:
    """Field-of-view codes the service would raise: coverage over a central box, no gland mask."""
    cfg = cfg or PreprocessConfig()
    if raw.t2w is None:
        return []
    roi = geo.central_roi(raw.t2w)
    found = set()
    for img in (raw.adc, raw.hbv):  # each sequence gets its own code, as in preprocess_study
        share = 1.0 if img is None else geo.coverage(img, raw.t2w, roi)
        if share < cfg.min_fov_coverage:
            found.add(Reason.FOV_MISMATCH.value)
        elif share < cfg.warn_fov_coverage:
            found.add(Reason.PARTIAL_DWI_COVERAGE.value)
    return sorted(found)


def full_grid(t2w: sitk.Image, cfg: PreprocessConfig) -> sitk.Image:
    """The uncropped grid that every crop of a study is cut from."""
    return geo.resample_to_spacing(t2w, cfg.spacing_zyx, geo.NEAREST)


def paste(arr: np.ndarray, reference: sitk.Image, grid: sitk.Image) -> np.ndarray:
    """Put a map made on a crop (``reference``) back on the uncropped grid, 0 outside the crop."""
    img = sitk.GetImageFromArray(arr)
    img.CopyInformation(reference)
    return np.asarray(sitk.GetArrayFromImage(geo.resample_to_reference(img, grid, geo.NEAREST, 0)))


def trim(maps: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Cut maps of one grid to the box that holds every non-zero voxel of any of them.

    Lesion matching is unaffected (only common background goes); it saves most of the memory.
    """
    used = np.any([m != 0 for m in maps.values()], axis=0)
    if not used.any():
        return {k: m[:1, :1, :1].copy() for k, m in maps.items()}
    box = tuple(slice(int(i.min()), int(i.max()) + 1) for i in np.nonzero(used))
    return {k: m[box].copy() for k, m in maps.items()}
