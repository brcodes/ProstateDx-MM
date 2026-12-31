"""Random intensity changes of the public PI-CAI baseline, per MRI channel.

Settings and order follow ``picai_baseline`` @ ``2f31d8e7`` (``unet/training_setup/augmentations/
nnUNet_DA.py``) and the definitions of the transforms it calls in ``batchgenerators`` 0.25.6.
One difference: after the simulated low resolution, images are upsampled linearly instead of with
cubic splines, which would be too slow for the data loader.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from monai.transforms import Randomizable, Transform
from scipy.ndimage import gaussian_filter

NOISE_PROB, NOISE_MAX_SD = 0.1, 0.1
BLUR_PROB, BLUR_CHANNEL_PROB, BLUR_SIGMA_VOXELS = 0.2, 0.5, (0.5, 1.0)
BRIGHTNESS_PROB, BRIGHTNESS_RANGE = 0.15, (0.75, 1.25)
CONTRAST_PROB, CONTRAST_RANGE = 0.15, (0.75, 1.25)
LOWRES_PROB, LOWRES_CHANNEL_PROB, LOWRES_ZOOM = 0.25, 0.5, (0.5, 1.0)
GAMMA_INVERTED_PROB, GAMMA_PROB, GAMMA_RANGE = 0.1, 0.3, (0.7, 1.5)


def low_resolution(ch: np.ndarray, zoom: float) -> np.ndarray:
    """One channel (Z, Y, X) sampled down by ``zoom`` (nearest) and back up (linear)."""
    t = torch.from_numpy(ch)[None, None]
    small = [max(1, round(n * zoom)) for n in ch.shape]
    down = F.interpolate(t, size=small, mode="nearest-exact")
    up: np.ndarray = F.interpolate(down, size=ch.shape, mode="trilinear")[0, 0].numpy()
    return up


def contrast(ch: np.ndarray, factor: float) -> np.ndarray:
    """Stretch around the channel mean, clipped to the channel's own range."""
    mean = ch.mean()
    out: np.ndarray = np.clip((ch - mean) * factor + mean, ch.min(), ch.max())
    return out


def gamma(ch: np.ndarray, g: float, inverted: bool = False) -> np.ndarray:
    """Gamma curve on the channel's own range; keeps the channel's mean and SD."""
    x = -ch if inverted else ch
    mean, sd, lo = x.mean(), x.std(), x.min()
    span = float(x.max() - lo) + 1e-7
    y = ((x - lo) / span) ** g * span + lo
    out: np.ndarray = (y - y.mean()) / (y.std() + 1e-8) * sd + mean
    return -out if inverted else out


class RandBaselineIntensityd(Randomizable, Transform):
    """Noise, blur, brightness, contrast, low resolution and gamma on ``image`` (C, Z, Y, X)."""

    def __init__(self, key: str = "image") -> None:
        self.key = key

    def _around_one(self, bounds: Sequence[float]) -> float:
        """Below 1 half of the time, above 1 the other half (batchgenerators' sampling)."""
        lo, hi = bounds
        return float(self.R.uniform(lo, 1.0) if self.R.random() < 0.5 else self.R.uniform(1.0, hi))

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        """A copy of ``data`` with a changed image; masks are not touched."""
        r = self.R
        x = torch.as_tensor(data[self.key], dtype=torch.float32).numpy().copy()
        n = range(x.shape[0])
        if r.random() < NOISE_PROB:
            x += r.normal(0.0, r.uniform(0.0, NOISE_MAX_SD), size=x.shape).astype(np.float32)
        if r.random() < BLUR_PROB:
            for c in n:
                if r.random() < BLUR_CHANNEL_PROB:
                    x[c] = gaussian_filter(x[c], r.uniform(*BLUR_SIGMA_VOXELS))
        if r.random() < BRIGHTNESS_PROB:
            for c in n:
                x[c] *= r.uniform(*BRIGHTNESS_RANGE)
        if r.random() < CONTRAST_PROB:
            for c in n:
                x[c] = contrast(x[c], self._around_one(CONTRAST_RANGE))
        if r.random() < LOWRES_PROB:
            for c in n:
                if r.random() < LOWRES_CHANNEL_PROB:
                    x[c] = low_resolution(x[c], r.uniform(*LOWRES_ZOOM))
        for prob, inverted in ((GAMMA_INVERTED_PROB, True), (GAMMA_PROB, False)):
            if r.random() < prob:
                for c in n:
                    x[c] = gamma(x[c], self._around_one(GAMMA_RANGE), inverted)
        return {**data, self.key: torch.from_numpy(x)}
