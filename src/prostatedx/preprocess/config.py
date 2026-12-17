"""Preprocessing settings (one object, recorded verbatim in every sidecar).

Axis order: tuples named ``*_zyx`` are NumPy order (z, y, x); SimpleITK takes (x, y, z).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

CropStrategy = Literal["gland", "center", "two_pass"]

#: Bump when outputs change for the same inputs; recorded in sidecars and the golden-hash test.
PREPROCESS_VERSION = "1.0.0"


@dataclass(frozen=True)
class PreprocessConfig:
    """All knobs of :func:`prostatedx.preprocess.pipeline.preprocess_study`.

    Attributes:
        spacing_zyx: target voxel spacing in mm (PI-CAI baseline: 3.0 x 0.5 x 0.5).
        crop_zyx: crop size in voxels (20 x 256 x 256 = 60 x 128 x 128 mm).
        clip_percentiles: per-sequence intensity clip before z-scoring.
        max_slice_thickness_mm: QC limit on any sequence's z spacing.
        min_axial_cosine: QC limit on |slice normal . patient z| for T2W (1 = pure axial).
        min_fov_coverage: share of the region of interest that ADC and HBV must cover.
        max_gland_truncation: share of gland voxels allowed outside the crop before a warning.
        hbv_target_b: b-value (s/mm^2) for computed HBV.
        max_gland_passes: most gland-model predictions in ``two_pass`` cropping (2 = the plan's
            two-pass; more lets a crop that first cut the gland off converge).
    """

    spacing_zyx: tuple[float, float, float] = (3.0, 0.5, 0.5)
    crop_zyx: tuple[int, int, int] = (20, 256, 256)
    clip_percentiles: tuple[float, float] = (0.5, 99.5)
    max_slice_thickness_mm: float = 4.0
    min_axial_cosine: float = 0.8
    min_fov_coverage: float = 0.95
    max_gland_truncation: float = 0.01
    hbv_target_b: float = 1400.0
    max_gland_passes: int = 3
    version: str = PREPROCESS_VERSION

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dict."""
        return asdict(self)
