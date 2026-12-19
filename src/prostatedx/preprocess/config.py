"""Preprocessing settings (one object, recorded verbatim in every sidecar).

Axis order: tuples named ``*_zyx`` are NumPy order (z, y, x); SimpleITK takes (x, y, z).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

CropStrategy = Literal["gland", "center", "two_pass"]

#: Bump when outputs change for the same inputs; recorded in sidecars and the golden-hash test.
PREPROCESS_VERSION = "1.2.0"


@dataclass(frozen=True)
class PreprocessConfig:
    """All knobs of :func:`prostatedx.preprocess.pipeline.preprocess_study`.

    Attributes:
        spacing_zyx: target voxel spacing in mm (PI-CAI baseline: 3.0 x 0.5 x 0.5).
        crop_zyx: crop size in voxels (20 x 256 x 256 = 60 x 128 x 128 mm).
        clip_percentiles: per-sequence intensity clip before z-scoring.
        max_slice_thickness_mm: QC error above this z spacing in any sequence (2x the 3.0 mm
            target grid; ADR-0011).
        pirads_t2w_thickness_mm / pirads_dwi_thickness_mm: PI-RADS v2.1 recommended slice
            thickness (T2W 3 mm, DWI <= 4 mm); thicker slices are a warning, not an exclusion.
        min_axial_cosine: QC error below this |slice normal . patient z| for T2W (1 = pure
            axial; 0.5 = 60 deg tilt, closer to coronal/sagittal than axial: a wrong series or
            header). ADR-0011 amendment 1.
        warn_axial_cosine: below this (but >= ``min_axial_cosine``) the T2W is kept with an
            ``OBLIQUE_T2W`` warning (0.8 = ~37 deg; steep oblique-axial, processed on its own
            grid like any other study).
        max_oblique_lr_component: in the 37-60 deg band, the slice normal's left-right
            component must be at most this (0.34 = sin 20 deg), i.e. the tilt is mainly about
            the left-right axis as in oblique-axial planning; otherwise ``NOT_AXIAL``.
        min_fov_coverage: share of the region of interest (gland mask if given) that ADC and
            HBV must cover; below it the study is rejected (ADR-0011).
        warn_fov_coverage: below this (but >= ``min_fov_coverage``) the study is kept with a
            ``PARTIAL_DWI_COVERAGE`` warning; uncovered voxels are filled neutrally.
        max_gland_truncation: share of gland voxels allowed outside the crop before a warning.
        hbv_target_b: b-value (s/mm^2) for computed HBV.
        max_gland_passes: most gland-model predictions in ``two_pass`` cropping (2 = the plan's
            two-pass; more lets a crop that first cut the gland off converge).
    """

    spacing_zyx: tuple[float, float, float] = (3.0, 0.5, 0.5)
    crop_zyx: tuple[int, int, int] = (20, 256, 256)
    clip_percentiles: tuple[float, float] = (0.5, 99.5)
    max_slice_thickness_mm: float = 6.0
    pirads_t2w_thickness_mm: float = 3.0
    pirads_dwi_thickness_mm: float = 4.0
    min_axial_cosine: float = 0.5
    warn_axial_cosine: float = 0.8
    max_oblique_lr_component: float = 0.34
    min_fov_coverage: float = 0.85
    warn_fov_coverage: float = 0.99
    max_gland_truncation: float = 0.01
    hbv_target_b: float = 1400.0
    max_gland_passes: int = 3
    version: str = PREPROCESS_VERSION

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dict."""
        return asdict(self)
