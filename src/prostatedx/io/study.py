"""The shared in-memory study: where the MHA (training) and DICOM (serving) paths converge.

Both readers return a :class:`RawStudy`; everything after that goes through the same
``prostatedx.preprocess`` functions (CLAUDE.md hard rule 8).

Geometry conventions: images are ``SimpleITK.Image`` objects in LPS physical space (mm), with
SimpleITK index order (x, y, z). NumPy arrays derived from them are (z, y, x).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import SimpleITK as sitk

SourceFormat = Literal["mha", "dicom", "synthetic"]
SEQUENCES: tuple[str, ...] = ("t2w", "adc", "hbv")


@dataclass
class RawStudy:
    """One bpMRI study as read from disk, before any preprocessing.

    Attributes:
        key: study key. PI-CAI: ``{patient_id}_{study_id}``. DICOM: a salted token from
            :func:`prostatedx.utils.logging.safe_id` (never a raw UID).
        t2w: axial T2W image, or None if the reader could not find one.
        adc: ADC map in the vendor's native units (harmonized later by
            :func:`prostatedx.preprocess.intensity.harmonize_adc_units`), or None.
        hbv: high-b-value DWI, acquired or computed (see ``meta["hbv_source"]``), or None.
        source: which reader produced it.
        meta: non-identifying provenance (vendor, field strength, salted series tokens, HBV
            provenance, reader notes). Never patient names, IDs, dates or raw UIDs.
    """

    key: str
    t2w: sitk.Image | None
    adc: sitk.Image | None
    hbv: sitk.Image | None
    source: SourceFormat
    meta: dict[str, Any] = field(default_factory=dict)

    def images(self) -> Mapping[str, sitk.Image | None]:
        """Return ``{"t2w": ..., "adc": ..., "hbv": ...}``."""
        return {"t2w": self.t2w, "adc": self.adc, "hbv": self.hbv}
