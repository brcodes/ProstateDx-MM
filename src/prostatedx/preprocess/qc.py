"""Sequence and crop QC with reason codes (the gate before training and serving).

Errors reject a study; warnings are recorded but let it through. The same codes are used in
the QC table, the provenance sidecar and the service's HTTP error responses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class Reason(StrEnum):
    """QC reason codes. Keep in sync with docs/PREPROCESSING.md."""

    # errors
    MISSING_T2W = "MISSING_T2W"
    MISSING_ADC = "MISSING_ADC"
    MISSING_HBV = "MISSING_HBV"
    NOT_3D = "NOT_3D"
    NOT_AXIAL = "NOT_AXIAL"
    SLICE_TOO_THICK = "SLICE_TOO_THICK"
    FOV_MISMATCH = "FOV_MISMATCH"
    ADC_UNITS_UNKNOWN = "ADC_UNITS_UNKNOWN"
    NON_FINITE = "NON_FINITE"
    CONSTANT_IMAGE = "CONSTANT_IMAGE"
    GLAND_MASK_EMPTY = "GLAND_MASK_EMPTY"
    GLAND_MASK_MISSING = "GLAND_MASK_MISSING"
    NON_UNIFORM_SLICES = "NON_UNIFORM_SLICES"
    DUPLICATE_SLICES = "DUPLICATE_SLICES"
    HBV_NOT_COMPUTABLE = "HBV_NOT_COMPUTABLE"
    MIXED_STUDIES = "MIXED_STUDIES"
    PROCESSING_ERROR = "PROCESSING_ERROR"
    PROCESSING_TIMEOUT = "PROCESSING_TIMEOUT"
    # warnings
    HBV_COMPUTED = "HBV_COMPUTED"
    HBV_LOW_B = "HBV_LOW_B"
    ADC_UNITS_CONVERTED = "ADC_UNITS_CONVERTED"
    GLAND_NOT_FOUND = "GLAND_NOT_FOUND"
    CROP_TRUNCATES_GLAND = "CROP_TRUNCATES_GLAND"
    SEQUENCE_MAP_UNVERIFIED = "SEQUENCE_MAP_UNVERIFIED"
    SLICE_THICKER_THAN_PIRADS = "SLICE_THICKER_THAN_PIRADS"
    PARTIAL_DWI_COVERAGE = "PARTIAL_DWI_COVERAGE"
    OBLIQUE_T2W = "OBLIQUE_T2W"
    REPEATED_T2W = "REPEATED_T2W"


WARNINGS: frozenset[Reason] = frozenset(
    {
        Reason.HBV_COMPUTED,
        Reason.HBV_LOW_B,
        Reason.ADC_UNITS_CONVERTED,
        Reason.GLAND_NOT_FOUND,
        Reason.CROP_TRUNCATES_GLAND,
        Reason.SEQUENCE_MAP_UNVERIFIED,
        Reason.SLICE_THICKER_THAN_PIRADS,
        Reason.PARTIAL_DWI_COVERAGE,
        Reason.OBLIQUE_T2W,
        Reason.REPEATED_T2W,
    }
)


@dataclass(frozen=True)
class Issue:
    """One QC finding."""

    code: Reason
    detail: str = ""

    @property
    def is_error(self) -> bool:
        return self.code not in WARNINGS


@dataclass
class QCReport:
    """All findings for one study."""

    issues: list[Issue] = field(default_factory=list)

    def add(self, code: Reason | str, detail: str = "") -> None:
        self.issues.append(Issue(Reason(code), detail))

    @property
    def passed(self) -> bool:
        return not any(i.is_error for i in self.issues)

    @property
    def errors(self) -> list[str]:
        return [str(i.code) for i in self.issues if i.is_error]

    @property
    def warnings(self) -> list[str]:
        return [str(i.code) for i in self.issues if not i.is_error]

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "errors": self.errors,
            "warnings": self.warnings,
            "details": [f"{i.code}: {i.detail}" for i in self.issues if i.detail],
        }
