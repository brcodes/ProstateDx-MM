"""Pydantic v2 request/response schemas for the inference service (units and ranges explicit).

PSA is in ng/mL. ``ug/L`` (µg/L) is accepted because it is numerically identical (1 µg/L =
1 ng/mL), and the response records the conversion. Any other unit is rejected (CLAUDE.md:
reject other units unless converted explicitly). Out-of-range values are rejected; values that
are possible but atypical are accepted with a flag.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DISCLAIMER = (
    "Research use only. ProstateDx-MM is not a medical device and is not clinically "
    "validated; its output must not be used for diagnosis or patient management."
)
UNTRAINED_WARNING = (
    "UNTRAINED MODEL: this bundle has randomly initialised weights. Outputs are meaningless "
    "and exist only to test the service and the PACS round trip."
)

#: Hard limits (reject) and soft limits (flag). Soft limits are plausibility bands, not the
#: training distribution, which is reported in the model card after GATE 5.
AGE_RANGE_YEARS = (18.0, 110.0)
AGE_TYPICAL_YEARS = (40.0, 90.0)
PSA_RANGE_NG_ML = (0.0, 10_000.0)
PSA_TYPICAL_MAX_NG_ML = 100.0

UID_PATTERN = r"^[0-9]+(\.[0-9]+)*$"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PSAInput(_Strict):
    """Serum PSA."""

    value: float = Field(
        ge=PSA_RANGE_NG_ML[0], le=PSA_RANGE_NG_ML[1], description="Serum PSA in `unit`."
    )
    unit: Literal["ng/mL", "ug/L"] = Field(
        description="ng/mL, or ug/L (identical value; converted 1:1)."
    )

    def ng_ml(self) -> float:
        """PSA in ng/mL."""
        return float(self.value)  # ng/mL and ug/L are the same quantity


class ClinicalInput(_Strict):
    """Clinical record sent with a study. Missing values are allowed and flagged."""

    age_years: float | None = Field(
        default=None, ge=AGE_RANGE_YEARS[0], le=AGE_RANGE_YEARS[1], description="Age, years."
    )
    psa: PSAInput | None = Field(default=None, description="Serum PSA; null if unknown.")
    sequence_map: str | None = Field(
        default=None,
        pattern=r"^[a-z0-9_-]{1,64}$",
        description="Site sequence map name (configs/sequence_maps/<name>.yaml); "
        "default is the service's configured map.",
    )

    def flags(self) -> list[str]:
        """Input flags (accepted, but worth showing to the user)."""
        out: list[str] = []
        if self.age_years is None:
            out.append("AGE_MISSING")
        elif not AGE_TYPICAL_YEARS[0] <= self.age_years <= AGE_TYPICAL_YEARS[1]:
            out.append("AGE_ATYPICAL")
        if self.psa is None:
            out.append("PSA_MISSING")
        else:
            if self.psa.unit != "ng/mL":
                out.append("PSA_UNIT_CONVERTED")
            if self.psa.ng_ml() > PSA_TYPICAL_MAX_NG_ML:
                out.append("PSA_ATYPICAL")
        return out


class DicomWebRequest(_Strict):
    """``POST /v1/predict/dicomweb`` body."""

    study_instance_uid: str = Field(pattern=UID_PATTERN, max_length=64)
    clinical: ClinicalInput = Field(default_factory=ClinicalInput)
    store: bool = Field(default=True, description="STOW-RS the SEG + SR back to the PACS.")


class Lesion(_Strict):
    """One lesion candidate from the detection map (one confidence per component)."""

    id: int = Field(description="Lesion number; SEG segment number = id + 1.")
    confidence: float = Field(ge=0.0, le=1.0, description="Detection-map value (uncalibrated).")
    volume_ml: float = Field(ge=0.0, description="Candidate volume, mL.")
    centroid_lps_mm: tuple[float, float, float] = Field(description="Centroid, LPS, mm.")


class RiskCategory(_Strict):
    """Calibrated probability compared with a pre-specified operating point."""

    name: str
    threshold: float
    at_or_above: bool


class CaseOutput(_Strict):
    """Case-level output."""

    probability: float | None = Field(
        description="Platt-calibrated csPCa probability; null if the bundle has no calibration."
    )
    uncalibrated_score: float = Field(description="sigmoid(case logit); not a probability.")
    risk_categories: list[RiskCategory]


class ModelInfo(_Strict):
    """Which model answered."""

    name: str
    trained: bool
    onnx_sha256: str
    preprocess_version: str
    code_git_sha: str
    weights_license: str


class InputsUsed(_Strict):
    """What actually went into the model (no identifiers)."""

    age_years: float | None
    psa_ng_ml: float | None
    sequence_map: str
    sequence_map_verified: bool
    hbv_source: str | None
    hbv_b_value: float | None
    manufacturer: str | None


class QCSummary(_Strict):
    """Accepted-with-warnings findings (input flags + preprocessing QC warnings)."""

    warnings: list[str]
    details: list[str]


class StoredInstances(_Strict):
    """Instances pushed to the PACS by ``/v1/predict/dicomweb``."""

    seg_sop_instance_uid: str
    sr_sop_instance_uid: str


class PredictionResponse(_Strict):
    """Response of both predict endpoints."""

    request_id: str
    model: ModelInfo
    case: CaseOutput
    gland_volume_ml: float = Field(description="Model-measured gland volume, mL.")
    psad_ng_ml2: float | None = Field(description="PSA / model gland volume, ng/mL^2.")
    lesions: list[Lesion]
    inputs_used: InputsUsed
    qc: QCSummary
    stored: StoredInstances | None = None
    warnings: list[str] = Field(default_factory=list)
    disclaimer: str = DISCLAIMER


ErrorCode = Literal[
    "INVALID_INPUT",
    "BAD_ARCHIVE",
    "PAYLOAD_TOO_LARGE",
    "LENGTH_REQUIRED",
    "UNKNOWN_SEQUENCE_MAP",
    "QC_REJECTED",
    "UNAUTHORIZED",
    "NOT_READY",
    "PACS_ERROR",
    "NOT_CONFIGURED",
    "INTERNAL_ERROR",
]


class ErrorBody(_Strict):
    """Error payload. ``reasons`` are QC reason codes (docs/PREPROCESSING.md) when relevant."""

    code: ErrorCode
    message: str
    reasons: list[str] = Field(default_factory=list)
    details: list[str] = Field(default_factory=list)
    request_id: str | None = None


class ErrorResponse(_Strict):
    """Envelope for every non-2xx response (no stack traces)."""

    error: ErrorBody
