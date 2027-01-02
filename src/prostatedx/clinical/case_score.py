"""Case score from network outputs: average the networks, apply the frozen equations, calibrate.

NumPy only (no torch, pandas or scikit-learn), because three callers must compute exactly the same
number: the development rescoring, the one-time locked evaluation and the service.

Rules (``docs/SAP.md`` §4, ADR-0015):

* Each network gives four numbers for a study: the lesion-map summary (:func:`summarize_lesion_map`)
  and its own gland volume. They are put in the form the equations use (:func:`network_features`:
  logarithms of volumes and of PSA density) and **then** averaged over the networks. Raw volumes
  and probability maps are not averaged for this purpose: the equations were fitted on
  single-network numbers, and the maximum of an averaged map is lower than the average maximum.
  On this form the equations are linear, so averaging inputs or log-odds is the same.
* Two scores. ``mri_only`` is the ``image`` equation. ``multimodal`` is ``image_clinical_psad``
  where PSA is known and the ``image`` log-odds where it is missing. Each score has its own Platt
  calibration and cut-offs, fitted with that same fallback in place.
* Cut-offs are stored and compared on the **log-odds** (``>=``), not on a rounded probability.

Units: age in years, PSA in ng/mL, volumes in mL, PSA density in ng/mL².
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

SCHEMA = 1
#: Floors before a logarithm; the same values as in training and fitting (unit-tested).
LOG_FLOOR = 1e-2
VOLUME_FLOOR_ML = 1.0
#: Share of voxels in the "top" mean and the probability above which a voxel counts as suspicious.
TOP_K_FRACTION = 0.001
LESION_VOLUME_THRESHOLD = 0.5

IMAGE_FEATURES: tuple[str, ...] = ("lesion_max_prob", "lesion_topk_prob", "log1p_lesion_volume")
FEATURES: tuple[str, ...] = (
    *IMAGE_FEATURES,
    "age",
    "log_psa",
    "log_psad_model",
    "log_volume_model",
)
MRI_ONLY = "mri_only"
MULTIMODAL = "multimodal"
IMAGE_EQUATION = "image"
MULTIMODAL_EQUATION = "image_clinical_psad"


class CaseScoreError(ValueError):
    """Unusable equations file or inputs."""


@dataclass(frozen=True)
class NetworkNumbers:
    """What one network says about one study. Volumes in mL."""

    lesion_max_prob: float
    lesion_topk_prob: float
    lesion_volume_ml: float
    gland_volume_ml: float


def summarize_lesion_map(
    prob: npt.NDArray[np.floating[Any]],
    voxel_volume_ml: float,
    top_k_fraction: float = TOP_K_FRACTION,
) -> tuple[float, float, float]:
    """Maximum, mean of the top ``top_k_fraction`` voxels, and soft suspicious volume in mL.

    The NumPy twin of :func:`prostatedx.models.prostatedx_mm.lesion_summary` (parity-tested) for
    one (z, y, x) probability map.
    """
    flat = np.asarray(prob, dtype=np.float64).ravel()
    k = max(1, int(flat.size * top_k_fraction))
    top = np.partition(flat, flat.size - k)[flat.size - k :]
    volume = float(flat[flat > LESION_VOLUME_THRESHOLD].sum() * voxel_volume_ml)
    return float(flat.max()), float(top.mean()), volume


def _missing(v: float | None) -> bool:
    return v is None or math.isnan(v)


def network_features(n: NetworkNumbers, age: float | None, psa: float | None) -> dict[str, float]:
    """The equations' inputs for one network (NaN where a value is missing), keys = FEATURES."""
    values = asdict(n)
    if not all(math.isfinite(v) for v in values.values()):
        raise CaseScoreError("a network returned a value that is not finite")
    log_psa = math.nan if _missing(psa) else math.log(max(float(psa or 0.0), LOG_FLOOR))
    log_volume = math.log(max(n.gland_volume_ml, VOLUME_FLOOR_ML))
    return {
        "lesion_max_prob": n.lesion_max_prob,
        "lesion_topk_prob": n.lesion_topk_prob,
        "log1p_lesion_volume": math.log1p(max(n.lesion_volume_ml, 0.0)),
        "age": math.nan if _missing(age) else float(age or 0.0),
        "log_psa": log_psa,
        "log_psad_model": log_psa - log_volume,
        "log_volume_model": log_volume,
    }


def average_features(
    networks: Sequence[NetworkNumbers], age: float | None, psa: float | None
) -> dict[str, float]:
    """Mean over the networks of each transformed input."""
    if not networks:
        raise CaseScoreError("no network outputs")
    rows = [network_features(n, age, psa) for n in networks]
    return {k: float(np.mean([r[k] for r in rows])) for k in FEATURES}


@dataclass(frozen=True)
class Equation:
    """One fitted logistic equation as plain numbers.

    ``log-odds = intercept + sum(coef * (x - mean) / scale)``. ``x`` is the inputs in ``features``
    order with missing values replaced by ``medians``, followed by one 0/1 "was missing" flag for
    each input in ``flags``.
    """

    features: tuple[str, ...]
    medians: tuple[float, ...]
    flags: tuple[str, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    coefs: tuple[float, ...]
    intercept: float

    def __post_init__(self) -> None:
        n = len(self.features) + len(self.flags)
        if len(self.medians) != len(self.features) or {
            len(self.means),
            len(self.scales),
            len(self.coefs),
        } != {n}:
            raise CaseScoreError("equation with inconsistent lengths")
        if not set(self.features) <= set(FEATURES) or not set(self.flags) <= set(self.features):
            raise CaseScoreError("equation with unknown inputs")
        numbers = (*self.medians, *self.means, *self.scales, *self.coefs, self.intercept)
        if not all(math.isfinite(v) for v in numbers) or min(self.scales) <= 0:
            raise CaseScoreError("equation with unusable numbers")

    def logit(self, features: Mapping[str, float]) -> float:
        """Log-odds for one study."""
        raw = np.array([features[f] for f in self.features], dtype=np.float64)
        flags = [float(math.isnan(features[f])) for f in self.flags]
        filled = np.where(np.isnan(raw), np.array(self.medians), raw)
        x = np.concatenate([filled, flags])
        z = (x - np.array(self.means)) / np.array(self.scales)
        return float(z @ np.array(self.coefs) + self.intercept)

    @classmethod
    def from_pipeline(cls, pipeline: Any, features: Sequence[str]) -> Equation:
        """Read the numbers out of a fitted ``clinical.baseline.make_model`` pipeline."""
        imputer, scaler, logistic = (step for _, step in pipeline.steps)
        names = tuple(features)
        indicator = imputer.indicator_
        flags = () if indicator is None else tuple(names[i] for i in indicator.features_)
        return cls(
            features=names,
            medians=tuple(float(v) for v in imputer.statistics_),
            flags=flags,
            means=tuple(float(v) for v in scaler.mean_),
            scales=tuple(float(v) for v in scaler.scale_),
            coefs=tuple(float(v) for v in logistic.coef_[0]),
            intercept=float(logistic.intercept_[0]),
        )

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Equation:
        """Inverse of ``dataclasses.asdict``."""
        kw: dict[str, Any] = {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}
        return cls(**kw)


@dataclass(frozen=True)
class Scale:
    """Platt slope and intercept of one score and its cut-offs on the log-odds."""

    a: float
    b: float
    cutoffs: dict[str, float]

    def __post_init__(self) -> None:
        if not (math.isfinite(self.a) and math.isfinite(self.b) and self.a > 0):
            raise CaseScoreError("calibration slope must be positive and finite")
        if not all(math.isfinite(v) for v in self.cutoffs.values()):
            raise CaseScoreError("a cut-off is not finite")

    def probability(self, logit: float) -> float:
        """Calibrated probability of csPCa."""
        return 0.5 * (1.0 + math.tanh(0.5 * (self.a * logit + self.b)))


@dataclass(frozen=True)
class CaseScore:
    """One score of one study."""

    score: str  # MRI_ONLY or MULTIMODAL
    equation: str  # the equation that was applied
    logit: float
    probability: float
    called: dict[str, bool]  # cut-off name -> at or above it


@dataclass(frozen=True)
class CaseScorer:
    """Both frozen equations with their calibration and cut-offs."""

    equations: dict[str, Equation]
    scales: dict[str, Scale]
    top_k_fraction: float
    fitted_on: dict[str, Any]

    def __post_init__(self) -> None:
        if set(self.equations) != {IMAGE_EQUATION, MULTIMODAL_EQUATION}:
            raise CaseScoreError("exactly the two equations of ADR-0015 are needed")
        if set(self.scales) != {MRI_ONLY, MULTIMODAL}:
            raise CaseScoreError("both scores need a calibration")
        if not set(self.equations[IMAGE_EQUATION].features) <= set(IMAGE_FEATURES):
            raise CaseScoreError("the MRI-only equation must use image inputs only")

    def score(
        self, networks: Sequence[NetworkNumbers], age: float | None, psa: float | None
    ) -> dict[str, CaseScore]:
        """Both scores of one study; ``None`` or NaN = missing."""
        x = average_features(networks, age, psa)
        image = self.equations[IMAGE_EQUATION].logit(x)
        fallback = math.isnan(x["log_psa"])
        main = image if fallback else self.equations[MULTIMODAL_EQUATION].logit(x)
        return {
            MRI_ONLY: self._finish(MRI_ONLY, IMAGE_EQUATION, image),
            MULTIMODAL: self._finish(
                MULTIMODAL, IMAGE_EQUATION if fallback else MULTIMODAL_EQUATION, main
            ),
        }

    def _finish(self, name: str, equation: str, logit: float) -> CaseScore:
        scale = self.scales[name]
        called = {k: logit >= t for k, t in scale.cutoffs.items()}
        return CaseScore(name, equation, logit, scale.probability(logit), called)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dict (floats keep full precision)."""
        return {"schema": SCHEMA, **asdict(self)}

    def save(self, path: Path) -> None:
        """Write the equations file."""
        path.write_text(json.dumps(self.to_dict(), indent=1, sort_keys=True, allow_nan=False))

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> CaseScorer:
        """Inverse of :meth:`to_dict`; refuses another schema."""
        if d.get("schema") != SCHEMA:
            raise CaseScoreError(f"unsupported equations schema {d.get('schema')!r}")
        return cls(
            equations={k: Equation.from_dict(v) for k, v in d["equations"].items()},
            scales={k: Scale(**v) for k, v in d["scales"].items()},
            top_k_fraction=float(d["top_k_fraction"]),
            fitted_on=dict(d["fitted_on"]),
        )

    @classmethod
    def load(cls, path: Path) -> CaseScorer:
        """Read a file written by :meth:`save`."""
        return cls.from_dict(json.loads(path.read_text()))
