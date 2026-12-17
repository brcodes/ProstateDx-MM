"""Load a model bundle (``model.onnx`` + ``bundle.json``) and run it with ONNX Runtime (CPU).

No torch here: the serve image does not install it. The bundle format is written by
:func:`prostatedx.export.onnx.write_bundle`.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk

from prostatedx.preprocess.config import PREPROCESS_VERSION, PreprocessConfig
from prostatedx.utils.logging import get_logger, log_fields

log = get_logger(__name__)

SUPPORTED_SCHEMA = 1
GLAND_THRESHOLD = 0.5


class BundleError(RuntimeError):
    """The bundle is missing, corrupt, or incompatible with this code."""


@dataclass(frozen=True)
class RawOutputs:
    """One forward pass. Maps are (z, y, x) float32 on the crop grid."""

    lesion_prob: np.ndarray
    gland_prob: np.ndarray
    gland_volume_ml: float
    psad: float | None
    case_logit: float


def stable_sigmoid(z: float) -> float:
    """1 / (1 + e^-z) without overflow for large |z|."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _preprocess_config(d: dict[str, Any]) -> PreprocessConfig:
    names = {f.name for f in fields(PreprocessConfig)}
    kw = {k: v for k, v in d.items() if k in names}
    for k in ("spacing_zyx", "crop_zyx", "clip_percentiles"):
        if k in kw:
            kw[k] = tuple(kw[k])
    return PreprocessConfig(**kw)


class ModelBundle:
    """A loaded, hash-verified bundle with an ONNX Runtime session."""

    def __init__(self, directory: Path, meta: dict[str, Any], session: Any) -> None:
        self.directory = directory
        self.meta = meta
        self.session = session
        self.preprocess = _preprocess_config(meta["preprocess"])

    @classmethod
    def load(cls, directory: Path, *, intra_op_threads: int = 0) -> ModelBundle:
        """Read ``bundle.json``, verify the ONNX file's sha256 and open a CPU session.

        Raises:
            BundleError: missing files, unknown schema, hash mismatch, or a preprocessing
                version other than this code's (the model would see different tensors).
        """
        import onnxruntime as ort

        meta_path = directory / "bundle.json"
        if not meta_path.is_file():
            raise BundleError(f"no bundle.json in {directory}")
        meta = json.loads(meta_path.read_text())
        if meta.get("schema") != SUPPORTED_SCHEMA:
            raise BundleError(f"unsupported bundle schema {meta.get('schema')!r}")
        onnx_path = directory / str(meta["onnx_file"])
        if not onnx_path.is_file():
            raise BundleError(f"missing {onnx_path.name}")
        digest = _sha256(onnx_path)
        if digest != meta["onnx_sha256"]:
            raise BundleError("model.onnx sha256 does not match bundle.json")
        pre_version = meta["preprocess"].get("version")
        if pre_version != PREPROCESS_VERSION:
            raise BundleError(
                f"bundle was made with preprocessing {pre_version}; this code is "
                f"{PREPROCESS_VERSION}"
            )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_op_threads
        opts.log_severity_level = 3
        session = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        log.info(
            "bundle loaded",
            extra=log_fields(model=meta["model_name"], trained=meta["trained"], sha256=digest[:12]),
        )
        return cls(directory, meta, session)

    # ------------------------------------------------------------------ properties
    @property
    def name(self) -> str:
        return str(self.meta["model_name"])

    @property
    def trained(self) -> bool:
        return bool(self.meta["trained"])

    @property
    def voxel_volume_ml(self) -> float:
        z, y, x = self.preprocess.spacing_zyx
        return z * y * x / 1000.0

    # ------------------------------------------------------------------ inference
    def run(self, image: np.ndarray, age: float | None, psa: float | None) -> RawOutputs:
        """One forward pass on a (3, z, y, x) normalized crop. None = missing."""
        if image.shape[1:] != tuple(self.preprocess.crop_zyx) or image.shape[0] != 3:
            raise ValueError(f"image shape {image.shape} does not match the bundle crop")
        feeds = {
            "image": np.ascontiguousarray(image[None], dtype=np.float32),
            "age": np.array([np.nan if age is None else age], dtype=np.float32),
            "psa": np.array([np.nan if psa is None else psa], dtype=np.float32),
        }
        names = list(self.meta["outputs"])
        out = dict(zip(names, self.session.run(names, feeds), strict=True))
        psad = float(out["psad"][0])
        return RawOutputs(
            lesion_prob=np.asarray(out["lesion_prob"][0], dtype=np.float32),
            gland_prob=np.asarray(out["gland_prob"][0], dtype=np.float32),
            gland_volume_ml=float(out["gland_volume_ml"][0]),
            psad=None if math.isnan(psad) else psad,
            case_logit=float(out["case_logit"][0]),
        )

    def gland_predictor(self, x: np.ndarray, reference: sitk.Image) -> np.ndarray:
        """Pass-1 gland mask for two-pass cropping (the gland head ignores clinical inputs)."""
        del reference
        return (self.run(x, None, None).gland_prob > GLAND_THRESHOLD).astype(np.uint8)

    @property
    def lesion_threshold(self) -> str | float:
        """Lesion-extraction threshold recorded in the bundle (default: the evaluation's)."""
        from prostatedx.evaluate.detection import EXTRACTION_THRESHOLD

        value = (self.meta.get("lesion_extraction") or {}).get("threshold", EXTRACTION_THRESHOLD)
        return value if isinstance(value, str) else float(value)

    def calibrate(self, logit: float) -> float | None:
        """Platt-calibrated probability, or None if the bundle carries no calibration."""
        cal = self.meta.get("calibration")
        if not cal:
            return None
        return stable_sigmoid(float(cal["a"]) * logit + float(cal["b"]))

    def operating_points(self) -> list[dict[str, Any]]:
        """Pre-specified operating points on the calibrated probability."""
        return list(self.meta.get("operating_points") or [])
