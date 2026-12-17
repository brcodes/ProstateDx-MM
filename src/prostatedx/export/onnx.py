"""ONNX export of ProstateDx-MM plus the model bundle the service loads.

The exported graph is :class:`InferenceGraph`: the network in eval mode with sigmoid applied,
so the service needs no torch. Inputs and outputs (B = 1, Z/Y/X = the preprocessing crop, axis
order z, y, x, spacing ``ModelConfig.spacing_zyx`` mm):

====================  ===============  ===========================================
name                  shape            meaning
====================  ===============  ===========================================
``image``             (1, 3, Z, Y, X)  float32, channels T2W, ADC, HBV (normalized)
``age``               (1,)             years, NaN = missing
``psa``               (1,)             ng/mL, NaN = missing
``lesion_prob``       (1, Z, Y, X)     csPCa voxel probability (head A)
``gland_prob``        (1, Z, Y, X)     whole-gland voxel probability (head B)
``gland_volume_ml``   (1,)             soft gland volume, mL
``psad``              (1,)             PSA / volume, ng/mL^2 (NaN if PSA missing)
``case_logit``        (1,)             uncalibrated case logit (head C)
====================  ===============  ===========================================

Platt calibration and operating points stay outside the graph, in ``bundle.json``, because
they are fitted after training on out-of-fold predictions (``train.calibration``).

A bundle is a directory with ``model.onnx`` and ``bundle.json`` (schema
:data:`BUNDLE_SCHEMA`). ``trained: false`` marks a randomly initialised model: the service
then says on every response that its outputs are meaningless.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from prostatedx.evaluate.detection import EXTRACTION_THRESHOLD
from prostatedx.models.prostatedx_mm import ModelConfig, ProstateDxMM
from prostatedx.preprocess.config import PreprocessConfig
from prostatedx.preprocess.sidecar import code_version
from prostatedx.utils.logging import get_logger, log_fields

log = get_logger(__name__)

BUNDLE_SCHEMA = 1
INPUT_NAMES: tuple[str, ...] = ("image", "age", "psa")
OUTPUT_NAMES: tuple[str, ...] = (
    "lesion_prob",
    "gland_prob",
    "gland_volume_ml",
    "psad",
    "case_logit",
)
#: ONNX opset for the dynamo exporter (torch 2.15 default is 18; pinned so bundles are stable).
OPSET = 18
WEIGHTS_LICENSE = "CC-BY-NC-4.0"  # PI-CAI images and labels are CC BY-NC 4.0 (hard rule 10)


class InferenceGraph(nn.Module):
    """Eval-mode network with probabilities as outputs (see the module docstring table)."""

    def __init__(self, net: ProstateDxMM) -> None:
        super().__init__()
        self.net = net

    def forward(
        self, image: Tensor, age: Tensor, psa: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Return (lesion_prob, gland_prob, gland_volume_ml, psad, case_logit)."""
        out = self.net(image, age, psa)
        probs = torch.sigmoid(out.seg_logits)
        return probs[:, 0], probs[:, 1], out.gland_volume_ml, out.psad, out.case_logit


def sha256_file(path: Path) -> str:
    """sha256 of a file's bytes."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_crop(cfg: ModelConfig, crop_zyx: tuple[int, int, int]) -> None:
    """Raise if the crop is not divisible by the network's total stride per axis."""
    for n, d in zip(crop_zyx, cfg.divisor_zyx, strict=True):
        if n % d:
            raise ValueError(
                f"crop {crop_zyx} is not divisible by the stride product {cfg.divisor_zyx}"
            )


def example_inputs(
    crop_zyx: tuple[int, int, int], seed: int = 0, *, psa_missing: bool = False
) -> tuple[Tensor, Tensor, Tensor]:
    """Deterministic example inputs (normal image noise, age 65, PSA 8 ng/mL or NaN)."""
    g = torch.Generator().manual_seed(seed)
    image = torch.randn((1, 3, *crop_zyx), generator=g)
    age = torch.tensor([65.0])
    psa = torch.tensor([float("nan") if psa_missing else 8.0])
    return image, age, psa


def export_onnx(net: ProstateDxMM, path: Path, crop_zyx: tuple[int, int, int]) -> Path:
    """Export ``net`` (put in eval mode) to ``path`` with static shapes (batch 1, the crop).

    Uses the torch.export-based exporter (``dynamo=True``, the torch 2.15 default) with all
    weights inside the one file. The exporter's progress lines on stdout are swallowed.
    """
    check_crop(net.cfg, crop_zyx)
    graph = InferenceGraph(net).eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
        torch.onnx.export(
            graph,
            example_inputs(crop_zyx),
            str(path),
            input_names=list(INPUT_NAMES),
            output_names=list(OUTPUT_NAMES),
            opset_version=OPSET,
            dynamo=True,
            external_data=False,
        )
    log.info(
        "onnx exported",
        extra=log_fields(seconds=round(time.perf_counter() - t0, 2), mb=_mb(path)),
    )
    return path


def _mb(path: Path) -> float:
    return round(path.stat().st_size / 1e6, 2)


@dataclass(frozen=True)
class ParityReport:
    """Torch-vs-ONNX Runtime agreement over all probes.

    ``max_excess`` is the largest ``|onnx - torch| - rtol * |torch|`` per output; an output
    passes when it is <= ``atol`` (numpy ``allclose`` semantics). The relative term matters for
    the gland volume, a float32 sum over ~10^6 voxels.
    """

    max_abs_diff: dict[str, float]
    max_excess: dict[str, float]
    n_probes: int
    atol: float
    rtol: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dict."""
        return asdict(self)


def check_parity(
    net: ProstateDxMM,
    onnx_path: Path,
    crop_zyx: tuple[int, int, int],
    *,
    n_probes: int = 2,
    atol: float = 1e-4,
    rtol: float = 1e-4,
) -> ParityReport:
    """Run torch and ONNX Runtime (CPU) on the same inputs and compare every output.

    Probes alternate PSA present / missing, so the NaN path of the clinical branch is covered.
    NaN must match NaN exactly (same positions).
    """
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    graph = InferenceGraph(net).eval()
    worst = dict.fromkeys(OUTPUT_NAMES, 0.0)
    excess = dict.fromkeys(OUTPUT_NAMES, float("-inf"))
    for i in range(n_probes):
        inputs = example_inputs(crop_zyx, seed=i, psa_missing=bool(i % 2))
        with torch.no_grad():
            ref = [t.numpy() for t in graph(*inputs)]
        feeds = {k: v.numpy() for k, v in zip(INPUT_NAMES, inputs, strict=True)}
        got = sess.run(list(OUTPUT_NAMES), feeds)
        for name, a, b in zip(OUTPUT_NAMES, got, ref, strict=True):
            a = np.asarray(a)
            if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
                worst[name] = excess[name] = float("inf")
                continue
            finite = ~np.isnan(b)
            if finite.any():
                diff = np.abs(a[finite] - b[finite])
                worst[name] = max(worst[name], float(np.max(diff)))
                rel = diff - rtol * np.abs(b[finite])
                excess[name] = max(excess[name], float(np.max(rel)))
    excess = {k: (0.0 if v == float("-inf") else v) for k, v in excess.items()}
    passed = all(v <= atol for v in excess.values())
    return ParityReport(worst, excess, n_probes, atol, rtol, passed)


def write_bundle(
    net: ProstateDxMM,
    out_dir: Path,
    *,
    preprocess: PreprocessConfig | None = None,
    trained: bool,
    model_name: str,
    calibration: dict[str, float] | None = None,
    operating_points: list[dict[str, Any]] | None = None,
    source: dict[str, Any] | None = None,
    parity_probes: int = 2,
    lesion_threshold: str | float = EXTRACTION_THRESHOLD,
) -> dict[str, Any]:
    """Export ``net`` to ``out_dir/model.onnx``, check parity and write ``bundle.json``.

    Args:
        net: the network (eval mode is set here).
        preprocess: the preprocessing settings the model was trained with; the service uses
            exactly these (default :class:`PreprocessConfig`).
        trained: False for a randomly initialised model (dummy bundle for service tests/demo).
        model_name: short name shown in responses, e.g. ``mm_fold0-seed0`` or ``dummy-untrained``.
        calibration: Platt ``{"a": ..., "b": ...}`` fitted on out-of-fold logits, or None.
        operating_points: ``[{"name": ..., "threshold": ..., "source": ...}]`` on the calibrated
            probability, fixed on OOF predictions per the SAP, or None.
        source: provenance of the weights (checkpoint path/hash, MLflow run ID).
        lesion_threshold: ``extract_lesion_candidates`` threshold the service uses. Default:
            the evaluation's (``evaluate.detection.EXTRACTION_THRESHOLD``), so served lesions
            are the scored lesions. A random-init bundle uses ``dynamic-fast``, because
            ``dynamic`` loops over every blob of a noise map and takes minutes.

    Raises:
        RuntimeError: if torch and ONNX Runtime disagree beyond tolerance (no bundle.json is
            written then).
    """
    pre = preprocess or PreprocessConfig()
    if tuple(pre.spacing_zyx) != tuple(net.cfg.spacing_zyx):
        raise ValueError(
            f"model spacing {net.cfg.spacing_zyx} != preprocessing spacing {pre.spacing_zyx}"
        )
    onnx_path = export_onnx(net, out_dir / "model.onnx", pre.crop_zyx)
    parity = check_parity(net, onnx_path, pre.crop_zyx, n_probes=parity_probes)
    if not parity.passed:
        raise RuntimeError(f"ONNX parity failed: {parity.max_abs_diff}")
    bundle: dict[str, Any] = {
        "schema": BUNDLE_SCHEMA,
        "model_name": model_name,
        "trained": trained,
        "onnx_file": onnx_path.name,
        "onnx_sha256": sha256_file(onnx_path),
        "onnx_opset": OPSET,
        "inputs": list(INPUT_NAMES),
        "outputs": list(OUTPUT_NAMES),
        "clinical_branch": net.cfg.clinical,
        "model_config": json.loads(json.dumps(asdict(net.cfg))),
        "preprocess": pre.to_dict(),
        "calibration": calibration,
        "operating_points": operating_points or [],
        "lesion_extraction": {"threshold": lesion_threshold},
        "parity": parity.to_dict(),
        "weights_license": WEIGHTS_LICENSE,
        "source": source or {},
        "code": code_version(),
        "torch_version": torch.__version__,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "bundle.json").write_text(json.dumps(bundle, indent=1, sort_keys=True) + "\n")
    log.info(
        "bundle written",
        extra=log_fields(model=model_name, trained=trained, parity=parity.max_abs_diff),
    )
    return bundle
