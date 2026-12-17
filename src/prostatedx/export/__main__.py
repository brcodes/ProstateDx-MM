"""Export a model bundle (ONNX + bundle.json) for the service.

Usage::

    # untrained, randomly initialised model: service tests and the PACS demo only
    python -m prostatedx.export --random-init --out $PROSTATEDX_DATA/models/dummy-untrained
    # a trained Lightning checkpoint (after GATE 5; calibration and operating points from OOF)
    python -m prostatedx.export --checkpoint last.ckpt --preprocess <training sidecar>.json \\
        --calibration platt.json --operating-points op.json --name mm-v1 \\
        --out $PROSTATEDX_DATA/models/mm-v1
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import fields
from pathlib import Path
from typing import Any

from prostatedx.evaluate.detection import EXTRACTION_THRESHOLD
from prostatedx.export.onnx import sha256_file, write_bundle
from prostatedx.models.prostatedx_mm import ModelConfig, ProstateDxMM
from prostatedx.preprocess.config import PREPROCESS_VERSION, PreprocessConfig
from prostatedx.utils.logging import get_logger, log_fields
from prostatedx.utils.seeding import seed_everything

log = get_logger(__name__)


def _load_checkpoint(path: Path) -> ProstateDxMM:
    from prostatedx.train.module import ProstateDxModule

    module = ProstateDxModule.load_from_checkpoint(str(path), map_location="cpu")
    return module.net


def load_preprocess_config(path: Path) -> PreprocessConfig:
    """PreprocessConfig from a sidecar (``config`` block) or a bare config JSON.

    Raises if the version differs from this code's: the service would refuse the bundle anyway.
    """
    doc = json.loads(path.read_text())
    doc = doc.get("config", doc)
    names = {f.name for f in fields(PreprocessConfig)}
    unknown = set(doc) - names
    if unknown:
        raise ValueError(f"unknown preprocessing keys {sorted(unknown)}")
    missing = names - set(doc)
    if missing:  # never fall back to defaults: they may not be what the model was trained on
        raise ValueError(f"incomplete preprocessing settings, missing {sorted(missing)}")
    kw: dict[str, Any] = {k: tuple(v) if isinstance(v, list) else v for k, v in doc.items()}
    cfg = PreprocessConfig(**kw)
    if cfg.version != PREPROCESS_VERSION:
        raise ValueError(f"preprocessing {cfg.version} != code {PREPROCESS_VERSION}")
    return cfg


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--random-init", action="store_true", help="untrained model (dummy bundle)")
    src.add_argument("--checkpoint", type=Path, help="Lightning checkpoint of a trained run")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", default=None, help="model name (default: dummy-untrained)")
    ap.add_argument(
        "--preprocess",
        type=Path,
        help="preprocessing settings the model was trained on: a sidecar JSON of its training "
        "data (its `config` block) or a PreprocessConfig JSON. Required with --checkpoint.",
    )
    ap.add_argument("--calibration", type=Path, help="PlattCalibrator JSON (train.calibration)")
    ap.add_argument("--operating-points", type=Path, help="JSON list of operating points")
    ap.add_argument("--mlflow-run-id", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    if args.checkpoint and not args.preprocess:
        ap.error("--checkpoint needs --preprocess (the training data's preprocessing settings)")
    seed_everything(args.seed)
    source: dict[str, object]
    if args.random_init:
        net = ProstateDxMM(ModelConfig())
        source = {"kind": "random-init", "seed": args.seed}
        name = args.name or "dummy-untrained"
    else:
        net = _load_checkpoint(args.checkpoint)
        source = {
            "kind": "checkpoint",
            "checkpoint_sha256": sha256_file(args.checkpoint),
            "mlflow_run_id": args.mlflow_run_id,
        }
        name = args.name or args.checkpoint.stem
    calibration = None
    if args.calibration:
        doc = json.loads(args.calibration.read_text())
        calibration = {"a": float(doc["a"]), "b": float(doc["b"])}
    ops = json.loads(args.operating_points.read_text()) if args.operating_points else None
    bundle = write_bundle(
        net,
        args.out,
        preprocess=load_preprocess_config(args.preprocess) if args.preprocess else None,
        trained=not args.random_init,
        model_name=name,
        calibration=calibration,
        operating_points=ops,
        source=source,
        # a noise map makes "dynamic" extraction take minutes; trained bundles use the eval's
        lesion_threshold="dynamic-fast" if args.random_init else EXTRACTION_THRESHOLD,
    )
    log.info("export done", extra=log_fields(out=str(args.out), sha256=bundle["onnx_sha256"]))


if __name__ == "__main__":
    main()
