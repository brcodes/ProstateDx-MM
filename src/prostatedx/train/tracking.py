"""MLflow tracking with automatic provenance (CLAUDE.md "Every run is reproducible").

Each training run logs, before any step runs: the resolved Hydra config, the seed, the git SHA
and dirty flag, the ``picai_labels`` and ``picai_baseline`` commits, the split-manifest sha256
and the dataset fingerprint (sha256 over the study keys and WS2 image hashes actually loaded).
The same record is written as ``provenance.json`` in the run directory, so a run is citable by
MLflow run ID or by output path (hard rule 7).

Backend: SQLite (``sqlite:///<data>/mlflow/mlflow.db``), artifacts under
``<data>/mlflow/artifacts``; MLflow 3 refuses the plain file store unless opted in. Telemetry is
disabled in :mod:`prostatedx` (no outbound calls).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from lightning.pytorch.loggers import MLFlowLogger
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from prostatedx.utils import provenance


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten a nested dict to ``a.b.c`` keys (MLflow params are flat strings)."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, f"{key}."))
        else:
            out[key] = v
    return out


def make_logger(
    tracking_uri: str,
    artifact_location: str | None,
    experiment: str,
    run_name: str,
    prov: dict[str, Any],
    run_id: str | None = None,
) -> MLFlowLogger:
    """An MLflow logger whose run is tagged with the provenance record.

    ``run_id`` continues an earlier run (a job restarted after preemption). If the database does
    not hold it (interrupted before its first backup), a new run is started.
    """
    if run_id is not None:
        try:
            MlflowClient(tracking_uri).get_run(run_id)
        except MlflowException:
            run_id = None
    tags = {f"prov.{k}": str(v) for k, v in prov.items() if not isinstance(v, dict)}
    tags["research_use_only"] = "true"
    return MLFlowLogger(
        experiment_name=f"prostatedx/{experiment}",
        run_name=run_name,
        tracking_uri=tracking_uri,
        artifact_location=artifact_location,
        tags=tags,
        run_id=run_id,
    )


def run_provenance(
    experiment: str,
    seed: int,
    cfg: dict[str, Any],
    data_summary: dict[str, Any],
    fingerprint: str,
) -> dict[str, Any]:
    """Provenance record for a training run (see module docstring)."""
    return provenance.collect(
        experiment,
        seed,
        {"dataset_fingerprint": fingerprint, "data_summary": data_summary, "config": cfg},
    )


def write_json(path: Path, obj: Any) -> None:
    """Write ``obj`` as indented JSON."""
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n")
