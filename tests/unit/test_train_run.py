"""End to end on CPU: Hydra config -> fast_dev_run fit -> OOF CSV, provenance and MLflow."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import mlflow
import pytest

from prostatedx.train.run import compose_config, plan_cost, train
from prostatedx.utils import provenance

TINY = [
    "data.synthetic.n=4",
    "data.synthetic.shape_zyx=[8,64,64]",
    "model.filters=[4,8,8,8,8,8]",
    "model.clinical_hidden=8",
    "model.img_embed=8",
    "model.fusion_hidden=8",
    "trainer.fast_dev_run=1",
]


def test_scratch_fast_dev_run_writes_provenance_oof_and_mlflow(tmp_path: Path) -> None:
    cfg = compose_config("scratch", [f"paths.data={tmp_path}", "tracking.enabled=true", *TINY])
    out = train(cfg, "scratch")
    prov = json.loads((out / "provenance.json").read_text())
    assert prov["experiment"] == "scratch" and len(prov["dataset_fingerprint"]) == 64
    assert prov["config"]["data"]["source"] == "synthetic"
    assert len(prov["picai_labels_commit"]) == 40
    with (out / "oof.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2 and {"case_logit", "gland_volume_ml", "psad_model"} <= set(rows[0])
    run_id = json.loads((out / "mlflow.json").read_text())["run_id"]
    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{tmp_path}/mlflow/mlflow.db")
    run = client.get_run(run_id)
    assert run.data.tags["prov.git_sha"] == prov["git_sha"]
    assert run.data.tags["research_use_only"] == "true"
    assert run.data.params["model.clinical"] == "True"
    names = {a.path for a in client.list_artifacts(run_id)}
    assert {"provenance.json", "oof.csv", "timing.json"} <= names


def test_image_only_variant_runs(tmp_path: Path) -> None:
    cfg = compose_config("scratch", [f"paths.data={tmp_path}", "model.clinical=false", *TINY])
    out = train(cfg, "scratch")
    with (out / "oof.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert rows and all(r["psa_used"] == "False" for r in rows)  # no clinical branch


def test_non_scratch_refuses_dirty_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(provenance, "git_dirty", lambda: True)
    cfg = compose_config("scratch", [f"paths.data={tmp_path}", *TINY])
    with pytest.raises(provenance.DirtyTreeError):
        train(cfg, "mm_fold0")


def test_bad_input_shape_is_rejected(tmp_path: Path) -> None:
    cfg = compose_config(
        "scratch", [f"paths.data={tmp_path}", *TINY, "data.synthetic.shape_zyx=[8,40,40]"]
    )
    with pytest.raises(ValueError, match="divisible"):
        train(cfg, "scratch")


@pytest.mark.parametrize("experiment", ["mm_fold0", "img_fold0", "bringup"])
def test_experiment_configs_compose_and_estimate(experiment: str) -> None:
    cfg = compose_config(experiment)
    assert cfg.optim.max_epochs == cfg.trainer.max_epochs
    est = plan_cost(cfg)
    assert est.n_train > 0 and est.gpu == cfg.modal.gpu
    if experiment != "bringup":
        assert est.n_val > 0 and cfg.data.source == "preprocessed"
