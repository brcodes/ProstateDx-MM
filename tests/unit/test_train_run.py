"""End to end on CPU: Hydra config -> fast_dev_run fit -> OOF CSV, provenance and MLflow."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlflow
import pytest
import torch
from lightning.fabric.plugins.io.torch_io import TorchCheckpointIO

from prostatedx.train.run import (
    NonFiniteLossError,
    ReplaceCheckpointIO,
    StopOnNonFiniteLoss,
    compose_config,
    plan_cost,
    train,
)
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


@pytest.mark.parametrize("experiment", ["mm_fold0", "img_fold0", "gpu_timing", "bringup"])
def test_experiment_configs_compose_and_estimate(experiment: str) -> None:
    cfg = compose_config(experiment)
    assert cfg.optim.max_epochs == cfg.trainer.max_epochs
    est = plan_cost(cfg)
    assert est.n_train > 0 and est.gpu == cfg.modal.gpu
    if experiment != "bringup":
        assert est.n_val > 0 and cfg.data.source == "preprocessed"


def test_named_run_resumes_from_its_last_checkpoint(tmp_path: Path) -> None:
    """A preempted Modal job restarts with the same run name and continues, not from scratch."""
    args = [f"paths.data={tmp_path}", "run_name=r1", "tracking.enabled=true", *TINY]
    args = [a for a in args if "fast_dev_run" not in a] + [
        "trainer.fast_dev_run=false",
        "trainer.max_epochs=4",
        "trainer.check_val_every_n_epoch=2",
        "checkpoint.every_n_epochs=2",
    ]
    stop = pytest.MonkeyPatch()
    real = StopOnNonFiniteLoss.on_train_epoch_end

    def preempt(self: Any, trainer: Any, pl_module: Any) -> None:
        if trainer.current_epoch == 2:
            raise RuntimeError("preempted")
        real(self, trainer, pl_module)

    stop.setattr(StopOnNonFiniteLoss, "on_train_epoch_end", preempt)
    with pytest.raises(RuntimeError, match="preempted"):
        train(compose_config("scratch", args), "scratch")
    stop.undo()
    ckpts = tmp_path / "runs" / "train" / "scratch" / "r1" / "checkpoints"
    assert torch.load(ckpts / "last.ckpt", weights_only=False)["epoch"] == 1

    first = json.loads((ckpts.parent / "provenance.json").read_text())
    mlflow_id = json.loads((ckpts.parent / "mlflow.json").read_text())["run_id"]

    out = train(compose_config("scratch", args), "scratch")
    assert out == ckpts.parent
    assert [p.name for p in ckpts.iterdir()] == ["last.ckpt"]  # no second "last-v1"
    assert torch.load(ckpts / "last.ckpt", weights_only=False)["global_step"] == 8  # 4 epochs x 2
    prov = json.loads((out / "provenance.json").read_text())
    assert [r["from_checkpoint"] for r in prov["resumed"]] == [True]
    timing = json.loads((out / "timing.json").read_text())
    assert timing["n_steps"] == 4 and timing["sec_per_step_wall"] > 0  # epochs 2-3 only
    with (out / "oof.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 2

    assert prov["run_name"] == "r1" and prov["created_utc"] == first["created_utc"]
    assert json.loads((out / "mlflow.json").read_text())["run_id"] == mlflow_id
    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{tmp_path}/mlflow/mlflow.db")
    steps = {m.step for m in client.get_metric_history(mlflow_id, "train/loss")}
    assert len(steps) == 4  # one run holds the epochs before and after the restart

    (out / "oof.csv").unlink()  # preempted between the last epoch and the predictions
    train(compose_config("scratch", args), "scratch")
    assert (out / "oof.csv").exists()
    assert json.loads((out / "timing.json").read_text()) == timing  # not wiped by the restart
    assert torch.load(ckpts / "last.ckpt", weights_only=False)["global_step"] == 8

    with pytest.raises(ValueError, match="belongs to another run"):
        train(compose_config("scratch", [*args, "seed=1"]), "scratch")


def test_final_epoch_is_saved_between_checkpoint_intervals(tmp_path: Path) -> None:
    args = [a for a in TINY if "fast_dev_run" not in a]
    args += [f"paths.data={tmp_path}", "trainer.fast_dev_run=false", "trainer.max_epochs=3"]
    out = train(compose_config("scratch", [*args, "checkpoint.every_n_epochs=2"]), "scratch")
    ckpt = torch.load(out / "checkpoints" / "last.ckpt", weights_only=False)
    assert ckpt["global_step"] == 3 * 2  # 3 epochs of 2 batches, not the epoch-2 restart point


def test_only_divergence_stops_the_run() -> None:
    trainer: Any = SimpleNamespace(current_epoch=3)
    net: Any = torch.nn.Linear(2, 1)
    nan, one = {"loss": torch.tensor(float("nan"))}, {"loss": torch.tensor(1.0)}

    def epoch(cb: StopOnNonFiniteLoss, outs: list[dict[str, torch.Tensor]]) -> None:
        cb.on_train_epoch_start(trainer, net)
        for i, o in enumerate(outs):
            cb.on_train_batch_end(trainer, net, o, None, i)
        cb.on_train_epoch_end(trainer, net)

    cb = StopOnNonFiniteLoss(max_consecutive=3)
    epoch(cb, [one, nan, nan, one, nan])  # isolated overflows: the scaler skips those steps
    with pytest.raises(NonFiniteLossError, match="3 batches in a row"):
        epoch(cb, [one, nan, nan, nan])
    with torch.no_grad():
        net.weight[0, 0] = float("inf")
    with pytest.raises(NonFiniteLossError, match="weights"):
        epoch(cb, [one])


def test_interrupted_checkpoint_write_keeps_the_previous_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    io, path = ReplaceCheckpointIO(), tmp_path / "last.ckpt"
    io.save_checkpoint({"epoch": 1}, path)

    def cut_off(self: Any, checkpoint: Any, p: Any, storage_options: Any = None) -> None:
        Path(p).write_bytes(b"half")
        raise KeyboardInterrupt

    monkeypatch.setattr(TorchCheckpointIO, "save_checkpoint", cut_off)
    with pytest.raises(KeyboardInterrupt):
        io.save_checkpoint({"epoch": 2}, path)
    assert torch.load(path)["epoch"] == 1
