"""Modal launcher. Modal only launches; every job runs the same image and package.

* ``hello_gpu`` (WS0) proves the image builds on Modal and sees a GPU.
* ``train`` (WS3) runs ``python -m prostatedx.train +experiment=<name>`` on a GPU with the
  preprocessed data on the ``prostatedx-data`` Volume mounted at ``/data``.

Cost guardrail (CLAUDE.md rule 11): ``train`` is a dry run unless ``--no-dry-run`` is passed.
It prints a cost estimate (``prostatedx.train.cost``); a job above 1 GPU-hour or $5 also needs
``--confirm-cost``, which is passed only after the user has agreed to that estimate. Every
function sets ``timeout=`` (``train``'s comes from the estimate x 1.5). Paid runs go in
``docs/COST_LEDGER.md``.

Usage (inside the dev container, ``make shell``)::

    modal run infra/modal_app.py::train --experiment=mm_fold0              # dry run
    modal run --detach infra/modal_app.py::train --experiment=mm_fold0 --no-dry-run [--confirm-cost]
    modal run infra/modal_app.py::upload_data [--dry-run]   # dev folds only (no fold 4)

Two things together keep a job alive if the Mac sleeps or loses its connection: ``--detach`` keeps
the app, and ``.spawn()`` keeps the call. Modal cancels a ``.remote()`` call within two minutes after
its caller disappears, detached or not (modal.com/docs/guide/function-invocation-methods; that ended
the first fold 1-3 runs on 31 Dec 2026). ``survival_probe`` tests it for real. Modal may preempt any
GPU job and restart it with the same input: ``train_remote`` gets a fixed ``run_name``, so the
restart continues from ``last.ckpt`` on the Volume instead of paying for the run twice.

Verified against modal 1.7.1 (``App.function(gpu=, timeout=, volumes=)``,
``Function.with_options(gpu=, timeout=)``, ``Volume.from_name(create_if_missing=)``,
``Image.from_dockerfile``; local-entrypoint bool params become ``--x/--no-x`` flags).
"""

from __future__ import annotations

import shlex
import shutil
import sqlite3
import subprocess
import threading
import time
from contextlib import closing
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
DATA_VOLUME = "prostatedx-data"
# The dev stage carries PyPI torch (CUDA-enabled wheels), so the same image trains on Modal.
# from_dockerfile has no `target`: it runs the LAST stage, so `dev` must stay last in the file.
image = modal.Image.from_dockerfile(REPO / "docker" / "Dockerfile", context_dir=REPO)
app = modal.App("prostatedx-mm", image=image)
data_volume = modal.Volume.from_name(DATA_VOLUME, create_if_missing=True)


@app.function(gpu="L4", timeout=300)
def hello_gpu() -> str:
    """Return nvidia-smi output and the package version from inside the project image."""
    import prostatedx

    smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False)
    return f"prostatedx {prostatedx.__version__}\n{smi.stdout or smi.stderr}"


@app.local_entrypoint()
def main() -> None:
    """``modal run infra/modal_app.py::main`` → hello_gpu."""
    print(hello_gpu.remote())  # noqa: T201


@app.function(cpu=0.125, timeout=600)
def survive(seconds: int) -> str:
    """Wait on a small CPU container; the reply proves that the call was not cancelled."""
    time.sleep(seconds)
    return f"alive after {seconds} s"


@app.local_entrypoint()
def survival_probe(seconds: int = 210) -> None:
    """Start ``survive`` the way ``train`` starts a job; ``scripts/train_folds.sh`` kills this client.

    Modal cancels the calls of a lost client within two minutes, so 210 s is long enough to tell.
    """
    call = survive.spawn(seconds)
    print(f"probe call {call.object_id}")  # noqa: T201
    print(call.get())  # noqa: T201


def _backup_db(src: Path, dest: Path) -> None:
    """Consistent copy of a live SQLite file (no-op until it exists)."""
    if not src.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    snap = src.with_suffix(".snapshot")
    with closing(sqlite3.connect(src)) as a, closing(sqlite3.connect(snap)) as b:
        a.backup(b)
    shutil.copy2(snap, tmp)
    tmp.replace(dest)


# GPU and timeout are placeholders, always replaced per job via ``with_options`` below. CPU and
# memory are what the cost estimate assumes (TRAIN_CPU_CORES, TRAIN_MEMORY_GIB; tested equal).
@app.function(gpu="L40S", cpu=8.0, memory=24 * 1024, timeout=600, volumes={"/data": data_volume})
def train_remote(
    experiment: str, overrides: list[str], git_sha: str, run_name: str
) -> dict[str, str]:
    """Run one training job in the image; the MLflow DB is backed up to the Volume.

    ``run_name`` is fixed by the launcher. After a preemption Modal calls this again with the same
    arguments, and training continues from the run's last checkpoint and MLflow DB.
    """
    import os

    env = {
        **os.environ,
        "PROSTATEDX_DATA": "/data",
        "PROSTATEDX_GIT_SHA": git_sha,
    }
    local_db = Path("/tmp/mlflow.db")  # noqa: S108 - SQLite on a network Volume is unsafe
    dest = Path("/data/mlflow/modal") / f"{run_name}_{experiment}.db"
    local_db.unlink(missing_ok=True)  # a warm container may hold another run's DB
    if dest.exists():  # restarted after a preemption
        shutil.copy2(dest, local_db)
    cmd = [
        "python",
        "-m",
        "prostatedx.train",
        f"+experiment={experiment}",
        f"run_name={run_name}",
        f"tracking.uri=sqlite:///{local_db}",
        "tracking.artifact_location=/data/mlflow/artifacts",
        *overrides,
    ]
    t0 = time.time()
    stop = threading.Event()

    def back_up() -> None:
        while not stop.wait(60):
            try:
                _backup_db(local_db, dest)
            except (OSError, sqlite3.Error) as e:  # never let bookkeeping kill a paid run
                print(f"MLflow DB backup failed, retrying: {e}")  # noqa: T201

    worker = threading.Thread(target=back_up, daemon=True)
    worker.start()
    try:
        proc = subprocess.run(cmd, env=env, check=False)  # noqa: S603
    finally:
        stop.set()
        worker.join()
    wall = time.time() - t0
    _backup_db(local_db, dest)
    data_volume.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"training exited with {proc.returncode} after {wall:.0f} s")
    return {"wall_seconds": f"{wall:.0f}"}


@app.local_entrypoint()
def train(
    experiment: str,
    overrides: str = "",
    dry_run: bool = True,
    confirm_cost: bool = False,
) -> None:
    """Estimate cost (always) and launch only with ``--no-dry-run`` (+ ``--confirm-cost``)."""
    from prostatedx.train.cost import check_guardrail
    from prostatedx.train.run import compose_config, plan_cost
    from prostatedx.utils import provenance

    extra = shlex.split(overrides)
    cfg = compose_config(experiment, extra)
    est = plan_cost(cfg)
    print(est.render())  # noqa: T201
    if dry_run:
        print("dry run only: add --no-dry-run to launch")  # noqa: T201
        return
    check_guardrail(est, confirm_cost)
    provenance.require_clean_tree(experiment)
    sha = provenance.git_sha()
    fn = train_remote.with_options(gpu=str(cfg.modal.gpu), timeout=est.timeout_s)
    run_name = f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{sha[:7]}"
    print(f"launching run {run_name} (volume path runs/train/{experiment}/{run_name})")  # noqa: T201
    call = fn.spawn(experiment, extra, sha, run_name)  # not .remote(): see the module docstring
    print(f"function call {call.object_id}")  # noqa: T201
    res = call.get()
    hours = float(res["wall_seconds"]) / 3600
    print(  # noqa: T201
        f"done in {hours:.2f} h (since the last restart, if any). Next: make modal-fetch-run "
        f"EXP={experiment} NAME={run_name}, then add to docs/COST_LEDGER.md (cost from the Modal dashboard):\n"
        f"| {time.strftime('%Y-%m-%d')} | train {experiment} @ {sha[:7]} | {cfg.modal.gpu} | "
        f"{hours:.2f} h | <USD> | {run_name} | <total> |"
    )


@app.local_entrypoint()
def upload_data(force: bool = False, dry_run: bool = False) -> None:
    """Upload development-fold inputs to the Volume; fold 4 never leaves the Mac (rule 2)."""
    from prostatedx.data.manifests import data_root
    from prostatedx.preprocess.config import PreprocessConfig
    from prostatedx.train.staging import MARKSHEET_REL, dev_files, dev_marksheet_bytes
    from prostatedx.train.targets import TARGETS_VERSION

    root = data_root()
    pre_rel = f"preprocessed/v{PreprocessConfig().version}"
    tgt_rel = f"targets/v{TARGETS_VERSION}"
    files = dev_files(root / pre_rel, root / tgt_rel, f"/{pre_rel}", f"/{tgt_rel}")
    size_gb = sum(p.stat().st_size for p, _ in files) / 1e9
    if not any(r.name == "lesion_targets.csv" for _, r in files):
        raise SystemExit(f"no lesion targets in {root / tgt_rel}: run make train-targets first")
    if dry_run:
        print(f"dry run: {len(files)} files, {size_gb:.1f} GB; nothing uploaded")  # noqa: T201
        return
    print(f"uploading {len(files)} files ({size_gb:.1f} GB) + dev-only marksheet")  # noqa: T201
    with data_volume.batch_upload(force=force) as batch:
        for local, remote in files:
            batch.put_file(local, remote)
        batch.put_file(dev_marksheet_bytes(root / str(MARKSHEET_REL)), f"/{MARKSHEET_REL}")
