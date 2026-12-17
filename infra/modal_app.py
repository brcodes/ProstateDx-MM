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
    modal run infra/modal_app.py::train --experiment=mm_fold0 --no-dry-run [--confirm-cost]
    modal run infra/modal_app.py::upload_data          # dev folds only (no fold 4)

Verified against modal 1.7.1 (``App.function(gpu=, timeout=, volumes=)``,
``Function.with_options(gpu=, timeout=)``, ``Volume.from_name(create_if_missing=)``,
``Image.from_dockerfile``; local-entrypoint bool params become ``--x/--no-x`` flags).
"""

from __future__ import annotations

import shlex
import shutil
import subprocess
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
DATA_VOLUME = "prostatedx-data"
# The dev stage carries PyPI torch (CUDA-enabled wheels), so the same image trains on Modal.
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


# GPU and timeout are placeholders, always replaced per job via ``with_options`` below.
@app.function(gpu="L40S", timeout=600, volumes={"/data": data_volume})
def train_remote(experiment: str, overrides: list[str], git_sha: str) -> dict[str, str]:
    """Run one training job in the image; MLflow DB is copied to the Volume at the end."""
    import os

    env = {
        **os.environ,
        "PROSTATEDX_DATA": "/data",
        "PROSTATEDX_GIT_SHA": git_sha,
    }
    local_db = "/tmp/mlflow.db"  # noqa: S108 - SQLite on a network Volume is unsafe; copy after
    cmd = [
        "python",
        "-m",
        "prostatedx.train",
        f"+experiment={experiment}",
        f"tracking.uri=sqlite:///{local_db}",
        "tracking.artifact_location=/data/mlflow/artifacts",
        *overrides,
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, env=env, check=False)  # noqa: S603
    wall = time.time() - t0
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    if Path(local_db).exists():
        dest = Path("/data/mlflow/modal") / f"{stamp}_{experiment}_{git_sha[:7]}.db"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_db, dest)
    data_volume.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"training exited with {proc.returncode} after {wall:.0f} s")
    return {"wall_seconds": f"{wall:.0f}", "stamp": stamp}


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
    res = fn.remote(experiment, extra, sha)
    hours = float(res["wall_seconds"]) / 3600
    print(  # noqa: T201
        f"done in {hours:.2f} h. Add to docs/COST_LEDGER.md (cost from the Modal dashboard):\n"
        f"| {time.strftime('%Y-%m-%d')} | train {experiment} @ {sha[:7]} | {cfg.modal.gpu} | "
        f"{hours:.2f} h | <USD> | {res['stamp']} | <total> |"
    )


@app.local_entrypoint()
def upload_data(force: bool = False) -> None:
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
    print(f"uploading {len(files)} files ({size_gb:.1f} GB) + dev-only marksheet")  # noqa: T201
    with data_volume.batch_upload(force=force) as batch:
        for local, remote in files:
            batch.put_file(local, remote)
        batch.put_file(dev_marksheet_bytes(root / str(MARKSHEET_REL)), f"/{MARKSHEET_REL}")
