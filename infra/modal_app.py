"""Modal launcher. Modal only launches; every job runs the same image and package.

Phase 0: ``hello_gpu`` proves the image builds on Modal and sees a GPU.
Cost guardrail (CLAUDE.md rule 11): jobs expected to exceed 1 GPU-hour or $5 need a dry-run
estimate and explicit confirmation; every function sets ``timeout=``.

Verified against modal 1.7.1 (``App.function(gpu=, timeout=)``, ``Image.from_dockerfile``).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
# from_dockerfile builds the final stage (currently `dev`); a CUDA `train` stage arrives in P3.
image = modal.Image.from_dockerfile(REPO / "docker" / "Dockerfile", context_dir=REPO)
app = modal.App("prostatedx-mm", image=image)


@app.function(gpu="L4", timeout=300)
def hello_gpu() -> str:
    """Return nvidia-smi output and the package version from inside the project image."""
    import prostatedx

    smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False)
    return f"prostatedx {prostatedx.__version__}\n{smi.stdout or smi.stderr}"


@app.local_entrypoint()
def main() -> None:
    """``modal run infra/modal_app.py`` → hello_gpu."""
    print(hello_gpu.remote())  # noqa: T201
