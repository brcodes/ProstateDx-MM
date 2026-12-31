"""Dry-run GPU cost estimate and the spend guardrail (CLAUDE.md hard rule 11).

The estimate is ``steps x seconds/step`` plus validation and a fixed start-up overhead, times
the hourly rate of the GPU plus the reserved CPU cores and memory. Two inputs are assumptions
until measured and are labelled as such in every printout: the hourly rates (modal.com/pricing on
the date below; verify at launch) and ``sec_per_step`` (replace it with ``sec_per_step_wall`` from
the ``gpu_timing`` run). A job whose estimate exceeds 1 GPU-hour or $5, or whose speed was not
measured on the same GPU and batch size, needs an explicit
``--confirm-cost`` from the user.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

#: USD per GPU-hour from modal.com/pricing, read 30 Dec 2026 (L40S $0.000553/s, L4 $0.000206/s,
#: A100-40GB $0.000608/s); A10 is still the PROJECT_PLAN §3.2 figure. Check before launch.
GPU_RATES_USD_PER_H: dict[str, float] = {"L4": 0.74, "A10": 1.10, "L40S": 1.99, "A100-40GB": 2.19}
#: Modal bills CPU and memory on top of the GPU: $0.0000131 per core-s, $0.00000222 per GiB-s.
CPU_USD_PER_CORE_H = 0.0000131 * 3600
MEMORY_USD_PER_GIB_H = 0.00000222 * 3600
#: What the training function reserves (``infra/modal_app.py``): data loading needs real cores.
TRAIN_CPU_CORES = 8
TRAIN_MEMORY_GIB = 24
CONFIRM_ABOVE_GPU_HOURS = 1.0
CONFIRM_ABOVE_USD = 5.0
MAX_TIMEOUT_S = 24 * 3600  # Modal's per-call ceiling
MIN_TIMEOUT_S = 600


class CostGuardrailError(RuntimeError):
    """Raised when a job above the guardrail is launched without confirmation."""


@dataclass(frozen=True)
class CostEstimate:
    """A dry-run estimate; ``assumptions`` says which inputs are unmeasured."""

    gpu: str
    n_train: int
    n_val: int
    epochs: int
    batch_size: int
    sec_per_step: float
    overhead_min: float
    train_steps: int
    gpu_hours: float
    usd: float
    timeout_s: int
    needs_confirmation: bool
    assumptions: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dict."""
        return asdict(self)

    def render(self) -> str:
        """Human-readable dry-run block."""
        lines = [
            "DRY RUN cost estimate (nothing launched)",
            f"  GPU {self.gpu}: {self.train_steps} train steps "
            f"({self.n_train} studies / batch {self.batch_size} x {self.epochs} epochs), "
            f"{self.n_val} out-of-fold studies per validation pass",
            f"  ~{self.gpu_hours:.2f} GPU-hours  ~${self.usd:.2f}  timeout {self.timeout_s} s",
            f"  needs --confirm-cost: {'YES' if self.needs_confirmation else 'no'} "
            f"(> {CONFIRM_ABOVE_GPU_HOURS:g} GPU-h, > ${CONFIRM_ABOVE_USD:g} or guessed speed)",
        ]
        lines += [f"  assumption: {a}" for a in self.assumptions]
        return "\n".join(lines)


def estimate(
    *,
    gpu: str,
    n_train: int,
    n_val: int,
    epochs: int,
    batch_size: int,
    sec_per_step: float,
    sec_per_step_measured: bool = False,
    val_every_n_epochs: int = 1,
    val_cost_fraction: float = 0.35,
    overhead_min: float = 10.0,
    timeout_margin: float = 1.5,
    cpu_cores: float = TRAIN_CPU_CORES,
    memory_gib: float = TRAIN_MEMORY_GIB,
) -> CostEstimate:
    """Estimate GPU time and cost for one training job.

    ``val_cost_fraction`` is the cost of one validation forward pass relative to a training
    step (no backward pass). ``timeout_s`` is the estimate times ``timeout_margin``, clamped to
    [10 min, 24 h], so a runaway job stops near its budget.
    """
    if gpu not in GPU_RATES_USD_PER_H:
        raise ValueError(f"unknown GPU {gpu!r}; known: {sorted(GPU_RATES_USD_PER_H)}")
    steps_per_epoch = max(1, n_train // batch_size)
    val_steps = math.ceil(n_val / batch_size) if n_val else 0
    train_steps = steps_per_epoch * epochs
    n_val_runs = epochs // max(1, val_every_n_epochs)
    seconds = (train_steps + val_steps * n_val_runs * val_cost_fraction) * sec_per_step
    seconds += overhead_min * 60
    hours = seconds / 3600
    host_rate = cpu_cores * CPU_USD_PER_CORE_H + memory_gib * MEMORY_USD_PER_GIB_H
    usd = hours * (GPU_RATES_USD_PER_H[gpu] + host_rate)
    timeout = int(min(MAX_TIMEOUT_S, max(MIN_TIMEOUT_S, seconds * timeout_margin)))
    assumptions = [
        f"{gpu} ${GPU_RATES_USD_PER_H[gpu]:.2f}/h + {cpu_cores:g} CPU cores and "
        f"{memory_gib:g} GiB memory ${host_rate:.2f}/h (modal.com/pricing, 30 Dec 2026)",
        "Modal can preempt a GPU job; it restarts from the last checkpoint, and the epochs since "
        "then (checkpoint.every_n_epochs) are repeated and billed again",
    ]
    if not sec_per_step_measured:
        assumptions.append(
            f"{sec_per_step:g} s/step is a guess, not measured; replace it with "
            "the gpu_timing measurement (cost.sec_per_step_measured=true)"
        )
    return CostEstimate(
        gpu=gpu,
        n_train=n_train,
        n_val=n_val,
        epochs=epochs,
        batch_size=batch_size,
        sec_per_step=sec_per_step,
        overhead_min=overhead_min,
        train_steps=train_steps,
        gpu_hours=round(hours, 3),
        usd=round(usd, 2),
        timeout_s=timeout,
        needs_confirmation=hours > CONFIRM_ABOVE_GPU_HOURS
        or usd > CONFIRM_ABOVE_USD
        or not sec_per_step_measured,  # a guess cannot clear the guardrail
        assumptions=tuple(assumptions),
    )


def check_guardrail(est: CostEstimate, confirmed: bool) -> None:
    """Refuse an above-threshold launch unless the user confirmed it (hard rule 11)."""
    if est.needs_confirmation and not confirmed:
        raise CostGuardrailError(
            f"estimate {est.gpu_hours:.2f} GPU-h / ${est.usd:.2f} needs confirmation; "
            "show the dry run to the user and relaunch with --confirm-cost only after they agree"
        )
