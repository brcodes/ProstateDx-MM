"""Dry-run GPU cost estimate and the spend guardrail (CLAUDE.md hard rule 11).

The estimate is ``steps x seconds/step`` plus validation and a fixed start-up overhead, times
the GPU's hourly rate. Two inputs are assumptions until measured and are labelled as such in
every printout: the hourly rates (PROJECT_PLAN §3.2 "indicative, verify at launch") and
``sec_per_step`` (replace it with the value measured on the first bring-up run). Any job whose
estimate exceeds 1 GPU-hour or $5 needs an explicit ``--confirm-cost`` from the user.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

#: USD per GPU-hour, PROJECT_PLAN §3.2 (indicative; check modal.com/pricing before launch).
GPU_RATES_USD_PER_H: dict[str, float] = {"L4": 0.80, "A10": 1.10, "L40S": 1.95, "A100-40GB": 2.10}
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
            f"(> {CONFIRM_ABOVE_GPU_HOURS:g} GPU-h or > ${CONFIRM_ABOVE_USD:g})",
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
    usd = hours * GPU_RATES_USD_PER_H[gpu]
    timeout = int(min(MAX_TIMEOUT_S, max(MIN_TIMEOUT_S, seconds * timeout_margin)))
    assumptions = [
        f"{gpu} rate ${GPU_RATES_USD_PER_H[gpu]:.2f}/h from PROJECT_PLAN §3.2 "
        "(indicative; check current Modal pricing)"
    ]
    if not sec_per_step_measured:
        assumptions.append(
            f"{sec_per_step:g} s/step is a guess, not measured; replace it with "
            "the bring-up measurement (cost.sec_per_step_measured=true)"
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
        needs_confirmation=hours > CONFIRM_ABOVE_GPU_HOURS or usd > CONFIRM_ABOVE_USD,
        assumptions=tuple(assumptions),
    )


def check_guardrail(est: CostEstimate, confirmed: bool) -> None:
    """Refuse an above-threshold launch unless the user confirmed it (hard rule 11)."""
    if est.needs_confirmation and not confirmed:
        raise CostGuardrailError(
            f"estimate {est.gpu_hours:.2f} GPU-h / ${est.usd:.2f} exceeds the guardrail; "
            "show the dry run to the user and relaunch with --confirm-cost only after they agree"
        )
