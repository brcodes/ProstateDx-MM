"""Dry-run cost estimate and the spend guardrail (hard rule 11)."""

from __future__ import annotations

import pytest

from prostatedx.train.cost import (
    MAX_TIMEOUT_S,
    MIN_TIMEOUT_S,
    CostGuardrailError,
    check_guardrail,
    estimate,
)


def test_estimate_arithmetic() -> None:
    est = estimate(
        gpu="L40S",
        n_train=800,
        n_val=0,
        epochs=10,
        batch_size=8,
        sec_per_step=1.0,
        sec_per_step_measured=True,
        overhead_min=0.0,
    )
    assert est.train_steps == 1000
    assert est.gpu_hours == pytest.approx(1000 / 3600, abs=1e-3)
    # L40S 1.99 + 8 cores x 0.04716 + 24 GiB x 0.007992 = 2.559 USD per hour
    assert est.usd == pytest.approx(1000 / 3600 * 2.559, abs=0.01)
    assert not est.needs_confirmation
    assert any("guess" in a for a in est.assumptions)


def test_big_job_needs_confirmation() -> None:
    est = estimate(
        gpu="L40S",
        n_train=900,
        n_val=300,
        epochs=100,
        batch_size=8,
        sec_per_step=0.8,
        sec_per_step_measured=True,
    )
    assert est.needs_confirmation
    assert not any("guess" in a for a in est.assumptions)
    with pytest.raises(CostGuardrailError):
        check_guardrail(est, confirmed=False)
    check_guardrail(est, confirmed=True)
    assert "DRY RUN" in est.render() and "YES" in est.render()


def test_timeout_is_clamped() -> None:
    small = estimate(
        gpu="L4", n_train=2, n_val=0, epochs=1, batch_size=2, sec_per_step=1, overhead_min=0
    )
    huge = estimate(gpu="L4", n_train=10**6, n_val=0, epochs=100, batch_size=1, sec_per_step=1)
    assert small.timeout_s == MIN_TIMEOUT_S and huge.timeout_s == MAX_TIMEOUT_S


def test_unknown_gpu() -> None:
    with pytest.raises(ValueError, match="unknown GPU"):
        estimate(gpu="H900", n_train=1, n_val=0, epochs=1, batch_size=1, sec_per_step=1)


def test_speed_measured_elsewhere_does_not_clear_the_guardrail() -> None:
    from prostatedx.train.run import compose_config, plan_cost

    assert not plan_cost(compose_config("mm_fold0", [])).needs_confirmation
    for change in ("modal.gpu=L4", "data.batch_size=16"):
        est = plan_cost(compose_config("mm_fold0", [change]))
        assert est.needs_confirmation and any("guess" in a for a in est.assumptions)
