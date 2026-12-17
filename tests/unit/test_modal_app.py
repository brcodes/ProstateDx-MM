"""The Modal train entrypoint is a dry run by default and never launches without consent."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("modal")
REPO = Path(__file__).resolve().parents[2]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("modal_app", REPO / "infra" / "modal_app.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dry_run_prints_estimate_and_launches_nothing(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load()

    def boom(**_: object) -> None:
        raise AssertionError("must not launch")

    monkeypatch.setattr(mod.train_remote, "with_options", boom)
    mod.train.info.raw_f(experiment="mm_fold0")
    out = capsys.readouterr().out
    assert "DRY RUN" in out and "dry run only" in out


def test_big_job_without_confirmation_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    from prostatedx.train.cost import CostGuardrailError

    mod = _load()
    monkeypatch.setattr(
        mod.train_remote,
        "with_options",
        lambda **_: (_ for _ in ()).throw(AssertionError("launched")),
    )
    with pytest.raises(CostGuardrailError):
        mod.train.info.raw_f(experiment="mm_fold0", dry_run=False, confirm_cost=False)
