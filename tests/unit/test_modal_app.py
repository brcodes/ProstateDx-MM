"""The Modal train entrypoint is a dry run by default and never launches without consent."""

from __future__ import annotations

import importlib.util
import re
import sqlite3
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
        mod.train.info.raw_f(
            experiment="mm_fold0",
            overrides="trainer.max_epochs=100",
            dry_run=False,
            confirm_cost=False,
        )


def test_dev_is_the_last_docker_stage() -> None:
    """Modal builds the last stage; `serve` has no torch, so training there cannot start."""
    text = (REPO / "docker" / "Dockerfile").read_text()
    stages = re.findall(r"^FROM\s+\S+\s+AS\s+(\S+)", text, flags=re.MULTILINE)
    assert stages[-1] == "dev" and "serve" in stages


def test_reserved_cpu_and_memory_match_the_cost_estimate(monkeypatch: pytest.MonkeyPatch) -> None:
    import modal

    from prostatedx.train.cost import TRAIN_CPU_CORES, TRAIN_MEMORY_GIB

    seen: dict[str, dict[str, object]] = {}
    real = modal.App.function

    def spy(self: object, *a: object, **kw: object) -> object:
        wrap = real(self, *a, **kw)  # type: ignore[arg-type]

        def inner(f: object) -> object:
            seen[f.__name__] = kw  # type: ignore[attr-defined]
            return wrap(f)  # type: ignore[arg-type]

        return inner

    monkeypatch.setattr(modal.App, "function", spy)
    _load()
    assert seen["train_remote"]["cpu"] == TRAIN_CPU_CORES
    assert seen["train_remote"]["memory"] == TRAIN_MEMORY_GIB * 1024


def test_live_mlflow_db_backup_is_readable(tmp_path: Path) -> None:
    mod = _load()
    src, dest = tmp_path / "a.db", tmp_path / "vol" / "b.db"
    mod._backup_db(src, dest)  # not created yet: nothing to do
    assert not dest.exists()
    con = sqlite3.connect(src)
    con.execute("create table t (x int)")
    con.execute("insert into t values (7)")
    con.commit()
    mod._backup_db(src, dest)  # while the writer is still open
    con.close()
    assert sqlite3.connect(dest).execute("select x from t").fetchall() == [(7,)]


def test_a_paid_job_is_spawned_so_a_lost_client_cannot_cancel_it(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Modal cancels a ``.remote()`` call within two minutes after its client disappears."""
    from prostatedx.utils import provenance

    class Call:
        object_id = "fc-1"

        def get(self) -> dict[str, str]:
            return {"wall_seconds": "3600"}

    class Fn:  # no ``remote``: using it would fail here
        def spawn(self, *args: object) -> Call:
            return Call()

    mod = _load()
    monkeypatch.setattr(mod.train_remote, "with_options", lambda **_: Fn())
    monkeypatch.setattr(provenance, "require_clean_tree", lambda _: None)
    mod.train.info.raw_f(experiment="mm_fold1", dry_run=False, confirm_cost=True)
    out = capsys.readouterr().out
    assert (
        out.index("launching run") < out.index("function call fc-1") < out.index("done in 1.00 h")
    )
