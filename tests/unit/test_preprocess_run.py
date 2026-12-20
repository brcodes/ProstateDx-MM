"""Robust preprocessing runs (ADR-0011): failure isolation, verified resume, atomic outputs."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import SimpleITK as sitk

import prostatedx.preprocess.run as cli
from prostatedx.io.synthetic import PhantomSpec, make_phantom, write_picai_layout
from prostatedx.preprocess.config import PreprocessConfig
from prostatedx.preprocess.sidecar import verify_outputs

GOOD, BOOM = "999990_1999990", "999993_1999993"


@pytest.fixture
def archive(tmp_path: Path) -> tuple[list[str], Path]:
    img, gl, out = tmp_path / "img", tmp_path / "gland", tmp_path / "out"
    for i, key in enumerate((GOOD, BOOM)):
        write_picai_layout(make_phantom(PhantomSpec(key=key, seed=i)), img, gl)
    return ["--images-dir", str(img), "--gland-dir", str(gl), "--out-dir", str(out)], out


def _table(out: Path) -> dict[str, dict[str, str]]:
    return {r["study_key"]: r for r in csv.DictReader((out / "qc_table.csv").open())}


def test_one_study_raising_does_not_stop_the_run_and_is_retried(
    archive: tuple[list[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    args, out = archive
    real = cli.preprocess_study

    def flaky(raw: Any, *a: Any, **k: Any) -> Any:
        if raw.key == BOOM:
            raise RuntimeError("simulated corrupt file")
        return real(raw, *a, **k)

    monkeypatch.setattr(cli, "preprocess_study", flaky)
    args = [*args, "--in-process"]  # the monkeypatch only reaches this process
    assert cli.main(args) == 1
    rows = _table(out)
    assert rows[GOOD]["passed"] == "True"
    assert rows[BOOM]["errors"] == "PROCESSING_ERROR"
    assert "simulated corrupt file" in rows[BOOM]["warnings"]
    err = json.loads((out / "errors" / f"{BOOM}.json").read_text())
    assert "Traceback" in err["traceback"]
    assert not (out / f"{BOOM}.json").exists()  # no commit marker: retried next time
    # fixed: the re-run processes only the failed study and clears its error record
    monkeypatch.setattr(cli, "preprocess_study", real)
    mtime = (out / f"{GOOD}_t2w.nii.gz").stat().st_mtime_ns
    assert cli.main(args) == 0
    assert (out / f"{GOOD}_t2w.nii.gz").stat().st_mtime_ns == mtime
    assert _table(out)[BOOM]["passed"] == "True"
    assert not (out / "errors" / f"{BOOM}.json").exists()
    # progress log has one line per study per run; run summaries are kept
    prog = list(csv.DictReader((out / "qc_progress.csv").open()))
    assert len(prog) == 4 and len({r["run_id"] for r in prog}) == 2
    runs = sorted((out / "runs").glob("*.json"))
    assert len(runs) == 2
    assert json.loads(runs[-1].read_text())["counts"] == {"passed": 2}


def test_resume_reprocesses_corrupted_or_stale_outputs(archive: tuple[list[str], Path]) -> None:
    args, out = archive
    assert cli.main(args) == 0
    cfg = PreprocessConfig().to_dict()
    assert verify_outputs(out, GOOD, cfg) == (True, "complete")
    assert not list(out.glob(".*tmp*")), "temp files left behind"
    side = json.loads((out / f"{GOOD}.json").read_text())
    assert side["run"]["run_id"] and set(side["input_files"]) == {"t2w", "adc", "hbv", "gland"}
    assert len(side["files"]["t2w"]["sha256"]) == 64

    # same-size corruption is caught by the hash (and only by the hash)
    f = out / f"{GOOD}_adc.nii.gz"
    b = bytearray(f.read_bytes())
    b[-10] ^= 0xFF
    f.write_bytes(bytes(b))
    assert verify_outputs(out, GOOD, cfg, check_hash=False)[0]
    assert verify_outputs(out, GOOD, cfg) == (False, "sha256 mismatch adc")
    # a sidecar from another config/version is stale
    p = out / f"{BOOM}.json"
    stale = json.loads(p.read_text())
    stale["config"]["version"] = "0.9.0"
    p.write_text(json.dumps(stale))
    assert verify_outputs(out, BOOM, cfg) == (False, "config or version changed")
    # a missing file
    (out / f"{GOOD}_gland.nii.gz").unlink()
    assert verify_outputs(out, GOOD, cfg, check_hash=False) == (False, "missing gland")

    assert cli.main([*args, "--verify"]) == 1
    assert cli.main(args) == 0
    assert cli.main([*args, "--verify"]) == 0
    for k in (GOOD, BOOM):
        assert verify_outputs(out, k, cfg) == (True, "complete")


def test_truncated_sidecar_is_not_trusted(archive: tuple[list[str], Path]) -> None:
    args, out = archive
    assert cli.main(args) == 0
    p = out / f"{GOOD}.json"
    p.write_text(p.read_text()[:50])
    assert verify_outputs(out, GOOD, PreprocessConfig().to_dict()) == (False, "unreadable sidecar")
    assert cli.main(args) == 0
    assert _table(out)[GOOD]["passed"] == "True"


def test_parallel_run_matches_serial(archive: tuple[list[str], Path], tmp_path: Path) -> None:
    args, out = archive
    assert cli.main([*args, "--workers", "2"]) == 0
    par = json.loads((out / f"{GOOD}.json").read_text())["sha256"]
    serial = tmp_path / "serial"
    assert cli.main([*args[:-1], str(serial), "--in-process"]) == 0
    assert json.loads((serial / f"{GOOD}.json").read_text())["sha256"] == par
    assert set(_table(out)) == {GOOD, BOOM}


def test_parallel_run_via_python_m_uses_importable_workers(
    archive: tuple[list[str], Path],
) -> None:
    """``python -m prostatedx.preprocess --workers 2`` (what ``make preprocess`` runs) works with
    spawn workers: the worker function must be importable outside ``__main__``."""
    args, out = archive
    proc = subprocess.run(
        [sys.executable, "-m", "prostatedx.preprocess", *args, "--workers", "2"],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert not (out / "errors").exists() or not list((out / "errors").iterdir())
    assert {r["passed"] for r in _table(out).values()} == {"True"}


def test_dwi_fov_edge_band_is_filled_not_blended() -> None:
    """Target voxels whose ADC is interpolated with the zero fill count as uncovered."""
    from prostatedx.preprocess import geometry as geo
    from prostatedx.preprocess.pipeline import outside_dwi_fov

    # 3.6 mm T2W slices: the second resampling (to 3.0 mm) blends covered and zero-filled slices
    ph = make_phantom(
        PhantomSpec(
            t2w_spacing_xyz=(0.6, 0.6, 3.6),
            t2w_size_xyz=(192, 192, 20),
            # DWI ends at z = -12.5 mm: T2W slice centre -12.9 is outside, target slice -12.0
            # is inside but interpolates between -12.9 (zero fill) and -9.3
            dwi_center_offset_mm=(0.0, 0.0, 23.5),
        )
    )
    t2w = sitk.Cast(ph.t2w, sitk.sitkFloat32)
    grid = geo.resample_to_spacing(t2w, (3.0, 0.5, 0.5), geo.LINEAR)
    mask = sitk.GetArrayFromImage(outside_dwi_fov(ph.adc, t2w, grid)).astype(bool)
    strict = geo.inside_fov(t2w, grid) & ~geo.inside_fov(ph.adc, grid)
    assert mask[strict].all()  # everything outside the FOV is filled...
    assert mask.sum() > strict.sum()  # ...plus the blended boundary band
    ones = sitk.Image(ph.adc.GetSize(), sitk.sitkFloat32) + 1.0
    ones.CopyInformation(ph.adc)
    w = sitk.GetArrayFromImage(
        geo.resample_to_spacing(
            geo.resample_to_reference(ones, t2w, geo.LINEAR), (3.0, 0.5, 0.5), geo.LINEAR
        )
    )
    in_t2w = geo.inside_fov(t2w, grid)
    np.testing.assert_allclose(w[in_t2w & ~mask], 1.0, atol=1e-3)


def test_worker_death_restarts_pool_and_isolates_the_killer(tmp_path: Path) -> None:
    from tests.unit._pool_helpers import KILLER, die_on_killer

    keys = [f"99999{i}_199999{i}" for i in range(8)]
    assert KILLER in keys
    rows: list[dict[str, Any]] = []
    cli._run_pool(keys, 2, {}, rows.append, tmp_path, {"run_id": "t"}, fn=die_on_killer)
    by_key = {r["study_key"]: r for r in rows}
    assert set(by_key) == set(keys) and len(rows) == len(keys)  # every study exactly once
    assert by_key[KILLER]["errors"] == "PROCESSING_ERROR"
    assert "died" in by_key[KILLER]["warnings"]
    assert all(by_key[k]["passed"] is True for k in keys if k != KILLER)
    assert (tmp_path / "errors" / f"{KILLER}.json").exists()
    assert not (tmp_path / ".inflight").exists()


def test_pool_recycles_workers_without_hanging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """More studies than workers x STUDIES_PER_WORKER finish, on fresh worker processes.

    Regression: ``max_tasks_per_child`` hangs on Python 3.12 once every worker has retired
    (CPython gh-115634); a 4-worker run stalled forever at study 200 = 4 x 50.
    """
    import threading

    from tests.unit._pool_helpers import report_pid

    monkeypatch.setattr(cli, "STUDIES_PER_WORKER", 2)
    keys = [f"9999{i:02d}_19999{i:02d}" for i in range(9)]  # 3 pools of 2 workers x 2 studies
    rows: list[dict[str, Any]] = []
    t = threading.Thread(
        target=cli._run_pool,
        args=(keys, 2, {}, rows.append, tmp_path, {"run_id": "t"}),
        kwargs={"fn": report_pid},
        daemon=True,
    )
    t.start()
    t.join(timeout=120)
    assert not t.is_alive(), "worker pool hung"
    assert sorted(r["study_key"] for r in rows) == keys  # every study exactly once
    assert len({r["pid"] for r in rows}) >= 3  # pools were replaced, not reused
    assert "max_tasks_per_child=" not in Path(cli.__file__).read_text()


def test_hung_study_is_killed_and_recorded_as_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A study that never finishes is killed after the timeout, retried alone, then recorded
    as PROCESSING_TIMEOUT (never dropped); its neighbours finish; heartbeats are logged."""
    import logging
    import time

    from prostatedx.utils.logging import get_logger
    from tests.unit._pool_helpers import KILLER, hang_on_killer

    monkeypatch.setattr(cli, "POLL_S", 0.1)
    monkeypatch.setattr(cli, "HEARTBEAT_S", 0.2)
    msgs: list[str] = []

    class _H(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            msgs.append(record.getMessage())

    h = _H()
    get_logger("prostatedx").addHandler(h)
    keys = [f"99999{i}_199999{i}" for i in range(6)]
    assert KILLER in keys
    rows: list[dict[str, Any]] = []
    t0 = time.monotonic()
    try:
        cli._run_pool(
            keys, 2, {}, rows.append, tmp_path, {"run_id": "t"}, fn=hang_on_killer, timeout_s=1.5
        )
    finally:
        get_logger("prostatedx").removeHandler(h)
    assert time.monotonic() - t0 < 60
    by_key = {r["study_key"]: r for r in rows}
    assert set(by_key) == set(keys) and len(rows) == len(keys)  # every study exactly once
    assert by_key[KILLER]["errors"] == "PROCESSING_TIMEOUT"
    assert "exceeded the 1.5 s study timeout 2 times" in by_key[KILLER]["warnings"]
    assert all(by_key[k]["passed"] is True for k in keys if k != KILLER)
    err = json.loads((tmp_path / "errors" / f"{KILLER}.json").read_text())
    assert err["reason"] == "PROCESSING_TIMEOUT"
    assert "study timed out; killing its worker" in msgs
    assert "preprocess heartbeat" in msgs
    assert not (tmp_path / ".inflight").exists()
    # the QC table keeps the reason when rebuilt from errors/
    table = cli._collect_table(tmp_path, PreprocessConfig().to_dict())
    assert [r["errors"] for r in table if r["study_key"] == KILLER] == ["PROCESSING_TIMEOUT"]


def test_cli_defaults_to_isolated_workers_with_timeout(
    archive: tuple[list[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--workers 1`` still runs in an isolated worker with the timeout (not in-process)."""
    args, _ = archive
    seen: dict[str, Any] = {}

    def fake_pool(keys: list[str], workers: int, *a: Any, **k: Any) -> None:
        seen.update(workers=workers, timeout_s=k.get("timeout_s"))

    monkeypatch.setattr(cli, "_run_pool", fake_pool)
    cli.main(args)
    assert seen == {"workers": 1, "timeout_s": cli.DEFAULT_STUDY_TIMEOUT_S}
    cli.main([*args, "--study-timeout", "0"])
    assert seen["timeout_s"] is None


def test_unkillable_worker_stops_the_run_loudly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If a killed worker never exits (uninterruptible I/O), the pool raises instead of
    waiting forever, without joining the stuck worker."""
    import os
    import signal
    import time

    from tests.unit._pool_helpers import KILLER, hang_on_killer

    real_kill = os.kill
    monkeypatch.setattr(cli, "POLL_S", 0.1)
    monkeypatch.setattr(cli, "KILL_GRACE_S", 0.5)
    monkeypatch.setattr(cli.os, "kill", lambda *a: None)  # the SIGKILL "does not take"
    t0 = time.monotonic()
    with pytest.raises(cli.PoolStalledError) as exc:
        cli._run_pool(
            [KILLER], 1, {}, lambda r: None, tmp_path, {}, fn=hang_on_killer, timeout_s=0.5
        )
    assert exc.value.keys == [KILLER]
    assert time.monotonic() - t0 < 30
    pid = json.loads((tmp_path / ".inflight" / KILLER).read_text())["pid"]
    monkeypatch.undo()
    real_kill(pid, signal.SIGKILL)  # clean up the "stuck" worker


def test_hang_before_marker_stops_the_run_and_kills_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hang the per-study watchdog cannot see (no marker yet) is caught by the pool-level
    no-progress check, and no worker is left running afterwards."""
    import os
    import time

    from tests.unit._pool_helpers import KILLER, hang_without_marker

    monkeypatch.setattr(cli, "POLL_S", 0.1)
    monkeypatch.setattr(cli, "KILL_GRACE_S", 0.5)
    with pytest.raises(cli.PoolStalledError) as exc:
        cli._run_pool(
            [KILLER], 1, {}, lambda r: None, tmp_path, {}, fn=hang_without_marker, timeout_s=0.5
        )
    assert "no study finished" in exc.value.why
    assert exc.value.keys == [] and exc.value.interrupted == []  # it never started a study
    pid = int((tmp_path / f"{KILLER}.pid").read_text())
    for _ in range(50):  # the kill is asynchronous
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        pytest.fail("worker still running after the run stopped")


def test_worker_that_will_not_exit_at_shutdown_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bounded shutdown join is live: a pool whose manager thread cannot finish (a worker
    that never exits) raises instead of returning or hanging."""
    import threading

    from tests.unit._pool_helpers import report_pid

    monkeypatch.setattr(cli, "KILL_GRACE_S", 0.3)
    real_join = threading.Thread.join

    def stuck_join(self: threading.Thread, timeout: float | None = None) -> None:
        if timeout is not None and "ExecutorManagerThread" in type(self).__name__:
            return  # pretend the manager is still joining a stuck worker
        real_join(self, timeout)

    monkeypatch.setattr(threading.Thread, "join", stuck_join)
    real_alive = threading.Thread.is_alive

    def stuck_alive(self: threading.Thread) -> bool:
        return "ExecutorManagerThread" in type(self).__name__ or real_alive(self)

    monkeypatch.setattr(threading.Thread, "is_alive", stuck_alive)
    with pytest.raises(cli.PoolStalledError, match="did not exit at pool shutdown"):
        cli._pool_round(["999990_1999990"], 1, {}, lambda r: None, tmp_path / "f", report_pid)


def test_main_records_unkillable_studies_and_exits_stopped(
    archive: tuple[list[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    args, out = archive

    def stuck_pool(*a: Any, **k: Any) -> None:
        raise cli.PoolStalledError([BOOM], "test")

    monkeypatch.setattr(cli, "_run_pool", stuck_pool)
    assert cli.main(args) == cli.EXIT_STOPPED
    assert _table(out)[BOOM]["errors"] == "PROCESSING_TIMEOUT"
    summary = json.loads(sorted((out / "runs").glob("*.json"))[-1].read_text())
    assert summary["stopped"] == {
        "reason": "POOL_STALLED",
        "why": "test",
        "timed_out": [BOOM],
        "interrupted": [],
    }
    assert summary["counts"] == {"timeout": 1}


def test_second_run_on_the_same_folder_is_refused(archive: tuple[list[str], Path]) -> None:
    import fcntl

    args, out = archive
    out.mkdir(parents=True)
    with (out / ".lock").open("a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert cli.main(args) == cli.EXIT_LOCKED
    assert cli.main(args) == 0  # released


def test_watchdog_never_signals_a_foreign_pid(tmp_path: Path) -> None:
    import os
    import time

    (tmp_path / "x").write_text(json.dumps({"pid": os.getpid(), "started": time.monotonic() - 99}))
    assert cli._kill_hung(tmp_path, 1.0, set(), {}) == set()  # our own pid is not a worker


def test_changed_inputs_trigger_reprocessing(archive: tuple[list[str], Path]) -> None:
    """A study that failed QC for a missing gland mask is redone once the mask appears."""
    args, out = archive
    gl = Path(args[3])
    mask = gl / f"{GOOD}.nii.gz"
    hidden = mask.with_suffix(".hidden")
    mask.rename(hidden)
    assert cli.main(args) == 0
    assert _table(out)[GOOD]["errors"] == "GLAND_MASK_MISSING"
    hidden.rename(mask)
    assert cli.main(args) == 0
    assert _table(out)[GOOD]["passed"] == "True"
