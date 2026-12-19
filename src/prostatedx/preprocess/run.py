"""Preprocess the PI-CAI MHA archive: ``python -m prostatedx.preprocess`` (``make preprocess``).

(The code lives here, not in ``__main__.py``, so that ``spawn`` worker processes can import
:func:`process_one` by its module name.)

This is the generic, label-blind QC run allowed on every study (CLAUDE.md hard rule 2
exception): all studies, fold 4 included, go through the identical pipeline with only images
and the Bosma22b whole-gland masks; no csPCa labels or lesion annotations are read. Training
code must still filter fold 4 out of what it loads (``utils.test_lock.drop_locked``).

Outputs under ``--out-dir``: ``<key>_{t2w,adc,hbv,gland}.nii.gz`` + ``<key>.json`` per study,
``qc_table.csv`` (one row per study, reason codes, no labels), ``qc_progress.csv`` (appended as
studies finish), ``errors/<key>.json`` (studies that raised) and ``runs/<run_id>.json``.

Run robustness (ADR-0011): one study raising does not stop the run (it is recorded as
``PROCESSING_ERROR`` and retried next time); a study that runs longer than ``--study-timeout``
has its worker killed and, after a second attempt alone, is recorded as ``PROCESSING_TIMEOUT``;
a heartbeat line is logged every minute while studies are in flight; outputs are written
atomically with the sidecar last; a re-run skips only studies verified complete (sidecar
with the current config and version, every output file present with its recorded size and
sha256); ``--verify`` checks without processing. ``--in-process`` (debugging only) runs
studies in this process with none of these protections.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import multiprocessing
import os
import secrets
import shutil
import sys
import time
import traceback
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from prostatedx.data.manifests import data_root, load_sources
from prostatedx.io.mha import discover_keys, read_gland_mask, read_picai_study, study_paths
from prostatedx.preprocess.config import PreprocessConfig
from prostatedx.preprocess.pipeline import preprocess_study
from prostatedx.preprocess.qc import Reason
from prostatedx.preprocess.sidecar import (
    code_version,
    file_record,
    verify_outputs,
    write_json_atomic,
    write_study,
)
from prostatedx.utils.logging import get_logger, log_fields
from prostatedx.utils.test_lock import is_locked_study

log = get_logger(__name__)
GLAND_SUBDIR = Path("anatomical_delineations/whole_gland/AI/Bosma22b")
QC_COLUMNS = (
    "study_key",
    "fold4_locked",
    "passed",
    "errors",
    "warnings",
    "adc_unit",
    "fov_coverage_adc",
    "fov_coverage_hbv",
    "gland_fraction_outside",
    "t2w_spacing_xyz",
    "dwi_fov_filled_fraction",
)


def _row(key: str, side: dict[str, Any]) -> dict[str, Any]:
    qc = side.get("qc", {})
    return {
        "study_key": key,
        "fold4_locked": is_locked_study(key),
        "passed": qc.get("passed"),
        "errors": ";".join(qc.get("errors", [])),
        "warnings": ";".join(qc.get("warnings", [])),
        "adc_unit": side.get("adc_units", {}).get("detected", ""),
        "fov_coverage_adc": side.get("fov_coverage", {}).get("adc", ""),
        "fov_coverage_hbv": side.get("fov_coverage", {}).get("hbv", ""),
        "gland_fraction_outside": side.get("crop", {}).get("gland_fraction_outside", ""),
        "t2w_spacing_xyz": side.get("inputs", {}).get("t2w", {}).get("spacing_xyz", ""),
        "dwi_fov_filled_fraction": side.get("dwi_fov_filled_fraction", {}).get("adc", ""),
    }


def _error_row(key: str, detail: str, reason: Reason = Reason.PROCESSING_ERROR) -> dict[str, Any]:
    return {
        **{c: "" for c in QC_COLUMNS},
        "study_key": key,
        "fold4_locked": is_locked_study(key),
        "passed": False,
        "errors": str(reason),
        "warnings": detail[:200],
    }


def _input_files(images: Path, glands: Path, key: str) -> dict[str, Any]:
    """Size + sha256 of every input file (provenance; names only, no absolute paths)."""
    out: dict[str, Any] = {}
    for seq, p in study_paths(images, key).items():
        if p.exists():
            out[seq] = file_record(p)
    g = glands / f"{key}.nii.gz"
    if g.exists():
        out["gland"] = file_record(g)
    return out


def _clear_study(out: Path, key: str) -> None:
    """Remove a study's previous outputs, sidecar (the commit marker) first."""
    (out / f"{key}.json").unlink(missing_ok=True)
    for f in out.glob(f"{key}_*.nii.gz"):
        f.unlink()


def _process(
    key: str, images: Path, glands: Path, out: Path, run: dict[str, Any]
) -> dict[str, Any]:
    _clear_study(out, key)
    raw = read_picai_study(images, key, allow_locked_for_qc=True)
    gland = read_gland_mask(glands, key, allow_locked_for_qc=True)
    if gland is None:
        res = preprocess_study(raw, crop="center")
        res.qc.add(Reason.GLAND_MASK_MISSING, "no Bosma22b file")
        res.sidecar["qc"] = res.qc.to_dict()
    else:
        res = preprocess_study(raw, PreprocessConfig(), crop="gland", gland_mask=gland)
    res.sidecar["run"] = run
    res.sidecar["input_files"] = _input_files(images, glands, key)
    if res.image is not None and res.reference is not None and res.passed:
        chans = {seq: res.image[i] for i, seq in enumerate(("t2w", "adc", "hbv"))}
        write_study(out, key, chans, res.masks, res.reference, res.sidecar)
    else:
        out.mkdir(parents=True, exist_ok=True)
        write_json_atomic(out / f"{key}.json", res.sidecar)
    log.info("preprocessed", extra=log_fields(study=key, passed=res.passed, errors=res.qc.errors))
    return _row(key, res.sidecar)


def _write_error(
    out: Path,
    key: str,
    detail: str,
    tb: str,
    run: dict[str, Any],
    reason: Reason = Reason.PROCESSING_ERROR,
) -> None:
    """Record a study that did not finish (``errors/<key>.json``); best effort, never raises."""
    p = out / "errors" / f"{key}.json"
    rec = {"study_key": key, "reason": str(reason), "error": detail, "traceback": tb, "run": run}
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(p, rec)
    except OSError:
        log.error("could not write error record", extra=log_fields(study=key))


def process_one(
    key: str,
    images: Path,
    glands: Path,
    out: Path,
    overwrite: bool = False,
    run: dict[str, Any] | None = None,
    check_hash: bool = True,
    inflight: Path | None = None,
) -> dict[str, Any]:
    """Preprocess one study unless it is verified complete; returns its QC-table row.

    Never raises for a study-level failure: an exception becomes a ``PROCESSING_ERROR`` row and
    an ``errors/<key>.json`` record (with traceback), and the study is retried on the next run.
    """
    err_path = out / "errors" / f"{key}.json"
    marker = None if inflight is None else inflight / key
    try:
        if marker is not None:
            # start record for the parent's timeout watchdog: which process, since when
            # time.monotonic() is system-wide (not per process) on Linux and macOS, and immune to
            # wall-clock jumps
            marker.write_text(json.dumps({"pid": os.getpid(), "started": time.monotonic()}))
        if not overwrite:
            ok, _ = verify_outputs(out, key, PreprocessConfig().to_dict(), check_hash=check_hash)
            if ok:
                side = json.loads((out / f"{key}.json").read_text())
                if _inputs_unchanged(side, images, glands, key):
                    err_path.unlink(missing_ok=True)
                    return _row(key, side)
        row = _process(key, images, glands, out, run or {})
        err_path.unlink(missing_ok=True)
        return row
    except Exception as e:  # failure isolation: one bad study must not stop the run
        detail = f"{type(e).__name__}: {e}"
        log.error("preprocess failed", extra=log_fields(study=key, error=detail[:300]))
        _write_error(out, key, detail, traceback.format_exc(), run or {})
        return _error_row(key, detail)
    finally:
        if marker is not None:
            marker.unlink(missing_ok=True)


def _inputs_unchanged(side: dict[str, Any], images: Path, glands: Path, key: str) -> bool:
    """Do the input files on disk still match (names and sizes) those the sidecar recorded?

    Catches inputs that appeared, vanished or were replaced since the study was processed, e.g.
    a run started before an unzip or the gland masks finished (a missing input is otherwise a
    final QC failure). Sizes only, so the check is cheap; content is hashed in the sidecar.
    """
    recorded = {k: v.get("bytes") for k, v in (side.get("input_files") or {}).items()}
    current = {s: p.stat().st_size for s, p in study_paths(images, key).items() if p.exists()}
    g = glands / f"{key}.nii.gz"
    if g.exists():
        current["gland"] = g.stat().st_size
    return recorded == current


#: A study whose worker died (or was killed for a timeout) this many times is recorded as an
#: error, and retried on the next run.
MAX_WORKER_DEATHS = 2
#: Default per-study wall-clock limit (s). Real studies take seconds (~2 s per study per worker
#: on the Mac mini); this is ~100x that, so only a hung study reaches it.
DEFAULT_STUDY_TIMEOUT_S = 600.0
#: Seconds between heartbeat log lines while a pool is working.
HEARTBEAT_S = 60.0
#: Seconds between checks of in-flight studies against the timeout.
POLL_S = 5.0
#: Seconds a killed (or finishing) worker gets to exit before the run is stopped
#: (PoolStalledError).
KILL_GRACE_S = 60.0


#: Exit code when the run stopped because a worker could not be killed.
EXIT_STOPPED = 3


class PoolStalledError(RuntimeError):
    """The worker pool stopped making progress and could not be recovered: stop the run.

    Raised when a killed worker survives SIGKILL, or no study finishes and the pool does not
    break for ``timeout_s + KILL_GRACE_S`` (a hang the per-study watchdog cannot see, e.g. a
    worker stuck before writing its marker), or worker processes do not exit at pool shutdown.
    Typical cause: uninterruptible I/O on a stalled drive. ``keys`` are the studies whose worker
    was killed for the timeout (recorded as ``PROCESSING_TIMEOUT``); ``interrupted`` are other
    studies that had started and were cut off when the run stopped (not failures: listed in the
    run summary). All are retried on the next run.
    """

    def __init__(self, keys: list[str], why: str, interrupted: list[str] | None = None) -> None:
        super().__init__(f"worker pool stalled ({why}); timed out: {keys}")
        self.keys = keys
        self.why = why
        self.interrupted = interrupted or []


#: Studies per worker before its pool is replaced by a fresh one (bounds memory growth).
STUDIES_PER_WORKER = 50


def _run_pool(
    keys: list[str],
    workers: int,
    kw: dict[str, Any],
    record: Callable[[dict[str, Any]], None],
    out: Path,
    run: dict[str, Any],
    fn: Callable[..., dict[str, Any]] = process_one,
    timeout_s: float | None = DEFAULT_STUDY_TIMEOUT_S,
) -> None:
    """Process ``keys`` in worker processes (``fn`` = :func:`process_one`); survive workers dying
    or hanging.

    Workers use ``spawn``, not ``fork``: SimpleITK runs threads, and fork() of a multi-threaded
    process can deadlock a child. To bound memory growth, each pool gets at most
    ``STUDIES_PER_WORKER`` studies per worker and is then replaced by a fresh one. (Not
    ``max_tasks_per_child``: on Python 3.12 the executor stops replacing retired workers once
    all of them have retired, so the run hangs forever after ``workers x max_tasks_per_child``
    studies; CPython gh-115634, fixed in 3.13 only. A 4-worker run stalled at study 200.)

    A study running longer than ``timeout_s`` seconds (elapsed time; ``None`` = no limit) has its
    worker process killed, which breaks the pool like any worker death. If a worker dies, the
    pool is rebuilt: the studies that were in flight (``.inflight/<key>`` markers; the executor
    kills every worker, so innocent neighbours are among them) are re-run one at a time in a
    single-worker pool, where a death or timeout identifies the culprit, and the rest continue
    at full width. A study is charged only when identified: a timeout (in any pool) or a death
    while running alone. One charged ``MAX_WORKER_DEATHS`` times is recorded as
    ``PROCESSING_TIMEOUT`` (if its last attempt timed out) or ``PROCESSING_ERROR``, with
    ``errors/<key>.json``; it is never dropped, and the next run retries it.

    Raises :class:`PoolStalledError` (after killing every worker it can) if the pool cannot be
    recovered, e.g. a worker stuck in uninterruptible I/O on a stalled drive: the run stops
    loudly rather than wait forever.
    """
    inflight = out / ".inflight"
    deaths: Counter[str] = Counter()
    timeouts: Counter[str] = Counter()
    last_timed_out: set[str] = set()
    pending = list(keys)
    isolate: list[str] = []  # suspects of a worker death, re-run one at a time

    def charge(k: str, timed_out: bool) -> None:
        deaths[k] += 1
        if timed_out:
            timeouts[k] += 1
            last_timed_out.add(k)
        else:
            last_timed_out.discard(k)

    def give_up(k: str) -> None:
        reason = Reason.PROCESSING_TIMEOUT if k in last_timed_out else Reason.PROCESSING_ERROR
        parts = []
        if timeouts[k]:
            parts.append(f"exceeded the {timeout_s:g} s study timeout {timeouts[k]} times")
        if deaths[k] - timeouts[k]:
            parts.append(f"worker process died {deaths[k] - timeouts[k]} times")
        detail = f"{' and '.join(parts)} on this study (last attempt: {reason})"
        log.error("study failed", extra=log_fields(study=k, reason=str(reason), error=detail))
        _write_error(out, k, detail, "", run, reason)
        record(_error_row(k, detail, reason))

    while pending or isolate:
        solo = bool(isolate)
        batch = isolate if solo else pending[: workers * STUDIES_PER_WORKER]
        finished, broke, suspects, timed_out = _pool_round(
            batch, 1 if solo else workers, kw, record, inflight, fn, timeout_s
        )
        if solo:
            isolate = [k for k in isolate if k not in finished]
            if broke:
                # one study in flight at a time: the suspect is the killer
                culprit = sorted((suspects | timed_out) & set(isolate)) or isolate[:1]
                for k in culprit:
                    charge(k, k in timed_out)
                    if deaths[k] >= MAX_WORKER_DEATHS:
                        give_up(k)
                        isolate.remove(k)
            continue
        pending = [k for k in pending if k not in finished]
        if not broke:
            continue
        # studies in flight when a worker died (the pool kills every worker, so innocent
        # neighbours are suspects too): re-run them alone, so only the culprit is charged
        moved = sorted((suspects | timed_out) & set(pending)) or pending[:1]
        log.error(
            "worker process died or was killed; re-running the in-flight studies one at a time",
            extra=log_fields(remaining=len(pending), suspects=moved, timed_out=sorted(timed_out)),
        )
        for k in sorted(timed_out & set(moved)):
            charge(k, True)  # identified even in a shared pool; plain deaths are charged alone
        isolate = moved
        pending = [k for k in pending if k not in moved]
    shutil.rmtree(inflight, ignore_errors=True)


def _read_marker(p: Path) -> tuple[int, float] | None:
    """(pid, start time) from an in-flight marker, or ``None`` if not (yet) readable."""
    try:
        m = json.loads(p.read_text())
        return int(m["pid"]), float(m["started"])
    except (OSError, ValueError, KeyError, TypeError):
        return None  # vanished (study finished) or being written: look again next poll


def _kill_hung(
    inflight: Path, timeout_s: float, already: set[str], procs: dict[int, Any]
) -> set[str]:
    """Kill the worker of every in-flight study older than ``timeout_s``; returns their keys.

    Only this pool's own workers (``procs``, pid -> Process) are ever signalled: a marker whose
    pid is not one of them (e.g. left by another run in the same folder) is ignored.
    """
    hung: set[str] = set()
    now = time.monotonic()
    for p in inflight.iterdir():
        m = _read_marker(p)
        if p.name in already or m is None or now - m[1] <= timeout_s:
            continue
        pid, started = m
        if pid not in procs:
            continue  # not one of this pool's workers: never signal a foreign process
        if _read_marker(p) != m:
            continue  # finished (or moved on) since the first read: not this study's worker
        log.error(
            "study timed out; killing its worker",
            extra=log_fields(study=p.name, elapsed_s=round(now - started), timeout_s=timeout_s),
        )
        with contextlib.suppress(OSError, ValueError):  # exited on its own meanwhile
            procs[pid].kill()
        hung.add(p.name)
    return hung


def _heartbeat(inflight: Path, n_done: int, n_batch: int) -> None:
    """Log that the run is alive: studies finished in this pool, in flight, oldest age."""
    now = time.monotonic()
    ages = [now - m[1] for p in inflight.iterdir() if (m := _read_marker(p)) is not None]
    log.info(
        "preprocess heartbeat",
        extra=log_fields(
            pool_done=n_done,
            pool_size=n_batch,
            in_flight=len(ages),
            oldest_in_flight_s=round(max(ages)) if ages else 0,
        ),
    )


def _pool_round(
    batch: list[str],
    workers: int,
    kw: dict[str, Any],
    record: Callable[[dict[str, Any]], None],
    inflight: Path,
    fn: Callable[..., dict[str, Any]],
    timeout_s: float | None = None,
) -> tuple[set[str], bool, set[str], set[str]]:
    """One worker pool over ``batch``.

    Returns (finished keys, pool broke, keys in flight at the end, keys killed for a timeout).
    Raises :class:`PoolStalledError` if the pool stops making progress (see ``_run_pool``).
    """
    shutil.rmtree(inflight, ignore_errors=True)
    inflight.mkdir(parents=True)
    finished: set[str] = set()
    timed_out: set[str] = set()
    broke = False
    # no max_tasks_per_child: it hangs on Python 3.12 (see _run_pool); _run_pool recycles pools.
    # Not a `with` block: its exit joins the workers, which would hang on an unkillable one.
    ex = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))
    procs: dict[int, Any] = {}  # every worker process this pool started (pid -> Process)
    manager: Any = None
    futs: dict[Future[dict[str, Any]], str] = {}
    killed_at: dict[str, float] = {}

    def stalled(why: str) -> PoolStalledError:
        # blame only studies identified by the watchdog; others that had started (have a
        # marker) were merely interrupted; queued ones never started and are not listed
        culprits = sorted(set(killed_at) - finished)
        started = {p.name for p in inflight.iterdir()} - finished - set(culprits)
        log.error(
            "worker pool stalled; stopping the run",
            extra=log_fields(why=why, timed_out=culprits, interrupted=sorted(started)),
        )
        return PoolStalledError(culprits, why, sorted(started))

    try:
        futs = {ex.submit(fn, k, inflight=inflight, **kw): k for k in batch}
        # private but stable executor attributes: the only handles on its worker processes and
        # its manager thread (shutdown() clears both, so keep our own references)
        manager = getattr(ex, "_executor_manager_thread", None)
        procs.update(getattr(ex, "_processes", None) or {})
        waiting = set(futs)
        last_beat = last_event = time.monotonic()
        while waiting and not broke:
            done, waiting = wait(waiting, timeout=POLL_S, return_when=FIRST_COMPLETED)
            procs.update(getattr(ex, "_processes", None) or {})
            if done:
                last_event = time.monotonic()
            for fut in done:
                try:
                    row = fut.result()
                except BrokenProcessPool:
                    broke = True
                    break
                record(row)
                finished.add(futs[fut])
            if broke or timeout_s is None:
                pass
            else:
                new = _kill_hung(inflight, timeout_s, timed_out, procs)
                timed_out |= new
                killed_at.update(dict.fromkeys(new, time.monotonic()))
                now = time.monotonic()
                if any(now - t > KILL_GRACE_S for k, t in killed_at.items() if k not in finished):
                    raise stalled("a killed worker did not exit (uninterruptible I/O?)")
                if now - last_event > timeout_s + KILL_GRACE_S:
                    raise stalled(f"no study finished for {round(now - last_event)} s")
            if not broke and time.monotonic() - last_beat >= HEARTBEAT_S:
                _heartbeat(inflight, len(finished), len(batch))
                last_beat = time.monotonic()
    except BaseException:
        # Ctrl-C or a stalled pool: stop now. Kill every worker so none keeps writing outputs
        # after the run has exited; never join them (a stuck one would hang the exit too).
        ex.shutdown(wait=False, cancel_futures=True)
        _kill_all(procs)
        raise
    # bounded shutdown: a worker that will not exit (e.g. stuck after the pool broke) must
    # stop the run, not hang it
    # = shutdown(wait=True) with a time limit: the executor's manager thread joins the workers
    # and exits. (Not Process.join/is_alive here: the manager thread reaps the workers, and a
    # second waiter's is_alive() then reports a reaped worker as alive.)
    procs.update(getattr(ex, "_processes", None) or {})
    ex.shutdown(wait=False)
    if manager is not None:
        manager.join(KILL_GRACE_S)
        if manager.is_alive():
            _kill_all(procs)
            raise stalled("worker processes did not exit at pool shutdown")
    # keep results that completed before the pool broke
    for fut, k in futs.items():
        done_ok = fut.done() and not fut.cancelled() and fut.exception() is None
        if k not in finished and done_ok:
            record(fut.result())
            finished.add(k)
    return finished, broke, {p.name for p in inflight.iterdir()}, timed_out - finished


def _kill_all(procs: dict[int, Any]) -> None:
    """SIGKILL every still-running worker process (best effort, never waits)."""
    for proc in procs.values():
        with contextlib.suppress(OSError, ValueError, AttributeError):
            proc.kill()  # no-op for a worker already reaped; ProcessLookupError if just gone


def _collect_table(out: Path, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """QC table of the whole output folder: every study sidecar with this config, plus errors."""
    rows: dict[str, dict[str, Any]] = {}
    norm_cfg = json.loads(json.dumps(cfg, default=str))
    for p in sorted(out.glob("*.json")):
        try:
            side = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(side, dict) and "study_key" in side and side.get("config") == norm_cfg:
            rows[side["study_key"]] = _row(side["study_key"], side)
    for p in sorted((out / "errors").glob("*.json")):
        try:
            err = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        try:
            reason = Reason(err.get("reason", Reason.PROCESSING_ERROR))
        except ValueError:  # record from another code version: still a failure
            reason = Reason.PROCESSING_ERROR
        rows.setdefault(
            err["study_key"], _error_row(err["study_key"], err.get("error", ""), reason)
        )
    return [rows[k] for k in sorted(rows)]


def _write_table(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=QC_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def verify(out: Path, keys: list[str], check_hash: bool = True) -> dict[str, list[str]]:
    """Check outputs without processing; ``{reason: [keys]}`` for every study not complete."""
    bad: dict[str, list[str]] = {}
    cfg = PreprocessConfig().to_dict()
    for k in keys:
        ok, why = verify_outputs(out, k, cfg, check_hash=check_hash)
        if not ok:
            bad.setdefault(why, []).append(k)
    return bad


#: Exit code when another run holds the output folder's lock.
EXIT_LOCKED = 4


def _lock_folder(out: Path) -> Any:
    """Take an exclusive, non-blocking lock on ``out/.lock`` (one run per output folder).

    Returns the open lock file (keep it open to hold the lock), ``False`` if another run holds
    it, or ``None`` if the filesystem does not support locking (warned, run continues).
    """
    try:
        import fcntl
    except ImportError:  # not POSIX: cannot lock
        return None
    fh = (out / ".lock").open("a")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        return False
    except OSError as e:
        log.warning("output folder lock not supported here", extra=log_fields(error=str(e)))
        fh.close()
        return None
    return fh


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns the exit code (0 = every requested study has a final result)."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--images-dir", type=Path, default=None, help="default: $DATA/picai/images")
    ap.add_argument("--gland-dir", type=Path, default=None, help="default: picai_labels Bosma22b")
    ap.add_argument("--out-dir", type=Path, default=None, help="default: $DATA/preprocessed/v<ver>")
    ap.add_argument(
        "--limit", type=int, default=None, help="first N studies (3, then 30, then all)"
    )
    ap.add_argument("--keys", nargs="*", default=None, help="explicit study keys")
    ap.add_argument(
        "--workers", type=int, default=1, help="worker processes (each study runs in one)"
    )
    ap.add_argument(
        "--study-timeout",
        type=float,
        default=DEFAULT_STUDY_TIMEOUT_S,
        help="seconds before a study's worker is killed (PROCESSING_TIMEOUT after a second "
        "attempt alone); 0 = no limit",
    )
    ap.add_argument(
        "--in-process",
        action="store_true",
        help="debugging only: run studies in this process, one at a time, with no timeout, "
        "heartbeat or crash isolation",
    )
    ap.add_argument("--overwrite", action="store_true", help="reprocess even verified studies")
    ap.add_argument(
        "--verify", action="store_true", help="only check outputs (sizes + sha256); no processing"
    )
    ap.add_argument(
        "--fast-resume",
        action="store_true",
        help="resume check uses file sizes only (skips re-hashing outputs)",
    )
    args = ap.parse_args(argv)

    root = data_root() if None in (args.images_dir, args.gland_dir, args.out_dir) else Path()
    sources = load_sources()
    images = args.images_dir or root / sources["zenodo"]["picai_images"]["local_dir"]
    glands = args.gland_dir or root / sources["picai_labels"]["local_dir"] / GLAND_SUBDIR
    out = args.out_dir or root / "preprocessed" / f"v{PreprocessConfig().version}"
    keys = args.keys or discover_keys(images)
    if args.limit is not None:
        keys = keys[: args.limit]
    check_hash = not args.fast_resume

    if args.verify:
        bad = verify(out, keys, check_hash=check_hash)
        n_bad = sum(len(v) for v in bad.values())
        log.info(
            "preprocess verify",
            extra=log_fields(
                n=len(keys),
                complete=len(keys) - n_bad,
                problems={k: len(v) for k, v in bad.items()},
            ),
        )
        for why, ks in sorted(bad.items()):
            sys.stderr.write(f"{why}: {len(ks)} (e.g. {', '.join(ks[:5])})\n")
        sys.stderr.write(f"{len(keys) - n_bad}/{len(keys)} studies complete in {out}\n")
        return 1 if n_bad else 0

    out.mkdir(parents=True, exist_ok=True)
    lock_fh = _lock_folder(out)  # held (open) until main returns
    if lock_fh is False:
        sys.stderr.write(
            f"another preprocessing run is using {out}; wait for it to finish (or stop it) "
            "before starting a new one\n"
        )
        return EXIT_LOCKED
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + "-" + secrets.token_hex(3)
    run = {"run_id": run_id, "code": code_version()}
    started = time.monotonic()
    log.info("preprocess start", extra=log_fields(n=len(keys), out=str(out), run_id=run_id))
    progress = out / "qc_progress.csv"
    stalled_run: PoolStalledError | None = None
    new_file = not progress.exists()
    rows: list[dict[str, Any]] = []
    with progress.open("a", newline="") as pf:
        pw = csv.DictWriter(pf, fieldnames=("run_id", *QC_COLUMNS))
        if new_file:
            pw.writeheader()

        def record(row: dict[str, Any]) -> None:
            rows.append(row)
            pw.writerow({"run_id": run_id, **row})
            pf.flush()
            if len(rows) % 25 == 0 or len(rows) == len(keys):
                el = time.monotonic() - started
                log.info(
                    "preprocess progress",
                    extra=log_fields(
                        done=len(rows),
                        n=len(keys),
                        elapsed_s=round(el),
                        eta_s=round(el / len(rows) * (len(keys) - len(rows))),
                    ),
                )

        kw = {
            "images": images,
            "glands": glands,
            "out": out,
            "overwrite": args.overwrite,
            "run": run,
            "check_hash": check_hash,
        }
        if args.in_process:
            for k in keys:
                record(process_one(k, **kw))
        else:
            timeout_s = args.study_timeout if args.study_timeout > 0 else None
            try:
                _run_pool(keys, max(1, args.workers), kw, record, out, run, timeout_s=timeout_s)
            except PoolStalledError as e:
                for k in e.keys:
                    detail = (
                        f"exceeded the {timeout_s:g} s study timeout; its worker could not be "
                        f"stopped and the run was stopped ({e.why})"
                    )
                    _write_error(out, k, detail, "", run, Reason.PROCESSING_TIMEOUT)
                    record(_error_row(k, detail, Reason.PROCESSING_TIMEOUT))
                stalled_run = e

    table = _collect_table(out, PreprocessConfig().to_dict())
    _write_table(out / "qc_table.csv", table)
    counts = Counter(
        "timeout"
        if r["errors"] == str(Reason.PROCESSING_TIMEOUT)
        else "error"
        if r["errors"] == str(Reason.PROCESSING_ERROR)
        else ("passed" if str(r["passed"]) == "True" else "qc_failed")
        for r in rows
    )
    summary = {
        **run,
        "config": PreprocessConfig().to_dict(),
        "n_requested": len(keys),
        "counts": dict(counts),
        "elapsed_s": round(time.monotonic() - started, 1),
        "args": {k: str(v) for k, v in vars(args).items() if k not in ("keys",)},
    }
    if stalled_run is not None:
        summary["stopped"] = {
            "reason": "POOL_STALLED",
            "why": stalled_run.why,
            "timed_out": stalled_run.keys,
            "interrupted": stalled_run.interrupted,
        }
    (out / "runs").mkdir(exist_ok=True)
    write_json_atomic(out / "runs" / f"{run_id}.json", summary)
    log.info("preprocess done", extra=log_fields(**dict(counts), n=len(rows), run_id=run_id))
    if stalled_run is not None:
        sys.stderr.write(
            f"STOPPED: the worker pool stalled ({stalled_run.why}); timed out: "
            f"{', '.join(stalled_run.keys) or 'none identified'}. "
            f"{len(rows)}/{len(keys)} studies "
            "recorded. Check the data drive, then re-run the same command to resume.\n"
        )
        return EXIT_STOPPED
    if counts.get("error") or counts.get("timeout"):
        sys.stderr.write(
            f"{counts['error'] + counts['timeout']} studies did not finish (errors or "
            f"timeouts; see {out / 'errors'}); "
            "re-run the same command to retry them\n"
        )
        return 1
    return 0
