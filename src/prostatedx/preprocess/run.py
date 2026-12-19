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
``PROCESSING_ERROR`` and retried next time); outputs are written atomically with the sidecar
last; a re-run skips only studies verified complete (sidecar with the current config and
version, every output file present with its recorded size and sha256); ``--verify`` checks
without processing.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import secrets
import shutil
import sys
import time
import traceback
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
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


def _error_row(key: str, detail: str) -> dict[str, Any]:
    return {
        **{c: "" for c in QC_COLUMNS},
        "study_key": key,
        "fold4_locked": is_locked_study(key),
        "passed": False,
        "errors": str(Reason.PROCESSING_ERROR),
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


def _write_error(out: Path, key: str, detail: str, tb: str, run: dict[str, Any]) -> None:
    """Record a study that raised (``errors/<key>.json``); best effort, never raises."""
    p = out / "errors" / f"{key}.json"
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(p, {"study_key": key, "error": detail, "traceback": tb, "run": run})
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
            marker.touch()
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


#: A study whose worker died this many times is recorded as an error (and retried next run).
MAX_WORKER_DEATHS = 2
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
) -> None:
    """Process ``keys`` in worker processes (``fn`` = :func:`process_one`); survive workers dying.

    Workers use ``spawn``, not ``fork``: SimpleITK runs threads, and fork() of a multi-threaded
    process can deadlock a child. To bound memory growth, each pool gets at most
    ``STUDIES_PER_WORKER`` studies per worker and is then replaced by a fresh one. (Not
    ``max_tasks_per_child``: on Python 3.12 the executor stops replacing retired workers once
    all of them have retired, so the run hangs forever after ``workers x max_tasks_per_child``
    studies; CPython gh-115634, fixed in 3.13 only. A 4-worker run stalled at study 200.) If a
    worker dies (e.g. killed for memory), the pool is rebuilt: the studies that were in flight
    (``.inflight/<key>`` markers; the executor kills every worker, so innocent neighbours are
    among them) are re-run one at a time in a single-worker pool, where a death identifies the
    culprit, and the rest continue at full width. A study whose worker died
    ``MAX_WORKER_DEATHS`` times is recorded as an error.
    """
    inflight = out / ".inflight"
    deaths: Counter[str] = Counter()
    pending = list(keys)
    isolate: list[str] = []  # suspects of a worker death, re-run one at a time

    def give_up(k: str, detail: str) -> None:
        _write_error(out, k, detail, "", run)
        record(_error_row(k, detail))

    while pending or isolate:
        solo = bool(isolate)
        batch = isolate if solo else pending[: workers * STUDIES_PER_WORKER]
        finished, broke, suspects = _pool_round(
            batch, 1 if solo else workers, kw, record, inflight, fn
        )
        if solo:
            isolate = [k for k in isolate if k not in finished]
            if broke:
                # one study in flight at a time: the suspect is the killer
                culprit = sorted(suspects & set(isolate)) or isolate[:1]
                for k in culprit:
                    deaths[k] += 1
                    if deaths[k] >= MAX_WORKER_DEATHS:
                        give_up(k, f"worker process died {deaths[k]} times on this study")
                        isolate.remove(k)
            continue
        pending = [k for k in pending if k not in finished]
        if not broke:
            continue
        # studies in flight when a worker died (the pool kills every worker, so innocent
        # neighbours are suspects too): re-run them alone, so only the culprit is charged
        moved = sorted(suspects & set(pending)) or pending[:1]
        log.error(
            "worker process died; re-running the in-flight studies one at a time",
            extra=log_fields(remaining=len(pending), suspects=moved),
        )
        for k in moved:
            deaths[k] += 1
        isolate = moved
        pending = [k for k in pending if k not in moved]
    shutil.rmtree(inflight, ignore_errors=True)


def _pool_round(
    batch: list[str],
    workers: int,
    kw: dict[str, Any],
    record: Callable[[dict[str, Any]], None],
    inflight: Path,
    fn: Callable[..., dict[str, Any]],
) -> tuple[set[str], bool, set[str]]:
    """One worker pool over ``batch``: returns (finished keys, pool broke, in-flight keys)."""
    shutil.rmtree(inflight, ignore_errors=True)
    inflight.mkdir(parents=True)
    finished: set[str] = set()
    broke = False
    # no max_tasks_per_child: it hangs on Python 3.12 (see _run_pool); _run_pool recycles pools
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        futs = {ex.submit(fn, k, inflight=inflight, **kw): k for k in batch}
        try:
            for fut in as_completed(futs):
                try:
                    row = fut.result()
                except BrokenProcessPool:
                    broke = True
                    break
                record(row)
                finished.add(futs[fut])
        except KeyboardInterrupt:
            # stop now: queued studies are cancelled; finished ones are on disk and a
            # re-run resumes after them
            ex.shutdown(wait=False, cancel_futures=True)
            raise
        # keep results that completed before the pool broke
        for fut, k in futs.items():
            done_ok = fut.done() and not fut.cancelled() and fut.exception() is None
            if k not in finished and done_ok:
                record(fut.result())
                finished.add(k)
    return finished, broke, {p.name for p in inflight.iterdir()}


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
        rows.setdefault(err["study_key"], _error_row(err["study_key"], err.get("error", "")))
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
    ap.add_argument("--workers", type=int, default=1)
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
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + "-" + secrets.token_hex(3)
    run = {"run_id": run_id, "code": code_version()}
    started = time.monotonic()
    log.info("preprocess start", extra=log_fields(n=len(keys), out=str(out), run_id=run_id))
    progress = out / "qc_progress.csv"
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
        if args.workers > 1:
            _run_pool(keys, args.workers, kw, record, out, run)
        else:
            for k in keys:
                record(process_one(k, **kw))

    table = _collect_table(out, PreprocessConfig().to_dict())
    _write_table(out / "qc_table.csv", table)
    counts = Counter(
        "error"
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
    (out / "runs").mkdir(exist_ok=True)
    write_json_atomic(out / "runs" / f"{run_id}.json", summary)
    log.info("preprocess done", extra=log_fields(**dict(counts), n=len(rows), run_id=run_id))
    if counts.get("error"):
        sys.stderr.write(
            f"{counts['error']} studies raised errors (see {out / 'errors'}); "
            "re-run the same command to retry them\n"
        )
        return 1
    return 0
