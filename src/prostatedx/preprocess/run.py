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
import sys
import time
import traceback
from collections import Counter
from collections.abc import Iterable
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
) -> dict[str, Any]:
    """Preprocess one study unless it is verified complete; returns its QC-table row.

    Never raises for a study-level failure: an exception becomes a ``PROCESSING_ERROR`` row and
    an ``errors/<key>.json`` record (with traceback), and the study is retried on the next run.
    """
    err_path = out / "errors" / f"{key}.json"
    try:
        if not overwrite:
            ok, _ = verify_outputs(out, key, PreprocessConfig().to_dict(), check_hash=check_hash)
            if ok:
                err_path.unlink(missing_ok=True)
                return _row(key, json.loads((out / f"{key}.json").read_text()))
        row = _process(key, images, glands, out, run or {})
        err_path.unlink(missing_ok=True)
        return row
    except Exception as e:  # failure isolation: one bad study must not stop the run
        detail = f"{type(e).__name__}: {e}"
        log.error("preprocess failed", extra=log_fields(study=key, error=detail[:300]))
        _write_error(out, key, detail, traceback.format_exc(), run or {})
        return _error_row(key, detail)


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
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(3)
    run = {"run_id": run_id, "code": code_version()}
    started = time.monotonic()
    log.info("preprocess start", extra=log_fields(n=len(keys), out=str(out), run_id=run_id))
    progress = out / "qc_progress.csv"
    new_file = not progress.exists()
    rows: list[dict[str, Any]] = []
    crashed: list[str] = []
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
            # spawn, not fork: SimpleITK runs threads, and fork() of a multi-threaded process
            # can deadlock a child; workers are recycled to bound memory growth
            with ProcessPoolExecutor(
                args.workers,
                mp_context=multiprocessing.get_context("spawn"),
                max_tasks_per_child=50,
            ) as ex:
                futs = {ex.submit(process_one, k, **kw): k for k in keys}
                try:
                    for fut in as_completed(futs):
                        record(fut.result())
                except BrokenProcessPool:
                    # a worker died (e.g. killed for memory). Keep results that did finish;
                    # every other study is recorded as an error and retried on the next run.
                    done = {r["study_key"] for r in rows}
                    for fut, k in futs.items():
                        finished = fut.done() and not fut.cancelled()
                        if k not in done and finished and fut.exception() is None:
                            record(fut.result())
                            done.add(k)
                    crashed = [k for k in keys if k not in done]
                    for k in crashed:
                        detail = "worker process died (out of memory?) before this study finished"
                        _write_error(out, k, detail, "", run)
                        record(_error_row(k, detail))
                except KeyboardInterrupt:
                    # stop now: queued studies are cancelled; finished ones are on disk and a
                    # re-run resumes after them
                    ex.shutdown(wait=False, cancel_futures=True)
                    raise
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
