"""Publish a run's aggregate summary into git: ``results/<experiment>/<run_id>/``.

Git history is the project's provenance and narrative trail, so every *official* run's summary is
committed. Only aggregates go in (hard rule 1): an allowlist of small JSON files, each checked
for per-case content. Per-case outputs (``oof.csv``, predictions), checkpoints and images stay in
``$PROSTATEDX_DATA/runs``; their sha256 is recorded in ``PUBLISHED.json`` so the committed summary
still pins them.

Refused:

* scratch runs, and runs whose ``provenance.json`` has ``git_dirty`` other than ``false``;
* runs whose ``git_sha`` is not a commit in this repository's history (``HEAD`` must contain it);
* any file outside :data:`ALLOWED_FILES` (withheld, not copied), and any allowed file that is
  large, is not JSON, holds a PI-CAI study key or a per-case field name, or holds a
  list/object longer than :data:`MAX_ITEMS` (a per-case table in disguise);
* runs on a locked cohort (provenance ``locked_cohorts``: ``picai_fold4``, ``prostate158``)
  unless the test lock is open (hard rules 2 and 3), and a second publication of the same locked
  cohort (locked results are committed exactly once, after ``sap-v1``);
* re-publishing a run ID: a published summary is never edited; a correction is a new run.

The published ``run_id`` is ``<provenance created_utc as YYYYMMDDTHHMMSSZ>_<sha7>``, so it comes
from the provenance record itself; the source directory name is kept in ``PUBLISHED.json``.

Usage (on the Mac: ``make publish-results RUN=<run dir>``)::

    python -m prostatedx.publish <run dir> [--results-root results] [--dry-run]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from prostatedx.data.manifests import REPO_ROOT, data_root
from prostatedx.utils import test_lock
from prostatedx.utils.logging import get_logger, log_fields
from prostatedx.utils.provenance import SCRATCH

log = get_logger(__name__)

#: Written by ``make fusion-check`` after the run; has its own code version (ADR-0010).
FUSION_FILE = "fusion_check.json"
#: Aggregate files that may be committed. Anything else in a run directory is withheld (hashed).
ALLOWED_FILES = (
    "metrics.json",
    "provenance.json",
    "timing.json",
    "mlflow.json",
    FUSION_FILE,
)
#: Files a run must have to be published, plus at least one other allowlisted file (an eval or
#: baseline run has ``metrics.json``; a training run has ``timing.json`` / ``mlflow.json``).
REQUIRED_FILES = ("provenance.json",)
#: Name of the record the publisher writes next to the copied files.
RECORD = "PUBLISHED.json"
#: Largest allowed file (bytes). Aggregates are small; a big file is a per-case table.
MAX_FILE_BYTES = 256 * 1024
#: Longest allowed JSON list / most keys in a JSON object. Summarized curves (ROC resampled to
#: <= 101 points, calibration bins, decision curves at 0.01 steps) fit; one entry per study of a
#: CV fold (~300) or of locked fold 4 (296) does not. Small per-case lists are caught by
#: :data:`PER_CASE_KEYS` instead, not by size.
MAX_ITEMS = 120
#: JSON keys that only per-case outputs use. Any of them, at any depth, refuses the file.
PER_CASE_KEYS = frozenset(
    {"study_key", "study_keys", "study_id", "study_ids", "patient_id", "patient_ids",
     "case_id", "case_ids", "per_case", "predictions", "oof", "y_true", "y_pred", "y_score",
     "y_prob"}
)  # fmt: skip
#: PI-CAI study key ``{patient_id}_{study_id}`` (5 + 7 digits).
STUDY_KEY = re.compile(r"(?<!\d)\d{5}_\d{7}(?!\d)")
#: Locked cohorts a run may declare in ``provenance.json`` ``locked_cohorts``.
LOCKED_COHORTS = frozenset({"picai_fold4", "prostate158"})
#: Experiment names that look like locked-test runs must declare their locked cohort.
LOCKED_NAME_HINT = re.compile(r"fold_?4|prostate_?158|p158|locked|unlock", re.IGNORECASE)
RESULTS_ROOT = REPO_ROOT / "results"
_SHA = re.compile(r"^[0-9a-f]{40}$")
_STAMP = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


class PublishError(RuntimeError):
    """Raised when a run may not be published; the message says why."""


@dataclass
class Plan:
    """What :func:`publish` will copy and record."""

    experiment: str
    run_id: str
    dest: Path
    files: dict[str, str] = field(default_factory=dict)  # name -> sha256 (published)
    withheld: dict[str, str] = field(default_factory=dict)  # name -> sha256 | "directory"
    locked_cohorts: list[str] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)


def sha256(path: Path) -> str:
    """Hex sha256 of a file's bytes."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        ["git", "-C", str(repo), *args],  # noqa: S607
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def commit_in_history(sha: str, repo: Path = REPO_ROOT) -> bool:
    """True if ``sha`` is a commit that ``HEAD`` contains (the run's code is in this history)."""
    return _git(repo, "merge-base", "--is-ancestor", sha, "HEAD").returncode == 0


def _too_big(obj: Any, where: str = "$") -> str | None:
    """Path of the first list/object in ``obj`` with more than :data:`MAX_ITEMS` entries."""
    if isinstance(obj, list | dict):
        if len(obj) > MAX_ITEMS:
            return where
        items: Iterable[tuple[str, Any]] = (
            ((str(k), v) for k, v in obj.items())
            if isinstance(obj, dict)
            else ((str(i), v) for i, v in enumerate(obj))
        )
        for k, v in items:
            hit = _too_big(v, f"{where}.{k}")
            if hit:
                return hit
    return None


def _per_case_key(obj: Any, where: str = "$") -> str | None:
    """Path of the first key in :data:`PER_CASE_KEYS` anywhere in ``obj``."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in PER_CASE_KEYS:
                return f"{where}.{k}"
            hit = _per_case_key(v, f"{where}.{k}")
            if hit:
                return hit
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hit = _per_case_key(v, f"{where}.{i}")
            if hit:
                return hit
    return None


def check_aggregate(path: Path) -> None:
    """Raise :class:`PublishError` if ``path`` could hold per-case content."""
    size = path.stat().st_size
    if size > MAX_FILE_BYTES:
        raise PublishError(f"{path.name}: {size} bytes > {MAX_FILE_BYTES} (per-case table?)")
    check_aggregate_text(path.read_text(encoding="utf-8"), path.name)


def check_aggregate_text(text: str, name: str) -> None:
    """:func:`check_aggregate` on JSON text already in memory (``name`` is for messages)."""
    if len(text.encode()) > MAX_FILE_BYTES:
        raise PublishError(f"{name}: larger than {MAX_FILE_BYTES} bytes (per-case table?)")
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        raise PublishError(f"{name}: not valid JSON ({e.msg})") from None
    if STUDY_KEY.search(text):
        raise PublishError(f"{name}: contains a PI-CAI study key (per-case content)")
    key = _per_case_key(obj)
    if key:
        raise PublishError(f"{name}: {key} is a per-case field")
    where = _too_big(obj)
    if where:
        raise PublishError(f"{name}: {where} has > {MAX_ITEMS} entries (per-case content?)")


def run_id_from(prov: dict[str, Any]) -> str:
    """The run directory's name (``run_name``) if recorded, else built from ``created_utc``.

    Both have the form ``<YYYYMMDDTHHMMSSZ>_<sha7>``. Training runs record ``run_name``: on Modal
    the directory is named before the job starts, so its stamp differs from ``created_utc``.
    """
    created = str(prov.get("created_utc", ""))
    if not _STAMP.match(created):
        raise PublishError(f"provenance created_utc {created!r} is not YYYY-MM-DDTHH:MM:SSZ")
    sha7 = prov["git_sha"][:7]
    name = prov.get("run_name")
    if name is not None:
        if not re.fullmatch(rf"\d{{8}}T\d{{6}}Z_{re.escape(sha7)}", str(name)):
            raise PublishError(f"provenance run_name {name!r} is not <UTC stamp>_{sha7}")
        return str(name)
    return f"{created.replace('-', '').replace(':', '')}_{sha7}"


def _published_locked(results_root: Path) -> dict[str, Path]:
    """Locked cohort -> the already-published run directory that reported it."""
    seen: dict[str, Path] = {}
    for rec in sorted(results_root.glob(f"*/*/{RECORD}")):
        doc = json.loads(rec.read_text())
        for c in doc.get("locked_cohorts", []):
            seen.setdefault(str(c), rec.parent)
    return seen


def sap_tag_time(repo: Path = REPO_ROOT) -> str | None:
    """UTC creation time (``YYYY-MM-DDTHH:MM:SSZ``) of the ``sap-v1`` tag, or None if absent."""
    out = _git(
        repo, "for-each-ref", f"refs/tags/{test_lock.SAP_TAG}", "--format=%(creatordate:unix)"
    ).stdout.strip()
    if not out:
        return None
    return datetime.fromtimestamp(int(out), UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def check_locked(prov: dict[str, Any], results_root: Path, repo: Path = REPO_ROOT) -> list[str]:
    """Validate ``locked_cohorts``; enforce the test lock and publish-once. Returns the cohorts.

    A run must declare ``locked_cohorts`` (``provenance.collect`` always writes it). Runs from
    before the key existed may omit it only if they predate the ``sap-v1`` tag: before that tag
    the loaders' test lock could not open, so such a run cannot have touched a locked cohort.
    ``test_unlocked`` is copied into ``PUBLISHED.json`` for the reader; it does not refuse a run,
    since development runs made while the flag is set are legitimate.
    """
    if "locked_cohorts" not in prov:
        tag = sap_tag_time(repo)
        if tag is not None and str(prov.get("created_utc", "")) >= tag:
            raise PublishError(
                "provenance has no locked_cohorts and the run is not older than sap-v1; "
                "re-run with current code (provenance.collect records it)"
            )
    raw = prov.get("locked_cohorts", [])
    if not isinstance(raw, list) or not all(isinstance(c, str) for c in raw):
        raise PublishError("provenance locked_cohorts must be a list of strings")
    unknown = sorted(set(raw) - LOCKED_COHORTS)
    if unknown:
        raise PublishError(f"unknown locked cohort(s) {unknown}; known: {sorted(LOCKED_COHORTS)}")
    experiment = str(prov["experiment"])
    if not raw and LOCKED_NAME_HINT.search(experiment):
        raise PublishError(
            f"experiment {experiment!r} looks like a locked-test run but provenance declares no "
            "locked_cohorts; refusing rather than guessing"
        )
    if raw:
        test_lock.assert_unlocked(f"publishing {sorted(raw)} results")
        already = {c: d for c, d in _published_locked(results_root).items() if c in raw}
        if already:
            done = ", ".join(f"{c} in {d}" for c, d in sorted(already.items()))
            raise PublishError(f"locked results are published exactly once; already: {done}")
    return sorted(raw)


def check_fusion_file(path: Path, repo: Path = REPO_ROOT) -> None:
    """``fusion_check.json`` is written after training, so its own code version is checked too.

    It must name this run and come from a clean tree at a commit in this history.
    """
    doc = json.loads(path.read_text())
    doc = doc if isinstance(doc, dict) else {}
    made = doc.get("provenance")
    made = made if isinstance(made, dict) else {}
    run = f"{path.parent.parent.name}/{path.parent.name}"
    if doc.get("run") != run:
        raise PublishError(f"{path.name}: made for run {doc.get('run')!r}, not {run!r}")
    if made.get("git_dirty") is not False:
        raise PublishError(f"{path.name}: not made from a clean tree; rerun make fusion-check")
    sha = str(made.get("git_sha", ""))
    if not _SHA.match(sha) or not commit_in_history(sha, repo):
        raise PublishError(f"{path.name}: its commit {sha[:7]!r} is not in this history")


def plan(run_dir: Path, results_root: Path = RESULTS_ROOT, repo: Path = REPO_ROOT) -> Plan:
    """Check ``run_dir`` and return what would be published; raises :class:`PublishError`."""
    if not run_dir.is_dir():
        raise PublishError(f"run directory not found: {run_dir}")
    missing = [f for f in REQUIRED_FILES if not (run_dir / f).is_file()]
    if missing:
        raise PublishError(f"run directory lacks {missing}")
    others = [f for f in ALLOWED_FILES if f not in REQUIRED_FILES]
    if not any((run_dir / f).is_file() for f in others):
        raise PublishError(f"run directory has none of {others}: nothing to publish")
    try:
        prov = json.loads((run_dir / "provenance.json").read_text())
    except json.JSONDecodeError as e:
        raise PublishError(f"provenance.json: not valid JSON ({e.msg})") from None
    if not isinstance(prov, dict):
        raise PublishError("provenance.json must be a JSON object")

    experiment = str(prov.get("experiment", ""))
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", experiment):
        raise PublishError(f"provenance experiment {experiment!r} is missing or not a safe name")
    if experiment == SCRATCH:
        raise PublishError("scratch runs are never published or cited")
    if prov.get("git_dirty") is not False:
        raise PublishError(
            f"provenance git_dirty is {prov.get('git_dirty')!r}, not false: only runs launched "
            "from a clean tree are published"
        )
    sha = str(prov.get("git_sha", ""))
    if not _SHA.match(sha):
        raise PublishError(f"provenance git_sha {sha!r} is not a full commit SHA")
    if not commit_in_history(sha, repo):
        raise PublishError(
            f"commit {sha[:7]} is not in this checkout's history (git fetch, or publish from "
            "a branch that contains it)"
        )
    locked = check_locked(prov, results_root, repo)

    run_id = run_id_from(prov)
    dest = results_root / experiment / run_id
    if dest.exists():
        raise PublishError(f"{dest} already exists: published summaries are never edited")

    p = Plan(experiment, run_id, dest, locked_cohorts=locked, provenance=prov)
    for entry in sorted(run_dir.iterdir()):
        if entry.name.startswith("."):
            continue
        if entry.name in ALLOWED_FILES and entry.is_file():
            check_aggregate(entry)
            if entry.name == FUSION_FILE:
                check_fusion_file(entry, repo)
            p.files[entry.name] = sha256(entry)
        elif entry.is_dir():
            p.withheld[entry.name + "/"] = "directory"
        else:
            p.withheld[entry.name] = sha256(entry)
    return p


def withheld_record(withheld: dict[str, str]) -> dict[str, Any]:
    """Withheld files by name, or (if names could be per-case IDs, or there are many) a count
    plus one sha256 over the sorted ``name  hash`` lines, so no study key reaches git."""
    names = "\n".join(withheld)
    if len(withheld) <= MAX_ITEMS and not STUDY_KEY.search(names):
        return {"withheld_sha256": withheld}
    listing = "".join(f"{n}  {h}\n" for n, h in sorted(withheld.items()))
    return {
        "withheld_n_entries": len(withheld),
        "withheld_listing_sha256": hashlib.sha256(listing.encode()).hexdigest(),
    }


def publish(run_dir: Path, results_root: Path = RESULTS_ROOT, repo: Path = REPO_ROOT) -> Plan:
    """Copy the allowlisted aggregates of ``run_dir`` and write ``PUBLISHED.json``."""
    p = plan(run_dir, results_root, repo)
    record: dict[str, Any] = {
        "experiment": p.experiment,
        "run_id": p.run_id,
        "source_run_dir": run_dir.name,
        "git_sha": p.provenance["git_sha"],
        "locked_cohorts": p.locked_cohorts,
        "test_unlocked": p.provenance.get("test_unlocked"),
        "published_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files_sha256": p.files,
        **withheld_record(p.withheld),
        "note": "Aggregates only. Withheld files stay in $PROSTATEDX_DATA/runs (hard rule 1). "
        "Research use only.",
    }
    text = json.dumps(record, indent=2) + "\n"
    check_aggregate_text(text, RECORD)
    # Build in a temporary sibling and rename, so a failure never leaves a partial folder
    # that would block the retry ("never edited").
    p.dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.dest.parent / f".{p.run_id}.partial"
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        tmp.mkdir()
        for name in p.files:
            (tmp / name).write_bytes((run_dir / name).read_bytes())
            if sha256(tmp / name) != p.files[name]:
                raise PublishError(f"{name}: copy does not match the source hash")
        (tmp / RECORD).write_text(text)
        tmp.rename(p.dest)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return p


def resolve_run_dir(arg: str) -> Path:
    """``arg`` as given, else relative to ``$PROSTATEDX_DATA`` (``runs/<exp>/<id>``)."""
    p = Path(arg).expanduser()
    if p.is_dir() or p.is_absolute():
        return p
    return data_root() / p


def main(argv: list[str] | None = None) -> int:
    """CLI: publish one run directory; exit 1 with the reason if it is refused."""
    ap = argparse.ArgumentParser(description="Publish a run's aggregate summary into results/")
    ap.add_argument("run_dir", help="run directory (absolute, or relative to $PROSTATEDX_DATA)")
    ap.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    ap.add_argument("--dry-run", action="store_true", help="check and list, write nothing")
    args = ap.parse_args(argv)
    run_dir = resolve_run_dir(args.run_dir)
    try:
        p = (
            plan(run_dir, args.results_root)
            if args.dry_run
            else publish(run_dir, args.results_root)
        )
    except (PublishError, test_lock.TestSetLockedError) as e:
        log.error("publish refused", extra=log_fields(reason=str(e)))
        return 1
    rel = p.dest.relative_to(REPO_ROOT) if p.dest.is_relative_to(REPO_ROOT) else p.dest
    log.info(
        "dry run: nothing written" if args.dry_run else "published",
        extra=log_fields(
            dest=str(rel),
            published=sorted(p.files),
            withheld=sorted(p.withheld),
            locked_cohorts=p.locked_cohorts,
            next=f"add a docs/RESULTS.md entry citing {rel}, then commit both: "
            f'git add {rel} docs/RESULTS.md && git commit -m "exp: publish {p.experiment} '
            f'{p.run_id}"',
        ),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
