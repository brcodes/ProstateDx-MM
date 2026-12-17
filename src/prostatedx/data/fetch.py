"""Download and verify pinned data sources (``make data-fetch``).

* Zenodo records (PI-CAI images, Prostate158): the record's file list and md5 checksums are
  pinned in ``data_manifests/zenodo/<record>.json`` on first fetch (commit that file). On later
  fetches the live record must match the pin, or we stop. Every file is md5-verified, and
  downloads resume after interruption.
* ``picai_labels``: cloned and checked out at the commit pinned in ``sources.json``.

Extraction is generic and label-blind, so it is allowed for locked studies (hard rule 2:
manifests and identical generic handling only). Nothing here reads image content.

Usage: ``python -m prostatedx.data.fetch [--only picai_images prostate158_train ...]``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import requests

from prostatedx.data.manifests import MANIFEST_DIR, data_root, load_sources
from prostatedx.utils.logging import get_logger, log_fields

log = get_logger(__name__)
ZENODO_API = "https://zenodo.org/api/records/{record}"
CHUNK = 8 * 1024 * 1024


class IntegrityError(RuntimeError):
    """Checksum, pin or archive-safety violation."""


def md5sum(path: Path, chunk: int = CHUNK) -> str:
    """Return the hex md5 of a file, streamed."""
    h = hashlib.md5()  # noqa: S324 - integrity check against Zenodo's published md5
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def parse_zenodo_files(record_json: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize a Zenodo record's ``files`` into ``[{key, size, md5, url}]`` sorted by key."""
    files = record_json.get("files")
    if isinstance(files, dict):  # some API variants nest entries
        files = files.get("entries", [])
        files = list(files.values()) if isinstance(files, dict) else files
    if not files:
        raise IntegrityError("Zenodo record lists no files")
    out = []
    for f in files:
        checksum = str(f["checksum"])
        algo, _, digest = checksum.partition(":")
        if algo != "md5" or not digest:
            raise IntegrityError(f"unexpected checksum format: {checksum}")
        links = f.get("links", {})
        url = links.get("self") or links.get("content") or links.get("download")
        out.append({"key": f["key"], "size": int(f["size"]), "md5": digest, "url": url})
    return sorted(out, key=lambda d: d["key"])


def pin_or_check(
    record: str, live: list[dict[str, Any]], manifest_dir: Path
) -> list[dict[str, Any]]:
    """Write the pin on first use; afterwards require the live list to match it exactly."""
    pin_path = manifest_dir / "zenodo" / f"{record}.json"
    slim = [{k: f[k] for k in ("key", "size", "md5")} for f in live]
    if not pin_path.exists():
        pin_path.parent.mkdir(parents=True, exist_ok=True)
        pin_path.write_text(json.dumps({"record": record, "files": slim}, indent=1) + "\n")
        log.info("pinned zenodo record", extra=log_fields(record=record, n_files=len(slim)))
        return live
    pinned = json.loads(pin_path.read_text())["files"]
    if pinned != slim:
        raise IntegrityError(
            f"Zenodo record {record} differs from pinned {pin_path}. Stop and review (CLAUDE.md "
            "rule 12) before re-pinning."
        )
    return live


class TransientHTTPError(RuntimeError):
    """A retryable server response (5xx or 429)."""


RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
RETRYABLE = (
    TransientHTTPError,
    requests.ConnectionError,
    requests.Timeout,
    requests.exceptions.ChunkedEncodingError,
)


def _stream_to_part(url: str, part: Path, size: int, session: requests.Session) -> None:
    """One attempt: append from the current partial size (HTTP Range) until ``size`` bytes."""
    have = part.stat().st_size if part.exists() else 0
    if have >= size:
        return
    headers = {"Range": f"bytes={have}-"} if have else {}
    with session.get(url, headers=headers, stream=True, timeout=60) as r:
        if r.status_code in RETRY_STATUS:
            raise TransientHTTPError(f"HTTP {r.status_code}")
        r.raise_for_status()
        if have and r.status_code != 206:  # server ignored Range: restart from zero
            have = 0
        with part.open("ab" if have else "wb") as f:
            for block in r.iter_content(CHUNK):
                f.write(block)


def download(
    url: str,
    dest: Path,
    size: int,
    md5: str,
    session: requests.Session,
    *,
    max_attempts: int = 8,
    backoff_s: float = 5.0,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Resumable download to ``dest`` with size + md5 verification. Skips verified files.

    Transient failures (HTTP 429/5xx, connection resets, timeouts, truncated chunks) are retried
    up to ``max_attempts`` times with exponential backoff (5, 10, 20 ... capped at 300 s); each
    retry resumes from the bytes already on disk. Other HTTP errors fail immediately.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    ok_marker = dest.with_name(dest.name + ".md5ok")
    if dest.exists() and ok_marker.exists() and ok_marker.read_text().strip() == md5:
        return
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, max_attempts + 1):
        try:
            _stream_to_part(url, part, size, session)
            break
        except RETRYABLE as e:
            if attempt == max_attempts:
                raise
            wait = min(backoff_s * 2 ** (attempt - 1), 300.0)
            have = part.stat().st_size if part.exists() else 0
            log.warning(
                "transient download error; will resume",
                extra=log_fields(
                    file=dest.name,
                    attempt=attempt,
                    error=type(e).__name__,
                    detail=str(e),
                    bytes_on_disk=have,
                    retry_in_s=wait,
                ),
            )
            sleep(wait)
    if part.stat().st_size != size:
        raise IntegrityError(f"{dest.name}: size {part.stat().st_size} != expected {size}")
    got = md5sum(part)
    if got != md5:
        part.unlink()
        raise IntegrityError(f"{dest.name}: md5 {got} != expected {md5} (partial file removed)")
    part.rename(dest)
    ok_marker.write_text(md5 + "\n")
    log.info("verified", extra=log_fields(file=dest.name, bytes=size))


def safe_extract(archive: Path, target: Path) -> None:
    """Extract a zip, refusing absolute paths and ``..`` traversal. Idempotent via marker."""
    marker = target / f".extracted-{archive.name}"
    if marker.exists():
        return
    target.mkdir(parents=True, exist_ok=True)
    root = target.resolve()
    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():
            resolved = (root / name).resolve()
            if not resolved.is_relative_to(root):
                raise IntegrityError(f"unsafe path in {archive.name}: {name}")
        zf.extractall(root)
    marker.write_text("ok\n")


def _get_json(
    url: str, session: requests.Session, *, max_attempts: int = 5, backoff_s: float = 5.0
) -> Any:
    """GET JSON with the same transient-error retry policy as :func:`download`."""
    for attempt in range(1, max_attempts + 1):
        try:
            r = session.get(url, timeout=60)
            if r.status_code in RETRY_STATUS:
                raise TransientHTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r.json()
        except RETRYABLE:
            if attempt == max_attempts:
                raise
            time.sleep(min(backoff_s * 2 ** (attempt - 1), 300.0))
    raise AssertionError("unreachable")


def fetch_zenodo(name: str, spec: dict[str, Any], root: Path, session: requests.Session) -> None:
    """Fetch, verify and extract one pinned Zenodo record."""
    record = spec["record"]
    meta = _get_json(ZENODO_API.format(record=record), session)
    (MANIFEST_DIR / "zenodo").mkdir(parents=True, exist_ok=True)
    lic = meta.get("metadata", {}).get("license")
    (MANIFEST_DIR / "zenodo" / f"{record}.license.json").write_text(
        json.dumps({"record": record, "license": lic}, indent=1) + "\n"
    )
    files = pin_or_check(record, parse_zenodo_files(meta), MANIFEST_DIR)
    raw_dir = root / "raw" / "zenodo" / record
    out_dir = root / spec["local_dir"]
    for f in files:
        url = f["url"] or f"{ZENODO_API.format(record=record)}/files/{f['key']}/content"
        dest = raw_dir / f["key"]
        download(url, dest, f["size"], f["md5"], session)
        if dest.suffix == ".zip":
            safe_extract(dest, out_dir)
    log.info("zenodo record ready", extra=log_fields(name=name, record=record))


def _git(*args: str) -> str:
    """Run git with fixed arguments (no shell) and return stdout."""
    out = subprocess.run(["git", *args], check=True, capture_output=True, text=True)  # noqa: S603,S607
    return out.stdout.strip()


def fetch_picai_labels(spec: dict[str, Any], root: Path) -> None:
    """Clone ``picai_labels`` and check out the pinned commit; verify HEAD."""
    dest = root / spec["local_dir"]
    if not (dest / ".git").exists():
        _git("clone", spec["repo"], str(dest))
    _git("-C", str(dest), "fetch", "--quiet", "origin")
    _git("-C", str(dest), "checkout", "--quiet", spec["commit"])
    head = _git("-C", str(dest), "rev-parse", "HEAD")
    if head != spec["commit"]:
        raise IntegrityError(f"picai_labels HEAD {head} != pinned {spec['commit']}")
    log.info("picai_labels pinned", extra=log_fields(commit=head))


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    sources = load_sources()
    targets = ["picai_labels", *sources["zenodo"].keys()]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="+", choices=targets, default=targets)
    args = ap.parse_args(argv)
    root = data_root()
    with requests.Session() as session:
        session.headers["User-Agent"] = "prostatedx-data-fetch"
        token = os.environ.get("ZENODO_TOKEN", "").strip()
        if token:  # only needed if a record turns out to be restricted; never logged
            session.params = {"access_token": token}
        for name in args.only:
            if name == "picai_labels":
                fetch_picai_labels(sources["picai_labels"], root)
            else:
                fetch_zenodo(name, sources["zenodo"][name], root, session)


if __name__ == "__main__":
    main()
