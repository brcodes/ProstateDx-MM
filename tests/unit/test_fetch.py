"""Download integrity helpers (no network)."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest
import requests

from prostatedx.data.fetch import (
    IntegrityError,
    TransientHTTPError,
    download,
    md5sum,
    parse_zenodo_files,
    pin_or_check,
    safe_extract,
)


def test_md5sum(tmp_path: Path) -> None:
    p = tmp_path / "f"
    p.write_bytes(b"prostate")
    assert md5sum(p, chunk=3) == hashlib.md5(b"prostate").hexdigest()


def _record() -> dict[str, object]:
    return {
        "files": [
            {"key": "b.zip", "size": 2, "checksum": "md5:bb", "links": {"self": "u2"}},
            {"key": "a.zip", "size": 1, "checksum": "md5:aa", "links": {"self": "u1"}},
        ]
    }


def test_parse_sorts_and_strips_prefix() -> None:
    files = parse_zenodo_files(_record())
    assert [f["key"] for f in files] == ["a.zip", "b.zip"]
    assert files[0]["md5"] == "aa"


def test_parse_rejects_non_md5() -> None:
    rec = {"files": [{"key": "a", "size": 1, "checksum": "sha1:zz", "links": {}}]}
    with pytest.raises(IntegrityError):
        parse_zenodo_files(rec)


def test_pin_then_detect_change(tmp_path: Path) -> None:
    live = parse_zenodo_files(_record())
    pin_or_check("123", live, tmp_path)
    assert json.loads((tmp_path / "zenodo" / "123.json").read_text())["files"][0]["md5"] == "aa"
    pin_or_check("123", live, tmp_path)  # identical: ok
    live[0]["md5"] = "changed"
    with pytest.raises(IntegrityError):
        pin_or_check("123", live, tmp_path)


def test_safe_extract_blocks_traversal(tmp_path: Path) -> None:
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("../escape.txt", "x")
    with pytest.raises(IntegrityError):
        safe_extract(z, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_safe_extract_ok_and_idempotent(tmp_path: Path) -> None:
    z = tmp_path / "ok.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("10000/10000_1000000_t2w.mha", "x")
    safe_extract(z, tmp_path / "out")
    safe_extract(z, tmp_path / "out")
    assert (tmp_path / "out" / "10000" / "10000_1000000_t2w.mha").exists()


class _Resp:
    def __init__(self, status: int, body: bytes = b"", fail_after: int | None = None) -> None:
        self.status_code = status
        self._body = body
        self._fail_after = fail_after

    def __enter__(self) -> _Resp:
        return self

    def __exit__(self, *a: object) -> None:
        return None

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def iter_content(self, _chunk: int):  # type: ignore[no-untyped-def]
        if self._fail_after is None:
            yield self._body
            return
        yield self._body[: self._fail_after]
        raise requests.exceptions.ChunkedEncodingError("connection broken")


class _Session:
    """Serves ``payload`` with HTTP Range support after scripted failures."""

    def __init__(self, payload: bytes, script: list[str]) -> None:
        self.payload = payload
        self.script = script
        self.ranges: list[str | None] = []

    def get(self, url: str, headers: dict[str, str] | None = None, **_: object) -> _Resp:
        rng = (headers or {}).get("Range")
        self.ranges.append(rng)
        start = int(rng.split("=")[1].rstrip("-")) if rng else 0
        step = self.script.pop(0) if self.script else "ok"
        if step == "500":
            return _Resp(500)
        if step == "404":
            return _Resp(404)
        body = self.payload[start:]
        status = 206 if rng else 200
        if step == "break":
            return _Resp(status, body, fail_after=len(body) // 2)
        return _Resp(status, body)


def test_download_retries_5xx_and_resumes(tmp_path: Path) -> None:
    payload = bytes(range(256)) * 40
    md5 = hashlib.md5(payload).hexdigest()
    sess = _Session(payload, ["500", "break", "ok"])
    waits: list[float] = []
    download("u", tmp_path / "f.zip", len(payload), md5, sess, sleep=waits.append)  # type: ignore[arg-type]
    assert (tmp_path / "f.zip").read_bytes() == payload
    assert waits == [5.0, 10.0]
    assert sess.ranges[0] is None and sess.ranges[2] == f"bytes={len(payload) // 2}-"


def test_download_gives_up_after_max_attempts(tmp_path: Path) -> None:
    sess = _Session(b"x", ["500"] * 10)
    with pytest.raises(TransientHTTPError):
        download("u", tmp_path / "f", 1, "m", sess, max_attempts=3, sleep=lambda _: None)  # type: ignore[arg-type]


def test_download_does_not_retry_4xx(tmp_path: Path) -> None:
    sess = _Session(b"x", ["404"])
    with pytest.raises(requests.HTTPError):
        download("u", tmp_path / "f", 1, "m", sess, sleep=lambda _: None)  # type: ignore[arg-type]
    assert len(sess.ranges) == 1
