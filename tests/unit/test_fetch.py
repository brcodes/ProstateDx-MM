"""Download integrity helpers (no network)."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from prostatedx.data.fetch import (
    IntegrityError,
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
