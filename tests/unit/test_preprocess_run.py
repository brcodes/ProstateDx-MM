"""Robust preprocessing runs (ADR-0011): failure isolation, verified resume, atomic outputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

import prostatedx.preprocess.__main__ as cli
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
    assert cli.main([*args[:-1], str(serial)]) == 0
    assert json.loads((serial / f"{GOOD}.json").read_text())["sha256"] == par
    assert set(_table(out)) == {GOOD, BOOM}
