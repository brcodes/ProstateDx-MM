"""scripts/score_runs.sh: order of the steps, repeatability and content of the bundle."""

from __future__ import annotations

import os
import subprocess
import tarfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "score_runs.sh"
MM, IMG, REF = "mm_x/r1", "img_x/r2", "img_old/r0"

MODAL = """#!/usr/bin/env bash
echo "modal $4" >> "$LOG"
[ -z "${FAIL_FETCH:-}" ] || { mkdir -p "$5/$(basename "$4")"; exit 1; }
case $4 in
  *.db) echo db > "$5/$(basename "$4")" ;;
  *) mkdir -p "$5/$(basename "$4")"; echo k > "$5/$(basename "$4")/oof.csv" ;;
esac
"""
PYTHON = """#!/usr/bin/env bash
echo "python ${*:2}" >> "$LOG"
case $2 in
  *.fold) echo '{}' > "$4/metrics.json" ;;
  *.publish) mkdir -p "$5/$(basename "$3")"; cp "$3/metrics.json" "$5/$(basename "$3")/" ;;
esac
"""


@pytest.fixture
def env(tmp_path: Path) -> dict[str, str]:
    stubs = tmp_path / "bin"
    stubs.mkdir()
    for name, body in (("modal", MODAL), ("python", PYTHON)):
        (stubs / name).write_text(body)
        (stubs / name).chmod(0o755)
    ref = tmp_path / "data/runs/train" / REF
    ref.mkdir(parents=True)
    (ref / "fusion_check.json").write_text("{}")
    return {
        "PATH": f"{stubs}:{os.environ['PATH']}",
        "LOG": str(tmp_path / "log"),
        "PROSTATEDX_DATA": str(tmp_path / "data"),
        "SCORE_OUT": str(tmp_path),
    }


def _run(env: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["bash", str(SCRIPT), *args], env=env, capture_output=True, text=True)


def test_scores_and_packs_without_per_case_files(tmp_path: Path, env: dict[str, str]) -> None:
    done = _run(env, MM, IMG, REF)
    assert done.returncode == 0, done.stderr
    steps = [" ".join(line.split()[:2]) for line in Path(env["LOG"]).read_text().splitlines()]
    assert steps[4:] == [
        "python prostatedx.evaluate.fold",
        "python prostatedx.evaluate.fold",
        "python prostatedx.evaluate.fusion_check",
        "python prostatedx.publish",
        "python prostatedx.publish",
    ]
    with tarfile.open(tmp_path / "scores_r1.tar.gz") as tar:
        names = {Path(m.name).name for m in tar if m.isfile()}
    assert names == {"metrics.json", "r1_mm_x.db", "r2_img_x.db", "img_old__r0.json"}
    assert not list((tmp_path / "data/runs/train").glob(".score.*"))

    Path(env["LOG"]).write_text("")
    assert _run(env, MM, IMG, REF).returncode == 0
    again = Path(env["LOG"]).read_text()
    assert "modal" not in again and "evaluate.fold" not in again


def test_a_broken_download_leaves_no_run_folder(tmp_path: Path, env: dict[str, str]) -> None:
    assert _run({**env, "FAIL_FETCH": "1"}, MM, IMG).returncode != 0
    assert not (tmp_path / "data/runs/train" / MM).exists()
    assert not (tmp_path / "scores_r1.tar.gz").exists()


@pytest.mark.parametrize("args", [(MM,), (MM, "../../etc"), (MM, "a/b/c")])
def test_bad_arguments_are_refused(env: dict[str, str], args: tuple[str, ...]) -> None:
    assert _run(env, *args).returncode == 1
    assert not Path(env["LOG"]).exists()
