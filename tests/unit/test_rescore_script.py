"""scripts/rescore_folds.sh: trial first, then the real run; kept and packed only if publishable."""

from __future__ import annotations

import os
import subprocess
import tarfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "rescore_folds.sh"
PYTHON = """#!/usr/bin/env bash
echo "$*" >> "$LOG"
case $* in
  *--limit*) exit "${TRIAL:-0}" ;;
  *evaluate.rescore*) d=${*: -1}/rescore_service_crop/r1
    mkdir -p "$d"; echo '{}' > "$d/metrics.json" ;;
  *publish*) [ -z "${REFUSE:-}" ] || exit 1
    mkdir -p "$5/rescore_service_crop/r1"; cp "$3/metrics.json" "$5/rescore_service_crop/r1/" ;;
esac
"""


@pytest.fixture
def env(tmp_path: Path) -> dict[str, str]:
    stubs = tmp_path / "bin"
    stubs.mkdir()
    git = '#!/usr/bin/env bash\n[ -z "${DIRTY:-}" ] || echo " M x"\n'
    for name, body in (("python", PYTHON), ("git", git)):
        (stubs / name).write_text(body)
        (stubs / name).chmod(0o755)
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    for f in ("oof.csv", "provenance.json", "metrics.json", "checkpoints/last.ckpt"):
        (run / f).write_text("x")
    return {
        "PATH": f"{stubs}:{os.environ['PATH']}",
        "LOG": str(tmp_path / "log"),
        "PROSTATEDX_DATA": str(tmp_path / "data"),
        "SCORE_OUT": str(tmp_path),
    }


def _run(env: dict[str, str], run: Path, **extra: str) -> subprocess.CompletedProcess[str]:
    cmd = ["bash", str(SCRIPT), "5", str(run)]
    return subprocess.run(cmd, env={**env, **extra}, capture_output=True, text=True, check=False)


def test_trial_then_run_then_pack(tmp_path: Path, env: dict[str, str]) -> None:
    res = _run(env, tmp_path / "run")
    assert res.returncode == 0, res.stderr
    calls = (tmp_path / "log").read_text().splitlines()
    assert "--experiment scratch --limit 6" in calls[0] and "scratch" not in calls[1]
    assert "publish" in calls[2] and len(calls) == 3
    assert (tmp_path / "data/runs/rescore_service_crop/r1/metrics.json").is_file()
    with tarfile.open(tmp_path / "rescore_folds.tar.gz") as t:
        assert "./results/rescore_service_crop/r1/metrics.json" in t.getnames()
    assert not list((tmp_path / "data/runs").glob(".rescore.*"))


@pytest.mark.parametrize("extra", [{"DIRTY": "1"}, {"TRIAL": "1"}, {"REFUSE": "1"}])
def test_nothing_is_kept_after_a_problem(
    tmp_path: Path, env: dict[str, str], extra: dict[str, str]
) -> None:
    assert _run(env, tmp_path / "run", **extra).returncode != 0
    assert not (tmp_path / "data/runs/rescore_service_crop").exists()
    assert not (tmp_path / "rescore_folds.tar.gz").exists()


def test_an_incomplete_run_folder_stops_before_any_work(
    tmp_path: Path, env: dict[str, str]
) -> None:
    (tmp_path / "run/checkpoints/last.ckpt").unlink()
    res = _run(env, tmp_path / "run")
    assert res.returncode != 0 and "last.ckpt" in res.stderr and not (tmp_path / "log").exists()
