"""scripts/train_folds.sh: estimate only by default, six launches once, no second launch."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "train_folds.sh"
MODAL = """#!/usr/bin/env bash
echo "$*" >> "$LOG"
[ "${PYTHONUNBUFFERED:-}" = 1 ] || exit 3
case $* in *survival_probe*) echo "probe call fc-1"; exec sleep 30 ;; esac
[ -z "${NO_LOGIN:-}" ] || { echo "token missing"; exit 1; }
case $* in *"${SKIP:-none}"*) echo "network down"; exit 1 ;; esac
echo "launching run r1 (volume path x)"
case $* in *"${CUT:-none}"*) exit 1 ;; esac
echo "function call fc-2"
case $* in *"${CRASH:-none}"*) echo "boom"; exit 1 ;; esac
echo "done in 0.65 h (since the last restart, if any)"
"""


@pytest.fixture
def env(tmp_path: Path) -> dict[str, str]:
    stubs = tmp_path / "bin"
    stubs.mkdir()
    git = '#!/usr/bin/env bash\n[ -z "${DIRTY:-}" ] || echo " M x"\n'
    # The estimate imports torch (slow): only the test that reads it runs the real one.
    python = (
        '#!/usr/bin/env bash\n[ "${2:-}" != fc-1 ] || exit "${CANCELLED:-0}"\n'
        f'[ -z "${{ESTIMATE:-}}" ] || exec "{sys.executable}" "$@"\n'
    )
    for name, body in (("modal", MODAL), ("git", git), ("python", python)):
        (stubs / name).write_text(body)
        (stubs / name).chmod(0o755)
    (tmp_path / "data/runs/train").mkdir(parents=True)
    return {
        **os.environ,
        "PATH": f"{stubs}:{os.environ['PATH']}",
        "LOG": str(tmp_path / "log"),
        "PROSTATEDX_DATA": str(tmp_path / "data"),
        "POLL_SECONDS": "0.05",
    }


def run(env: dict[str, str], *args: str, **extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        env={**env, **extra},
        capture_output=True,
        text=True,
        check=False,
    )


def launches(env: dict[str, str]) -> list[str]:
    """Paid launches only, not the survival test."""
    log = Path(env["LOG"])
    lines = log.read_text().splitlines() if log.exists() else []
    return [c for c in lines if "survival_probe" not in c]


def test_estimate_only_without_confirmation(env: dict[str, str]) -> None:
    res = run(env, ESTIMATE="1")
    assert res.returncode == 0 and "nothing launched" in res.stdout and "Total: ~" in res.stdout
    assert not launches(env)


def test_six_runs_once_and_never_twice(env: dict[str, str]) -> None:
    res = run(env, "--confirm-cost")
    assert res.returncode == 0, res.stderr
    assert res.stdout.count("done in 0.65 h") == 6
    names = {f"{arm}_fold{k}" for arm in ("mm", "img") for k in (1, 2, 3)}
    assert len(launches(env)) == 6
    assert {n for n in names if any(f"--experiment={n} " in c for c in launches(env))} == names
    again = run(env, "--confirm-cost")
    assert again.returncode != 0 and "Nothing started" in again.stderr
    assert len(launches(env)) == 6


def test_a_failed_login_starts_nothing_and_can_be_repeated(env: dict[str, str]) -> None:
    res = run(env, "--confirm-cost", NO_LOGIN="1")
    assert res.returncode != 0 and "were not tried" in res.stderr
    assert len(launches(env)) == 1  # the other five were never tried
    assert run(env, "--confirm-cost").returncode == 0


def test_a_run_without_an_end_may_still_be_running(env: dict[str, str]) -> None:
    res = run(env, "--confirm-cost", CRASH="img_fold2")
    assert res.returncode != 0 and "img_fold2: lost contact or crashed" in res.stdout
    assert "img_fold2: launching run r1 (volume path x) NO END SEEN" in res.stdout
    assert run(env, "--confirm-cost").returncode != 0 and len(launches(env)) == 6


def test_only_runs_that_never_started_are_launched_again(env: dict[str, str]) -> None:
    res = run(env, "--confirm-cost", SKIP="img_fold3")
    assert res.returncode != 0 and "img_fold3: did not start" in res.stdout
    res = run(env, "--confirm-cost")
    assert res.returncode == 0 and res.stdout.count("skipped") == 5
    assert len(launches(env)) == 7 and "--experiment=img_fold3 " in launches(env)[-1]


def test_a_data_folder_that_is_not_the_mounted_one_is_refused(env: dict[str, str]) -> None:
    res = run(env, "--confirm-cost", PROSTATEDX_DATA=env["PROSTATEDX_DATA"] + "/other")
    assert res.returncode != 0 and "make shell" in res.stderr and not launches(env)


def test_dirty_tree_or_a_parallel_launch_is_refused(env: dict[str, str]) -> None:
    assert "Uncommitted" in run(env, "--confirm-cost", DIRTY="1").stderr
    (Path(env["PROSTATEDX_DATA"]) / "launches/adr0015-attempt2/.lock").mkdir(parents=True)
    assert "Another launch" in run(env, "--confirm-cost").stderr
    assert not launches(env)


def test_nothing_paid_starts_when_modal_cancels_the_test_job(env: dict[str, str]) -> None:
    """31 Dec 2026: six paid runs died with the container on the Mac."""
    res = run(env, "--confirm-cost", CANCELLED="1")
    assert res.returncode != 0 and "cancelled when its client was killed" in res.stderr
    assert not launches(env)
    assert run(env, "--confirm-cost").returncode == 0 and len(launches(env)) == 6


def test_a_run_cut_off_during_its_launch_needs_a_look_at_modal(env: dict[str, str]) -> None:
    assert run(env, "--confirm-cost", CUT="img_fold2").returncode != 0
    res = run(env, "--confirm-cost")
    assert res.returncode != 0 and "img_fold2 was cut off" in res.stderr
    assert len(launches(env)) == 6
    (Path(env["PROSTATEDX_DATA"]) / "launches/adr0015-attempt2/img_fold2.log").unlink()
    assert run(env, "--confirm-cost").returncode == 0 and len(launches(env)) == 7
