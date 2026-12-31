"""scripts/score_runs.sh: order of the steps, repeatability and content of the bundle."""

from __future__ import annotations

import os
import shutil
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
  *) mkdir -p "$5/$(basename "$4")"; mkdir "$5/$(basename "$4")/checkpoints"
     echo k > "$5/$(basename "$4")/oof.csv"; echo c > "$5/$(basename "$4")/checkpoints/last.ckpt"
     [ -n "${UNFINISHED:-}" ] || echo '{}' > "$5/$(basename "$4")/timing.json" ;;
esac
"""
PYTHON = """#!/usr/bin/env bash
echo "python ${*:2}" >> "$LOG"
case $2 in
  *.fold) b=${6%/*}
    echo "{\\"a\\": \\"${b##*/}/${6##*/}\\", \\"git_sha\\": \\"$SHA\\", \\"n_boot\\": 2000}" \\
      > "$4/metrics.json" ;;
  *.fusion_nested) out=${*: -1}/fusion_nested/n1_${SHA:0:7}
    mkdir -p "$out"
    for a in "$@"; do
      case $a in */runs/train/*) echo "\\"${a##*/runs/train/}\\"" ;; esac
    done > "$out/metrics.json"
    echo '{"n_boot": 2000}' > "$out/provenance.json" ;;
  *.publish) case "${REFUSE_NESTED:-}$3" in 1*fusion_nested*) exit 1 ;; esac
    [ -z "${REFUSE:-}" ] || exit 1
    [ "${6:-}" != --dry-run ] || exit 0
    d=$5/$(basename "$(dirname "$3")")/$(basename "$3")
    mkdir -p "$d"; cp "$3/metrics.json" "$d/" ;;
esac
"""


@pytest.fixture
def env(tmp_path: Path) -> dict[str, str]:
    stubs = tmp_path / "bin"
    stubs.mkdir()
    git = """#!/usr/bin/env bash
[ "$1" != rev-parse ] || echo "$SHA"
[ "$1" != status ] || [ -z "${DIRTY:-}" ] || echo " M x"
"""
    for name, body in (("modal", MODAL), ("python", PYTHON), ("git", git)):
        (stubs / name).write_text(body)
        (stubs / name).chmod(0o755)
    ref = tmp_path / "data/runs/train" / REF
    ref.mkdir(parents=True)
    (ref / "fusion_check.json").write_text("{}")
    return {
        "PATH": f"{stubs}:{os.environ['PATH']}",
        "SHA": "a" * 40,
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
        "python prostatedx.publish",
        "python prostatedx.publish",
        "python prostatedx.evaluate.fold",
        "python prostatedx.evaluate.fold",
        "python prostatedx.evaluate.fusion_check",
        "python prostatedx.publish",
        "python prostatedx.publish",
    ]
    with tarfile.open(tmp_path / "scores_mm_x_r1.tar.gz") as tar:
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
    assert not (tmp_path / "scores_mm_x_r1.tar.gz").exists()


@pytest.mark.parametrize("args", [(MM,), (MM, "../../etc"), (MM, "a/b/c")])
def test_bad_arguments_are_refused(env: dict[str, str], args: tuple[str, ...]) -> None:
    assert _run(env, *args).returncode == 1
    assert not Path(env["LOG"]).exists()


def test_an_unfinished_run_is_not_kept(tmp_path: Path, env: dict[str, str]) -> None:
    done = _run({**env, "UNFINISHED": "1"}, MM, IMG)
    assert done.returncode == 1 and "not finished" in done.stderr
    assert not (tmp_path / "data/runs/train" / MM).exists()
    assert _run(env, MM, IMG).returncode == 0


def test_an_incomplete_local_copy_stops(tmp_path: Path, env: dict[str, str]) -> None:
    (tmp_path / "data/runs/train" / MM).mkdir(parents=True)
    done = _run(env, MM, IMG)
    assert done.returncode == 1 and "incomplete copy" in done.stderr


def test_scores_again_when_the_code_or_the_other_run_changes(
    tmp_path: Path, env: dict[str, str]
) -> None:
    assert _run(env, MM, IMG).returncode == 0
    Path(env["LOG"]).write_text("")
    assert _run({**env, "SHA": "b" * 40}, MM, IMG).returncode == 0
    assert Path(env["LOG"]).read_text().count("evaluate.fold") == 2  # other scoring code
    assert _run(env, MM, "img_x/r3").returncode == 0
    assert "r3" in (tmp_path / "data/runs/train" / MM / "metrics.json").read_text()


def test_blockers_are_found_before_any_work(env: dict[str, str]) -> None:
    dirty = _run({**env, "DIRTY": "1"}, MM, IMG)
    assert dirty.returncode == 1 and "Uncommitted" in dirty.stderr
    no_ref = _run(env, MM, IMG, "img_old/none")
    assert no_ref.returncode == 1 and "make fusion-check" in no_ref.stderr
    assert not Path(env["LOG"]).exists()


def test_a_run_that_cannot_be_published_stops_before_scoring(env: dict[str, str]) -> None:
    assert _run({**env, "REFUSE": "1"}, MM, IMG).returncode != 0
    assert "evaluate" not in Path(env["LOG"]).read_text()


FOLDS = Path(__file__).parents[2] / "scripts" / "score_folds.sh"


@pytest.fixture
def folds_env(tmp_path: Path, env: dict[str, str]) -> dict[str, str]:
    """Launch logs of six runs, the fold 0 pair and a repo copy that has the scoring module."""
    logs = tmp_path / "data/launches/adr0015-attempt2"
    logs.mkdir(parents=True)
    for arm in ("mm", "img"):
        for k in (1, 2, 3):
            (logs / f"{arm}_fold{k}.log").write_text(
                f"building\nlaunching run r{k} (volume path x)\n"
            )
        run = tmp_path / f"data/runs/train/{arm}_fold0/20261231T035303Z_d1237c1"
        run.mkdir(parents=True)
        (run / "oof.csv").write_text("k")
    module = tmp_path / "repo/src/prostatedx/evaluate/fusion_nested.py"
    module.parent.mkdir(parents=True)
    module.touch()
    return env


def _folds(env: dict[str, str], cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(FOLDS), *args], env=env, cwd=cwd, capture_output=True, text=True
    )


def test_score_folds_packs_all_folds_and_the_comparison(
    tmp_path: Path, folds_env: dict[str, str]
) -> None:
    done = _folds(folds_env, tmp_path / "repo")
    assert done.returncode == 0, done.stderr
    calls = Path(folds_env["LOG"]).read_text().splitlines()
    nested = next(c for c in calls if "fusion_nested " in c)
    main, compare = nested.split("--compare-run-dir")
    assert [main.count(f"/img_fold{k}/") for k in range(4)] == [1] * 4 and "/mm_" not in main
    assert [compare.count(f"/mm_fold{k}/") for k in range(4)] == [1] * 4 and "/img_" not in compare
    with tarfile.open(tmp_path / "scores_folds123.tar.gz") as tar:
        names = [Path(m.name).name for m in tar if m.isfile()]
    assert sum(n.endswith(".db") for n in names) == 6
    assert names.count("metrics.json") == 7 and "oof.csv" not in names
    assert (tmp_path / "data/runs/fusion_nested/n1_aaaaaaa/metrics.json").exists()
    assert not list((tmp_path / "data/runs/train").glob(".folds.*"))


def test_score_folds_names_what_is_missing(tmp_path: Path, folds_env: dict[str, str]) -> None:
    assert "git pull first" in _folds(folds_env, tmp_path).stderr
    (tmp_path / "data/launches/adr0015-attempt2/img_fold2.log").write_text("no login")
    done = _folds(folds_env, tmp_path / "repo")
    assert done.returncode == 1 and "No launch of img_fold2" in done.stderr
    assert not Path(folds_env["LOG"]).exists()


def test_score_folds_checks_every_run_before_scoring_any(
    tmp_path: Path, folds_env: dict[str, str]
) -> None:
    bad = tmp_path / "data/runs/train/img_fold3/r3"  # half copied: no timing.json, no checkpoint
    bad.mkdir(parents=True)
    done = _folds(folds_env, tmp_path / "repo")
    assert done.returncode == 1 and "incomplete copy" in done.stderr
    assert "evaluate" not in Path(folds_env["LOG"]).read_text()


def test_score_folds_repeats_nothing_and_takes_a_named_repeat(
    tmp_path: Path, folds_env: dict[str, str]
) -> None:
    repo, log = tmp_path / "repo", Path(folds_env["LOG"])
    assert _folds(folds_env, repo).returncode == 0
    log.write_text("")
    assert _folds(folds_env, repo).returncode == 0
    assert "fusion_nested " not in log.read_text() and "evaluate.fold " not in log.read_text()
    trial = tmp_path / "data/runs/fusion_nested/n1_aaaaaaa/provenance.json"
    trial.write_text('{"n_boot": 50}')  # a quick check must not pass for the official result
    (trial.parent).rename(trial.parent.with_name("n0_aaaaaaa"))
    assert _folds(folds_env, repo).returncode == 0
    assert "fusion_nested " in log.read_text()
    log.write_text("")
    shutil.rmtree(tmp_path / "data/runs/fusion_nested")
    done = _folds(folds_env, repo, "mm_fold2=r9")
    assert done.returncode == 0, done.stderr
    nested = next(c for c in log.read_text().splitlines() if "fusion_nested " in c)
    assert "/mm_fold2/r9" in nested and "/mm_fold2/r2" not in nested
    assert _folds(folds_env, repo, "mm_fold4=r1").returncode == 1


def test_score_folds_does_not_keep_a_refused_comparison(
    tmp_path: Path, folds_env: dict[str, str]
) -> None:
    done = _folds({**folds_env, "REFUSE_NESTED": "1"}, tmp_path / "repo")
    assert done.returncode != 0
    assert not (tmp_path / "data/runs/fusion_nested").exists()
