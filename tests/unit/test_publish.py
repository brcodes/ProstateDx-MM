"""Publishing run summaries into results/ (aggregates only, provenance-checked, test-locked)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from prostatedx import publish as pub
from prostatedx.utils import test_lock

_spec = importlib.util.spec_from_file_location(
    "check_no_data", Path(__file__).parents[2] / "scripts" / "check_no_data.py"
)
assert _spec and _spec.loader
guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(guard)

METRICS = {"n_studies": 1204, "models": {"lr_psa": {"auroc": {"estimate": 0.63}}}}


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "repo"
    r.mkdir()
    _git(r, "init", "-q")
    _git(r, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "x")
    return r


def _make_run(
    base: Path, repo: Path, prov: dict[str, Any] | None = None, metrics: Any = None
) -> Path:
    sha = _git(repo, "rev-parse", "HEAD")
    run = base / "runs" / "clinical_baseline" / f"20261217T224512Z_{sha[:7]}"
    run.mkdir(parents=True)
    p = {
        "experiment": "clinical_baseline",
        "seed": 1,
        "git_sha": sha,
        "git_dirty": False,
        "created_utc": "2026-12-17T22:45:11Z",
        **(prov or {}),
    }
    (run / "provenance.json").write_text(json.dumps(p))
    (run / "metrics.json").write_text(json.dumps(METRICS if metrics is None else metrics))
    (run / "oof.csv").write_text("study_key,y,p\n10000_1000000,0,0.2\n")
    (run / "checkpoints").mkdir()
    (run / "checkpoints" / "last.ckpt").write_bytes(b"w")
    return run


def _publish(run: Path, tmp_path: Path, repo: Path) -> pub.Plan:
    return pub.publish(run, tmp_path / "results", repo)


def test_publishes_aggregates_and_withholds_per_case(tmp_path: Path, repo: Path) -> None:
    run = _make_run(tmp_path, repo)
    p = _publish(run, tmp_path, repo)
    sha7 = _git(repo, "rev-parse", "HEAD")[:7]
    assert p.dest == tmp_path / "results" / "clinical_baseline" / f"20261217T224511Z_{sha7}"
    assert sorted(f.name for f in p.dest.iterdir()) == [
        "PUBLISHED.json",
        "metrics.json",
        "provenance.json",
    ]
    rec = json.loads((p.dest / "PUBLISHED.json").read_text())
    assert rec["source_run_dir"] == run.name
    assert rec["files_sha256"]["metrics.json"] == pub.sha256(run / "metrics.json")
    assert rec["withheld_sha256"]["oof.csv"] == pub.sha256(run / "oof.csv")
    assert rec["withheld_sha256"]["checkpoints/"] == "directory"
    assert (p.dest / "metrics.json").read_bytes() == (run / "metrics.json").read_bytes()
    # The published folder passes the git data guard.
    names = [f"results/clinical_baseline/{p.run_id}/{f.name}" for f in p.dest.iterdir()]
    assert all(guard.results_violation(n, p.dest / Path(n).name) is None for n in names)


@pytest.mark.parametrize(
    ("prov", "match"),
    [
        ({"experiment": "scratch"}, "scratch"),
        ({"git_dirty": True}, "git_dirty"),
        ({"git_dirty": None}, "git_dirty"),
        ({"git_sha": "unknown"}, "full commit SHA"),
        ({"git_sha": "f" * 40}, "not in this checkout"),
        ({"created_utc": "yesterday"}, "created_utc"),
        ({"experiment": "../evil"}, "safe name"),
    ],
)
def test_provenance_refusals(tmp_path: Path, repo: Path, prov: dict[str, Any], match: str) -> None:
    run = _make_run(tmp_path, repo, prov)
    with pytest.raises(pub.PublishError, match=match):
        _publish(run, tmp_path, repo)


def test_dirty_key_missing_is_refused(tmp_path: Path, repo: Path) -> None:
    run = _make_run(tmp_path, repo)
    prov = json.loads((run / "provenance.json").read_text())
    del prov["git_dirty"]
    (run / "provenance.json").write_text(json.dumps(prov))
    with pytest.raises(pub.PublishError, match="git_dirty"):
        _publish(run, tmp_path, repo)


@pytest.mark.parametrize(
    ("metrics", "match"),
    [
        ({"worst": "10000_1000000"}, "study key"),
        ({"m": {"study_key": "x"}}, "per-case field"),
        ({"a": [{"y_score": 0.1}]}, "per-case field"),
        ({"scores": [0.1] * (pub.MAX_ITEMS + 1)}, "entries"),
        ({str(i): i for i in range(pub.MAX_ITEMS + 1)}, "entries"),
        ({"pad": "x" * (pub.MAX_FILE_BYTES + 1)}, "bytes"),
    ],
)
def test_per_case_content_refused(tmp_path: Path, repo: Path, metrics: Any, match: str) -> None:
    run = _make_run(tmp_path, repo, metrics=metrics)
    with pytest.raises(pub.PublishError, match=match):
        _publish(run, tmp_path, repo)
    assert not (tmp_path / "results").exists()


def test_invalid_json_and_missing_files(tmp_path: Path, repo: Path) -> None:
    run = _make_run(tmp_path, repo)
    (run / "metrics.json").write_text("{not json")
    with pytest.raises(pub.PublishError, match="not valid JSON"):
        _publish(run, tmp_path, repo)
    (run / "metrics.json").unlink()
    with pytest.raises(pub.PublishError, match="lacks"):
        _publish(run, tmp_path, repo)


def test_published_run_is_never_overwritten(tmp_path: Path, repo: Path) -> None:
    run = _make_run(tmp_path, repo)
    _publish(run, tmp_path, repo)
    with pytest.raises(pub.PublishError, match="never edited"):
        _publish(run, tmp_path, repo)


def test_locked_cohort_needs_unlock(tmp_path: Path, repo: Path) -> None:
    run = _make_run(tmp_path, repo, {"experiment": "eval", "locked_cohorts": ["picai_fold4"]})
    with pytest.raises(test_lock.TestSetLockedError):
        _publish(run, tmp_path, repo)


def test_locked_cohort_published_exactly_once(
    tmp_path: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(test_lock, "is_unlocked", lambda: True)
    first = _make_run(
        tmp_path / "a", repo, {"experiment": "eval", "locked_cohorts": ["prostate158"]}
    )
    p = _publish(first, tmp_path, repo)
    assert json.loads((p.dest / "PUBLISHED.json").read_text())["locked_cohorts"] == ["prostate158"]
    again = _make_run(
        tmp_path / "b",
        repo,
        {
            "experiment": "eval2",
            "locked_cohorts": ["prostate158"],
            "created_utc": "2027-01-01T00:00:00Z",
        },
    )
    with pytest.raises(pub.PublishError, match="exactly once"):
        _publish(again, tmp_path, repo)


@pytest.mark.parametrize(
    "prov",
    [
        {"locked_cohorts": ["fold3"]},
        {"locked_cohorts": "picai_fold4"},
        {"experiment": "mm_fold4_test"},
        {"experiment": "prostate158_eval"},
    ],
)
def test_locked_declaration_must_be_valid(tmp_path: Path, repo: Path, prov: dict[str, Any]) -> None:
    run = _make_run(tmp_path, repo, prov)
    with pytest.raises(pub.PublishError):
        _publish(run, tmp_path, repo)


def test_cli_dry_run_and_refusal(
    tmp_path: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pub, "commit_in_history", lambda sha, repo=repo: True)
    run = _make_run(tmp_path, repo)
    results = tmp_path / "results"
    assert pub.main([str(run), "--results-root", str(results), "--dry-run"]) == 0
    assert not results.exists()
    assert pub.main([str(run), "--results-root", str(results)]) == 0
    assert pub.main([str(run), "--results-root", str(results)]) == 1  # already published


def test_relative_run_dir_resolves_under_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PROSTATEDX_DATA", str(tmp_path))
    assert pub.resolve_run_dir("runs/x/y") == tmp_path / "runs" / "x" / "y"


# --- the git data guard for results/ ---------------------------------------------------------


def test_guard_allowlist_matches_publisher() -> None:
    assert set(guard.RESULTS_FILES) == {*pub.ALLOWED_FILES, pub.RECORD}
    assert guard.MAX_RESULT_BYTES == pub.MAX_FILE_BYTES
    assert guard.STUDY_KEY.pattern == pub.STUDY_KEY.pattern


@pytest.mark.parametrize(
    "name",
    [
        "results/clinical_baseline/r1/oof.csv",
        "results/clinical_baseline/r1/predictions.json",
        "results/clinical_baseline/metrics.json",
        "results/a/b/c/metrics.json",
        "results/notes.md",
    ],
)
def test_guard_blocks_non_summary_files_under_results(name: str) -> None:
    assert guard.violations([name])


def test_guard_allows_summaries_and_index() -> None:
    assert guard.violations(["results/README.md", "results/exp/run/metrics.json"]) == []


def test_guard_checks_content(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "results" / "exp" / "run"
    d.mkdir(parents=True)
    (d / "metrics.json").write_text('{"auroc": 0.7}')
    assert guard.violations(["results/exp/run/metrics.json"]) == []
    (d / "metrics.json").write_text('{"worst": "10000_1000000"}')
    assert "study key" in guard.violations(["results/exp/run/metrics.json"])[0]
    (d / "metrics.json").write_text("a,b\n1,2\n")
    assert "JSON" in guard.violations(["results/exp/run/metrics.json"])[0]
