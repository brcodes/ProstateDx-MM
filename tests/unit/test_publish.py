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
    (run / "provenance.json").unlink()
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


# --- review fixes: training runs, atomic writes, withheld names, locked declaration ------------


def test_training_run_without_metrics_publishes(tmp_path: Path, repo: Path) -> None:
    run = _make_run(tmp_path, repo)
    (run / "metrics.json").unlink()
    (run / "timing.json").write_text('{"sec_per_step": 0.8}')
    p = _publish(run, tmp_path, repo)
    assert (p.dest / "timing.json").is_file() and not (p.dest / "metrics.json").exists()


def _fusion_doc(run: Path, repo: Path, changes: dict[str, Any] | None = None) -> str:
    prov = {"git_sha": _git(repo, "rev-parse", "HEAD"), "git_dirty": False}
    doc = {"run": f"{run.parent.name}/{run.name}", "provenance": prov, "auroc": {"image": 0.5}}
    return json.dumps({**doc, **(changes or {})})


def test_fusion_check_publishes(tmp_path: Path, repo: Path) -> None:
    run = _make_run(tmp_path, repo)
    (run / "fusion_check.json").write_text(_fusion_doc(run, repo))
    assert (_publish(run, tmp_path, repo).dest / "fusion_check.json").is_file()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"study_key": ["x"]}, "per-case"),
        ({"run": "img_fold0/other"}, "made for run"),
        ({"provenance": {"git_sha": "0" * 40, "git_dirty": True}}, "clean tree"),
        ({"provenance": {"git_sha": "0" * 40, "git_dirty": False}}, "not in this history"),
        ({"provenance": None}, "clean tree"),
    ],
)
def test_fusion_check_is_refused(
    tmp_path: Path, repo: Path, changes: dict[str, Any], message: str
) -> None:
    run = _make_run(tmp_path, repo)
    (run / "fusion_check.json").write_text(_fusion_doc(run, repo, changes))
    with pytest.raises(pub.PublishError, match=message):
        _publish(run, tmp_path, repo)


def test_provenance_alone_is_refused(tmp_path: Path, repo: Path) -> None:
    run = _make_run(tmp_path, repo)
    (run / "metrics.json").unlink()
    with pytest.raises(pub.PublishError, match="nothing to publish"):
        _publish(run, tmp_path, repo)


def test_failed_copy_leaves_nothing_behind(
    tmp_path: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _make_run(tmp_path, repo)
    real = pub.sha256
    calls = {"n": 0}

    def flaky(path: Path) -> str:
        calls["n"] += 1
        return "0" * 64 if ".partial" in str(path) else real(path)

    monkeypatch.setattr(pub, "sha256", flaky)
    with pytest.raises(pub.PublishError, match="copy does not match"):
        _publish(run, tmp_path, repo)
    exp_dir = tmp_path / "results" / "clinical_baseline"
    assert list(exp_dir.iterdir()) == []
    monkeypatch.setattr(pub, "sha256", real)
    _publish(run, tmp_path, repo)  # the retry is not blocked


def test_withheld_study_key_names_are_collapsed(tmp_path: Path, repo: Path) -> None:
    run = _make_run(tmp_path, repo)
    (run / "10000_1000000_pred.json").write_text("{}")
    p = _publish(run, tmp_path, repo)
    text = (p.dest / "PUBLISHED.json").read_text()
    rec = json.loads(text)
    assert "withheld_sha256" not in rec and rec["withheld_n_entries"] == 3
    assert not pub.STUDY_KEY.search(text)


def _tag_sap(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Fixed tag time, after the helper's 2026-12-17T22:45:11Z run (no wall-clock dependence).
    monkeypatch.setenv("GIT_COMMITTER_DATE", "2026-12-20T00:00:00Z")
    _git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "tag", "-a", "sap-v1", "-m", "sap")


def test_missing_locked_cohorts_ok_only_before_sap_tag(
    tmp_path: Path, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _make_run(tmp_path / "a", repo)  # helper omits locked_cohorts (pre-convention run)
    _tag_sap(repo, monkeypatch)
    assert pub.sap_tag_time(repo) == "2026-12-20T00:00:00Z"
    _publish(run, tmp_path, repo)
    late = _make_run(tmp_path / "b", repo, {"created_utc": "2999-01-01T00:00:00Z"})
    with pytest.raises(pub.PublishError, match="no locked_cohorts"):
        _publish(late, tmp_path, repo)
    declared = _make_run(
        tmp_path / "c", repo, {"created_utc": "2999-01-02T00:00:00Z", "locked_cohorts": []}
    )
    _publish(declared, tmp_path, repo)


def test_dev_run_made_while_unlocked_is_published_and_flagged(tmp_path: Path, repo: Path) -> None:
    run = _make_run(tmp_path, repo, {"test_unlocked": True, "locked_cohorts": []})
    p = _publish(run, tmp_path, repo)
    assert json.loads((p.dest / "PUBLISHED.json").read_text())["test_unlocked"] is True


def test_collect_records_lock_state(monkeypatch: pytest.MonkeyPatch) -> None:
    from prostatedx.utils import provenance

    monkeypatch.delenv(test_lock.UNLOCK_ENV, raising=False)
    p = provenance.collect("unit", 1)
    assert p["locked_cohorts"] == [] and p["test_unlocked"] is False
    assert provenance.collect("u", 1, {"locked_cohorts": ["prostate158"]})["locked_cohorts"] == [
        "prostate158"
    ]


def test_run_id_is_the_run_directory_name_when_recorded() -> None:
    prov = {"created_utc": "2026-12-30T16:05:00Z", "git_sha": "b1b7ad9" + "0" * 33}
    assert pub.run_id_from(prov) == "20261230T160500Z_b1b7ad9"
    named = {**prov, "run_name": "20261230T160000Z_b1b7ad9"}
    assert pub.run_id_from(named) == named["run_name"]
    with pytest.raises(pub.PublishError, match="run_name"):
        pub.run_id_from({**prov, "run_name": "../elsewhere"})
