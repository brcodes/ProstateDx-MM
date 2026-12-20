"""Non-expert review (tier 2, ADR-0013): the sample, the figure, the review check and the
guards; synthetic data only."""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from prostatedx.data.splits import dev_study_keys
from prostatedx.io.synthetic import PhantomSpec, make_phantom, write_picai_layout
from prostatedx.preprocess import autoqc
from prostatedx.preprocess import spotcheck as expert
from prostatedx.preprocess import spotcheck_nonexpert as ne
from prostatedx.preprocess.run import main as preprocess_main
from prostatedx.utils.test_lock import TestSetLockedError, locked_study_keys

DEV = dev_study_keys()
LOCKED_KEY = sorted(locked_study_keys())[0]
RULE = expert.SampleRule(n_truncated=0, n_partial_dwi=0, n_oblique=0, n_other=1, seed=1)


def _qc_rows(n: int) -> list[dict[str, str]]:
    return [{"study_key": DEV[i], "passed": "True", "warnings": ""} for i in range(n)]


def test_sample_is_the_seeded_one_plus_most_flagged_up_to_the_cap() -> None:
    rows = _qc_rows(10)
    tier1 = {
        DEV[2]: ["MASK_HOLES"],
        DEV[3]: ["MASK_HOLES", "DWI_SHIFT"],
        DEV[4]: [],
        DEV[5]: ["FLUID_IN_MASK"],
        DEV[50]: ["MASK_EMPTY"] * 3,  # not a QC-passed row of this table: never added
    }
    base = expert.select_sample(rows, RULE)
    assert len(base) == 1
    got = ne.select_nonexpert(rows, tier1, RULE, max_studies=3)
    assert [s.key for s in got[:1]] == [s.key for s in base]  # same studies as the expert tool
    added = [s for s in got if s.group == "auto_flagged"]
    want = [k for k in (DEV[3], DEV[2], DEV[5]) if k != base[0].key][:2]
    assert [s.key for s in added] == want and len(got) == 3
    assert "MASK_HOLES" in added[0].reason
    assert got == ne.select_nonexpert(rows, tier1, RULE, max_studies=3)  # deterministic
    assert ne.select_nonexpert(rows, None, RULE) == base
    assert len(ne.select_nonexpert(rows, tier1, RULE, max_studies=0)) == 1  # sample is kept
    with pytest.raises(TestSetLockedError):
        ne.select_nonexpert(rows, tier1, RULE, explicit_keys=[LOCKED_KEY])


def test_tier1_table_drops_non_dev_rows_and_flags_read_in_plain_words(tmp_path: Path) -> None:
    p = tmp_path / "qc_auto.csv"
    p.write_text(
        f"study_key,n_flags,flags\n{DEV[0]},2,MASK_HOLES;OUTLIER:volume_ml\n{DEV[1]},0,\n"
        f"{LOCKED_KEY},1,MASK_EMPTY\n"
    )
    assert ne.read_tier1(p) == {DEV[0]: ["MASK_HOLES", "OUTLIER:volume_ml"], DEV[1]: []}
    assert ne.flag_words("MASK_HOLES") == autoqc.FLAG_HELP["MASK_HOLES"]
    assert "volume_ml" in ne.flag_words("OUTLIER:volume_ml")


def test_checkerboard_and_slice_order() -> None:
    a, b = np.zeros((64, 64)), np.ones((64, 64))
    board = ne.checkerboard(a, b, tile=32)
    assert board[0, 0] == 0 and board[0, 32] == 1 and board[32, 0] == 1 and board[32, 32] == 0
    assert ne.head_first((1, 0, 0, 0, 1, 0, 0, 0, 1)) is True
    assert ne.head_first((1, 0, 0, 0, 1, 0, 0, 0, -1)) is False


def test_no_question_asks_for_anatomy() -> None:
    organs = ("prostate", "bladder", "rectum", "gland", "seminal", "apex", "base", "tumor")
    for name, question, bad in ne.QUESTIONS:
        text = f"{name} {question} {bad}".lower()
        assert not [o for o in organs if o in text], name
    assert len({name for name, _, _ in ne.QUESTIONS}) == len(ne.QUESTIONS)
    assert "radiologist" in ne.NOT_ESTABLISHED


@pytest.fixture(scope="module")
def archive(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("nonexpert")
    img, gl, pre, auto = root / "img", root / "gland", root / "pre", root / "auto"
    for i, key in enumerate((DEV[0], DEV[1], LOCKED_KEY)):
        write_picai_layout(make_phantom(PhantomSpec(key=key, seed=i)), img, gl)
    common = ["--images-dir", str(img), "--gland-dir", str(gl)]
    preprocess_main([*common, "--out-dir", str(pre), "--in-process"])
    code = autoqc.main(
        [*common, "--pre-dir", str(pre), "--out-dir", str(auto), "--no-report-volume"]
    )
    assert code == 0
    return {"img": img, "gland": gl, "pre": pre, "root": root, "auto": auto / "qc_auto.csv"}


def _args(archive: dict[str, Path], out: Path) -> list[str]:
    return [
        "--pre-dir", str(archive["pre"]), "--images-dir", str(archive["img"]),
        "--gland-dir", str(archive["gland"]), "--qc-auto", str(archive["auto"]),
        "--out-dir", str(out), "--keys", DEV[0], DEV[1], "--only-keys", "--slices", "3",
    ]  # fmt: skip


def _fill(review: Path, answers: dict[str, dict[str, str]]) -> None:
    rows = list(csv.DictReader(review.open()))
    for r in rows:
        r.update({name: "yes" for name, _, _ in ne.QUESTIONS})
        r.update(reviewer="tester", reviewed_on="2026-12-20")
        r.update(answers.get(r["study_key"], {}))
    with review.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ne.REVIEW_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def test_report_and_review_check_end_to_end(archive: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "r"
    assert ne.main(_args(archive, out)) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["tier"] == "nonexpert" and manifest["label_blind"] is True
    assert [s["study_key"] for s in manifest["studies"]] == [DEV[0], DEV[1]]
    assert manifest["studies"][0]["tier1_flags"] == []
    page = (out / "index.html").read_text()
    assert "<script" not in page and "http://" not in page and "https://" not in page
    assert page.count("data:image/png;base64,") == 3  # the example and two figures
    assert LOCKED_KEY not in page and "not performed" in page
    assert (out / "studies" / f"{DEV[0]}.png").stat().st_size > 20_000
    review = out / "review.csv"
    # an untouched template is incomplete
    assert ne.main(["--check-review", str(review)]) == 2
    # all yes: complete, exit 0
    _fill(review, {})
    code, summary = ne.check_review(review)
    assert code == 0 and summary["n_all_yes"] == 2 and summary["expert_review"] == "not performed"
    # unsure is a valid answer: still exit 0, and the study is listed for the expert
    _fill(review, {DEV[1]: {"sequences_overlay": "Unsure"}})
    code, summary = ne.check_review(review)
    assert code == 0 and summary["needs_expert"] == [DEV[1]] and summary["n_all_yes"] == 1
    assert summary["by_question"]["sequences_overlay"] == {"yes": 1, "unsure": 1}
    # a no needs a note, then fails the review
    _fill(review, {DEV[0]: {"images_complete": "n"}})
    code, summary = ne.check_review(review)
    assert code == 2 and any("needs a note" in p for p in summary["problems"])
    _fill(review, {DEV[0]: {"images_complete": "no", "notes": "ADC panel is blank"}})
    code, summary = ne.check_review(review)
    assert code == 1 and summary["answered_no"] == [DEV[0]]
    # an answer from the expert vocabulary is rejected
    _fill(review, {DEV[0]: {"images_complete": "pass"}})
    assert ne.check_review(review)[0] == 2
    # the expert command checks a non-expert file too, and each checker refuses the other's
    _fill(review, {})
    assert expert.main(["--check-review", str(review)]) == 0
    with pytest.raises(ValueError, match="not from the expert"):
        expert.check_review(review)
    # a changed figure invalidates the review
    (out / "studies" / f"{DEV[0]}.png").write_bytes(b"x")
    assert ne.check_review(review)[0] == 2


def test_refusals(archive: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "x"
    args = _args(archive, out)
    locked = [LOCKED_KEY if a == DEV[1] else a for a in args]
    assert ne.main(locked) == 2 and not out.exists()
    missing = [str(tmp_path / "nope.csv") if a == str(archive["auto"]) else a for a in args]
    assert ne.main(missing) == 2 and not out.exists()
    inside = [str(expert.REPO_ROOT / "never") if a == str(out) else a for a in args]
    assert ne.main(inside) == 2
    # without tier 1 the report still works and says the flags are missing
    no_auto = [a for a in args if a not in ("--qc-auto", str(archive["auto"]))]
    assert ne.main([*no_auto, "--no-qc-auto"]) == 0
    rows = list(csv.DictReader((out / "review.csv").open()))
    assert {r["tier1_flags"] for r in rows} == {"not available"}
    assert ne.main(args) == 2  # the folder is not empty any more


def test_label_blind_by_construction() -> None:
    tree = ast.parse(Path(ne.__file__).read_text())
    mods = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {
        a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names
    }
    banned = ("prostatedx.data.labels", "prostatedx.data.marksheet", "prostatedx.data.external")
    assert not [m for m in mods if m.startswith((*banned, "prostatedx.train"))]
