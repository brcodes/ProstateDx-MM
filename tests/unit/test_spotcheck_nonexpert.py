"""Non-expert review (tier 2, ADR-0013): the sample, the figure, the review check and the
guards; synthetic data only."""

from __future__ import annotations

import ast
import csv
import json
import re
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


def test_sample_is_the_seeded_one_plus_rarest_flag_first_up_to_the_cap() -> None:
    rows = _qc_rows(12)
    rows[6] = {"study_key": DEV[6], "passed": "False", "warnings": ""}  # stale tier 1 row
    rule = expert.SampleRule(0, 0, 0, 0, seed=1)  # no seeded study: only flagged ones
    edge, holes, adc = "MASK_TOUCHES_VOLUME_EDGE", "MASK_HOLES", "GLAND_ADC_IMPLAUSIBLE"
    tier1 = {
        DEV[2]: [edge, holes],  # two flags, both common: after the one rare flag of DEV[5]
        DEV[3]: [edge, holes],
        DEV[4]: [],
        DEV[5]: [adc],
        DEV[7]: [edge],
        DEV[8]: [edge, edge],  # a repeated code counts once
        DEV[9]: [holes],
        DEV[6]: ["MASK_EMPTY"] * 4,  # in the table but QC-failed: never added
        DEV[50]: ["MASK_EMPTY"] * 3,  # not a QC-passed row of this table: never added
    }
    tier1 = {k: list(dict.fromkeys(v)) for k, v in tier1.items()}
    # holes: 3 studies, edge: 4, adc: 1. Rarest flag first, then more flags, then key.
    want = [DEV[5], DEV[2], DEV[3], DEV[9], DEV[7], DEV[8]]
    got, counts, targeted = ne.select_nonexpert(rows, tier1, rule, max_studies=10, n_extra=0)
    assert [s.key for s in got] == want and {s.group for s in got} == {"auto_flagged"}
    assert targeted == frozenset(want) and "GLAND_ADC_IMPLAUSIBLE" in got[0].reason
    capped, counts, targeted = ne.select_nonexpert(rows, tier1, rule, max_studies=2, n_extra=0)
    assert [s.key for s in capped] == want[:2] and targeted == frozenset(want[:2])
    assert counts == {"n_flagged_total": 6, "n_flagged_in_sample": 2, "n_flagged_left_out": 4}
    assert capped == ne.select_nonexpert(rows, tier1, rule, max_studies=2, n_extra=0)[0]
    # places kept for unflagged studies come off the flagged places; a requested key takes one
    assert len(ne.select_nonexpert(rows, tier1, rule, max_studies=10, n_extra=7)[2]) == 3
    req, _, targeted = ne.select_nonexpert(
        rows, tier1, rule, explicit_keys=[DEV[7]], max_studies=3, n_extra=0
    )
    assert [s.key for s in req] == [DEV[7], DEV[5], DEV[2]] and len(targeted) == 3
    # the seeded sample is always among the candidates; its flagged studies are ranked with
    # all the others and not targeted just for being drawn
    base = expert.select_sample(rows, RULE)
    with_base, _, targeted = ne.select_nonexpert(rows, tier1, RULE, max_studies=0)
    assert with_base == base and targeted == frozenset()
    assert ne.select_nonexpert(rows, None, RULE)[0] == base
    with pytest.raises(TestSetLockedError):
        ne.select_nonexpert(rows, tier1, RULE, explicit_keys=[LOCKED_KEY])


def test_review_never_exceeds_its_places_however_many_studies_are_flagged() -> None:
    rows = _qc_rows(200)
    tier1 = {k: ["MASK_TOUCHES_VOLUME_EDGE"] for k in DEV[:60]} | {DEV[150]: ["SLICE_HOLES"]}
    rule = expert.SampleRule(0, 0, 0, n_other=30, seed=1)
    cands, _, targeted = ne.select_nonexpert(rows, tier1, rule)
    review = ne.reduce_to_review(cands, tier1, targeted_keys=targeted, size=40)
    assert len(review) == 40 and len(targeted) == 33 and DEV[150] in targeted
    others = [s for s in review if s.key not in targeted]
    assert len(others) == 7 and not any(tier1.get(s.key) for s in others)
    # few flagged studies: the places left go to unflagged studies of the seeded sample
    few = {DEV[150]: ["SLICE_HOLES"]}
    cands, _, targeted = ne.select_nonexpert(rows, few, rule)
    review = ne.reduce_to_review(cands, few, targeted_keys=targeted, size=40)
    assert len(targeted) == 1 and review == cands and len(cands) in (30, 31)
    assert review == ne.reduce_to_review(cands, few, targeted_keys=targeted, size=40)


def test_tier1_table_drops_non_dev_rows_and_flags_read_in_plain_words(tmp_path: Path) -> None:
    p = tmp_path / "qc_auto.csv"
    p.write_text(
        f"study_key,n_flags,flags\n{DEV[0]},3,MASK_HOLES;FILL_IN_GLAND;MASK_HOLES\n{DEV[1]},0,\n"
        f"{LOCKED_KEY},1,MASK_EMPTY\n"
    )
    assert ne.read_tier1(p) == {DEV[0]: ["MASK_HOLES", "FILL_IN_GLAND"], DEV[1]: []}
    assert ne.flag_words("MASK_HOLES") == autoqc.FLAG_HELP["MASK_HOLES"]
    assert ne.flag_words("NOT_A_FLAG") == "NOT_A_FLAG"  # unknown codes are shown as they are


def test_checkerboard_slice_order_and_detail_slices() -> None:
    a, b = np.zeros((64, 64)), np.ones((64, 64))
    board = ne.checkerboard(a, b, tile=32)
    assert board[0, 0] == 0 and board[0, 32] == 1 and board[32, 0] == 1 and board[32, 32] == 0
    assert (ne.tile_parity((64, 64), 32) == (board == 1)).all()
    assert ne.head_end((1, 0, 0, 0, 1, 0, 0, 0, 1)) == "last"
    assert ne.head_end((1, 0, 0, 0, 1, 0, 0, 0, -1)) == "first"
    # slice axis along left-right: which end is the head is unknown
    assert ne.head_end((0, 0, 1, 0, 1, 0, 1, 0, 0)) is None
    gland = np.zeros((20, 4, 4), dtype=bool)
    gland[3:15] = True
    picks = ne.detail_slices(gland, 6)
    assert picks[0] == 3 and picks[-1] == 14 and len(picks) == 6  # both ends always drawn
    assert ne.detail_slices(gland, 50) == list(range(3, 15))
    assert ne.detail_slices(np.zeros((20, 4, 4), dtype=bool), 2) == [0, 19]


ORGANS = ("prostate", "bladder", "rectum", "gland", "seminal", "apex", "tumor", "lesion")


def _words(text: str) -> str:
    """Prose only: warning codes such as CROP_TRUNCATES_GLAND are names, not questions."""
    return re.sub(r"\b[A-Z][A-Z0-9_]{3,}\b", "", text).lower()


def test_no_question_asks_for_anatomy() -> None:
    for name, question, bad, where in ne.QUESTIONS:
        text = _words(f"{question} {bad} {where}") + name
        assert not [o for o in ORGANS if o in text], name
    for case in ne.SPECIAL_CASES:
        assert not [o for o in ORGANS if o in _words(case)], case
    assert len(set(ne.QUESTION_NAMES)) == len(ne.QUESTIONS) == 7
    assert "radiologist" in ne.NOT_ESTABLISHED
    assert set(ne.example_pngs()) == set(ne.QUESTION_NAMES)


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
        r.update({name: "yes" for name in ne.QUESTION_NAMES})
        r.update(reviewer="tester", review_completed="2026-12-20")
        r.update(answers.get(r["study_key"], {}))
    with review.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ne.REVIEW_COLUMNS)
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
    # seven drawn examples and two figures, all embedded
    assert page.count("data:image/png;base64,") == 7 + 2
    assert "a review has" in page and "Situations you will meet" in page
    fl = manifest["flagged"]  # --only-keys: flagged studies are counted, not added
    assert fl["n_flagged_in_sample"] + fl["n_flagged_left_out"] == fl["n_flagged_total"]
    assert manifest["expert_review"] == "not performed"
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
    _fill(review, {DEV[1]: {"q5_sequences_overlay": "Unsure"}})
    code, summary = ne.check_review(review)
    assert code == 0 and summary["needs_expert"] == [DEV[1]] and summary["n_all_yes"] == 1
    assert summary["by_question"]["q5_sequences_overlay"] == {"yes": 1, "unsure": 1}
    # a no without a note is a complete answer: a finding, recorded as having no note
    _fill(review, {DEV[0]: {"q1_images_complete": "n"}})
    code, summary = ne.check_review(review)
    assert code == 1 and summary["complete"] and summary["pipeline_findings"] == [DEV[0]]
    assert summary["answered_no_without_note"] == [DEV[0]]
    _fill(review, {DEV[0]: {"q1_images_complete": "no", "notes": "ADC panel is blank"}})
    code, summary = ne.check_review(review)
    assert code == 1 and summary["answered_no"] == [DEV[0]]
    assert summary["answered_no_without_note"] == []
    assert summary["pipeline_findings"] == [DEV[0]] and summary["confirms_warning"] == []
    # a no that the study's own warning predicts confirms it and does not fail the review
    m = json.loads((out / "manifest.json").read_text())
    m["studies"][0]["warnings"] = ["CROP_TRUNCATES_GLAND"]
    (out / "manifest.json").write_text(json.dumps(m))
    _fill(review, {DEV[0]: {"q3_outline_in_box": "no", "notes": "cut at the top"}})
    code, summary = ne.check_review(review)
    assert code == 0 and summary["confirms_warning"] == [DEV[0]]
    assert summary["pipeline_findings"] == [] and summary["needs_expert"] == []
    # ... but the same no on a study without that warning is a finding
    _fill(review, {DEV[1]: {"q3_outline_in_box": "no", "notes": "cut at the top"}})
    code, summary = ne.check_review(review)
    assert code == 1 and summary["pipeline_findings"] == [DEV[1]]
    # a no about the outline's shape is an observation for the expert, not a failure
    _fill(review, {DEV[1]: {"q4_outline_changes_gradually": "no", "notes": "widens at the top"}})
    code, summary = ne.check_review(review)
    assert code == 0 and summary["needs_expert"] == [DEV[1]] and summary["answered_no"] == [DEV[1]]
    # a study with both a no and an unsure is listed under both
    both = {"q1_images_complete": "no", "q3_outline_in_box": "?", "notes": "blank"}
    _fill(review, {DEV[0]: both})
    code, summary = ne.check_review(review)
    assert summary["answered_no"] == [DEV[0]] and summary["needs_expert"] == [DEV[0]]
    # a blank answer is a problem and never counts as all-yes
    _fill(review, {DEV[0]: {"q3_outline_in_box": ""}})
    code, summary = ne.check_review(review)
    assert code == 2 and summary["n_all_yes"] == 1
    # an answer from the expert vocabulary is rejected
    _fill(review, {DEV[0]: {"q1_images_complete": "pass"}})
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
    assert {r["tier1_flags"] for r in rows} == {"tier 1 not used"}
    assert ne.main(args) == 2  # the folder is not empty any more


def test_label_blind_by_construction() -> None:
    tree = ast.parse(Path(ne.__file__).read_text())
    mods = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {
        a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names
    }
    banned = ("prostatedx.data.labels", "prostatedx.data.marksheet", "prostatedx.data.external")
    assert not [m for m in mods if m.startswith((*banned, "prostatedx.train"))]


def test_either_command_checks_either_review_file(archive: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "expert"
    args = [
        "--pre-dir", str(archive["pre"]), "--images-dir", str(archive["img"]),
        "--gland-dir", str(archive["gland"]), "--out-dir", str(out), "--slices", "1",
        "--only-keys", "--keys", DEV[0],
    ]  # fmt: skip
    assert expert.main(args) == 0
    review = out / "review.csv"
    (row,) = csv.DictReader(review.open())
    verdicts = {name: "pass" for name, _ in expert.CHECKS}
    done = [{**row, **verdicts, "overall": "pass", "reviewer": "x", "reviewed_on": "2026-12-20"}]
    expert.write_review_csv(review, done)
    assert ne.main(["--check-review", str(review)]) == 0  # the non-expert command, expert file
    # an expert manifest from before the tier field existed is still an expert manifest
    m = json.loads((out / "manifest.json").read_text())
    assert m.pop("tier") == "expert"
    (out / "manifest.json").write_text(json.dumps(m))
    assert ne.review_tier(review) == "expert" and ne.main(["--check-review", str(review)]) == 0
    with pytest.raises(ValueError, match="not from the non-expert"):
        ne.check_review(review)
    summary = json.loads((out / "review_summary.json").read_text())
    assert summary["reviewer_must_be"] == "radiologist"
    assert "not performed" in (out / "index.html").read_text()


def test_fluid_share_maps_full_grid_slices_onto_the_crop(
    archive: dict[str, Path], tmp_path: Path
) -> None:
    side = archive["pre"] / f"{DEV[0]}.json"
    got = ne.tier1_fluid_by_crop_slice(archive["auto"], DEV[0], side, -2, 4)
    cache = json.loads((archive["auto"].parent / "studies" / f"{DEV[0]}.json").read_text())
    full = cache["metrics"]["fluid_share_by_slice"]
    assert got is not None and got[:2] == [None, None] and got[2:] == full[:2]
    # a cache made from another sidecar is stale and not shown
    other = tmp_path / "side.json"
    other.write_text("{}")
    assert ne.tier1_fluid_by_crop_slice(archive["auto"], DEV[0], other, 0, 4) is None
    with pytest.raises(TestSetLockedError):
        ne.tier1_fluid_by_crop_slice(archive["auto"], LOCKED_KEY, side, 0, 4)


def test_tier1_from_another_preprocessing_version_and_conflicting_options(
    archive: dict[str, Path], tmp_path: Path
) -> None:
    auto = tmp_path / "auto"
    auto.mkdir()
    (auto / "qc_auto.csv").write_bytes(archive["auto"].read_bytes())
    summary = json.loads((archive["auto"].parent / "summary.json").read_text())
    summary["preprocess_version"] = "0.0.1"
    (auto / "summary.json").write_text(json.dumps(summary))
    args = _args(archive, tmp_path / "out")
    old = [str(auto / "qc_auto.csv") if a == str(archive["auto"]) else a for a in args]
    assert ne.main(old) == 2 and not (tmp_path / "out").exists()
    (auto / "summary.json").unlink()  # no version recorded: refused too
    assert ne.main(old) == 2 and not (tmp_path / "out").exists()
    with pytest.raises(SystemExit):
        ne.main([*args, "--no-qc-auto"])


def _sel(i: int, group: str) -> expert.Selection:
    return expert.Selection(DEV[i], group, group, {"study_key": DEV[i]})


def test_review_sample_is_targeted_plus_one_per_group_then_random() -> None:
    groups = ["requested"] + ["auto_flagged"] * 3 + ["truncated"] * 3 + ["partial_dwi"] * 2
    groups += ["oblique"] + ["other"] * 4
    cands = [_sel(i, g) for i, g in enumerate(groups)]
    tier1 = {DEV[i]: ["FILL_IN_GLAND"] for i in range(1, 4)} | {DEV[4]: ["MASK_HOLES"]}
    got = ne.reduce_to_review(cands, tier1, n_extra=5, seed=3)
    keys = [s.key for s in got]
    # targeted: requested and every flagged candidate, whatever its group; candidate order kept
    assert keys[:5] == [DEV[i] for i in range(5)] and keys == sorted(keys, key=DEV.index)
    extra = [s for s in got if s.key not in {DEV[i] for i in range(5)}]
    assert len(extra) == 5
    assert {s.group for s in extra} == {"truncated", "partial_dwi", "oblique", "other"}
    # deterministic; the seed changes the draw; always a subset of the candidates
    assert ne.reduce_to_review(cands, tier1, 5, 3) == got
    assert (
        len({tuple(s.key for s in ne.reduce_to_review(cands, tier1, 5, x)) for x in range(10)}) > 1
    )
    assert len(ne.reduce_to_review(cands, tier1, 2)) == 5 + 2
    assert ne.reduce_to_review(cands, tier1, 99) == cands
    assert [s.key for s in ne.reduce_to_review(cands, None, 0)] == [DEV[0]]
    with pytest.raises(ValueError):
        ne.reduce_to_review(cands, tier1, -1)


def _draw(archive: dict[str, Path], out: Path, *extra: str) -> dict[str, object]:
    args = [
        "--pre-dir", str(archive["pre"]), "--images-dir", str(archive["img"]),
        "--gland-dir", str(archive["gland"]), "--qc-auto", str(archive["auto"]),
        "--out-dir", str(out), "--keys", DEV[0], "--slices", "3", *extra,
    ]  # fmt: skip
    assert ne.main(args) == 0
    return dict(json.loads((out / "manifest.json").read_text()))


def test_default_report_is_the_review_sample_with_the_usual_files(
    archive: dict[str, Path], tmp_path: Path
) -> None:
    full = _draw(archive, tmp_path / "all", "--all-candidates")
    assert full["review_sample"] is None
    assert [s["study_key"] for s in full["studies"]] == [DEV[0], DEV[1]]  # type: ignore[index]
    m = _draw(archive, tmp_path / "r", "--extra", "0", "--max-studies", "1")
    assert [s["study_key"] for s in m["studies"]] == [DEV[0]]  # type: ignore[index]
    red = m["review_sample"]
    assert red["n_candidates"] == 2 and red["n_targeted"] == 1 and red["n_extra"] == 0  # type: ignore[index]
    assert {p.name for p in (tmp_path / "r").iterdir()} == {
        "index.html", "manifest.json", "review.csv", "studies"
    }  # fmt: skip
    assert "Of the 2 candidates" in (tmp_path / "r" / "index.html").read_text()
    m1 = _draw(archive, tmp_path / "r1", "--extra", "1")
    assert [s["study_key"] for s in m1["studies"]] == [DEV[0], DEV[1]]  # type: ignore[index]


def test_merge_answers_from_the_earlier_report(
    archive: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _draw(archive, tmp_path / "old", "--all-candidates")
    _draw(archive, tmp_path / "new", "--extra", "0", "--max-studies", "1")
    old, new = tmp_path / "old" / "review.csv", tmp_path / "new" / "review.csv"
    _fill(old, {DEV[0]: {"q1_images_complete": "no", "notes": "Q1: ADC blank"}})
    # the new sheet: reviewer and date filled down and an added column; neither blocks the merge
    rows = list(csv.DictReader(new.open()))
    for r in rows:
        r.update(reviewer="tester", review_completed="2026-12-21", my_col="x")
    with new.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[*ne.REVIEW_COLUMNS, "my_col"])
        w.writeheader()
        w.writerows(rows)
    assert ne.main(["--merge-answers", str(old), "--into", str(new)]) == 0
    assert "still to answer in the new report: 0" in capsys.readouterr().out
    res = json.loads((tmp_path / "new" / "merged_answers.json").read_text())
    assert res["merged"] == [DEV[0]] and res["answered_but_not_in_new_report"] == [DEV[1]]
    assert res["not_in_old_report"] == [] and res["figure_differs"] == []
    assert next(csv.DictReader(new.open()))["my_col"] == "x"
    row = next(csv.DictReader(new.open()))
    assert row["q1_images_complete"] == "no" and row["notes"] == "Q1: ADC blank"
    assert row["reviewer"] == "tester" and row["image_file"]  # facts kept
    # the row still names the picture it was answered from
    assert row["figure_run_id"] == json.loads((old.parent / "manifest.json").read_text())["run_id"]
    code, summary = ne.check_review(new)
    assert summary["complete"] and summary["answered_no"] == [DEV[0]] and code == 1
    # partly answered on another drawing: the row keeps the earlier picture and is listed
    _draw(archive, tmp_path / "new2", "--extra", "0", "--max-studies", "1", "--slices", "2")
    _fill(old, {DEV[0]: {"q5_sequences_overlay": ""}})
    res = ne.merge_answers(old, tmp_path / "new2" / "review.csv")
    assert res["figure_differs"] == res["finish_on_earlier_figure"] == [DEV[0]]
    _fill(old, {DEV[0]: {"q1_images_complete": "no", "notes": "Q1: ADC blank"}})
    # an answer already in the new sheet is never overwritten
    _fill(new, {DEV[0]: {"notes": "mine"}})
    ne.merge_answers(old, new)
    assert next(csv.DictReader(new.open()))["notes"] == "mine"
    with pytest.raises(SystemExit):  # argparse error: --into missing
        ne.main(["--merge-answers", str(old)])


def test_notes_name_their_question_when_a_row_has_several_no(
    archive: dict[str, Path], tmp_path: Path
) -> None:
    out = tmp_path / "r"
    assert ne.main(_args(archive, out)) == 0
    review = out / "review.csv"
    two_no = {"q1_images_complete": "no", "q5_sequences_overlay": "no"}
    _fill(review, {DEV[0]: {**two_no, "notes": "ADC blank and shifted"}})
    _, summary = ne.check_review(review)
    assert summary["complete"] and any("Q1, Q5" in w for w in summary["warnings"])
    for note in ("Q1: ADC blank; Q5: shifted left", "Q1: ADC blank", ""):  # notes are optional
        _fill(review, {DEV[0]: {**two_no, "notes": note}})
        assert ne.check_review(review)[1]["warnings"] == []
    _fill(review, {DEV[0]: {"q1_images_complete": "no", "notes": "ADC blank"}})
    assert ne.check_review(review)[1]["warnings"] == []
    assert "question number" in (out / "index.html").read_text()


def test_a_partly_answered_older_sheet_merges_into_a_new_report(
    archive: dict[str, Path], tmp_path: Path
) -> None:
    _draw(archive, tmp_path / "old", "--extra", "0", "--max-studies", "1")
    _draw(archive, tmp_path / "new", "--extra", "0", "--max-studies", "1")
    old, new = tmp_path / "old" / "review.csv", tmp_path / "new" / "review.csv"
    # the older report carries earlier question wording; one column answered, no note
    m = json.loads((old.parent / "manifest.json").read_text())
    m["questions"][0]["no_when"] = "earlier wording"
    (old.parent / "manifest.json").write_text(json.dumps(m))
    rows = list(csv.DictReader(old.open()))
    rows[0]["q1_images_complete"] = "no"
    with old.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ne.REVIEW_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    assert ne.merge_answers(old, new)["merged"] == [DEV[0]]
    row = next(csv.DictReader(new.open()))
    assert row["q1_images_complete"] == "no" and row["notes"] == ""
    assert all(row[c] == "" for c in ne.QUESTION_NAMES[1:])  # blanks stay blank, never 'yes'


def test_question_columns_are_numbered_and_other_columns_are_refused(
    archive: dict[str, Path], tmp_path: Path
) -> None:
    assert ne.QUESTION_NAMES[0] == "q1_images_complete"
    assert [int(n[1]) for n in ne.QUESTION_NAMES] == list(range(1, 8))
    _draw(archive, tmp_path / "r", "--extra", "0", "--max-studies", "1")
    review = tmp_path / "r" / "review.csv"
    assert ",q1_images_complete,q2_outline_one_shape," in review.read_text().splitlines()[0]
    m = json.loads((review.parent / "manifest.json").read_text())
    m["questions"][0]["name"] = "images_complete"
    (review.parent / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="draw a new report"):
        ne.check_review(review)
    assert ne.main(["--check-review", str(review)]) == 2
    # the merge refuses such a sheet instead of silently dropping its answers
    _draw(archive, tmp_path / "new", "--extra", "0", "--max-studies", "1")
    new = tmp_path / "new" / "review.csv"
    before = new.read_bytes()
    _fill(review, {DEV[0]: {"notes": "Q1: blank"}})
    review.write_text(re.sub(r"\bq\d_", "", review.read_text()))
    for old, into in ((review, new), (new, review)):
        with pytest.raises(ValueError, match="lacks the columns"):
            ne.merge_answers(old, into)
    assert new.read_bytes() == before


def test_submit_checks_each_figure_in_the_report_its_row_names(
    archive: dict[str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "data"
    monkeypatch.setenv("PROSTATEDX_DATA", str(root))
    folder = root / "qc_review_nonexpert" / "v1"
    early, final = folder / "early", folder / "final"
    _draw(archive, early, "--all-candidates")
    _draw(archive, final, "--all-candidates", "--slices", "2")  # same studies, other figures
    m = json.loads((early / "manifest.json").read_text())
    # an earlier report, drawn with the earlier question names
    m["questions"][0]["name"] = "images_complete"
    m["created_utc"] = "2026-01-01T00:00:00+00:00"
    (early / "manifest.json").write_text(json.dumps(m))
    run_final = json.loads((final / "manifest.json").read_text())["run_id"]
    table = root / "preprocessed" / f"v{m['preprocess_version']}" / "qc_table.csv"
    table.parent.mkdir(parents=True)
    key = m["studies"][0]["study_key"]
    sha = m["studies"][0]["image_sha256"]
    table.write_text(f"study_key,gland_fraction_outside\n{key},0.004\n{LOCKED_KEY},0.5\n")

    # the first study was answered on the earlier report, the rest on the final one
    rows = list(csv.DictReader((final / "review.csv").open()))
    assert {r["figure_run_id"] for r in rows} == {run_final} and len(rows) == 2
    header = list(rows[0])
    assert header.index("figure_run_id") == header.index("image_sha256") + 1
    rows = [
        {**r, "image_sha256": sha, "figure_run_id": m["run_id"]} if r["study_key"] == key else r
        for r in rows
    ]
    sheet = tmp_path / "Downloads" / "my review.csv"
    sheet.parent.mkdir()
    with sheet.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)
    assert ne.main(["--submit", str(sheet)]) == 2  # blank answers
    assert "NOT complete" in capsys.readouterr().out
    assert not (final / "final_review.csv").exists()
    assert not (final / "review_summary.json").exists()

    _fill(sheet, {key: {"q3_outline_in_box": "no"}})
    assert ne.main(["--submit", str(sheet)]) == 0  # a finding is a result
    text = capsys.readouterr().out
    assert "complete and valid" in text and f"{key}  0.400%" in text
    assert f"{m['run_id']} (1)" in text and f"{run_final} (1)" in text
    s = json.loads((final / "review_summary.json").read_text())
    assert s["pipeline_findings"] == [key] and s["report_question_names_differ"] is False
    assert s["figure_runs"][m["run_id"]]["question_names_differ"] is True
    assert s["figure_runs"][run_final]["question_names_differ"] is False
    assert s["q3_no_without_warning"] == {key: 0.004}
    assert (final / "final_review.csv").read_bytes() == sheet.read_bytes()
    assert not (early / "review_summary.json").exists()

    # a later redraw of the same studies, which no row names, does not take the result
    _draw(archive, folder / "redraw", "--all-candidates", "--slices", "1")
    r_m = json.loads((folder / "redraw" / "manifest.json").read_text())
    r_m["created_utc"] = "2099-01-01T00:00:00+00:00"
    (folder / "redraw" / "manifest.json").write_text(json.dumps(r_m))
    assert ne.find_report(ne.read_review_csv(sheet), folder.parent) == final

    # a different complete sheet keeps the first one; a missing QC table is "not recorded"
    good = sheet.read_text()
    table.unlink()
    sheet.write_text(good.replace("tester", "second"))
    assert ne.main(["--submit", str(sheet)]) == 0
    assert "not recorded" in capsys.readouterr().out
    (kept,) = final.glob("final_review_*.csv")
    assert kept.read_text() == good
    (old,) = final.glob("review_summary_*.json")
    assert json.loads(old.read_text())["reviewers"] == ["tester"]

    for column in ("q1_images_complete", "figure_run_id", "review_completed"):
        sheet.write_text(good.replace(column, "other_name"))
        assert ne.main(["--submit", str(sheet)]) == 2  # earlier formats stay unsupported
        assert f"lacks the columns {column}" in capsys.readouterr().err
    for before, after, message in (
        (sha, "0" * 64, "image_sha256 is not the one report"),
        (m["run_id"], "../elsewhere", "not a non-expert report folder"),
        (m["run_id"], run_final, "image_sha256 is not the one report"),
    ):
        sheet.write_text(good.replace(before, after))
        assert ne.main(["--submit", str(sheet)]) == 2
        assert message in capsys.readouterr().out
    sheet.write_text("\n".join(good.splitlines()[:-1]) + "\n")  # a row removed
    assert ne.main(["--submit", str(sheet)]) == 2
    assert "no report under" in capsys.readouterr().err
    sheet.write_text(good.replace(key, LOCKED_KEY))
    assert ne.main(["--submit", str(sheet)]) == 2
    (early / m["studies"][0]["image_file"]).write_bytes(b"x")
    sheet.write_text(good)
    assert ne.main(["--submit", str(sheet)]) == 2
    assert "missing or changed" in capsys.readouterr().out
