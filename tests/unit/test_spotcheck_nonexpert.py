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
    got, counts = ne.select_nonexpert(rows, tier1, rule, max_studies=10)
    assert [s.key for s in got] == want and {s.group for s in got} == {"auto_flagged"}
    assert "GLAND_ADC_IMPLAUSIBLE" in got[0].reason
    capped, counts = ne.select_nonexpert(rows, tier1, rule, max_studies=2)
    assert [s.key for s in capped] == want[:2]
    assert counts == {"n_flagged_total": 6, "n_flagged_in_sample": 2, "n_flagged_left_out": 4}
    assert capped == ne.select_nonexpert(rows, tier1, rule, max_studies=2)[0]  # deterministic
    # the seeded sample comes first and is never dropped
    base = expert.select_sample(rows, RULE)
    with_base, _ = ne.select_nonexpert(rows, tier1, RULE, max_studies=0)
    assert with_base == base and ne.select_nonexpert(rows, None, RULE)[0] == base
    with pytest.raises(TestSetLockedError):
        ne.select_nonexpert(rows, tier1, RULE, explicit_keys=[LOCKED_KEY])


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
    # seven drawn examples and two figures, all embedded
    assert page.count("data:image/png;base64,") == 7 + 2
    assert "the cap of" in page and "Situations you will meet" in page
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
    assert summary["pipeline_findings"] == [DEV[0]] and summary["confirms_warning"] == []
    # a no that the study's own warning predicts confirms it and does not fail the review
    m = json.loads((out / "manifest.json").read_text())
    m["studies"][0]["warnings"] = ["CROP_TRUNCATES_GLAND"]
    (out / "manifest.json").write_text(json.dumps(m))
    _fill(review, {DEV[0]: {"outline_in_box": "no", "notes": "cut at the top"}})
    code, summary = ne.check_review(review)
    assert code == 0 and summary["confirms_warning"] == [DEV[0]]
    assert summary["pipeline_findings"] == [] and summary["needs_expert"] == []
    # ... but the same no on a study without that warning is a finding
    _fill(review, {DEV[1]: {"outline_in_box": "no", "notes": "cut at the top"}})
    code, summary = ne.check_review(review)
    assert code == 1 and summary["pipeline_findings"] == [DEV[1]]
    # a no about the outline's shape is an observation for the expert, not a failure
    _fill(review, {DEV[1]: {"outline_changes_gradually": "no", "notes": "widens at the top"}})
    code, summary = ne.check_review(review)
    assert code == 0 and summary["needs_expert"] == [DEV[1]] and summary["answered_no"] == [DEV[1]]
    # a study with both a no and an unsure is listed under both
    both = {"images_complete": "no", "outline_in_box": "?", "notes": "blank"}
    _fill(review, {DEV[0]: both})
    code, summary = ne.check_review(review)
    assert summary["answered_no"] == [DEV[0]] and summary["needs_expert"] == [DEV[0]]
    # a blank answer is a problem and never counts as all-yes
    _fill(review, {DEV[0]: {"outline_in_box": ""}})
    code, summary = ne.check_review(review)
    assert code == 2 and summary["n_all_yes"] == 1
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


def _manifest(groups: list[tuple[str, list[str]]]) -> dict[str, object]:
    studies = [
        {"study_key": DEV[i], "group": g, "tier1_flags": flags}
        for i, (g, flags) in enumerate(groups)
    ]
    return {"run_id": "r", "studies": studies}


def test_official_subset_is_targeted_plus_one_per_group_then_random() -> None:
    groups = [("requested", [])] + [("auto_flagged", ["FILL_IN_GLAND"])] * 3
    groups += [("truncated", ["MASK_HOLES"])] + [("truncated", [])] * 2
    groups += [("partial_dwi", [])] * 2 + [("oblique", [])] + [("other", [])] * 4
    m = _manifest(groups)
    sub = ne.choose_review_subset(m, n_extra=5, seed=3)
    # targeted: requested, every flagged study whatever its group
    assert sub["targeted"] == [DEV[i] for i in range(5)]
    assert len(sub["extra"]) == 5 and not set(sub["extra"]) & set(sub["targeted"])
    # one from each sample group first, so every group is represented
    assert set(sub["extra_groups"].values()) == {"truncated", "partial_dwi", "oblique", "other"}
    assert sorted(sub["official"] + sub["not_reviewed"]) == sorted(DEV[: len(groups)])
    assert len(sub["official"]) == 10 and len(sub["not_reviewed"]) == len(groups) - 10
    # deterministic, and a different seed can give a different draw
    assert ne.choose_review_subset(m, n_extra=5, seed=3) == sub
    draws = {tuple(ne.choose_review_subset(m, 5, s)["extra"]) for s in range(10)}
    assert len(draws) > 1
    # fewer groups than extra slots, and more slots than studies left
    assert len(ne.choose_review_subset(m, n_extra=2)["extra"]) == 2
    assert ne.choose_review_subset(m, n_extra=99)["not_reviewed"] == []
    with pytest.raises(ValueError):
        ne.choose_review_subset(m, n_extra=-1)


def test_subset_on_a_drawn_report_and_the_check_skips_the_rest(
    archive: dict[str, Path], tmp_path: Path
) -> None:
    out = tmp_path / "r"
    assert ne.main(_args(archive, out)) == 0
    m = json.loads((out / "manifest.json").read_text())
    m["studies"][1]["group"] = "other"  # make DEV[1] a non-targeted, seeded study
    (out / "manifest.json").write_text(json.dumps(m))
    assert ne.main(["--review-subset", str(out / "review.csv"), "--subset-extra", "0"]) == 0
    sub = json.loads((out / ne.SUBSET_JSON).read_text())
    assert sub["official"] == [DEV[0]] and sub["not_reviewed"] == [DEV[1]]
    page = (out / ne.SUBSET_HTML).read_text()
    assert "Official subset" in page and ne.SUBSET_CSV in page
    assert page.count("data:image/png;base64,") == 7 + 1
    # the subset sheet: one row; filled, the check passes and lists the rest as not reviewed
    sheet = out / ne.SUBSET_CSV
    got = list(csv.DictReader(sheet.open()))
    want = next(r for r in csv.DictReader((out / "review.csv").open()) if r["study_key"] == DEV[0])
    assert [r["study_key"] for r in got] == [DEV[0]]
    assert {k: got[0][k] for k in ("tier1_flags", "automated_checks", "image_sha256")} == {
        k: want[k] for k in ("tier1_flags", "automated_checks", "image_sha256")
    }  # facts rebuilt from the manifest match the drawn sheet
    _fill(sheet, {})
    code, summary = ne.check_review(sheet)
    assert code == 0 and summary["not_reviewed"] == [DEV[1]] and summary["n_official"] == 1
    # the full sheet works too: a blank row outside the subset is not reviewed ...
    full = out / "review.csv"
    _fill(full, {})
    rows = list(csv.DictReader(full.open()))
    for c in ne.QUESTION_NAMES:
        rows[1][c] = ""  # reviewer and date filled down: still not reviewed
    with full.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ne.REVIEW_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    code, summary = ne.check_review(full)
    assert code == 0 and summary["not_reviewed"] == [DEV[1]]
    # answers outside the subset are listed and never counted, even a 'no' without a note
    _fill(full, {DEV[1]: {"images_complete": "no"}})
    code, summary = ne.check_review(full)
    assert code == 0 and summary["reviewed_outside_subset"] == [DEV[1]]
    assert summary["answered_no"] == [] and summary["n_all_yes"] == 1
    # ... but a blank row inside the subset is still incomplete
    _fill(sheet, {DEV[0]: {"images_complete": ""}})
    assert ne.check_review(sheet)[0] == 2
    # rerunning is a no-op, never overwrites the sheet; another rule is refused
    _fill(sheet, {})
    before = sheet.read_bytes()
    assert ne.main(["--review-subset", str(out), "--subset-extra", "0"]) == 0
    assert sheet.read_bytes() == before
    assert ne.main(["--review-subset", str(out), "--subset-extra", "1"]) == 2
    # a manifest changed after the subset was chosen invalidates the check
    m["created_utc"] = "changed"
    (out / "manifest.json").write_text(json.dumps(m))
    code, summary = ne.check_review(sheet)
    assert code == 2 and any("another manifest" in p for p in summary["problems"])


def test_notes_name_their_question_when_a_row_has_several_no(
    archive: dict[str, Path], tmp_path: Path
) -> None:
    out = tmp_path / "r"
    assert ne.main(_args(archive, out)) == 0
    review = out / "review.csv"
    two_no = {"images_complete": "no", "sequences_overlay": "no"}
    _fill(review, {DEV[0]: {**two_no, "notes": "ADC blank and shifted"}})
    _, summary = ne.check_review(review)
    assert summary["complete"] and any("Q1, Q5" in w for w in summary["warnings"])
    _fill(review, {DEV[0]: {**two_no, "notes": "Q1: ADC blank; Q5: shifted left"}})
    _, summary = ne.check_review(review)
    assert summary["warnings"] == []
    # one no needs no prefix
    _fill(review, {DEV[0]: {"images_complete": "no", "notes": "ADC blank"}})
    assert ne.check_review(review)[1]["warnings"] == []
    assert "question number" in (out / "index.html").read_text()
