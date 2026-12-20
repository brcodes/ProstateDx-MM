"""Visual spot-check tool: sampling rule, dev-fold-only guard, figures, report and review check
(synthetic phantoms under real development-fold keys; IDs only)."""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from prostatedx.data.splits import dev_study_keys
from prostatedx.io.synthetic import PhantomSpec, make_phantom, write_picai_layout
from prostatedx.preprocess import spotcheck as sc
from prostatedx.preprocess.run import QC_COLUMNS
from prostatedx.preprocess.run import main as preprocess_main
from prostatedx.utils import test_lock
from prostatedx.utils.test_lock import TestSetLockedError, locked_study_keys

DEV = dev_study_keys()
LOCKED_KEY = sorted(locked_study_keys())[0]
P158_KEY = "024"  # Prostate158-style ID: not a PI-CAI development key


def _row(key: str, warnings: str = "", outside: float = 0.0, cov: float = 1.0, **kw: str) -> dict:
    row = dict.fromkeys(QC_COLUMNS, "")
    row.update(
        study_key=key,
        fold4_locked="False",
        passed="True",
        warnings=warnings,
        gland_fraction_outside=str(outside),
        fov_coverage_adc=str(cov),
        fov_coverage_hbv="1.0",
    )
    row.update(kw)
    return row


def _table() -> list[dict]:
    rows = [_row(DEV[i], "CROP_TRUNCATES_GLAND", outside=0.02 + 0.01 * i) for i in range(5)]
    rows += [
        _row(DEV[5 + i], "PARTIAL_DWI_COVERAGE;PARTIAL_DWI_COVERAGE", cov=0.98 - 0.02 * i)
        for i in range(4)
    ]
    rows += [_row(DEV[9 + i], "OBLIQUE_T2W") for i in range(6)]
    rows += [_row(DEV[15 + i]) for i in range(30)]
    rows += [_row(DEV[45 + i], "SLICE_THICKER_THAN_PIRADS") for i in range(5)]
    rows.append(_row(DEV[50], passed="False", errors="FOV_MISMATCH"))
    # in several groups at once: the worst truncation, also oblique
    rows.append(_row(DEV[51], "CROP_TRUNCATES_GLAND;OBLIQUE_T2W", outside=0.5))
    return rows


def test_sample_rule_is_worst_first_seeded_and_disjoint() -> None:
    rule = sc.SampleRule(n_truncated=3, n_partial_dwi=2, n_oblique=3, n_clean=5, seed=7)
    got = sc.select_sample(_table(), rule)
    by_group: dict[str, list[str]] = {}
    for s in got:
        by_group.setdefault(s.group, []).append(s.key)
    assert list(by_group) == ["truncated", "partial_dwi", "oblique", "clean"]
    assert by_group["truncated"] == [DEV[51], DEV[4], DEV[3]]  # largest fraction outside first
    assert by_group["partial_dwi"] == [DEV[8], DEV[7]]  # lowest coverage first
    assert len(by_group["oblique"]) == 3 and set(by_group["oblique"]) <= set(DEV[9:15])
    assert len(by_group["clean"]) == 5 and set(by_group["clean"]) <= set(DEV[15:45])
    keys = [s.key for s in got]
    assert len(keys) == len(set(keys)) and DEV[50] not in keys
    assert all(s.reason for s in got)
    # same seed -> same sample; the random groups depend on the seed, the worst-first ones don't
    assert [s.key for s in sc.select_sample(_table(), rule)] == keys
    other = sc.select_sample(_table(), sc.SampleRule(3, 2, 3, 5, seed=8))
    assert [s.key for s in other][:5] == keys[:5]
    assert [s.key for s in other] != keys
    # a group's draw does not depend on the other groups' sizes
    fewer = sc.select_sample(_table(), sc.SampleRule(3, 2, 0, 5, seed=7))
    assert [s.key for s in fewer if s.group == "clean"] == by_group["clean"]


def test_sample_takes_what_exists_and_puts_requested_keys_first() -> None:
    got = sc.select_sample(_table(), sc.SampleRule(100, 100, 100, 100), explicit_keys=[DEV[20]])
    assert got[0].key == DEV[20] and got[0].group == "requested"
    counts = {g: sum(1 for s in got if s.group == g) for g in {s.group for s in got}}
    assert counts == {"requested": 1, "truncated": 6, "partial_dwi": 4, "oblique": 6, "clean": 29}
    with pytest.raises(ValueError, match="did not pass QC"):
        sc.select_sample(_table(), explicit_keys=[DEV[50]])
    with pytest.raises(ValueError, match="not in the QC table"):
        sc.select_sample(_table(), explicit_keys=[DEV[400]])


def test_fold4_and_non_picai_keys_are_refused_even_when_unlocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(test_lock.UNLOCK_ENV, "1")
    monkeypatch.setattr(test_lock, "_sap_tag_exists", lambda *a, **k: True)
    assert test_lock.is_unlocked()
    with pytest.raises(TestSetLockedError):
        sc.require_dev_keys([DEV[0], LOCKED_KEY])
    with pytest.raises(ValueError, match="not development-fold"):
        sc.require_dev_keys([P158_KEY])
    with pytest.raises(TestSetLockedError):
        sc.select_sample([_row(DEV[0]), _row(LOCKED_KEY)])
    with pytest.raises(TestSetLockedError):
        sc.select_sample([_row(DEV[0])], explicit_keys=[LOCKED_KEY])
    # the table reader drops locked and unknown rows before anything is computed
    table = tmp_path / "qc_table.csv"
    with table.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=QC_COLUMNS)
        w.writeheader()
        w.writerows([_row(DEV[1]), _row(LOCKED_KEY, "CROP_TRUNCATES_GLAND", 0.9), _row(P158_KEY)])
    assert [r["study_key"] for r in sc.read_qc_table(table)] == [DEV[1]]


def test_label_blind_by_construction() -> None:
    """The module imports nothing that reads labels, lesion annotations or the marksheet."""
    tree = ast.parse(Path(sc.__file__).read_text())
    mods = {
        n.module if isinstance(n, ast.ImportFrom) else a.name
        for n in ast.walk(tree)
        if isinstance(n, ast.Import | ast.ImportFrom)
        for a in n.names
    }
    banned = ("prostatedx.data.labels", "prostatedx.data.marksheet", "prostatedx.data.external")
    assert not [m for m in mods if m and m.startswith((*banned, "prostatedx.train"))]
    assert not {"lesion", "case_csPCa", "isup"} & {c.lower() for c in sc.REVIEW_COLUMNS}


def test_pick_slices_and_axis_letters() -> None:
    gland = np.zeros((20, 8, 8), dtype=bool)
    gland[4:16] = True
    picks = sc.pick_slices(gland, 4)
    assert len(picks) == 4 and picks == sorted(picks) and picks[0] > 4 and picks[-1] < 15
    assert sc.pick_slices(np.zeros((20, 4, 4), dtype=bool), 3) == [5, 10, 14]
    gland[:] = False
    gland[9:11] = True
    assert sc.pick_slices(gland, 4) == [9, 10]
    identity = (1, 0, 0, 0, 1, 0, 0, 0, 1)
    assert [sc.axis_letters(identity, a) for a in range(3)] == [("R", "L"), ("A", "P"), ("I", "S")]
    flipped = (-1, 0, 0, 0, 1, 0, 0, 0, -1)
    assert sc.axis_letters(flipped, 0) == ("L", "R") and sc.axis_letters(flipped, 2) == ("S", "I")


@pytest.fixture(scope="module")
def archive(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Four preprocessed phantoms: clean, truncated + partial DWI, QC-failed, and one fold-4."""
    root = tmp_path_factory.mktemp("spotcheck")
    img, gl, pre = root / "img", root / "gland", root / "pre"
    specs = [
        PhantomSpec(key=DEV[0]),
        PhantomSpec(
            key=DEV[1],
            seed=1,
            gland_radii_mm=(26, 24, 36),
            gland_center_mm=(10, -8, 6),
            t2w_size_xyz=(256, 256, 30),
        ),
        PhantomSpec(key=DEV[2], seed=2, dwi_fov_scale=0.33, dwi_center_offset_mm=(14, 0, 0)),
        PhantomSpec(key=LOCKED_KEY, seed=3),
    ]
    for s in specs:
        write_picai_layout(make_phantom(s), img, gl)
    args = ["--images-dir", str(img), "--gland-dir", str(gl), "--out-dir", str(pre)]
    preprocess_main([*args, "--in-process"])
    rows = {r["study_key"]: r for r in csv.DictReader((pre / "qc_table.csv").open())}
    assert rows[DEV[2]]["passed"] == "False" and rows[LOCKED_KEY]["fold4_locked"] == "True"
    assert "CROP_TRUNCATES_GLAND" in rows[DEV[1]]["warnings"]
    return {"img": img, "gland": gl, "pre": pre, "root": root}


def _args(archive: dict[str, Path], out: Path) -> list[str]:
    return [
        "--pre-dir", str(archive["pre"]), "--images-dir", str(archive["img"]),
        "--gland-dir", str(archive["gland"]), "--out-dir", str(out), "--slices", "2",
    ]  # fmt: skip


def test_report_review_template_and_review_check(archive: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "rev"
    assert sc.main(_args(archive, out)) == sc.EXIT_OK
    manifest = json.loads((out / "manifest.json").read_text())
    studies = {s["study_key"]: s for s in manifest["studies"]}
    # the fold-4 study and the QC-failed study are in the folder but never drawn
    assert set(studies) == {DEV[0], DEV[1]}
    assert studies[DEV[1]]["group"] == "truncated" and studies[DEV[0]]["group"] == "clean"
    assert manifest["label_blind"] is True and manifest["rule"]["seed"] == sc.DEFAULT_SEED
    assert manifest["qc_table"]["n_dev_rows"] == 3 and manifest["qc_table"]["n_dev_passed"] == 2
    for s in studies.values():
        assert set(s["checks"]) == {
            "crop_grid", "gland_mask", "gland_fraction_outside", "neutral_fill",
        }  # fmt: skip
        assert all(c["ok"] for c in s["checks"].values()), s["checks"]
        png = out / s["image_file"]
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and png.stat().st_size > 20_000
    assert "filled 0.1" in studies[DEV[1]]["checks"]["neutral_fill"]["detail"]  # a real fill
    assert sorted(p.name for p in (out / "studies").iterdir()) == [f"{k}.png" for k in DEV[:2]]
    page = (out / "index.html").read_text()
    assert DEV[0] in page and LOCKED_KEY not in page and "Research use only" in page
    assert "<script" not in page and "http" not in page

    review = out / "review.csv"
    rows = list(csv.DictReader(review.open()))
    assert [r["study_key"] for r in rows] == [DEV[1], DEV[0]]
    assert all(r["automated_checks"] == "pass" and not r["overall"] for r in rows)
    code, summary = sc.check_review(review)
    assert code == sc.EXIT_INCOMPLETE and not summary["complete"]

    def fill(overall: str = "pass", notes: str = "", **over: str) -> None:
        done = []
        for r in rows:
            verdicts = {name: "pass" for name, _ in sc.CHECKS} | {"fill_neutral": "na"}
            done.append(
                {**r, **verdicts, "overall": "pass", "reviewer": "B", "reviewed_on": "2026-12-20"}
            )
        done[0].update(overall=overall, notes=notes, **over)
        sc.write_review_csv(review, done)

    fill()
    code, summary = sc.check_review(review)
    assert code == sc.EXIT_OK and summary["complete"] and summary["n_failed"] == 0
    assert summary["by_check"]["fill_neutral"] == {"na": 2}
    assert json.loads((out / "review_summary.json").read_text())["review_sha256"]
    fill(overall="fail", gland_in_crop="fail")
    assert sc.check_review(review)[0] == sc.EXIT_INCOMPLETE  # a fail needs a note
    fill(overall="pass", gland_in_crop="fail", notes="apex cut")
    assert sc.check_review(review)[0] == sc.EXIT_INCOMPLETE  # overall contradicts a check
    fill(overall="fail", gland_in_crop="fail", notes="apex cut")
    code, summary = sc.check_review(review)
    assert code == sc.EXIT_FAILED and summary["failed"] == [DEV[1]]
    assert sc.main(["--check-review", str(review)]) == sc.EXIT_FAILED
    # a figure changed after the report was made invalidates the review
    fill()
    (out / studies[DEV[0]]["image_file"]).write_bytes(b"not the reviewed figure")
    assert sc.check_review(review)[0] == sc.EXIT_INCOMPLETE
    # an existing review is never overwritten
    assert sc.main(_args(archive, out)) == sc.EXIT_INCOMPLETE


def test_cli_refuses_locked_unknown_and_failed_keys(
    archive: dict[str, Path], tmp_path: Path
) -> None:
    for key in (LOCKED_KEY, P158_KEY, DEV[2]):
        out = tmp_path / key
        assert sc.main([*_args(archive, out), "--only-keys", "--keys", key]) == sc.EXIT_INCOMPLETE
        assert not out.exists()
    with pytest.raises(TestSetLockedError):
        sc.load_crop(archive["pre"], LOCKED_KEY, sc.PreprocessConfig())


def test_requested_key_crop_only_and_a_failed_automated_check(
    archive: dict[str, Path], tmp_path: Path
) -> None:
    out = tmp_path / "crop"
    args = ["--pre-dir", str(archive["pre"]), "--out-dir", str(out), "--slices", "1"]
    assert sc.main([*args, "--crop-only", "--only-keys", "--keys", DEV[0]]) == sc.EXIT_OK
    manifest = json.loads((out / "manifest.json").read_text())
    assert [s["study_key"] for s in manifest["studies"]] == [DEV[0]]
    assert manifest["context"] is False and manifest["automated_checks"] == {"na": 1}

    # a sidecar that disagrees with the re-derivation fails the automated check (exit 1)
    pre2 = tmp_path / "pre2"
    pre2.mkdir()
    for p in archive["pre"].iterdir():
        if p.is_file():
            (pre2 / p.name).write_bytes(p.read_bytes())
    side_path = pre2 / f"{DEV[0]}.json"
    side = json.loads(side_path.read_text())
    side["crop"]["gland_fraction_outside"] = 0.25
    side_path.write_text(json.dumps(side))
    out2 = tmp_path / "bad"
    args2 = _args({**archive, "pre": pre2}, out2)
    assert sc.main([*args2, "--only-keys", "--keys", DEV[0]]) == sc.EXIT_FAILED
    checks = json.loads((out2 / "manifest.json").read_text())["studies"][0]["checks"]
    assert not checks["gland_fraction_outside"]["ok"] and checks["gland_mask"]["ok"]
    (row,) = csv.DictReader((out2 / "review.csv").open())
    assert row["automated_checks"] == "fail"
