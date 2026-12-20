"""The ProstateX conformance checker itself, on synthetic DICOM/MHA pairs (the real run is
``tests/conformance``, ``make test-conformance``)."""

from __future__ import annotations

from pathlib import Path

import pytest
import SimpleITK as sitk

import prostatedx.io.conformance as conf
from prostatedx.io.dicom import DicomSeries, scan_dicom_dir
from prostatedx.io.sequence_map import load_sequence_map
from prostatedx.io.synthetic import (
    PhantomSpec,
    make_phantom,
    write_dicom_series,
    write_dicom_study,
    write_picai_layout,
)
from prostatedx.utils.test_lock import TestSetLockedError, locked_study_keys

REPO = Path(__file__).resolve().parents[2]
SEQ_MAP = load_sequence_map(REPO / "configs/sequence_maps/prostatex.yaml")
KEYS = [f"99999{i}_199999{i}" for i in range(6)]


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Six studies as PI-CAI MHA; the same six as DICOM, plus one DICOM-only study."""
    root = tmp_path_factory.mktemp("conf")
    img, gl, dcm = root / "img", root / "gland", root / "dicom"
    for i, key in enumerate(KEYS):
        # distinct grids, as real studies have (here: a different in-plane rotation each)
        # (on the 0.5 mm target spacing with an off-centre gland, so neither the mask
        # resampling nor the crop rounding sits on an exact tie, as the default phantom does)
        spec = PhantomSpec(
            key=key,
            seed=i,
            t2w_rotation_z_deg=3.0 * i,
            t2w_spacing_xyz=(0.5, 0.5, 3.0),
            gland_center_mm=(3.3 + i, -2.1, 1.0),
        )
        ph = make_phantom(spec)
        write_picai_layout(ph, img, gl)
        write_dicom_study(ph, dcm / f"P{i}" / "study", shuffle=bool(i % 2))
    extra = make_phantom(PhantomSpec(key="999996_1999996", seed=9, t2w_size_xyz=(200, 200, 20)))
    write_dicom_study(extra, dcm / "P9" / "study")
    return {"img": img, "gland": gl, "dicom": dcm}


def test_matched_studies_conform_and_the_unmatched_one_is_left_alone(
    world: dict[str, Path],
) -> None:
    rep = conf.run(world["dicom"], world["img"], world["gland"], SEQ_MAP, KEYS, limit=0)
    s = rep["summary"]
    assert s["status_counts"] == {"compared": 6, "unmatched": 1}
    assert s["passed"] and s["n_conform"] == 6, s
    by = {r.get("picai_key"): r for r in rep["studies"]}
    assert set(by) == {*KEYS, None}
    assert set(by[None]) == {  # nothing computed on the unmatched study
        "dicom_token",
        "io_issues",
        "hbv_source",
        "hbv_b_value",
        "series_candidates",
        "status",
    }
    assert s["n_with_repeated_series"] == 0
    assert by[KEYS[0]]["preprocessed"]["same_crop"]
    # the summary and the per-study rows carry tokens, not DICOM folder names
    assert "P0" not in str(rep["studies"]) and "P0" not in str(s)


def test_reference_series_needs_exact_equality(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A repeat that differs from the MHA by less than the pass tolerance is not PI-CAI's
    series (ADR-0012 identifies it by exact equality), so a small conversion error cannot pick
    the reference: the exact repeat is the reference and the reader's pick is a disagreement.
    """
    key = "999995_1999995"
    # integer phantoms: an offset of 1 is ~0.4% of the range, so widen the tolerance to 1%
    monkeypatch.setattr(conf, "VOXEL_REL_TOL", 1e-2)
    ph = make_phantom(PhantomSpec(key=key, seed=5, t2w_spacing_xyz=(0.5, 0.5, 3.0)))
    write_picai_layout(ph, tmp_path / "img", tmp_path / "gl")
    study = write_dicom_study(ph, tmp_path / "dcm" / "P5" / "s")  # T2W = series 1
    near = sitk.Cast(sitk.Cast(ph.t2w, sitk.sitkFloat32) + 1.0, ph.t2w.GetPixelID())
    near.CopyInformation(ph.t2w)
    write_dicom_series(
        [(None, near)],
        study / "near",
        series_description="t2_tse_tra",
        study_uid=scan_dicom_dir(study)[0].metadata["studyinstanceuid"],
        series_number=9,  # acquired last, so the reader selects it
    )
    rep = conf.run(tmp_path / "dcm", tmp_path / "img", tmp_path / "gl", SEQ_MAP, [key], limit=0)
    (r,) = rep["studies"]
    sel, exact = r["t2w_repeats"]
    assert sel["selected"] and sel["within_tolerance"] and not sel["matches_mha"]
    assert exact["matches_mha"] and exact["within_tolerance"]
    assert r["selection_agrees"] is False and r["judged_on"] == "picai_series"
    assert r["raw"]["t2w"]["max_abs_diff"] == 0.0 and r["ok"]


@pytest.mark.parametrize(("earlier_number", "conforms"), [(0, True), (9, False)])
def test_repeated_t2w_reads_the_last_acquisition(
    tmp_path: Path, earlier_number: int, conforms: bool
) -> None:
    """A second T2W series on the same grid with other voxel values (a repeat). The reader
    takes the one acquired last. When that is not the one the MHA was made from, the reader's
    own comparison fails on voxel values (kept under ``selected_series``), and the study is
    judged on PI-CAI's series instead (ADR-0012), which conforms; selection is reported apart.
    """
    key = "999992_1999992"
    spec = PhantomSpec(
        key=key, seed=2, t2w_spacing_xyz=(0.5, 0.5, 3.0), gland_center_mm=(3.3, -2.1, 1.0)
    )
    ph = make_phantom(spec)
    write_picai_layout(ph, tmp_path / "img", tmp_path / "gl")
    study = write_dicom_study(ph, tmp_path / "dcm" / "P2" / "s")  # T2W = series 1
    other = sitk.Cast(sitk.Cast(ph.t2w, sitk.sitkFloat32) * 0.6 + 40.0, ph.t2w.GetPixelID())
    other.CopyInformation(ph.t2w)
    write_dicom_series(
        [(None, other)],
        study / "other",
        series_description="t2_tse_tra",
        study_uid=scan_dicom_dir(study)[0].metadata["studyinstanceuid"],
        series_number=earlier_number,
    )
    rep = conf.run(tmp_path / "dcm", tmp_path / "img", tmp_path / "gl", SEQ_MAP, [key], limit=0)
    (r,) = rep["studies"]
    s = rep["summary"]
    assert r["series_candidates"]["t2w"] == 2 and s["n_with_repeated_series"] == 1
    assert r["ok"] and r["raw"]["t2w"]["same_grid"] and s["checks"]["no_failed_study"]
    assert s["n_failed_with_repeated_series"] == 0
    assert r["raw"]["adc"]["ok"] and r["raw"]["hbv"]["ok"]
    assert r["selection_agrees"] is conforms
    assert r["judged_on"] == ("selected_series" if conforms else "picai_series")
    if not conforms:
        sel = r["selected_series"]
        assert not sel["ok"] and sel["raw_t2w"]["why"] == "voxel values differ"
        assert not sel["preprocessed"]["ok"]
    assert s["selection"] == {
        "n_with_identified_picai_series": 1,
        "n_reader_selected_picai_series": 1 if conforms else 0,
        "n_judged_on_picai_series": 0 if conforms else 1,
    }
    # the diagnostic shows which repeat the MHA was made from, whatever the reader selected
    first, second = r["t2w_repeats"]
    assert first["selected"] and not second["selected"]
    assert first["matches_mha"] is conforms and second["matches_mha"] is not conforms
    assert {first["order"], second["order"]} == {0, 1}
    assert "ORIGINAL" in first["image_type"] and first["n_files"] == second["n_files"]
    rs = s["t2w_repeats"]
    assert rs["n_compared_with_t2w_repeats"] == 1
    assert rs["n_reader_selected_the_mha_series"] == (1 if conforms else 0)
    # the MHA's series is number 1; the other one is number 0 (earlier) or 9 (later)
    assert rs["mha_series_position"] == ({"last": 1} if conforms else {"first": 1})
    assert s["worst_tensor_abs_diff_failed"]["t2w"] is None
    assert "dcm" not in str(r["t2w_repeats"])  # no paths or identifiers


def _study_with_repeat(tmp_path: Path, repeat: sitk.Image, number: int) -> tuple[str, Path]:
    key = "999993_1999993"
    spec = PhantomSpec(
        key=key, seed=3, t2w_spacing_xyz=(0.5, 0.5, 3.0), gland_center_mm=(3.3, -2.1, 1.0)
    )
    ph = make_phantom(spec)
    write_picai_layout(ph, tmp_path / "img", tmp_path / "gl")
    study = write_dicom_study(ph, tmp_path / "dcm" / "P3" / "s")
    img = repeat if repeat.GetSize() != (1, 1, 1) else ph.t2w
    write_dicom_series(
        [(None, img)],
        study / "other",
        series_description="t2_tse_tra",
        study_uid=scan_dicom_dir(study)[0].metadata["studyinstanceuid"],
        series_number=number,
    )
    return key, study


def test_a_fault_in_the_repeat_diagnostic_does_not_change_the_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key, _ = _study_with_repeat(tmp_path, sitk.Image(1, 1, 1, sitk.sitkInt16), number=0)

    def boom(*_a: object, **_k: object) -> None:
        raise RuntimeError("bad series /secret/path/1.2.3.4.5.6")

    monkeypatch.setattr(conf, "compare_t2w_repeats", boom)
    rep = conf.run(tmp_path / "dcm", tmp_path / "img", tmp_path / "gl", SEQ_MAP, [key], limit=0)
    (r,) = rep["studies"]
    assert r["status"] == "compared" and r["ok"] and "t2w_repeats" not in r
    assert "secret" not in r["t2w_repeats_error"] and "RuntimeError" in r["t2w_repeats_error"]
    assert rep["summary"]["n_diagnostic_errors"] == 1 and rep["summary"]["checks"]["no_errors"]
    assert rep["summary"]["t2w_repeats"] == {
        "n_compared_with_t2w_repeats": 1,
        "n_without_diagnostic": 1,
        "n_reader_selected_the_mha_series": 0,
        "mha_series_position": {},
        "n_scored_unmatched": 0,
        "pick_rules": {
            "n_decidable": 0,
            "rules": {k: {"agree": 0, "n": 0} for k in conf.PICK_RULES},
        },
    }


def test_an_unreadable_repeat_keeps_the_other_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key, _ = _study_with_repeat(tmp_path, sitk.Image(1, 1, 1, sitk.sitkInt16), number=0)
    real = conf.read_volume
    calls = {"n": 0}

    def flaky(files: tuple[Path, ...], what: str = "series") -> sitk.Image:
        calls["n"] += 1
        if calls["n"] == 2:
            raise AttributeError("no ImageOrientationPatient in /a/b.dcm")
        return real(files, what)

    monkeypatch.setattr(conf, "read_volume", flaky)
    rep = conf.run(tmp_path / "dcm", tmp_path / "img", tmp_path / "gl", SEQ_MAP, [key], limit=0)
    (r,) = rep["studies"]
    first, second = r["t2w_repeats"]
    assert first["matches_mha"] and first["order"] == 1 and second["order"] == 0
    assert not second["matches_mha"] and second["why"].startswith("unreadable: AttributeError")
    assert "/a/b" not in second["why"]
    assert rep["summary"]["t2w_repeats"]["mha_series_position"] == {"last": 1}


def test_repeats_without_a_series_number_have_no_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key, _ = _study_with_repeat(tmp_path, sitk.Image(1, 1, 1, sitk.sitkInt16), number=0)
    monkeypatch.setattr(DicomSeries, "acquisition_order", property(lambda _self: (-1, "")))
    rep = conf.run(tmp_path / "dcm", tmp_path / "img", tmp_path / "gl", SEQ_MAP, [key], limit=0)
    (r,) = rep["studies"]
    assert [c["order"] for c in r["t2w_repeats"]] == [None, None]
    assert sum(c["matches_mha"] for c in r["t2w_repeats"]) == 2  # same pixels in both here
    assert rep["summary"]["t2w_repeats"]["mha_series_position"] == {"several": 1}
    one_hit = [
        {**r, "t2w_repeats": [r["t2w_repeats"][0], {**r["t2w_repeats"][1], "matches_mha": False}]}
    ]
    pos = conf.summarize(one_hit, limit=0, expect_gland=True)["t2w_repeats"]
    assert pos["mha_series_position"] == {"unknown_order": 1}


def test_unmatched_because_the_selected_repeat_is_on_another_grid(tmp_path: Path) -> None:
    """The later repeat sits on a shifted grid, so the reader's pick matches nothing. Without
    the ID map the study stays unmatched; with the map confirming the study, it is compared on
    PI-CAI's repeat (ADR-0012) and counted as a selection disagreement."""
    moved = make_phantom(
        PhantomSpec(key="x", seed=3, t2w_spacing_xyz=(0.5, 0.5, 3.0), t2w_rotation_z_deg=7.0)
    ).t2w
    key, study = _study_with_repeat(tmp_path, moved, number=9)
    args = (tmp_path / "dcm", tmp_path / "img", tmp_path / "gl", SEQ_MAP, [key])
    # without the ID map confirming the study, its voxels are not compared
    (r0,) = conf.run(*args, limit=0)["studies"]
    assert r0["status"] == "unmatched" and "t2w_repeats" not in r0
    assert r0["other_t2w_repeats_matching_a_dev_study"] == 1
    rep0 = conf.run(*args, limit=0)
    assert rep0["summary"]["n_unmatched_with_another_repeat_matching"] == 1
    rep = conf.run(*args, limit=0, id_map={conf.id_map_key(study): key})
    (r,) = rep["studies"]
    s = rep["summary"]
    assert r["status"] == "compared" and r["ok"] and r["judged_on"] == "picai_series"
    assert r["selection_agrees"] is False and not r["selected_series"]["ok"]
    assert r["picai_key"] == key and r["id_map_agrees"] is True
    assert s["selection"]["n_judged_on_picai_series"] == 1
    assert s["selection"]["n_reader_selected_picai_series"] == 0
    assert s["n_unmatched_with_another_repeat_matching"] == 0  # it was compared
    # the repeats were compared with that study's MHA, and the pick rules score the study
    sel, other = r["t2w_repeats"]
    assert sel["selected"] and not sel["matches_mha"] and other["matches_mha"]
    rules = s["t2w_repeats"]["pick_rules"]
    assert rules["n_decidable"] == 1
    assert rules["rules"]["first_acquired"] == {"agree": 1, "n": 1}
    assert rules["rules"]["picai_tiebreaks_then_last"] == {"agree": 0, "n": 1}


def test_reference_series_redoes_the_reader_checks(tmp_path: Path) -> None:
    """Swapping in PI-CAI's repeat copies the reader's meta (never shares it), names the
    reference's series token, and flags MIXED_STUDIES when the reference comes from another
    study than the other selected series."""
    ph = make_phantom(PhantomSpec(key="x", seed=6, t2w_spacing_xyz=(0.5, 0.5, 3.0)))
    study = write_dicom_study(ph, tmp_path / "dcm" / "P6" / "s")
    write_dicom_series(
        [(None, ph.t2w)],
        study / "other",
        series_description="t2_tse_tra",
        study_uid="1.2.826.0.1.3680043.8.498.99",  # another study
        series_number=0,  # acquired first, so ranked second
    )
    raw = conf.load_dicom_study(study, SEQ_MAP)
    before = {**raw.meta, "series_tokens": dict(raw.meta["series_tokens"])}
    ref = conf._with_reference_t2w(raw, study, SEQ_MAP, 1)
    assert "MIXED_STUDIES" not in raw.meta["io_issues"] and raw.meta == before
    assert "MIXED_STUDIES" in ref.meta["io_issues"]
    assert ref.meta["series_tokens"]["t2w"] != raw.meta["series_tokens"]["t2w"]
    assert ref.meta["series_tokens"]["adc"] == raw.meta["series_tokens"]["adc"]
    same = conf._with_reference_t2w(raw, study, SEQ_MAP, 0)
    assert same.meta["io_issues"] == raw.meta["io_issues"]
    # the reader's own pick mixed the studies: the flag goes once the reference is from one
    mixed = conf._with_reference_t2w(raw, study, SEQ_MAP, 1)
    back = conf._with_reference_t2w(mixed, study, SEQ_MAP, 0)
    assert "MIXED_STUDIES" not in back.meta["io_issues"]


def test_reference_rejudging_fault_keeps_the_reader_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other = sitk.Image(1, 1, 1, sitk.sitkInt16)
    key, _ = _study_with_repeat(tmp_path, other, number=9)  # the later repeat is identical

    def boom(*_a: object, **_k: object) -> None:
        raise RuntimeError("cannot re-read /x/y")

    monkeypatch.setattr(conf, "_judge_on_reference_series", boom)
    rep = conf.run(tmp_path / "dcm", tmp_path / "img", tmp_path / "gl", SEQ_MAP, [key], limit=0)
    (r,) = rep["studies"]
    assert r["status"] == "compared" and "RuntimeError" in r["t2w_reference_error"]
    assert "/x/y" not in r["t2w_reference_error"] and rep["summary"]["checks"]["no_errors"]


def _row(order: int, number: int, hit: bool, n: int = 20, area: float = 0.25) -> dict[str, object]:
    return {
        "order": order,
        "series_number": number,
        "matches_mha": hit,
        "n_files": n,
        "pixel_area_mm2": area,
        "selected": False,
    }


def test_pick_rules_are_scored_only_on_decidable_studies() -> None:
    rows = [
        [_row(0, 9, True), _row(1, 10, False)],  # first acquired; "10" < "9" as text
        [_row(0, 3, False), _row(1, 4, True, n=24)],  # more slices wins under picai rules
        [_row(0, 3, True), _row(1, 4, True)],  # both match: not decidable
        [{**_row(0, 3, True), "order": None}, _row(1, 4, False)],  # order unknown
    ]
    rows.append([_row(0, 5, True), _row(1, 5, False)])  # same SeriesNumber: text rule ties
    rows.append([_row(0, 3, False, area=0.2500004), _row(1, 4, True, area=0.2500001)])
    out = conf._rule_agreement(rows)
    assert out["n_decidable"] == 4
    assert out["rules"] == {
        "first_acquired": {"agree": 2, "n": 4},
        "last_acquired": {"agree": 2, "n": 4},
        "picai_tiebreaks_then_first": {"agree": 4, "n": 4},  # finer pixels decide the last
        "picai_tiebreaks_then_last": {"agree": 2, "n": 4},
        "picai_tiebreaks_then_series_number_as_text": {"agree": 2, "n": 3},
    }


def test_id_map_refuses_fold4_before_reading_voxels_and_confirms_matches(
    world: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fixture's DICOM studies get map entries: P0 -> its own dev key, P1 -> a fold-4 key
    (refused from headers; the voxel reader must not be called for it), P2 -> a wrong key."""
    dirs = {d.parent.name: d for d in conf.study_dirs(world["dicom"])}
    fold4 = sorted(locked_study_keys())[0]
    # the phantoms share one PatientID and StudyDate, so key the map by folder here
    # (id_map_key itself is tested below)
    monkeypatch.setattr(conf, "id_map_key", lambda d, *_: d.parent.name)
    id_map = {"P0": KEYS[0], "P1": fold4, "P2": KEYS[5], "P4": KEYS[4]}  # 4 of 7: coverage ok
    real = conf.load_dicom_study

    def guarded(root: Path, *a: object, **k: object) -> object:
        assert root != dirs["P1"], "voxels read for a fold-4 study"
        return real(root, *a, **k)  # type: ignore[arg-type]

    monkeypatch.setattr(conf, "load_dicom_study", guarded)
    rep = conf.run(
        world["dicom"], world["img"], world["gland"], SEQ_MAP, KEYS, limit=0, id_map=id_map
    )
    dirs_sorted = conf.study_dirs(world["dicom"])
    by = {d.parent.name: r for d, r in zip(dirs_sorted, rep["studies"], strict=True)}
    assert by["P1"] == {
        "dicom_token": by["P1"]["dicom_token"],
        "status": "unmatched",
        "refused_fold4": True,
        "in_id_map": True,
    }
    assert by["P0"]["id_map_agrees"] is True and by["P0"]["ok"]
    assert by["P2"]["id_map_agrees"] is False and not by["P2"]["ok"]  # conflict fails it
    assert s_ok_reason(rep)
    assert by["P3"]["id_map_agrees"] is None  # not in the map
    s = rep["summary"]
    assert s["n_refused_fold4_by_id_map"] == 1 and s["n_id_map_disagrees"] == 1
    assert fold4 not in str(rep)


def s_ok_reason(rep: dict[str, object]) -> bool:
    reasons = rep["summary"]["failure_reasons"]  # type: ignore[index]
    return "ID map names another study than the grid match" in reasons  # type: ignore[operator]


def test_unresolved_map_key_fails_closed(
    world: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(conf, "id_map_key", lambda *_: None)
    monkeypatch.setattr(conf, "check_id_map_coverage", lambda *_a, **_k: None)

    def never(*_a: object, **_k: object) -> None:
        raise AssertionError("voxels read for a study whose map key is unknown")

    monkeypatch.setattr(conf, "load_dicom_study", never)
    rep = conf.run(world["dicom"], world["img"], world["gland"], SEQ_MAP, KEYS, limit=0, id_map={})
    assert all(r["status"] == "unmatched" and r["id_map_unresolved"] for r in rep["studies"])
    assert rep["summary"]["n_refused_id_map_unresolved"] == len(rep["studies"])


def test_id_map_coverage_guard() -> None:
    dirs = [Path(f"/nope/P{i}/s") for i in range(3)]  # small runs are guarded too
    with pytest.raises(RuntimeError, match="0 of 3"):
        conf.check_id_map_coverage(dirs, SEQ_MAP, {"x": KEYS[0]}, KEYS)
    with pytest.raises(RuntimeError, match="not PI-CAI keys"):
        conf.check_id_map_coverage(dirs, SEQ_MAP, {"x": "nonsense"}, KEYS)


def test_id_map_file_is_pinned(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="picai_labels"):
        conf.load_id_map(tmp_path / "missing.json")
    f = tmp_path / "m.json"
    f.write_text('{"ProstateX-0000_07-07-2011": "10000_1000000"}')
    with pytest.raises(ValueError, match="pinned"):
        conf.load_id_map(f)
    assert conf.load_id_map(f, sha256=None) == {"ProstateX-0000_07-07-2011": "10000_1000000"}


def test_id_map_key_from_headers(world: dict[str, Path]) -> None:
    d = conf.study_dirs(world["dicom"])[0]
    assert conf.id_map_key(d) == "SYNTHETIC_01-01-2000"  # PatientID_MM-DD-YYYY of StudyDate
    assert conf.id_map_key(d, SEQ_MAP) == "SYNTHETIC_01-01-2000"


def test_id_map_key_ignores_unmapped_series(world: dict[str, Path], tmp_path: Path) -> None:
    """An extra series that the sequence map doesn't use, with no StudyDate, is ignored."""
    import shutil

    import pydicom

    src = conf.study_dirs(world["dicom"])[0]
    d = tmp_path / "P" / "s"
    shutil.copytree(src, d)
    extra = d / "localizer"
    extra.mkdir()
    one = next((d / "s1").iterdir())
    ds = pydicom.dcmread(one)
    ds.SeriesInstanceUID = ds.SeriesInstanceUID + ".9"
    ds.SeriesDescription = "localizer"
    ds.StudyDate = ""
    ds.save_as(extra / "x.dcm")
    assert conf.id_map_key(d) is None
    assert conf.id_map_key(d, SEQ_MAP) == "SYNTHETIC_01-01-2000"


@pytest.mark.parametrize("named", [True, False])
def test_named_input_defect_is_reported_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, named: bool
) -> None:
    """A DICOM ADC series missing one slice is rejected by the reader (NON_UNIFORM_SLICES).
    Named in KNOWN_INPUT_DEFECTS with that exact signature, the study is reported as an input
    defect outside the pass count; unnamed, the same study is an ordinary failure."""
    key = "999994_1999994"
    spec = PhantomSpec(
        key=key, seed=4, t2w_spacing_xyz=(0.5, 0.5, 3.0), gland_center_mm=(3.3, -2.1, 1.0)
    )
    ph = make_phantom(spec)
    write_picai_layout(ph, tmp_path / "img", tmp_path / "gl")
    study = write_dicom_study(ph, tmp_path / "dcm" / "P4" / "s")
    adc = sorted((study / "s2").iterdir())
    adc[len(adc) // 2].unlink()  # a gap in the middle of the ADC stack
    if named:
        monkeypatch.setitem(conf.KNOWN_INPUT_DEFECTS, key, ("adc", "NON_UNIFORM_SLICES", "gap"))
    rep = conf.run(tmp_path / "dcm", tmp_path / "img", tmp_path / "gl", SEQ_MAP, [key], limit=0)
    (r,) = rep["studies"]
    s = rep["summary"]
    assert "NON_UNIFORM_SLICES" in r["io_issues"]
    if named:
        assert r["status"] == "input_defect" and s["n_input_defect"] == 1
        assert s["input_defects"] == ["gap"] and s["n_failed"] == 0
    else:
        assert r["status"] == "compared" and s["n_failed"] == 1 and not s["passed"]


def test_named_input_defect_with_another_failure_still_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    res = {
        "io_issues": ["NON_UNIFORM_SLICES"],
        "raw": {
            "t2w": {"ok": False, "why": "voxel values differ"},
            "adc": {"ok": False, "why": "missing in dicom"},
            "hbv": {"ok": True},
        },
    }
    assert not conf._is_known_defect(res, ("adc", "NON_UNIFORM_SLICES", "gap"))
    res["raw"]["t2w"] = {"ok": True}
    assert conf._is_known_defect(res, ("adc", "NON_UNIFORM_SLICES", "gap"))
    res["io_issues"] = ["DUPLICATE_SLICES"]
    assert not conf._is_known_defect(res, ("adc", "NON_UNIFORM_SLICES", "gap"))
    res["io_issues"] = ["NON_UNIFORM_SLICES"]
    res["id_map_agrees"] = False  # an ID-map conflict is never hidden as a defect
    assert not conf._is_known_defect(res, ("adc", "NON_UNIFORM_SLICES", "gap"))
    res["id_map_agrees"] = True
    res["preprocessed"] = {"mha_qc_errors": [], "dicom_qc_errors": ["MISSING_ADC", "NOT_AXIAL"]}
    assert not conf._is_known_defect(res, ("adc", "NON_UNIFORM_SLICES", "gap"))
    res["preprocessed"]["dicom_qc_errors"] = ["NON_UNIFORM_SLICES", "MISSING_ADC"]
    assert conf._is_known_defect(res, ("adc", "NON_UNIFORM_SLICES", "gap"))


def test_dicom_time_differences() -> None:
    assert conf._seconds("101502.5") == pytest.approx(36902.5)
    assert conf._seconds("1015") == 36900 and conf._seconds("") is None


def test_one_voxel_crop_shift_from_grid_rounding_is_reported_as_explained(tmp_path: Path) -> None:
    """0.6 -> 0.5 mm resampling has exact nearest-neighbour ties for the mask; the ~1e-7 mm
    difference between DICOM and MHA geometry then moves the crop by one voxel. That is
    reported as explained (never as conforming), and only because the tensors agree on the
    MHA grid."""
    key = "999991_1999991"
    ph = make_phantom(PhantomSpec(key=key, seed=1, t2w_rotation_z_deg=3.0))
    write_picai_layout(ph, tmp_path / "img", tmp_path / "gl")
    write_dicom_study(ph, tmp_path / "dcm" / "P1" / "s", shuffle=True)
    rep = conf.run(tmp_path / "dcm", tmp_path / "img", tmp_path / "gl", SEQ_MAP, [key], limit=0)
    row = rep["studies"][0]
    assert all(c["ok"] for c in row["raw"].values())  # the readers agree
    pre = row["preprocessed"]
    assert not row["ok"] and row["explained"], pre
    assert max(abs(v) for v in pre["crop_shift_voxels_xyz"]) == 1
    assert max(pre["max_abs_diff_on_mha_grid"].values()) <= conf.TENSOR_ATOL
    s = rep["summary"]
    assert (s["n_conform"], s["n_explained_crop_shift"], s["n_failed"]) == (0, 1, 0)


def test_fold4_keys_are_refused_even_when_unlocked(
    world: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    locked = sorted(locked_study_keys())[0]
    monkeypatch.setattr("prostatedx.utils.test_lock.is_unlocked", lambda: True)
    with pytest.raises(TestSetLockedError, match="development folds"):
        conf.geometry_index(world["img"], [*KEYS, locked])
    with pytest.raises(TestSetLockedError):
        conf.run(world["dicom"], world["img"], None, SEQ_MAP, [locked])


def test_the_cli_candidates_are_the_development_folds_only() -> None:
    from prostatedx.data.splits import dev_study_keys

    assert not set(dev_study_keys()) & locked_study_keys()
    assert conf.refuse_locked(dev_study_keys())


def test_a_voxel_difference_fails_the_study(world: dict[str, Path], tmp_path: Path) -> None:
    key = KEYS[1]
    src = world["img"] / key.split("_")[0]
    dst = tmp_path / "img" / key.split("_")[0]
    dst.mkdir(parents=True)
    for p in src.iterdir():
        img = sitk.ReadImage(str(p))
        if p.name.endswith("_adc.mha"):
            img = sitk.Cast(img, sitk.sitkFloat32) * 1.05  # e.g. a different ADC rescale
        sitk.WriteImage(img, str(dst / p.name))
    rep = conf.run(world["dicom"], tmp_path / "img", world["gland"], SEQ_MAP, [key], limit=0)
    row = next(r for r in rep["studies"] if r["status"] == "compared")
    assert row["raw"]["t2w"]["ok"] and not row["raw"]["adc"]["ok"]
    assert row["raw"]["adc"]["dicom_over_mha_slope"] == pytest.approx(1 / 1.05, abs=1e-3)
    assert not row["ok"]
    s = rep["summary"]
    assert not s["passed"] and s["failure_reasons"]["raw adc: voxel values differ"] == 1


def test_too_few_compared_studies_is_not_a_pass(world: dict[str, Path]) -> None:
    rep = conf.run(world["dicom"], world["img"], world["gland"], SEQ_MAP, KEYS[:2], limit=0)
    s = rep["summary"]
    assert s["n_compared"] == 2 and s["n_conform"] == 2 and not s["passed"]
    # 5 of 7 readable studies found no match: far above the expected fold-4 share, which is
    # also what a reader with wrong geometry would look like
    assert s["checks"] == {
        "no_errors": True,
        "unreadable_share_ok": True,
        "unmatched_share_ok": False,
        "no_failed_study": True,
        "enough_compared": False,
        "gland_crop_used": True,
    }


def test_a_shifted_grid_is_not_a_match(world: dict[str, Path]) -> None:
    index = conf.geometry_index(world["img"], KEYS)
    t2w = sitk.ReadImage(str(conf.study_paths(world["img"], KEYS[0])["t2w"]))
    assert conf.find_matches(t2w, index) == [KEYS[0]]
    t2w.SetOrigin([v + 0.2 for v in t2w.GetOrigin()])
    assert conf.find_matches(t2w, index) == []


def test_an_unreadable_study_is_recorded_not_raised(world: dict[str, Path], tmp_path: Path) -> None:
    empty = tmp_path / "dicom" / "P0" / "study"
    empty.mkdir(parents=True)
    (empty / "junk.dcm").write_bytes(b"not dicom")
    rep = conf.run(tmp_path / "dicom", world["img"], None, SEQ_MAP, KEYS, limit=0)
    s = rep["summary"]
    assert s["status_counts"] == {"no_t2w": 1} and not s["passed"]
    assert not s["checks"]["unreadable_share_ok"]


def test_rejected_on_both_paths_is_agreement_but_not_evidence(tmp_path: Path) -> None:
    key = "999992_1999992"
    spec = PhantomSpec(key=key, seed=2, dwi_fov_scale=0.4, dwi_center_offset_mm=(40.0, 0.0, 0.0))
    ph = make_phantom(spec)
    write_picai_layout(ph, tmp_path / "img", tmp_path / "gl")
    write_dicom_study(ph, tmp_path / "dcm" / "P2" / "s")
    rep = conf.run(tmp_path / "dcm", tmp_path / "img", tmp_path / "gl", SEQ_MAP, [key], limit=0)
    row, s = rep["studies"][0], rep["summary"]
    assert row["ok"] and row["preprocessed"]["both_rejected"]
    assert row["preprocessed"]["dicom_qc_errors"] == row["preprocessed"]["mha_qc_errors"] != []
    assert (s["n_conform"], s["n_both_rejected_by_qc"]) == (0, 1)
    assert not s["checks"]["enough_compared"] and s["worst_tensor_abs_diff"]["t2w"] is None


def test_summary_bounds_come_from_same_crop_studies_and_record_the_limit() -> None:
    def row(ok: bool, explained: bool, diff: float, grid_diff: float | None = None) -> dict:
        pre = {"ok": ok, "max_abs_diff": dict.fromkeys(("t2w", "adc", "hbv"), diff)}
        if grid_diff is not None:
            pre["max_abs_diff_on_mha_grid"] = dict.fromkeys(("t2w", "adc", "hbv"), grid_diff)
        raw = {q: {"ok": True, "rel_diff": 0.0} for q in ("t2w", "adc", "hbv")}
        return {
            "status": "compared",
            "ok": ok,
            "explained": explained,
            "raw": raw,
            "preprocessed": pre,
        }

    rows = [row(True, False, 1e-5) for _ in range(5)] + [row(False, True, 2.5, 3e-5)]
    s = conf.summarize(rows, limit=40)
    assert s["passed"] and s["limit"] == 40
    assert s["worst_tensor_abs_diff"]["adc"] == 1e-5  # not the 2.5 across two crop positions
    assert s["worst_tensor_abs_diff_on_mha_grid_explained"]["adc"] == 3e-5
    assert (s["n_conform"], s["n_explained_crop_shift"]) == (5, 1)
    assert not conf.summarize([*rows, {"status": "error"}])["passed"]


def test_a_small_origin_error_matches_but_does_not_conform(
    world: dict[str, Path], tmp_path: Path
) -> None:
    """0.03 mm off: close enough to be matched, so it is compared and fails (not 'no match'),
    and it cannot be 'explained' either."""
    key = KEYS[2]
    dst = tmp_path / "img" / key.split("_")[0]
    dst.mkdir(parents=True)
    for p in (world["img"] / key.split("_")[0]).iterdir():
        img = sitk.ReadImage(str(p))
        img.SetOrigin([v + 0.03 for v in img.GetOrigin()])
        sitk.WriteImage(img, str(dst / p.name))
    rep = conf.run(world["dicom"], tmp_path / "img", world["gland"], SEQ_MAP, [key], limit=0)
    row = next(r for r in rep["studies"] if r["status"] == "compared")
    assert not row["ok"] and not row["explained"]
    assert row["raw"]["t2w"]["grid_delta"]["origin_mm"] == pytest.approx(0.03, abs=1e-4)
    assert rep["summary"]["worst_grid_delta"]["origin_mm"] == pytest.approx(0.03, abs=1e-4)
    assert (
        "raw t2w: grid differs beyond the conformance tolerance"
        in (rep["summary"]["failure_reasons"])
    )


def test_missing_gland_masks_fail_the_run(world: dict[str, Path], tmp_path: Path) -> None:
    rep = conf.run(world["dicom"], world["img"], tmp_path / "nowhere", SEQ_MAP, KEYS, limit=0)
    s = rep["summary"]
    assert s["crop_counts"] == {"center": 6} and not s["checks"]["gland_crop_used"]
    assert not s["passed"]


def test_error_messages_carry_no_paths_or_uids() -> None:
    msg = conf._scrub(
        "RuntimeError: Unable to read /data/prostatex/dicom/ProstateX-0012/"
        "1.3.6.1.4.1.14519.5.2.1.7311/x.dcm (series 1.3.6.1.4.1.14519.5.2.1.99)"
    )
    assert "ProstateX" not in msg and "14519" not in msg and "<path>" in msg and "<uid>" in msg
