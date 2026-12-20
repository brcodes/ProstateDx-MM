"""DICOM reading via site sequence maps (prostatedx.io.dicom, .sequence_map)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
from picai_prep.dcm2mha import Series as PicaiSeries

from prostatedx.io.dicom import load_dicom_study, read_volume, scan_dicom_dir
from prostatedx.io.sequence_map import (
    SequenceMapError,
    load_sequence_map,
    metadata_matches,
    rank_series,
    select_series,
    sequence_map_from_dict,
    values_matcher,
)
from prostatedx.io.synthetic import PhantomSpec, make_phantom, write_dicom_series, write_dicom_study

REPO = Path(__file__).resolve().parents[2]
PROSTATEX = load_sequence_map(REPO / "configs" / "sequence_maps" / "prostatex.yaml")


def _no_hbv_map() -> object:
    doc = {
        "site": "t",
        "values_match_func": PROSTATEX.values_match_func,
        "verified": True,
        "mappings": {k: dict(v) for k, v in PROSTATEX.mappings.items() if k != "hbv"},
    }
    return sequence_map_from_dict(
        {
            **doc,
            "mappings": {
                k: {kk: list(vv) for kk, vv in v.items()} for k, v in doc["mappings"].items()
            },
        }
    )  # type: ignore[union-attr]


@pytest.fixture(scope="module")
def phantom():  # type: ignore[no-untyped-def]
    return make_phantom(PhantomSpec(seed=3, gland_center_mm=(10.0, -5.0, 3.0)))


def test_roundtrip_matches_source_images_and_geometry(phantom, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    write_dicom_study(phantom, tmp_path)
    raw = load_dicom_study(tmp_path, PROSTATEX)
    assert raw.meta["hbv_source"] == "acquired" and raw.meta["io_issues"] == []
    for seq in ("t2w", "adc", "hbv"):
        got, exp = getattr(raw, seq), getattr(phantom, seq)
        np.testing.assert_array_equal(sitk.GetArrayFromImage(got), sitk.GetArrayFromImage(exp))
        np.testing.assert_allclose(got.GetOrigin(), exp.GetOrigin(), atol=1e-4)
        np.testing.assert_allclose(got.GetSpacing(), exp.GetSpacing(), atol=1e-5)
        np.testing.assert_allclose(got.GetDirection(), exp.GetDirection(), atol=1e-6)


def test_misordered_slices_read_identically(phantom, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    a = load_dicom_study(write_dicom_study(phantom, tmp_path / "a"), PROSTATEX)
    b = load_dicom_study(write_dicom_study(phantom, tmp_path / "b", shuffle=True), PROSTATEX)
    for seq in ("t2w", "adc", "hbv"):
        np.testing.assert_array_equal(
            sitk.GetArrayFromImage(getattr(a, seq)), sitk.GetArrayFromImage(getattr(b, seq))
        )


@pytest.mark.parametrize("tag", ["standard", "siemens", "ge", "philips"])
def test_multi_b_dwi_split_and_hbv_computed_for_each_vendor_tag(
    phantom, tmp_path: Path, tag: str
) -> None:  # type: ignore[no-untyped-def]
    write_dicom_study(phantom, tmp_path, b_value_tag=tag, shuffle=True)  # type: ignore[arg-type]
    dwi = [s for s in scan_dicom_dir(tmp_path) if len(s.distinct_b_values) > 1]
    assert len(dwi) == 1 and dwi[0].distinct_b_values == (50.0, 400.0, 800.0)
    raw = load_dicom_study(tmp_path, _no_hbv_map())  # type: ignore[arg-type]
    assert raw.meta["hbv_source"] == "computed"
    assert raw.meta["hbv_fit_b_values"] == [50.0, 400.0, 800.0]
    got = sitk.GetArrayFromImage(raw.hbv)
    exp = sitk.GetArrayFromImage(phantom.hbv)
    m = exp > 50
    assert np.median(np.abs(got[m] - exp[m]) / exp[m]) < 0.06  # noise only


def test_missing_hbv_and_dwi_is_reported(tmp_path: Path) -> None:
    ph = make_phantom(PhantomSpec(hbv_present=False, dwi_b_values=()))
    write_dicom_study(ph, tmp_path)
    raw = load_dicom_study(tmp_path, PROSTATEX)
    assert raw.hbv is None and raw.t2w is not None


def test_missing_slice_is_detected(phantom, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    write_dicom_study(phantom, tmp_path, include_dwi=False)
    t2_files = sorted((tmp_path / "s1").glob("*.dcm"))
    t2_files[10].unlink()
    raw = load_dicom_study(tmp_path, PROSTATEX)
    assert raw.t2w is None and "NON_UNIFORM_SLICES" in raw.meta["io_issues"]


def test_images_carry_no_dicom_metadata_and_logs_no_uids(phantom, tmp_path: Path, capfd) -> None:  # type: ignore[no-untyped-def]
    write_dicom_study(phantom, tmp_path)
    raw = load_dicom_study(tmp_path, PROSTATEX)
    for seq in ("t2w", "adc", "hbv"):
        assert getattr(raw, seq).GetMetaDataKeys() == ()
    uids = {s.metadata["seriesinstanceuid"] for s in scan_dicom_dir(tmp_path)}
    uids.add(scan_dicom_dir(tmp_path)[0].metadata["studyinstanceuid"])
    err = capfd.readouterr().err
    assert all(u not in err for u in uids) and "Synthetic" not in err
    assert all(u not in str(raw.meta) and u not in raw.key for u in uids)


def test_tiebreak_prefers_more_slices_then_finer_pixels(phantom, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    small = sitk.RegionOfInterest(phantom.t2w, [192, 192, 12], [0, 0, 6])
    common = {"study_uid": "1.2.3", "series_description": "t2_tse_tra"}
    write_dicom_series([(None, small)], tmp_path / "a", series_number=1, **common)  # type: ignore[arg-type]
    write_dicom_series([(None, phantom.t2w)], tmp_path / "b", series_number=2, **common)  # type: ignore[arg-type]
    chosen = select_series(scan_dicom_dir(tmp_path), PROSTATEX)
    assert chosen["t2w"].n_files == 24


@pytest.mark.parametrize("repeat_dir", ["a", "z"])  # the folder name must not decide
def test_tiebreak_prefers_the_repeat_acquired_last(
    phantom, tmp_path: Path, repeat_dir: str
) -> None:  # type: ignore[no-untyped-def]
    """Two T2W series on one grid (a repeated acquisition): the later SeriesNumber is read."""
    write_dicom_study(phantom, tmp_path)  # its T2W is series 1 in s1/
    repeat = sitk.Cast(phantom.t2w, sitk.sitkFloat32) * 0.5
    write_dicom_series(
        [(None, repeat)],
        tmp_path / repeat_dir,
        study_uid=scan_dicom_dir(tmp_path)[0].metadata["studyinstanceuid"],
        series_description="t2_tse_tra",
        series_number=9,
    )
    ranked = [
        s.acquisition_order[0] for s in rank_series(scan_dicom_dir(tmp_path), PROSTATEX)["t2w"]
    ]
    assert ranked == [9, 1]
    raw = load_dicom_study(tmp_path, PROSTATEX)
    assert raw.meta["series_candidates"]["t2w"] == 2
    assert raw.meta["series_candidates"]["adc"] == 1
    got = sitk.GetArrayFromImage(raw.t2w).astype(float)
    want = np.round(sitk.GetArrayFromImage(repeat).astype(float))
    assert np.abs(got - want).max() <= 1.0


@pytest.mark.parametrize(
    "variant", ["lower_strip_equals", "lower_strip_contains", "lower_strip_regex", "contains"]
)
@pytest.mark.parametrize(
    ("value", "needle"),
    [
        ("T2_TSE_TRA ", "t2_tse_tra"),
        ("ep2d_diff_tra_ADC", "_adc$"),
        ("ep2d_diff_tra_ADC", "adc"),
        ("x", "y"),
    ],
)
def test_matching_agrees_with_picai_prep(
    tmp_path: Path, variant: str, value: str, needle: str
) -> None:
    mapping = {"t2w": {"seriesdescription": [needle]}}
    s = PicaiSeries(tmp_path, "p", "s", metadata={"seriesdescription": value})
    try:
        s.apply_mappings(mapping, values_match_func=variant)
        theirs = "t2w" in s.mappings
    except Exception:  # picai_prep raises NoMappingsApplyError when nothing matches
        theirs = False
    assert metadata_matches({"seriesdescription": value}, mapping["t2w"], variant) is theirs
    assert callable(values_matcher(variant))


@pytest.mark.parametrize(
    "doc",
    [
        {"mappings": {}},
        {"mappings": {"t2w": {"seriesdescription": ["a"]}}},  # no adc
        {"mappings": {"t2w": {"x": ["a"]}, "adc": {"x": ["b"]}}},  # no hbv/dwi
        {"mappings": {"t2w": {"x": ["a"]}, "adc": {"x": ["b"]}, "hbv": {"x": "c"}}},  # not a list
        {"mappings": {"t2w": {"x": ["a"]}, "adc": {"x": ["b"]}, "flair": {"x": ["c"]}}},
        {
            "values_match_func": "fuzzy",
            "mappings": {"t2w": {"x": ["a"]}, "adc": {"x": ["b"]}, "dwi": {"x": ["c"]}},
        },
        {
            "values_match_func": "regex",
            "mappings": {"t2w": {"x": ["("]}, "adc": {"x": ["b"]}, "dwi": {"x": ["c"]}},
        },
    ],
)
def test_invalid_sequence_maps_are_rejected(doc: dict[str, object]) -> None:
    with pytest.raises(SequenceMapError):
        sequence_map_from_dict(doc)


def test_prostatex_map_is_verified() -> None:
    """Set after the real conformance run passed (GATE 2, ADR-0012)."""
    assert PROSTATEX.site == "prostatex" and PROSTATEX.verified is True


def test_read_volume_rejects_duplicate_positions(phantom, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    files = write_dicom_series(
        [(None, phantom.t2w)], tmp_path, series_description="t2", study_uid="1.2", series_number=1
    )
    from prostatedx.io.dicom import DicomReadError

    with pytest.raises(DicomReadError, match="DUPLICATE"):
        read_volume((files[0], files[0], files[1]))
