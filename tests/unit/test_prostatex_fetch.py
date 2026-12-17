"""ProstateX IDC fetch: selection, pinning and hashing with a fake IDC client (no network)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from prostatedx.data import prostatex as px
from prostatedx.io.synthetic import make_phantom, write_dicom_series

SERIES = [
    # PatientID, study, series, description, n files
    ("ProstateX-0002", "st2", "se2a", "t2_tse_tra", 3),
    ("ProstateX-0002", "st2", "se2b", "ep2d_diff_tra_DYNDIST_ADC", 2),
    ("ProstateX-0000", "st0", "se0a", "t2_tse_tra", 3),
    ("ProstateX-0000", "st0", "se0b", "ep2d_diff_tra_DYNDISTCALC_BVAL", 2),
    ("ProstateX-0000", "st0", "se0c", "ep2d_diff_tra_DYNDIST", 2),
    ("ProstateX-0000", "st0", "se0d", "tfl_dyn_fast_tra_1.5x1.5_t3.5sec", 2),  # DCE: not fetched
    ("ProstateX-0000", "st0", "se0e", "ep2d_diff_tra_DYNDIST_ADC", 2),
    ("ProstateX-0001", "st1", "se1a", "t2_tse_tra", 3),
]


def _index() -> pd.DataFrame:
    rows = [
        {
            "collection_id": "prostatex",
            "Modality": "MR",
            "PatientID": p,
            "StudyInstanceUID": st,
            "SeriesInstanceUID": se,
            "crdc_series_uuid": f"uuid-{se}",
            "SeriesDescription": d,
            "instanceCount": n,
            "series_size_MB": 0.1 * n,
            "license_short_name": "CC BY 3.0",
            "source_DOI": "10.7937/k9tcia.2017.murs5cl",
        }
        for p, st, se, d, n in SERIES
    ]
    rows.append({**rows[0], "collection_id": "other", "PatientID": "X-1", "SeriesInstanceUID": "o"})
    return pd.DataFrame(rows)


class FakeClient:
    """Mimics the parts of idc_index.IDCClient that px.fetch uses."""

    def __init__(self, drop_file: bool = False) -> None:
        self.index = _index()
        self.downloads: list[list[str]] = []
        self.drop_file = drop_file

    def get_idc_version(self) -> str:
        return "v26"

    def download_from_selection(  # same keyword names as idc-index
        self,
        downloadDir: str,  # noqa: N803
        seriesInstanceUID: list[str],  # noqa: N803
        **kw: Any,
    ) -> None:
        assert kw["dirTemplate"] == px.DIR_TEMPLATE
        self.downloads.append(seriesInstanceUID)
        img = make_phantom().t2w[:8, :8, :3]
        for se in seriesInstanceUID:
            r = self.index[self.index.SeriesInstanceUID == se].iloc[0]
            d = Path(downloadDir) / r.PatientID / r.StudyInstanceUID / se
            vol = img[:, :, : int(r.instanceCount)]
            files = write_dicom_series(
                [(None, vol)],
                d,
                series_description=r.SeriesDescription,
                study_uid="1.2.3",
                series_number=1,
            )
            if self.drop_file:
                files[0].unlink()


def test_select_is_deterministic_and_filters_by_sequence_map() -> None:
    sm = px.load_sequence_map(px.SEQUENCE_MAP)
    sel = px.select(_index(), sm, limit=2)
    assert list(sel.PatientID.unique()) == ["ProstateX-0000", "ProstateX-0001"]
    assert "tfl_dyn_fast_tra_1.5x1.5_t3.5sec" not in set(sel.SeriesDescription)
    maps = dict(zip(sel.SeriesDescription, sel.mappings, strict=False))
    assert (
        maps["ep2d_diff_tra_DYNDIST"] == "dwi" and maps["ep2d_diff_tra_DYNDISTCALC_BVAL"] == "hbv"
    )
    assert len(px.select(_index(), sm, limit=None)) == 7
    assert set(px.select(_index(), sm, patients=["ProstateX-0002"]).SeriesInstanceUID) == {
        "se2a",
        "se2b",
    }
    with pytest.raises(ValueError, match="not in IDC"):
        px.select(_index(), sm, patients=["ProstateX-9999"])


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        ("t2_tse_tra", ["t2w"]),
        ("t2_tse_sag", []),
        ("ep2d_diff_tra_DYNDIST_ADC", ["adc"]),
        ("diff tra b 50 500 800 WIP511b alle spoelen_ADC", ["adc"]),
        ("diff tra b 50 500 800 WIP511b alle spoelenCALC_BVAL", ["hbv"]),
        ("ep2d_diff_tra_DYNDIST_MIX", ["dwi"]),
        ("diffusie-3Scan-4bval_fs", ["dwi"]),
        ("ep2d-advdiff-MDDW-12dir_spair_511b_FA", []),
        ("t2_tse_tra_exacte_copy_diffusie", []),
        ("tfl_dyn_fast_tra_1.5x1.5_t3.5sec", []),
    ],
)
def test_prostatex_map_on_real_series_descriptions(description: str, expected: list[str]) -> None:
    """Descriptions taken from the IDC v26 ProstateX index (17 Dec 2026)."""
    assert px.mappings_for(description, px.load_sequence_map(px.SEQUENCE_MAP)) == expected


def test_series_digest_is_order_independent_and_content_sensitive() -> None:
    a = px.series_digest({"b.dcm": "2", "a.dcm": "1"})
    assert a == px.series_digest({"a.dcm": "1", "b.dcm": "2"})
    assert a != px.series_digest({"a.dcm": "1", "b.dcm": "3"})


def test_fetch_pins_then_verifies_and_writes_local_md5s(tmp_path: Path) -> None:
    pin = tmp_path / "pin.json"
    client = FakeClient()
    s1 = px.fetch(tmp_path / "px", patients=["ProstateX-0000"], pin_path=pin, client=client)
    assert s1["pinned"] == 4 and s1["ok"] == 0 and s1["licenses"] == ["CC BY 3.0"]
    doc = json.loads(pin.read_text())
    assert set(doc["series"]) == {"uuid-se0a", "uuid-se0b", "uuid-se0c", "uuid-se0e"}
    assert doc["series"]["uuid-se0b"]["mappings"] == ["hbv"]
    local = json.loads((tmp_path / "px" / "files_md5.json").read_text())
    assert len(local["uuid-se0a"]) == 3
    s2 = px.fetch(tmp_path / "px", patients=["ProstateX-0000"], pin_path=pin, client=client)
    assert s2["ok"] == 4 and s2["pinned"] == 0


def test_fetch_rejects_changed_series(tmp_path: Path) -> None:
    pin = tmp_path / "pin.json"
    px.fetch(tmp_path / "px", patients=["ProstateX-0001"], pin_path=pin, client=FakeClient())
    doc = json.loads(pin.read_text())
    doc["series"]["uuid-se1a"]["digest_sha256"] = "0" * 64
    pin.write_text(json.dumps(doc))
    with pytest.raises(px.IntegrityError, match="digest_sha256"):
        px.fetch(tmp_path / "px", patients=["ProstateX-0001"], pin_path=pin, client=FakeClient())


def test_fetch_rejects_incomplete_series(tmp_path: Path) -> None:
    with pytest.raises(px.IntegrityError, match="IDC index says"):
        px.fetch(
            tmp_path / "px",
            patients=["ProstateX-0001"],
            pin_path=tmp_path / "p.json",
            client=FakeClient(drop_file=True),
        )


def test_dry_run_downloads_nothing(tmp_path: Path) -> None:
    client = FakeClient()
    s = px.fetch(
        tmp_path / "px", limit=None, dry_run=True, pin_path=tmp_path / "p.json", client=client
    )
    assert s["n_patients"] == 3 and s["n_series"] == 7 and client.downloads == []
    assert not (tmp_path / "p.json").exists()


def test_fetch_rejects_a_revised_idc_version_of_a_pinned_series(tmp_path: Path) -> None:
    pin = tmp_path / "pin.json"
    px.fetch(tmp_path / "px", patients=["ProstateX-0001"], pin_path=pin, client=FakeClient())
    revised = FakeClient()
    revised.index.loc[revised.index.SeriesInstanceUID == "se1a", "crdc_series_uuid"] = "uuid-v2"
    with pytest.raises(px.IntegrityError, match="already pinned under IDC uuid uuid-se1a"):
        px.fetch(tmp_path / "px", patients=["ProstateX-0001"], pin_path=pin, client=revised)
