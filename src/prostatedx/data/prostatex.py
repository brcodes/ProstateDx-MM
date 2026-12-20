"""ProstateX DICOM from Imaging Data Commons (IDC): conformance tests and demo only.

ProstateX overlaps PI-CAI (328 cases), so it is **never** training data or an external test
(CLAUDE.md). We fetch only the series a study needs for the DICOM path (those matched by
``configs/sequence_maps/prostatex.yaml``: T2W, ADC, HBV, raw DWI), not the whole collection
(~16.5 GB, mostly DCE).

Verified against idc-index 0.14.0 / idc-index-data 26.0.0 (IDC v26) source, 17 Dec 2026: the
series index is a local parquet table queried with DuckDB (``IDCClient.sql_query``, table
``index``); ``download_from_selection(seriesInstanceUID=..., dirTemplate=...)`` copies each
series from IDC's public S3 bucket with the bundled ``s5cmd`` (no credentials).

Reproducibility and integrity:

* Selection is deterministic: patients sorted by PatientID, the first ``--limit`` (or
  ``--patients``), every MR series of their studies whose SeriesDescription matches a mapping.
* ``crdc_series_uuid`` names an immutable version of a series in IDC; it is pinned in the
  committed manifest ``data_manifests/external/prostatex.json`` together with a digest of the
  series' files (sha256 over sorted ``name:md5`` lines). First fetch pins; later fetches must
  match (like the Zenodo md5 pins). Per-file md5s are kept locally in
  ``$PROSTATEDX_DATA/prostatex/files_md5.json``.

Fold-4 caveat: by picai_labels' ``additional_resources/ProstateX-mapping.json`` (328 studies),
61 fetched studies are PI-CAI fold-4 studies in DICOM form. Conformance matching may only look at
development-fold MHA studies; the conformance check refuses mapped fold-4 studies from their
headers, and unmatched ProstateX cases get no pass-check use (docs/SEQUENCE_MAPPING.md).

Usage: ``python -m prostatedx.data.prostatex [--limit N | --patients ID ...] [--dry-run]``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from prostatedx.data.manifests import MANIFEST_DIR, REPO_ROOT, data_root
from prostatedx.io.sequence_map import SequenceMap, load_sequence_map, metadata_matches
from prostatedx.utils.logging import get_logger, log_fields

if TYPE_CHECKING:
    import pandas as pd

log = get_logger(__name__)

COLLECTION = "prostatex"
SEQUENCE_MAP = REPO_ROOT / "configs" / "sequence_maps" / "prostatex.yaml"
PIN_PATH = MANIFEST_DIR / "external" / "prostatex.json"
LOCAL_DIR = "prostatex"
#: idc-index download hierarchy (only these attributes are allowed by idc-index).
DIR_TEMPLATE = "%PatientID/%StudyInstanceUID/%SeriesInstanceUID"
DEFAULT_LIMIT = 20
_COLUMNS = (
    "PatientID",
    "StudyInstanceUID",
    "SeriesInstanceUID",
    "crdc_series_uuid",
    "SeriesDescription",
    "instanceCount",
    "series_size_MB",
    "license_short_name",
    "source_DOI",
)


class IntegrityError(RuntimeError):
    """A fetched series differs from its pin, or the pin file is inconsistent."""


def mappings_for(description: str, seq_map: SequenceMap) -> list[str]:
    """Names of the sequence-map mappings a SeriesDescription matches."""
    return [
        name
        for name, mapping in seq_map.mappings.items()
        if metadata_matches({"seriesdescription": description}, mapping, seq_map.values_match_func)
    ]


def select(
    index: pd.DataFrame,
    seq_map: SequenceMap,
    limit: int | None = DEFAULT_LIMIT,
    patients: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Rows of ``index`` (IDC series index) to fetch, one per series, with a ``mappings`` column.

    ``index`` needs the IDC columns in ``_COLUMNS`` plus ``collection_id`` and ``Modality``.
    """
    df = index[(index["collection_id"] == COLLECTION) & (index["Modality"] == "MR")]
    all_patients = sorted(df["PatientID"].unique())
    if patients:
        unknown = sorted(set(patients) - set(all_patients))
        if unknown:
            raise ValueError(f"not in IDC {COLLECTION}: {unknown}")
        chosen = sorted(set(patients))
    else:
        chosen = all_patients if limit is None else all_patients[:limit]
    df = df[df["PatientID"].isin(chosen)].copy()
    df["mappings"] = [";".join(mappings_for(d, seq_map)) for d in df["SeriesDescription"]]
    df = df[df["mappings"] != ""]
    return (
        df.loc[:, [*_COLUMNS, "mappings"]]
        .sort_values(["PatientID", "StudyInstanceUID", "SeriesDescription", "SeriesInstanceUID"])
        .reset_index(drop=True)
    )


def md5_file(path: Path) -> str:
    """md5 of one file (hex)."""
    h = hashlib.md5()  # noqa: S324 - integrity check, not security
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def series_digest(file_md5: dict[str, str]) -> str:
    """sha256 over sorted ``name:md5`` lines: one stable fingerprint per series."""
    lines = "".join(f"{k}:{v}\n" for k, v in sorted(file_md5.items()))
    return hashlib.sha256(lines.encode()).hexdigest()


def hash_series_dir(series_dir: Path) -> dict[str, str]:
    """``{file name: md5}`` for every ``*.dcm`` file in a downloaded series folder."""
    files = sorted(series_dir.glob("*.dcm"))
    if not files:
        raise IntegrityError(f"no DICOM files in {series_dir.name}")
    return {p.name: md5_file(p) for p in files}


def load_pin(path: Path = PIN_PATH) -> dict[str, Any]:
    """The committed pin file, or an empty skeleton."""
    if path.exists():
        doc: dict[str, Any] = json.loads(path.read_text())
        return doc
    return {"collection": COLLECTION, "series": {}}


def pin_or_check(pin: dict[str, Any], uuid: str, entry: dict[str, Any]) -> str:
    """Add a new series to ``pin`` or check it against its pin. Returns "pinned" or "ok"."""
    old = pin["series"].get(uuid)
    if old is None:
        clash = [
            u
            for u, e in pin["series"].items()
            if e.get("SeriesInstanceUID") == entry.get("SeriesInstanceUID")
        ]
        if clash:
            raise IntegrityError(
                f"series is already pinned under IDC uuid {clash[0]}; IDC now serves it as "
                f"{uuid} (a revised version). Stop and review (CLAUDE.md rule 12) before "
                "re-pinning."
            )
        pin["series"][uuid] = entry
        return "pinned"
    for key in ("SeriesInstanceUID", "n_files", "digest_sha256"):
        if old.get(key) != entry.get(key):
            raise IntegrityError(
                f"series {uuid}: {key} differs from the pin in {PIN_PATH.name}. Stop and review "
                "(CLAUDE.md rule 12) before re-pinning."
            )
    return "ok"


def _client() -> Any:
    from idc_index.index import IDCClient  # heavy import (parquet index, s5cmd lookup)

    return IDCClient()  # type: ignore[no-untyped-call]


def fetch(
    out_root: Path,
    limit: int | None = DEFAULT_LIMIT,
    patients: Sequence[str] | None = None,
    dry_run: bool = False,
    seq_map_path: Path = SEQUENCE_MAP,
    pin_path: Path = PIN_PATH,
    client: Any = None,
) -> dict[str, Any]:
    """Select, download, hash and pin ProstateX series. Returns a summary dict."""
    import idc_index_data

    client = client or _client()
    seq_map = load_sequence_map(seq_map_path)
    sel = select(client.index, seq_map, limit=limit, patients=patients)
    summary: dict[str, Any] = {
        "idc_version": client.get_idc_version(),
        "n_patients": int(sel["PatientID"].nunique()),
        "n_studies": int(sel["StudyInstanceUID"].nunique()),
        "n_series": len(sel),
        "size_mb": round(float(sel["series_size_MB"].sum()), 1),
        "licenses": sorted(set(sel["license_short_name"])),
    }
    log.info("prostatex selection", extra=log_fields(**summary, dry_run=dry_run))
    if dry_run or sel.empty:
        return summary

    raw = out_root / "dicom"
    raw.mkdir(parents=True, exist_ok=True)
    client.download_from_selection(
        downloadDir=str(raw),
        seriesInstanceUID=list(sel["SeriesInstanceUID"]),
        dirTemplate=DIR_TEMPLATE,
        use_s5cmd_sync=True,
        show_progress_bar=False,
        quiet=True,
    )

    pin = load_pin(pin_path)
    pin.update(
        collection=COLLECTION,
        idc_version_first_pinned=pin.get("idc_version_first_pinned", summary["idc_version"]),
        idc_index_data=pin.get("idc_index_data", idc_index_data.__version__),
        dir_template=DIR_TEMPLATE,
        note=(
            "ProstateX via IDC: conformance tests and demo only (CLAUDE.md). crdc_series_uuid "
            "pins an immutable series version; digest_sha256 = sha256 of sorted 'name:md5' lines."
        ),
    )
    md5_path = out_root / "files_md5.json"
    local_md5: dict[str, dict[str, str]] = (
        json.loads(md5_path.read_text()) if md5_path.exists() else {}
    )
    counts = {"pinned": 0, "ok": 0}
    rows: list[dict[str, Any]] = [{str(k): v for k, v in r.items()} for r in sel.to_dict("records")]
    for row in rows:
        series_dir = raw / row["PatientID"] / row["StudyInstanceUID"] / row["SeriesInstanceUID"]
        md5s = hash_series_dir(series_dir)
        if len(md5s) != int(row["instanceCount"]):
            raise IntegrityError(
                f"{row['PatientID']}: series has {len(md5s)} files; "
                f"IDC index says {row['instanceCount']}"
            )
        entry = {
            "PatientID": row["PatientID"],
            "StudyInstanceUID": row["StudyInstanceUID"],
            "SeriesInstanceUID": row["SeriesInstanceUID"],
            "SeriesDescription": row["SeriesDescription"],
            "mappings": row["mappings"].split(";"),
            "n_files": len(md5s),
            "digest_sha256": series_digest(md5s),
            "license": row["license_short_name"],
            "source_doi": row["source_DOI"],
        }
        counts[pin_or_check(pin, str(row["crdc_series_uuid"]), entry)] += 1
        local_md5[str(row["crdc_series_uuid"])] = md5s
    pin["series"] = dict(sorted(pin["series"].items()))
    pin_path.parent.mkdir(parents=True, exist_ok=True)
    pin_path.write_text(json.dumps(pin, indent=1, sort_keys=True) + "\n")
    md5_path.write_text(json.dumps(local_md5, indent=1, sort_keys=True) + "\n")
    summary.update(counts)
    log.info("prostatex fetched", extra=log_fields(**summary))
    return summary


def main(argv: Iterable[str] | None = None) -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    g = ap.add_mutually_exclusive_group()
    g.add_argument(
        "--limit", type=int, default=DEFAULT_LIMIT, help="first N patients by ID (0 = all)"
    )
    g.add_argument("--patients", nargs="+", default=None, help="explicit ProstateX PatientIDs")
    ap.add_argument(
        "--dry-run", action="store_true", help="print the selection size; download nothing"
    )
    args = ap.parse_args(list(argv) if argv is not None else None)
    limit = None if args.limit == 0 else args.limit
    out = data_root() / LOCAL_DIR
    summary = fetch(out, limit=limit, patients=args.patients, dry_run=args.dry_run)
    log.info("prostatex summary", extra=log_fields(**summary))


if __name__ == "__main__":
    main()
