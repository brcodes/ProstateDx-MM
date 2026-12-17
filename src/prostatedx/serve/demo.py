"""PACS demo: ProstateX DICOM -> Orthanc (STOW-RS) -> service (/v1/predict/dicomweb) -> SEG + SR.

Runs as the ``demo`` compose service (``make demo``), next to ``orthanc`` and ``api``:

1. Finds ProstateX studies fetched by ``make data-fetch-prostatex``
   (``$PROSTATEDX_DATA/prostatex/dicom/<PatientID>/<StudyUID>/<SeriesUID>/``).
2. Uploads each study's mapped series to Orthanc with STOW-RS.
3. Calls ``POST /v1/predict/dicomweb``. ProstateX DICOM carries no PSA, so PSA is sent as
   missing (the model's missing-PSA path); age comes from the PatientAge header when present.
4. Checks with QIDO-RS that a SEG and an SR series now exist in the study, and reports the
   wall time per study (GATE 6 needs SEG + SR back in < 10 min on a fresh machine).

ProstateX is for conformance tests and this demo only; it is never training or test data
(CLAUDE.md). Logs carry salted tokens, never UIDs or patient attributes.
"""

from __future__ import annotations

import argparse
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pydicom
import requests

from prostatedx.serve.dicomweb import make_client
from prostatedx.utils.logging import get_logger, log_fields, safe_id

log = get_logger(__name__)

STOW_BATCH = 50


def find_studies(root: Path) -> list[Path]:
    """Study folders under ``<root>/<PatientID>/<StudyUID>/`` that contain DICOM files."""
    return sorted(p for p in root.glob("*/*") if p.is_dir() and any(p.rglob("*.dcm")))


def patient_age_years(ds: pydicom.Dataset) -> float | None:
    """PatientAge (``nnnY``) as years, or None (months/weeks/days ages are not plausible here)."""
    age = str(getattr(ds, "PatientAge", "") or "")
    if len(age) == 4 and age[:3].isdigit() and age[3] == "Y":
        return float(int(age[:3]))
    return None


def wait_ready(url: str, timeout_s: float, headers: dict[str, str] | None = None) -> None:
    """Poll ``url`` until it answers 200."""
    t0 = time.monotonic()
    while True:
        try:
            if requests.get(url, headers=headers, timeout=5).status_code == 200:
                return
        except requests.RequestException:
            pass
        if time.monotonic() - t0 > timeout_s:
            raise TimeoutError(f"{url} not ready after {timeout_s:.0f} s")
        time.sleep(2)


def upload_study(client: Any, folder: Path) -> tuple[str, float | None]:
    """STOW-RS every file of one study; return (StudyInstanceUID, age in years or None)."""
    files = sorted(folder.rglob("*.dcm"))
    first = pydicom.dcmread(files[0], stop_before_pixels=True)
    study_uid = str(first.StudyInstanceUID)
    for i in range(0, len(files), STOW_BATCH):
        client.store_instances([pydicom.dcmread(p) for p in files[i : i + STOW_BATCH]])
    log.info("study uploaded", extra=log_fields(study=safe_id(study_uid), n_files=len(files)))
    return study_uid, patient_age_years(first)


def result_modalities(client: Any, study_uid: str) -> set[str]:
    """Modalities of the study's series (QIDO-RS)."""
    series = client.search_for_series(study_instance_uid=study_uid, fields=["Modality"])
    return {s.get("00080060", {}).get("Value", [""])[0] for s in series}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; returns a process exit code."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    data = Path(os.environ.get("PROSTATEDX_DATA", "/data"))
    ap.add_argument("--prostatex-dir", type=Path, default=data / "prostatex" / "dicom")
    ap.add_argument("--limit", type=int, default=1, help="number of studies (default 1)")
    ap.add_argument("--api-url", default=os.environ.get("DEMO_API_URL", "http://api:8000"))
    ap.add_argument(
        "--dicomweb-url",
        default=os.environ.get("PROSTATEDX_DICOMWEB_URL", "http://orthanc:8042/dicom-web"),
    )
    ap.add_argument("--sequence-map", default="prostatex")
    ap.add_argument("--wait-s", type=float, default=300)
    args = ap.parse_args(argv)

    token = os.environ.get("PROSTATEDX_API_TOKEN", "")
    headers = {"Authorization": f"Bearer {token}"}
    studies = find_studies(args.prostatex_dir)[: args.limit]
    if not studies:
        log.error(
            "no ProstateX studies found; run `make data-fetch-prostatex` first",
            extra=log_fields(path=str(args.prostatex_dir)),
        )
        return 2
    pacs = make_client(
        args.dicomweb_url,
        username=os.environ.get("PROSTATEDX_DICOMWEB_USER"),
        password=os.environ.get("PROSTATEDX_DICOMWEB_PASSWORD"),
    )
    wait_ready(f"{args.api_url}/ready", args.wait_s)
    failures = 0
    for folder in studies:
        t0 = time.monotonic()
        study_uid, age = upload_study(pacs, folder)
        body = {
            "study_instance_uid": study_uid,
            "clinical": {"age_years": age, "psa": None, "sequence_map": args.sequence_map},
            "store": True,
        }
        r = requests.post(
            f"{args.api_url}/v1/predict/dicomweb", json=body, headers=headers, timeout=1800
        )
        elapsed = round(time.monotonic() - t0, 1)
        if r.status_code != 200:
            err = (
                r.json().get("error", {})
                if r.headers.get("content-type", "").startswith("application/json")
                else {}
            )
            log.error(
                "prediction failed",
                extra=log_fields(
                    study=safe_id(study_uid),
                    status=r.status_code,
                    code=err.get("code"),
                    reasons=err.get("reasons"),
                ),
            )
            failures += 1
            continue
        res = r.json()
        mods = result_modalities(pacs, study_uid)
        ok = {"SEG", "SR"} <= mods
        failures += 0 if ok else 1
        log.info(
            "demo study done",
            extra=log_fields(
                study=safe_id(study_uid),
                seconds_upload_to_results=elapsed,
                seg_and_sr_in_pacs=ok,
                model=res["model"]["name"],
                trained=res["model"]["trained"],
                n_lesions=len(res["lesions"]),
                qc_warnings=res["qc"]["warnings"],
            ),
        )
    log.info(
        "demo finished: open Orthanc Explorer at http://localhost:8042/ui/app/ "
        "(OHIF viewer: http://localhost:8042/ohif/)",
        extra=log_fields(n_studies=len(studies), failures=failures),
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
