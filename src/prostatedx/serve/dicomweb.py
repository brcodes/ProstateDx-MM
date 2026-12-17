"""DICOMweb client side: WADO-RS pull of a study, STOW-RS push of the SEG + SR.

Uses ``dicomweb-client`` 0.61 (``DICOMwebClient.retrieve_study`` / ``store_instances``,
signatures checked in the installed package). Pulled instances are written to a private temp
folder and read by the same DICOM reader as an uploaded zip, so both endpoints share one path.

The only outbound connection the service makes is to the configured PACS URL (PROJECT_PLAN §7).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import pydicom

from prostatedx.utils.logging import get_logger, log_fields, safe_id

log = get_logger(__name__)


class PacsClient(Protocol):
    """The two DICOMweb calls the service needs (a fake implements it in tests)."""

    def retrieve_study(self, study_instance_uid: str) -> list[pydicom.Dataset]: ...

    def store_instances(self, datasets: Sequence[pydicom.Dataset]) -> pydicom.Dataset: ...


class PacsError(RuntimeError):
    """The PACS could not be reached, or refused a request."""


def make_client(
    url: str, *, username: str | None = None, password: str | None = None, timeout_s: float = 60
) -> PacsClient:
    """A ``dicomweb_client.DICOMwebClient`` (optionally with HTTP basic auth)."""
    import requests
    from dicomweb_client.api import DICOMwebClient

    session = requests.Session()
    if username:
        session.auth = (username, password or "")
    client: PacsClient = DICOMwebClient(url=url, session=session, timeout=timeout_s)
    return client


def pull_study(client: PacsClient, study_instance_uid: str, dest: Path) -> int:
    """WADO-RS retrieve a whole study into ``dest`` (files named by index, never by UID)."""
    try:
        datasets = client.retrieve_study(study_instance_uid)
    except Exception as e:  # requests/HTTP errors from the client library
        raise PacsError(f"WADO-RS retrieve failed: {type(e).__name__}") from e
    dest.mkdir(parents=True, exist_ok=True)
    for i, ds in enumerate(datasets):
        if not hasattr(ds, "file_meta") or "TransferSyntaxUID" not in ds.file_meta:
            raise PacsError("retrieved instance has no transfer syntax")
        pydicom.dcmwrite(dest / f"{i:06d}.dcm", ds, enforce_file_format=True)
    log.info(
        "study pulled",
        extra=log_fields(study=safe_id(study_instance_uid), n_instances=len(datasets)),
    )
    return len(datasets)


def push_instances(client: PacsClient, datasets: Sequence[pydicom.Dataset]) -> None:
    """STOW-RS store the result instances; raise :class:`PacsError` if any is refused."""
    try:
        resp = client.store_instances(list(datasets))
    except Exception as e:
        raise PacsError(f"STOW-RS store failed: {type(e).__name__}") from e
    failed = getattr(resp, "FailedSOPSequence", None)
    if failed:
        raise PacsError(f"STOW-RS refused {len(failed)} instance(s)")
    log.info("results stored", extra=log_fields(n_instances=len(datasets)))
