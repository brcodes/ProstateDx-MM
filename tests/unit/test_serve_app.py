"""FastAPI service: endpoints, auth, input validation, QC gate (422 + codes), DICOMweb round
trip against an in-memory fake PACS, archive safety, and no PHI in responses or logs."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pydicom
import pytest
from fastapi.testclient import TestClient

from prostatedx.io.dicom import scan_dicom_dir
from prostatedx.io.synthetic import (
    PhantomSpec,
    make_phantom,
    write_dicom_series,
    write_dicom_study,
)
from prostatedx.serve.app import Settings, create_app
from prostatedx.serve.schemas import UNTRAINED_WARNING

TOKEN = "test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
PHI_STRINGS = ("Synthetic^Phantom", "SYNTHETIC", "20000101")


@pytest.fixture
def json_logs() -> Any:
    """Every JSON log line the service writes during the test (the prostatedx logger does not
    propagate, and its stderr handler is bound before capture starts)."""
    import logging

    from prostatedx.utils.logging import _JsonFormatter, get_logger

    lines: list[str] = []

    class _H(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            lines.append(self.format(record))

    h = _H()
    h.setFormatter(_JsonFormatter())
    root = get_logger("prostatedx")
    root.addHandler(h)
    yield lines
    root.removeHandler(h)


class FakePacs:
    """In-memory DICOMweb peer: WADO-RS returns stored studies, STOW-RS appends."""

    def __init__(self) -> None:
        self.instances: list[pydicom.Dataset] = []
        self.fail_store = False

    def load_folder(self, folder: Path) -> str:
        files = sorted(p for p in folder.rglob("*.dcm"))
        for p in files:
            self.instances.append(pydicom.dcmread(p))
        return str(self.instances[-1].StudyInstanceUID)

    def retrieve_study(self, study_instance_uid: str) -> list[pydicom.Dataset]:
        return [d for d in self.instances if d.StudyInstanceUID == study_instance_uid]

    def store_instances(self, datasets: Sequence[pydicom.Dataset]) -> pydicom.Dataset:
        if self.fail_store:
            raise ConnectionError("down")
        self.instances.extend(datasets)
        return pydicom.Dataset()


def _settings(bundle: Path, **kw: Any) -> Settings:
    return Settings(model_dir=bundle, api_token=TOKEN, **kw)


@pytest.fixture(scope="module")
def pacs() -> FakePacs:
    return FakePacs()


@pytest.fixture(scope="module")
def client(tiny_bundle_dir: Path, pacs: FakePacs) -> TestClient:
    return TestClient(create_app(_settings(tiny_bundle_dir), pacs=pacs))


def _zip(folder: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(folder).as_posix())
    return buf.getvalue()


def _predict(client: TestClient, data: bytes, clinical: dict[str, Any] | str) -> Any:
    body = clinical if isinstance(clinical, str) else json.dumps(clinical)
    return client.post(
        "/v1/predict",
        headers=AUTH,
        files={"study": ("study.zip", data, "application/zip")},
        data={"clinical": body},
    )


def test_health_ready_and_model_card(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}
    r = client.get("/ready").json()
    assert r["status"] == "ready" and r["trained"] is False
    card = client.get("/v1/model-card", headers=AUTH).json()
    assert card["weights_license"] == "CC-BY-NC-4.0"
    assert UNTRAINED_WARNING in card["warnings"]
    assert "not clinically validated" in card["status"]


def test_auth_is_required_and_startup_needs_a_token(
    client: TestClient, tiny_bundle_dir: Path
) -> None:
    r = client.get("/v1/model-card")
    assert r.status_code == 401 and r.json()["error"]["code"] == "UNAUTHORIZED"
    r = client.get("/v1/model-card", headers={"Authorization": "Bearer wrong"})
    assert r.status_code == 401
    with pytest.raises(RuntimeError, match="PROSTATEDX_API_TOKEN"):
        create_app(Settings(model_dir=tiny_bundle_dir))
    assert create_app(Settings(model_dir=tiny_bundle_dir, allow_no_auth=True)) is not None


def test_not_ready_without_a_bundle(tmp_path: Path) -> None:
    c = TestClient(create_app(_settings(tmp_path)))
    assert c.get("/ready").status_code == 503
    r = c.get("/v1/model-card", headers=AUTH)
    assert r.status_code == 503 and r.json()["error"]["code"] == "NOT_READY"


def test_predict_zip_end_to_end(
    client: TestClient, synthetic_dicom_dir: Path, json_logs: list[str]
) -> None:
    clinical = {"age_years": 66, "psa": {"value": 7.2, "unit": "ug/L"}}
    r = _predict(client, _zip(synthetic_dicom_dir), clinical)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model"]["trained"] is False and UNTRAINED_WARNING in body["warnings"]
    assert body["inputs_used"]["psa_ng_ml"] == pytest.approx(7.2)
    assert body["inputs_used"]["sequence_map"] == "prostatex"
    assert "PSA_UNIT_CONVERTED" in body["qc"]["warnings"]
    assert "SEQUENCE_MAP_UNVERIFIED" not in body["qc"]["warnings"]  # the ProstateX map is verified
    assert body["psad_ng_ml2"] == pytest.approx(7.2 / max(body["gland_volume_ml"], 1.0), rel=1e-3)
    assert 0 <= body["case"]["probability"] <= 1
    assert [c["name"] for c in body["case"]["risk_categories"]] == ["rule-out"]
    assert "Research use only" in body["disclaimer"]
    assert r.headers["X-Request-ID"] == body["request_id"]
    logs = "\n".join(json_logs)
    assert '"route": "/v1/predict"' in logs
    study_uid = str(pydicom.dcmread(next(synthetic_dicom_dir.rglob("*.dcm"))).StudyInstanceUID)
    for s in (*PHI_STRINGS, study_uid):
        assert s not in r.text and s not in logs


def test_missing_psa_is_accepted_and_flagged(client: TestClient, synthetic_dicom_dir: Path) -> None:
    r = _predict(client, _zip(synthetic_dicom_dir), {})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["psad_ng_ml2"] is None
    assert {"PSA_MISSING", "AGE_MISSING"} <= set(body["qc"]["warnings"])


@pytest.mark.parametrize(
    ("clinical", "field"),
    [
        ({"psa": {"value": 7.0, "unit": "nmol/L"}}, "psa.unit"),
        ({"psa": {"value": -1, "unit": "ng/mL"}}, "psa.value"),
        ({"age_years": 5}, "age_years"),
        ({"age_years": 60, "patient_name": "x"}, "patient_name"),
        ("not json", ""),
    ],
)
def test_invalid_clinical_input_is_rejected(
    client: TestClient, synthetic_dicom_dir: Path, clinical: Any, field: str
) -> None:
    r = _predict(client, b"PK", clinical)
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["code"] == "INVALID_INPUT"
    assert any(field in d for d in err["details"])
    assert "Traceback" not in r.text


@pytest.mark.parametrize(
    ("spec", "drop", "reason"),
    [
        (PhantomSpec(), "s2", "MISSING_ADC"),
        (PhantomSpec(t2w_tilt_x_deg=70.0), None, "NOT_AXIAL"),
        (
            PhantomSpec(dwi_fov_scale=0.4, dwi_center_offset_mm=(40.0, 0.0, 0.0)),
            None,
            "FOV_MISMATCH",
        ),
    ],
)
def test_qc_gate_returns_422_with_reason_codes(
    client: TestClient, tmp_path: Path, spec: PhantomSpec, drop: str | None, reason: str
) -> None:
    folder = write_dicom_study(make_phantom(spec), tmp_path / "study")
    if drop:
        for p in (folder / drop).iterdir():
            p.unlink()
    r = _predict(client, _zip(folder), {"age_years": 60})
    assert r.status_code == 422, r.text
    err = r.json()["error"]
    assert err["code"] == "QC_REJECTED" and reason in err["reasons"]


def test_repeated_t2w_is_returned_as_a_warning(client: TestClient, tmp_path: Path) -> None:
    """A study with two T2W series that fit the map is analysed and flagged (ADR-0012)."""
    ph = make_phantom(PhantomSpec(seed=8))
    folder = write_dicom_study(ph, tmp_path / "study")
    write_dicom_series(
        [(None, ph.t2w)],
        folder / "repeat",
        series_description="t2_tse_tra",
        study_uid=scan_dicom_dir(folder)[0].metadata["studyinstanceuid"],
        series_number=9,
    )
    r = _predict(client, _zip(folder), {"age_years": 60})
    assert r.status_code == 200, r.text
    assert "REPEATED_T2W" in r.json()["qc"]["warnings"]


def test_unknown_sequence_map_and_bad_archives(
    client: TestClient, synthetic_dicom_dir: Path
) -> None:
    r = _predict(client, _zip(synthetic_dicom_dir), {"sequence_map": "nosuchsite"})
    assert r.json()["error"]["code"] == "UNKNOWN_SEQUENCE_MAP"
    r = _predict(client, b"not a zip", {})
    assert r.status_code == 422 and r.json()["error"]["code"] == "BAD_ARCHIVE"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../../etc/evil.dcm", b"x")
    r = _predict(client, buf.getvalue(), {})
    assert r.json()["error"]["code"] == "BAD_ARCHIVE"


def test_upload_and_archive_size_limits(tiny_bundle_dir: Path, synthetic_dicom_dir: Path) -> None:
    c = TestClient(create_app(_settings(tiny_bundle_dir, max_upload_mb=0)))
    r = _predict(c, _zip(synthetic_dicom_dir), {})
    assert r.status_code == 413 and r.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"
    c = TestClient(create_app(_settings(tiny_bundle_dir, max_zip_members=3)))
    r = _predict(c, _zip(synthetic_dicom_dir), {})
    assert r.status_code == 413


def test_dicomweb_round_trip_stores_seg_and_sr(
    client: TestClient, pacs: FakePacs, tmp_path: Path
) -> None:
    folder = write_dicom_study(make_phantom(PhantomSpec(seed=3)), tmp_path / "s")
    uid = pacs.load_folder(folder)
    n_before = len(pacs.instances)
    r = client.post(
        "/v1/predict/dicomweb",
        headers=AUTH,
        json={
            "study_instance_uid": uid,
            "clinical": {"age_years": 70, "psa": {"value": 5, "unit": "ng/mL"}},
        },
    )
    assert r.status_code == 200, r.text
    stored = r.json()["stored"]
    new = pacs.instances[n_before:]
    assert {str(d.SOPInstanceUID) for d in new} == set(stored.values())
    assert {d.Modality for d in new} == {"SEG", "SR"}
    assert all(d.StudyInstanceUID == uid for d in new)


def test_dicomweb_errors(
    client: TestClient, pacs: FakePacs, tiny_bundle_dir: Path, tmp_path: Path
) -> None:
    r = client.post("/v1/predict/dicomweb", headers=AUTH, json={"study_instance_uid": "1.2.3"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "QC_REJECTED"
    r = client.post("/v1/predict/dicomweb", headers=AUTH, json={"study_instance_uid": "x; drop"})
    assert r.json()["error"]["code"] == "INVALID_INPUT"
    folder = write_dicom_study(make_phantom(PhantomSpec(seed=4)), tmp_path / "s")
    uid = pacs.load_folder(folder)
    pacs.fail_store = True
    try:
        r = client.post("/v1/predict/dicomweb", headers=AUTH, json={"study_instance_uid": uid})
    finally:
        pacs.fail_store = False
    assert r.status_code == 502 and r.json()["error"]["code"] == "PACS_ERROR"
    c = TestClient(create_app(_settings(tiny_bundle_dir)))
    r = c.post("/v1/predict/dicomweb", headers=AUTH, json={"study_instance_uid": uid})
    assert r.status_code == 503 and r.json()["error"]["code"] == "NOT_CONFIGURED"


def test_settings_from_env() -> None:
    s = Settings.from_env(
        {
            "PROSTATEDX_MODEL_DIR": "/models/x",
            "PROSTATEDX_API_TOKEN": "t",
            "PROSTATEDX_DICOMWEB_URL": "http://orthanc:8042/dicom-web",
            "PROSTATEDX_MAX_UPLOAD_MB": "10",
        }
    )
    assert s.model_dir == Path("/models/x") and s.max_upload_mb == 10
    assert "t" not in repr(s.dicomweb_password)
    with pytest.raises(RuntimeError, match="MODEL_DIR"):
        Settings.from_env({})


def test_serving_path_imports_without_torch() -> None:
    """The serve image has no torch/MONAI/Lightning/MLflow: the whole serving path must not
    import them."""
    code = (
        "import sys\n"
        "for m in ('torch','monai','lightning','mlflow'): sys.modules[m] = None\n"
        "import prostatedx.serve.app, prostatedx.serve.demo\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr[-2000:]


def test_demo_helpers(tmp_path: Path) -> None:
    from prostatedx.serve.demo import find_studies, patient_age_years

    folder = write_dicom_study(make_phantom(), tmp_path / "P1" / "1.2.3")
    (tmp_path / "P2" / "empty").mkdir(parents=True)
    assert find_studies(tmp_path) == [folder]
    ds = pydicom.Dataset()
    ds.PatientAge = "065Y"
    assert patient_age_years(ds) == 65.0
    ds.PatientAge = "006M"
    assert patient_age_years(ds) is None
    assert patient_age_years(pydicom.Dataset()) is None


def test_mixed_patient_series_are_rejected(client: TestClient, tmp_path: Path) -> None:
    a = write_dicom_study(make_phantom(PhantomSpec(seed=5)), tmp_path / "a")
    b = write_dicom_study(make_phantom(PhantomSpec(seed=6)), tmp_path / "b")
    for p in (a / "s2").iterdir():  # replace patient A's ADC with patient B's
        p.unlink()
    for p in (b / "s2").iterdir():
        ds = pydicom.dcmread(p)
        ds.PatientID = "OTHER"
        ds.save_as(a / "s2" / p.name)
    r = _predict(client, _zip(a), {})
    assert r.status_code == 422
    assert "MIXED_STUDIES" in r.json()["error"]["reasons"]


def test_auth_and_size_are_checked_before_the_body_is_parsed(
    tiny_bundle_dir: Path, json_logs: list[str]
) -> None:
    c = TestClient(create_app(_settings(tiny_bundle_dir, max_upload_mb=1)))
    big = b"x" * 3_000_000
    r = c.post("/v1/predict", files={"study": ("s.zip", big)})
    assert r.status_code == 401
    r = c.post("/v1/predict", headers=AUTH, files={"study": ("s.zip", big)})
    assert r.status_code == 413 and r.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"

    def chunks():  # type: ignore[no-untyped-def]
        yield b"--x\r\n"

    r = c.post(
        "/v1/predict",
        headers={**AUTH, "content-type": "multipart/form-data; boundary=x"},
        content=chunks(),
    )
    assert r.status_code == 411
    r = c.post(
        "/v1/predict",
        headers={**AUTH, "transfer-encoding": "chunked"},
        files={"study": ("s.zip", b"PK")},
    )
    assert r.status_code == 411
    r = c.get("/v1/predict/1.2.840.99999.123", headers=AUTH)
    assert r.status_code in (404, 405)
    logs = "\n".join(json_logs)
    assert "1.2.840.99999.123" not in logs and "<unmatched>" in logs


def test_calibration_is_stable_for_extreme_logits(tiny_bundle_dir: Path) -> None:
    from prostatedx.serve.bundle import ModelBundle

    b = ModelBundle.load(tiny_bundle_dir)
    assert b.calibrate(-1000.0) == pytest.approx(0.0)
    assert b.calibrate(1000.0) == pytest.approx(1.0)
