"""FastAPI inference service (research use only).

Endpoints:

* ``GET /health`` — liveness (no auth).
* ``GET /ready`` — model bundle loaded and hash-verified (no auth).
* ``GET /v1/model-card`` — structured model facts from the bundle.
* ``POST /v1/predict`` — multipart: ``study`` = zip of one study's DICOM, ``clinical`` = JSON
  (:class:`~prostatedx.serve.schemas.ClinicalInput`).
* ``POST /v1/predict/dicomweb`` — JSON (:class:`~prostatedx.serve.schemas.DicomWebRequest`):
  WADO-RS pull -> same pipeline -> STOW-RS push of DICOM SEG + SR.

Every non-2xx response is an :class:`~prostatedx.serve.schemas.ErrorResponse` with an explicit
code; the QC gate returns 422 ``QC_REJECTED`` with the preprocessing reason codes. No stack
traces leave the process. Uploads live in a per-request temp folder (tmpfs in the container)
that is deleted when the request ends; nothing is retained.

Configuration is environment-only (:class:`Settings`).
"""

from __future__ import annotations

import hmac
import os
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

import pydicom
from fastapi import Depends, FastAPI, File, Form, Header, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import ValidationError
from starlette.routing import Match

from prostatedx import __version__ as PACKAGE_VERSION  # noqa: N812
from prostatedx.io.dicom import read_dicom_study
from prostatedx.io.sequence_map import SequenceMap, SequenceMapError, load_sequence_map
from prostatedx.serve.bundle import BundleError, ModelBundle
from prostatedx.serve.dicom_out import (
    OutputInfo,
    build_seg,
    build_sr,
    read_source_instances,
)
from prostatedx.serve.dicomweb import PacsClient, PacsError, make_client, pull_study, push_instances
from prostatedx.serve.inference import QCRejectedError, StudyResult, analyze_study
from prostatedx.serve.schemas import (
    DISCLAIMER,
    UNTRAINED_WARNING,
    CaseOutput,
    ClinicalInput,
    DicomWebRequest,
    ErrorBody,
    ErrorCode,
    ErrorResponse,
    InputsUsed,
    Lesion,
    ModelInfo,
    PredictionResponse,
    QCSummary,
    RiskCategory,
    StoredInstances,
)
from prostatedx.utils.logging import get_logger, log_fields, safe_id

log = get_logger(__name__)

_DEFAULT_MAP_DIR = Path(__file__).resolve().parents[3] / "configs" / "sequence_maps"


@dataclass(frozen=True)
class Settings:
    """Service configuration (all from environment variables; see docs/DEPLOYMENT.md).

    Attributes:
        model_dir: bundle directory (``PROSTATEDX_MODEL_DIR``).
        api_token: bearer token required on /v1 routes (``PROSTATEDX_API_TOKEN``).
        allow_no_auth: run without a token (``PROSTATEDX_ALLOW_NO_AUTH=1``; tests/local only).
        sequence_map_dir / default_sequence_map: site maps (``PROSTATEDX_SEQUENCE_MAP_DIR``,
            ``PROSTATEDX_DEFAULT_SEQUENCE_MAP``).
        dicomweb_url (+ user/password): the PACS for /v1/predict/dicomweb.
        max_upload_mb / max_unzipped_mb / max_zip_members: archive limits.
        work_dir: parent of per-request temp folders (tmpfs in the container).
        ort_threads: ONNX Runtime intra-op threads (0 = library default).
    """

    model_dir: Path
    api_token: str | None = None
    allow_no_auth: bool = False
    sequence_map_dir: Path = _DEFAULT_MAP_DIR
    default_sequence_map: str = "prostatex"
    dicomweb_url: str | None = None
    dicomweb_user: str | None = None
    dicomweb_password: str | None = field(default=None, repr=False)
    max_upload_mb: int = 1024
    max_unzipped_mb: int = 4096
    max_zip_members: int = 20_000
    work_dir: Path | None = None
    ort_threads: int = 0

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> Settings:
        """Read ``PROSTATEDX_*`` variables."""
        e = dict(os.environ if env is None else env)

        def opt(k: str) -> str | None:
            v = e.get(k, "").strip()
            return v or None

        model_dir = opt("PROSTATEDX_MODEL_DIR")
        if model_dir is None:
            raise RuntimeError("PROSTATEDX_MODEL_DIR is not set")
        return cls(
            model_dir=Path(model_dir),
            api_token=opt("PROSTATEDX_API_TOKEN"),
            allow_no_auth=e.get("PROSTATEDX_ALLOW_NO_AUTH", "") == "1",
            sequence_map_dir=Path(opt("PROSTATEDX_SEQUENCE_MAP_DIR") or _DEFAULT_MAP_DIR),
            default_sequence_map=opt("PROSTATEDX_DEFAULT_SEQUENCE_MAP") or "prostatex",
            dicomweb_url=opt("PROSTATEDX_DICOMWEB_URL"),
            dicomweb_user=opt("PROSTATEDX_DICOMWEB_USER"),
            dicomweb_password=opt("PROSTATEDX_DICOMWEB_PASSWORD"),
            max_upload_mb=int(opt("PROSTATEDX_MAX_UPLOAD_MB") or 1024),
            max_unzipped_mb=int(opt("PROSTATEDX_MAX_UNZIPPED_MB") or 4096),
            work_dir=Path(w) if (w := opt("PROSTATEDX_WORK_DIR")) else None,
            ort_threads=int(opt("PROSTATEDX_ORT_THREADS") or 0),
        )


class ServiceError(Exception):
    """An error with an explicit code and HTTP status."""

    def __init__(
        self,
        status: int,
        code: ErrorCode,
        message: str,
        reasons: list[str] | None = None,
        details: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code: ErrorCode = code
        self.message = message
        self.reasons = reasons or []
        self.details = details or []


def _error(
    status: int,
    code: ErrorCode,
    message: str,
    request_id: str | None,
    reasons: list[str] | None = None,
    details: list[str] | None = None,
) -> JSONResponse:
    body = ErrorResponse(
        error=ErrorBody(
            code=code,
            message=message,
            reasons=reasons or [],
            details=details or [],
            request_id=request_id,
        )
    )
    return JSONResponse(status_code=status, content=body.model_dump())


# --------------------------------------------------------------------------- archive handling
def safe_extract(zip_path: Path, dest: Path, *, max_bytes: int, max_members: int) -> int:
    """Extract a zip into ``dest`` refusing path traversal, links and zip bombs.

    Returns the number of files written. Raises :class:`ServiceError` (BAD_ARCHIVE /
    PAYLOAD_TOO_LARGE).
    """
    try:
        zf = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile as e:
        raise ServiceError(422, "BAD_ARCHIVE", "upload is not a zip archive") from e
    with zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        if len(infos) > max_members:
            raise ServiceError(413, "PAYLOAD_TOO_LARGE", f"more than {max_members} files")
        if sum(i.file_size for i in infos) > max_bytes:
            raise ServiceError(413, "PAYLOAD_TOO_LARGE", "archive expands beyond the limit")
        root = dest.resolve()
        written = 0
        for i, info in enumerate(infos):
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ServiceError(422, "BAD_ARCHIVE", "archive contains a symbolic link")
            name = Path(info.filename)
            if name.is_absolute() or ".." in name.parts:
                raise ServiceError(422, "BAD_ARCHIVE", "archive member path escapes the folder")
            # flatten names: we never need the uploader's folder structure (series are grouped
            # by SeriesInstanceUID), and file names can carry identifiers
            target = root / f"{i:06d}.dcm"
            with zf.open(info) as src, target.open("wb") as dst:
                copied = 0
                while chunk := src.read(1 << 20):
                    copied += len(chunk)
                    if copied > info.file_size + 1024:  # lying header
                        raise ServiceError(413, "PAYLOAD_TOO_LARGE", "member larger than declared")
                    dst.write(chunk)
            written += 1
    return written


# --------------------------------------------------------------------------- the app
class Service:
    """Holds the bundle, sequence maps and settings; one per app."""

    def __init__(self, settings: Settings, pacs: PacsClient | None = None) -> None:
        self.settings = settings
        self.bundle: ModelBundle | None = None
        self.load_error: str | None = None
        self._pacs = pacs
        self._lock = threading.Lock()  # one study at a time: ORT already uses all cores
        if settings.api_token is None and not settings.allow_no_auth:
            raise RuntimeError(
                "PROSTATEDX_API_TOKEN is not set (set PROSTATEDX_ALLOW_NO_AUTH=1 for local tests)"
            )
        try:
            self.bundle = ModelBundle.load(
                settings.model_dir, intra_op_threads=settings.ort_threads
            )
        except (BundleError, OSError, KeyError, ValueError) as e:
            self.load_error = str(e)
            log.error("bundle not loaded", extra=log_fields(reason=type(e).__name__))

    # ---- helpers
    def require_bundle(self) -> ModelBundle:
        if self.bundle is None:
            raise ServiceError(503, "NOT_READY", "model bundle not loaded")
        return self.bundle

    def sequence_map(self, name: str | None) -> SequenceMap:
        name = name or self.settings.default_sequence_map
        path = self.settings.sequence_map_dir / f"{name}.yaml"
        if not path.is_file():
            raise ServiceError(422, "UNKNOWN_SEQUENCE_MAP", f"no sequence map named {name!r}")
        try:
            return load_sequence_map(path)
        except SequenceMapError as e:
            raise ServiceError(500, "INTERNAL_ERROR", "sequence map is invalid") from e

    def pacs(self) -> PacsClient:
        if self._pacs is None:
            if not self.settings.dicomweb_url:
                raise ServiceError(503, "NOT_CONFIGURED", "PROSTATEDX_DICOMWEB_URL is not set")
            self._pacs = make_client(
                self.settings.dicomweb_url,
                username=self.settings.dicomweb_user,
                password=self.settings.dicomweb_password,
            )
        return self._pacs

    def tempdir(self) -> Path:
        base = self.settings.work_dir
        if base is not None:
            base.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix="pdx-req-", dir=base))

    # ---- the shared pipeline for both endpoints
    def predict_folder(
        self,
        folder: Path,
        clinical: ClinicalInput,
        request_id: str,
        *,
        want_dicom: bool,
    ) -> tuple[PredictionResponse, list[pydicom.Dataset]]:
        bundle = self.require_bundle()
        seq_map = self.sequence_map(clinical.sequence_map)
        raw, chosen = read_dicom_study(folder, seq_map, key=safe_id(request_id))
        psa = clinical.psa.ng_ml() if clinical.psa else None
        with self._lock:
            try:
                result = analyze_study(raw, bundle, age=clinical.age_years, psa_ng_ml=psa)
            except QCRejectedError as e:
                raise ServiceError(
                    422, "QC_REJECTED", "study failed input QC", e.reasons, e.details
                ) from e
        outputs: list[pydicom.Dataset] = []
        if want_dicom:
            if raw.t2w is None or "t2w" not in chosen:  # QC would have rejected; be explicit
                raise ServiceError(422, "QC_REJECTED", "no T2W series", ["MISSING_T2W"])
            info = OutputInfo(
                model_name=bundle.name,
                model_version=str(bundle.meta["onnx_sha256"])[:12],
                trained=bundle.trained,
                disclaimer=DISCLAIMER,
            )
            sources = read_source_instances(chosen["t2w"].files)
            seg = build_seg(result, raw.t2w, sources, info)
            sr = build_sr(result, seg, sources, info)
            outputs = [seg, sr]
        return self.response(result, clinical, request_id, raw.meta), outputs

    def response(
        self,
        result: StudyResult,
        clinical: ClinicalInput,
        request_id: str,
        meta: dict[str, Any],
    ) -> PredictionResponse:
        bundle = self.require_bundle()
        cats = [
            RiskCategory(
                name=str(op["name"]),
                threshold=float(op["threshold"]),
                at_or_above=result.probability >= float(op["threshold"]),
            )
            for op in bundle.operating_points()
            if result.probability is not None
        ]
        warnings = []
        if not bundle.trained:
            warnings.append(UNTRAINED_WARNING)
        if result.probability is None:
            warnings.append("No calibration in this bundle: probability is null.")
        hbv_b = meta.get("hbv_b_value")
        return PredictionResponse(
            request_id=request_id,
            model=ModelInfo(
                name=bundle.name,
                trained=bundle.trained,
                onnx_sha256=str(bundle.meta["onnx_sha256"]),
                preprocess_version=bundle.preprocess.version,
                code_git_sha=str(bundle.meta.get("code", {}).get("git_sha", "unknown")),
                weights_license=str(bundle.meta.get("weights_license", "")),
            ),
            case=CaseOutput(
                probability=result.probability,
                uncalibrated_score=result.uncalibrated_score,
                risk_categories=cats,
            ),
            gland_volume_ml=round(result.gland_volume_ml, 3),
            psad_ng_ml2=None if result.psad is None else round(result.psad, 5),
            lesions=[
                Lesion(
                    id=les.id,
                    confidence=round(les.confidence, 6),
                    volume_ml=round(les.volume_ml, 4),
                    centroid_lps_mm=les.centroid_lps_mm,
                )
                for les in result.lesions
            ],
            inputs_used=InputsUsed(
                age_years=clinical.age_years,
                psa_ng_ml=clinical.psa.ng_ml() if clinical.psa else None,
                sequence_map=str(meta.get("sequence_map", "")),
                sequence_map_verified=bool(meta.get("sequence_map_verified", False)),
                hbv_source=meta.get("hbv_source"),
                hbv_b_value=None if hbv_b is None else float(hbv_b),
                manufacturer=meta.get("manufacturer") or None,
            ),
            qc=QCSummary(
                warnings=[*clinical.flags(), *result.qc_warnings], details=result.qc_details
            ),
            warnings=warnings,
        )

    def model_card(self) -> dict[str, Any]:
        bundle = self.require_bundle()
        m = bundle.meta
        return {
            "name": m["model_name"],
            "trained": m["trained"],
            "status": "research use only; not clinically validated",
            "intended_use": (
                "Research prototype: case-level probability of clinically significant "
                "prostate cancer (ISUP >= 2) and a lesion detection map from biparametric "
                "prostate MRI (T2W, ADC, high-b DWI) plus age and PSA. Not for diagnosis."
            ),
            "warnings": [] if m["trained"] else [UNTRAINED_WARNING],
            "inputs": {
                "images": ["T2W (axial)", "ADC", "high-b DWI (acquired or computed)"],
                "clinical": {"age_years": "optional", "psa": "ng/mL, optional"},
            },
            "outputs": [
                "case probability (Platt-calibrated, when the bundle carries calibration)",
                "gland volume (mL) and PSAD (ng/mL^2), measured by the model",
                "lesion candidates (confidence, volume)",
                "DICOM SEG + SR (TID 1500) on the DICOMweb route",
            ],
            "calibration": m.get("calibration"),
            "operating_points": m.get("operating_points", []),
            "preprocessing": m["preprocess"],
            "onnx_sha256": m["onnx_sha256"],
            "parity": m.get("parity"),
            "training_data": "PI-CAI public development folds 0-3 (CC BY-NC 4.0)",
            "weights_license": m.get("weights_license"),
            "code_license": "Apache-2.0",
            "code": m.get("code"),
            "documentation": "docs/MODEL_CARD.md, docs/DEPLOYMENT.md",
            "package_version": PACKAGE_VERSION,
            "disclaimer": DISCLAIMER,
        }


#: Multipart framing and the clinical JSON on top of the zip itself.
_BODY_OVERHEAD_BYTES = 1_000_000


def _route_template(app: FastAPI, request: Request) -> str:
    """The matched route's path template, or a constant: raw paths are client-controlled and
    could carry identifiers (e.g. a UID pasted into the URL)."""
    for r in app.router.routes:
        match, _ = r.matches(request.scope)
        if match == Match.FULL:
            return str(getattr(r, "path", "<route>"))
    return "<unmatched>"


def _early_reject(settings: Settings, request: Request) -> JSONResponse | None:
    """Reject /v1 requests without a valid token, and POST bodies that are too large or have no
    Content-Length, before the body is read."""
    if not request.url.path.startswith("/v1/"):
        return None
    rid = request.state.request_id
    token = settings.api_token
    if token is not None:
        auth = request.headers.get("authorization")
        if auth is None or not hmac.compare_digest(auth, f"Bearer {token}"):
            return _error(401, "UNAUTHORIZED", "missing or invalid bearer token", rid)
    if request.method == "POST":
        if "transfer-encoding" in request.headers:
            # chunked framing overrides Content-Length, so the size check below would not hold
            return _error(411, "LENGTH_REQUIRED", "Transfer-Encoding is not accepted", rid)
        length = request.headers.get("content-length")
        if length is None or not length.isdigit():
            return _error(411, "LENGTH_REQUIRED", "Content-Length is required", rid)
        if int(length) > settings.max_upload_mb * 1_000_000 + _BODY_OVERHEAD_BYTES:
            return _error(413, "PAYLOAD_TOO_LARGE", "request body exceeds the limit", rid)
    return None


def create_app(settings: Settings | None = None, *, pacs: PacsClient | None = None) -> FastAPI:
    """Build the app (settings from the environment when not given)."""
    service = Service(settings or Settings.from_env(), pacs=pacs)
    app = FastAPI(
        title="ProstateDx-MM inference service",
        version=PACKAGE_VERSION,
        description=DISCLAIMER,
        docs_url="/docs",
        redoc_url=None,
    )
    app.state.service = service

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request.state.request_id = uuid.uuid4().hex
        t0 = time.perf_counter()
        route = _route_template(app, request)
        try:
            # auth and size are checked before FastAPI parses (and spools) a multipart body
            early = _early_reject(service.settings, request)
            response = early if early is not None else await call_next(request)
        except Exception as e:  # last resort: never leak a stack trace
            log.error(
                "unhandled error",
                extra=log_fields(request=request.state.request_id, error=type(e).__name__),
            )
            response = _error(500, "INTERNAL_ERROR", "internal error", request.state.request_id)
        response.headers["X-Request-ID"] = request.state.request_id
        log.info(
            "request",
            extra=log_fields(
                request=request.state.request_id,
                route=route,  # the route template, never the client's raw path
                status=response.status_code,
                ms=round(1000 * (time.perf_counter() - t0)),
            ),
        )
        return response

    @app.exception_handler(ServiceError)
    async def service_error(request: Request, exc: ServiceError) -> JSONResponse:
        return _error(
            exc.status, exc.code, exc.message, request.state.request_id, exc.reasons, exc.details
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        details = [
            f"{'.'.join(str(p) for p in err.get('loc', ()))}: {err.get('msg', '')}"
            for err in exc.errors()
        ]
        return _error(
            422, "INVALID_INPUT", "invalid request", request.state.request_id, [], details
        )

    def authorize(authorization: Annotated[str | None, Header()] = None) -> None:
        token = service.settings.api_token
        if token is None:
            return
        if authorization is None or not hmac.compare_digest(authorization, f"Bearer {token}"):
            raise ServiceError(401, "UNAUTHORIZED", "missing or invalid bearer token")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    def ready() -> JSONResponse:
        if service.bundle is None:
            return _error(503, "NOT_READY", "model bundle not loaded", None)
        return JSONResponse(
            {"status": "ready", "model": service.bundle.name, "trained": service.bundle.trained}
        )

    @app.get("/v1/model-card", dependencies=[Depends(authorize)])
    def model_card() -> dict[str, Any]:
        return service.model_card()

    @app.post(
        "/v1/predict",
        dependencies=[Depends(authorize)],
        response_model=PredictionResponse,
        responses={422: {"model": ErrorResponse}, 413: {"model": ErrorResponse}},
    )
    def predict(
        request: Request,
        study: Annotated[UploadFile, File(description="zip of one study's DICOM files")],
        clinical: Annotated[str, Form(description="ClinicalInput as JSON")] = "{}",
    ) -> PredictionResponse:
        rid = request.state.request_id
        try:
            clin = ClinicalInput.model_validate_json(clinical)
        except ValidationError as e:
            details = [
                f"clinical.{'.'.join(str(p) for p in x['loc'])}: {x['msg']}" for x in e.errors()
            ]
            raise ServiceError(422, "INVALID_INPUT", "invalid clinical record", [], details) from e
        work = service.tempdir()
        try:
            upload = work / "upload.zip"
            limit = service.settings.max_upload_mb * 1_000_000
            size = 0
            with upload.open("wb") as f:
                while chunk := study.file.read(1 << 20):
                    size += len(chunk)
                    if size > limit:
                        raise ServiceError(413, "PAYLOAD_TOO_LARGE", "upload exceeds the limit")
                    f.write(chunk)
            dicom_dir = work / "dicom"
            dicom_dir.mkdir()
            n = safe_extract(
                upload,
                dicom_dir,
                max_bytes=service.settings.max_unzipped_mb * 1_000_000,
                max_members=service.settings.max_zip_members,
            )
            upload.unlink()
            log.info("upload extracted", extra=log_fields(request=rid, n_files=n))
            resp, _ = service.predict_folder(dicom_dir, clin, rid, want_dicom=False)
            return resp
        finally:
            shutil.rmtree(work, ignore_errors=True)

    @app.post(
        "/v1/predict/dicomweb",
        dependencies=[Depends(authorize)],
        response_model=PredictionResponse,
        responses={422: {"model": ErrorResponse}, 502: {"model": ErrorResponse}},
    )
    def predict_dicomweb(request: Request, body: DicomWebRequest) -> PredictionResponse:
        rid = request.state.request_id
        pacs = service.pacs()
        service.require_bundle()
        work = service.tempdir()
        try:
            try:
                n = pull_study(pacs, body.study_instance_uid, work / "dicom")
            except PacsError as e:
                raise ServiceError(502, "PACS_ERROR", str(e)) from e
            if n == 0:
                raise ServiceError(422, "QC_REJECTED", "study has no instances", ["MISSING_T2W"])
            resp, outputs = service.predict_folder(
                work / "dicom", body.clinical, rid, want_dicom=True
            )
            if not body.store:
                return resp
            try:
                push_instances(pacs, outputs)
            except PacsError as e:
                raise ServiceError(502, "PACS_ERROR", str(e)) from e
            seg, sr = outputs
            return resp.model_copy(
                update={
                    "stored": StoredInstances(
                        seg_sop_instance_uid=str(seg.SOPInstanceUID),
                        sr_sop_instance_uid=str(sr.SOPInstanceUID),
                    )
                }
            )
        finally:
            shutil.rmtree(work, ignore_errors=True)

    return app
