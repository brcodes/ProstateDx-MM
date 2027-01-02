# Deployment: inference service and PACS sandbox (WS6)

> **Research use only.** Not a medical device, not clinically validated. Until GATE 5 passes
> there are **no trained weights**: everything below runs with an *untrained* random-init
> bundle, and every response, SEG and SR says so.

Status: **provisional** (built ahead of GATE 5 on synthetic DICOM; see `docs/STATUS.md`).
Nothing here has been run against real ProstateX DICOM or a real Orthanc yet; the first
`make serve && make demo` on the Mac is the first such run.

## Pieces

| Piece | Where | What it does |
|---|---|---|
| ONNX export | `prostatedx.export` | A checkpoint export must be given the training data's complete preprocessing settings (`--preprocess`, a sidecar or config JSON; every field required), so the bundle can't silently carry defaults. Exports the network (eval mode, sigmoid outputs) to ONNX with the torch.export-based exporter (opset 18), checks torch-vs-ONNX Runtime parity on 2 probes (PSA present and missing), writes `bundle.json` |
| Model bundle | folder with `model.onnx` + `bundle.json` | ONNX sha256, preprocessing config + version, calibration (Platt `a`, `b`) and operating points (null/empty until fitted on OOF predictions), lesion-extraction threshold, parity report, weights license (CC BY-NC 4.0), code SHA, `trained` flag |
| Service | `prostatedx.serve` (FastAPI + ONNX Runtime CPU) | The endpoints below. No torch: the serve image installs only the `serve` dependency group |
| Serve image | `docker/Dockerfile` target `serve` | `python:3.12-slim`, non-root (uid 10001), runs with a read-only root filesystem and a tmpfs `/tmp` |
| Sandbox | `compose.yaml` | `orthanc` (`orthancteam/orthanc:26.12.0`, DICOMweb + OHIF plugins) + `api`; `demo` profile |

## The one preprocessing path

Both predict endpoints end in the same call chain:

```
DICOM folder (unzipped upload | WADO-RS pull written to a temp folder)
  -> prostatedx.io.dicom.read_dicom_study      (site sequence map; picai_prep DICOM reader)
  -> prostatedx.preprocess.pipeline.preprocess_study(crop="two_pass")   # QC gate here
  -> ONNX Runtime (bundle)                      # gland head = pass-1 crop predictor too
  -> report_guided_annotation.extract_lesion_candidates   # PI-CAI lesion convention
  -> JSON response  [+ highdicom SEG + SR -> STOW-RS]
```

Nothing in `serve/` re-implements preprocessing (CLAUDE.md hard rule 8). The bundle carries the
preprocessing config the model was trained with, and the service refuses a bundle whose
preprocessing version differs from the code's.

## Endpoints

All `/v1` routes need `Authorization: Bearer $PROSTATEDX_API_TOKEN`. The service refuses to
start without a token unless `PROSTATEDX_ALLOW_NO_AUTH=1` (tests only).

| Route | Body | Returns |
|---|---|---|
| `GET /health` | – | `{"status": "ok"}` (liveness) |
| `GET /ready` | – | 200 when the bundle is loaded and its hash verified, else 503 `NOT_READY` |
| `GET /v1/model-card` | – | Structured model facts from the bundle (intended use, inputs/outputs, calibration, license, code SHA, warnings) |
| `POST /v1/predict` | multipart: `study` = zip of one study's DICOM; `clinical` = JSON `ClinicalInput` | `PredictionResponse` |
| `POST /v1/predict/dicomweb` | JSON `{"study_instance_uid", "clinical", "store": true}` | `PredictionResponse` + the SOP Instance UIDs of the stored SEG and SR |

`ClinicalInput` (Pydantic v2, extra fields rejected):

| Field | Unit / range | Missing |
|---|---|---|
| `age_years` | years, 18–110 (flag `AGE_ATYPICAL` outside 40–90) | allowed, flag `AGE_MISSING` |
| `psa.value`, `psa.unit` | `ng/mL`, or `ug/L` (same value, flag `PSA_UNIT_CONVERTED`); 0–10,000 (flag `PSA_ATYPICAL` > 100) | allowed (`psa: null`): the model's missing-PSA path, flag `PSA_MISSING`, `psad_ng_ml2: null` |
| `sequence_map` | name of `configs/sequence_maps/<name>.yaml` | service default (`prostatex`) |

The atypical-value bands are plausibility bands, not the training distribution; the model card
will report the training distribution after GATE 5.

`PredictionResponse`: `case.probability` (Platt-calibrated; `null` while the bundle has no
calibration), `case.uncalibrated_score` (sigmoid of the logit, not a probability),
`case.risk_categories` (one per pre-specified operating point), `gland_volume_ml` and
`psad_ng_ml2` (model-measured), `lesions` (id, confidence, volume mL, LPS centroid mm),
`inputs_used`, `qc.warnings`, `model` (name, trained, ONNX sha256, preprocessing version, code
SHA, weights license), `warnings` and `disclaimer`.

### Errors

Every non-2xx response is `{"error": {"code", "message", "reasons", "details", "request_id"}}`;
no stack traces leave the process.

| HTTP | `code` | When |
|---|---|---|
| 401 | `UNAUTHORIZED` | missing or wrong bearer token |
| 411 | `LENGTH_REQUIRED` | a POST to `/v1` without Content-Length or with Transfer-Encoding (chunked uploads are refused, so the size limit holds before the body is read) |
| 413 | `PAYLOAD_TOO_LARGE` | upload > `PROSTATEDX_MAX_UPLOAD_MB`, archive expands > `PROSTATEDX_MAX_UNZIPPED_MB`, or > 20,000 members |
| 422 | `INVALID_INPUT` | schema violation (unit, range, unknown field, malformed JSON or UID) |
| 422 | `BAD_ARCHIVE` | not a zip; member paths that escape the folder; symbolic links |
| 422 | `UNKNOWN_SEQUENCE_MAP` | no such site map |
| 422 | `QC_REJECTED` | the input QC gate failed; `reasons` holds the codes from `docs/PREPROCESSING.md`, e.g. `MISSING_ADC`, `MISSING_HBV`, `NOT_AXIAL`, `FOV_MISMATCH`, `ADC_UNITS_UNKNOWN`, `SLICE_TOO_THICK`, `NON_UNIFORM_SLICES` |
| 502 | `PACS_ERROR` | WADO-RS or STOW-RS failed |
| 503 | `NOT_READY` / `NOT_CONFIGURED` | no bundle loaded / no DICOMweb URL set |

QC *warnings* (`SEQUENCE_MAP_UNVERIFIED`, `HBV_COMPUTED`, `HBV_LOW_B`, `ADC_UNITS_CONVERTED`,
`GLAND_NOT_FOUND`, `CROP_TRUNCATES_GLAND`, `REPEATED_T2W`, …; full list in
`docs/PREPROCESSING.md`) do not reject; they are returned in `qc.warnings`.
`REPEATED_T2W` means the study holds more than one T2W series that fits the site map (a
repeated acquisition, often after motion) and the reader chose one by its tie-breakers. PI-CAI's
curated choice between such repeats is undocumented and no header rule reproduces it
(ADR-0012), so the service does not claim to pick the repeat a radiologist would: it flags the
study, and the SR's source-series reference shows which series was analysed. The SR carries
every QC warning code as a text item (private code `99PDX` `QCWARN`), so a reader in the PACS
sees the same flags as the HTTP response.
The ProstateX map is `verified: true` since the real DICOM↔MHA conformance test passed (20 Dec
2026, GATE 2), so ProstateX responses no longer carry `SEQUENCE_MAP_UNVERIFIED`; a new site's
map carries it until that site's own check passes.

**Known limitation: choice between repeated T2W series.** In the passing conformance run, 54
compared ProstateX studies held repeated T2W series; the reader picked the same repeat as
PI-CAI's curated MHA in 32 of 54 (PI-CAI's pick was the first acquired in 26, the last in 27,
in between in 1; `summary.selection` in `$DATA/conformance/prostatex/report.json`, code
`a90a9bc`). Conversion of the chosen series is exact; which series to read is a clinical choice,
hence the `REPEATED_T2W` flag.

## DICOM outputs

Written with highdicom 0.29.1 (`prostatedx.serve.dicom_out`), both marked
`RESEARCH ONLY` (and `UNTRAINED` for a random-init bundle) in SeriesDescription:

- **SEG** (BINARY, series 9901): segment 1 = prostate gland (SCT 41216001), segments 2.. = lesion
  candidates (SCT 52988006) in descending confidence, labels include the confidence. Segments
  are independent planes and may overlap, so a lesion inside the gland leaves the gland mask
  whole. Labels
  are mapped from the crop grid back to the original T2W grid (nearest neighbour), and each
  frame is matched to its source T2W instance by ImagePositionPatient (unit-tested by decoding
  the SEG and comparing frame by frame).
- **SR** (Comprehensive 3D SR, TID 1500, series 9902): a case group with probability of cancer
  (DCM 111047; or a private uncalibrated-score code when the bundle has no calibration),
  model PSAD and a disclaimer text item; a volumetric group for the gland (volume, mL) and one
  per lesion (volume, mL, and detection confidence), each referencing its SEG segment.
  `CompletionFlag = COMPLETE`, `VerificationFlag = UNVERIFIED`. Codes without a standard
  equivalent use the private scheme `99PDX`.

Identifiers (CLAUDE.md rule 9): highdicom copies the Patient and General Study modules from the
source images; `dicom_out.minimize_identifiers` then keeps only the linking attributes
(PatientID, IssuerOfPatientID, StudyInstanceUID, AccessionNumber, StudyID), empties the required
Type 2 ones (PatientName, PatientBirthDate, PatientSex, StudyDate, StudyTime,
ReferringPhysicianName), removes every other Patient-group (0010,xxxx) attribute (other names, mother's birth name, address, age, ...) by allowlist, and removes study-level people/place attributes (referring-physician identification and contact details, physicians of record, institution). A viewer therefore shows
the results without a patient name; the PACS files them by PatientID and StudyInstanceUID. The
source datasets are not modified (tested).

## Privacy and security controls

- Mixed inputs: if the selected series do not share one StudyInstanceUID and PatientID, the
  study is rejected with `MIXED_STUDIES` (compared in memory, never logged).
- Logs: structured JSON, request IDs and salted hashes only (`utils.logging.safe_id`, salt
  `PROSTATEDX_LOG_SALT`); no names, IDs, dates or UIDs. Uvicorn's access log is off; the
  service's own middleware logs the matched route *template* (never the raw path, which a client
could fill with an identifier), status and duration. A unit test checks that patient
  attributes and the StudyInstanceUID appear in neither the response nor the logs.
- Uploads are flattened into a per-request temp folder under `/tmp` (tmpfs in the container)
  and deleted when the request ends, success or failure. Nothing is retained.
- Archive safety: the token and the declared Content-Length are checked before the multipart
  body is parsed (no Content-Length, or any Transfer-Encoding: 411), then no absolute or `..` member paths, no symlinks,
  size and member-count limits, member sizes re-checked while extracting.
- One outbound destination: the configured DICOMweb URL.
- Container health check calls `/ready`, so `make serve --wait` fails when the bundle did not
  load.
- Container: non-root, read-only root filesystem, `cap_drop: ALL`, `no-new-privileges`, ports
  bound to 127.0.0.1; secrets only from `.env` (gitignored).
- CI (`docker-serve` job): builds the image, runs it read-only and non-root against a tiny
  untrained bundle, calls `/ready` and `/v1/predict`, asserts torch is absent, writes an SPDX
  SBOM (syft) and a trivy report. Trivy is report-only for now (`exit-code: 0`) because base-image
  CVEs without fixes would block unrelated PRs; make it blocking for HIGH/CRITICAL before any
  image is pushed to GHCR.
- CI (`docker-dev` job): builds the dev/training image and re-runs the unit tests inside it.
  On a PR whose every changed file is on a short allowlist of things the image never builds or
  runs (`docs/`, `notebooks/`, `CLAUDE.md`, `LICENSE`, `.gitignore`,
  `.pre-commit-config.yaml`, `.env.example`), its steps are skipped and the job passes, so the
  required check still reports. Any other change (code, tests, manifests, lockfile,
  `README.md`, Docker, CI, a new file) runs it in full, and so does every push to master.

## Running it (Mac)

One-time: add to `.env` `PROSTATEDX_API_TOKEN` and `ORTHANC_PASSWORD` (e.g.
`openssl rand -hex 24`), then fetch some ProstateX DICOM (`make data-fetch-prostatex`).

```bash
make export-dummy     # dev image: untrained full-size bundle -> $PROSTATEDX_DATA/models/dummy-untrained
                      # (re-run after any PREPROCESS_VERSION bump: the service refuses a bundle made
                      #  with another preprocessing version, e.g. 1.1.0 bundles under 1.2.0)
make serve            # builds the serve image; checks the bundle from inside a container (the Mac
                      # Terminal may not read the data drive); starts orthanc + api; waits until healthy
make demo             # 1 ProstateX study -> Orthanc -> /v1/predict/dicomweb -> SEG + SR back
make demo ARGS="--limit 3"
make serve-logs
make serve-down       # ARGS=-v also deletes the Orthanc volume
```

Then open Orthanc Explorer at <http://localhost:8042/ui/app/> or the OHIF viewer at
<http://localhost:8042/ohif/> (user `orthanc`, the password from `.env`) and look for the
`ProstateDx-MM SEG` and `SR` series in the study. To serve another bundle:
`make serve PROSTATEDX_MODEL_HOST_DIR=/path/to/bundle`.

`make demo` logs the wall time from upload to SEG + SR stored per study. That is the GATE 6
measurement (SEG + SR in < 10 min on a fresh machine following the README); report it only
from a logged run, with real weights.

## To verify on the first real run

These were set from documentation, not exercised, because the cloud sessions cannot run Docker
or reach Docker Hub:

1. The Orthanc environment variables (`DICOM_WEB_PLUGIN_ENABLED`, `OHIF_PLUGIN_ENABLED`,
   `ORTHANC__OHIF__DATA_SOURCE=dicom-web`, `ORTHANC_PASSWORD`) and the `/probes/test-aliveness.py`
   health check, taken from `orthanc-server/orthanc-builder` (`plugins-def.json`,
   `generateConfiguration.py`, `test-aliveness.py`, release notes for 26.12.0).
2. That OHIF shows the SEG overlay and the SR measurements.
3. Pin `orthancteam/orthanc` and `python:3.12-slim-bookworm` by digest
   (`docker buildx imagetools inspect <image>:<tag>`).
4. CPU latency of the full-size model on the Mac mini (plan target: < 60 s per study end to end,
   including DICOM decode and the two-pass crop). The two-pass crop runs the network up to 3
   times plus the final pass.

## Known limits

- The untrained bundle uses lesion extraction `dynamic-fast`: the evaluation's `dynamic`
  threshold loops over every blob of a noise map and takes minutes. Trained bundles use the
  evaluation's threshold (`evaluate.detection.EXTRACTION_THRESHOLD`), so served lesions match
  scored lesions.
- Requests are processed one at a time (ONNX Runtime already uses all cores); a second request
  waits.
- WADO-RS pulls the whole study, including series the sequence map will ignore (e.g. DCE).
  A QIDO-filtered pull is a possible optimisation.
- `/v1/predict/dicomweb` sends no PSA from the PACS: clinical values come from the request (the
  demo sends PSA as missing, because ProstateX DICOM carries none).
- Not done yet (needs B's go-ahead or GATE 5): weights on Hugging Face, images on GHCR, a GitHub
  Release / Zenodo DOI (CLAUDE.md rule 13).
