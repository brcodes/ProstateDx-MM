# Privacy and security — ProstateDx-MM

> **Research use only.** Not a medical device. The datasets used here are public and
> de-identified, but every pipeline is built as if its inputs could contain protected health
> information (PHI), because at a hospital they will.

Status: **draft** (WS7). Each control below is marked **in place** (code and tests exist on
`master`), **planned (WS6)** (owned by the serving workstream; specified in
`docs/DEPLOYMENT.md`), or **org-level** (stated, not something a code repository can
implement). This page is the threat model and the policy; `DEPLOYMENT.md` is the operational
how-to.

## 1. Data inventory

| Data | Where it lives | Identifiability | Licence / constraint | Controls |
|---|---|---|---|---|
| PI-CAI MHA images, labels, marksheet | `$PROSTATEDX_DATA` on the local NVMe; dev folds also on a Modal Volume | De-identified by the provider (no names, IDs are study keys) | CC BY-NC 4.0 | Never in git (hard rule 1); fold 4 locked in code (rule 2) |
| Prostate158 NIfTI | `$PROSTATEDX_DATA` only | De-identified by the provider | No data licence; redistribution prohibited (`LICENSES.md`) | Never uploaded to Modal; never redistributed; only aggregate metrics published; locked like fold 4 |
| ProstateX DICOM | `$PROSTATEDX_DATA` only | De-identified by TCIA; DICOM headers still carry UIDs and dates (shifted) | CC BY 3.0 | Treated as PHI-bearing: UIDs hashed in logs; demo-only |
| Derived arrays, predictions, weights, MLflow runs | `$PROSTATEDX_DATA`, Modal Volume | Per-study keys | Inherit CC BY-NC 4.0 | Never in git; `.gitignore` + pre-commit `check_no_data.py` + CI |
| Service requests (DICOM zip, DICOMweb pulls, age, PSA) | Container memory and tmpfs only | **Assumed PHI** | — | §3 |

## 2. Threat model (STRIDE-style, for the serving container)

| Threat | Example | Control | Status |
|---|---|---|---|
| Information disclosure via logs | Patient name, MRN, birth date or a raw StudyInstanceUID in a log line or error | Structured JSON logging; identifiers pass through `utils.logging.safe_id()` (salted SHA-256, salt from `PROSTATEDX_LOG_SALT`); no stack traces in HTTP responses | `safe_id` **in place**; response policy **planned (WS6)** |
| Information disclosure via outputs | SEG/SR copying more header fields than needed | SEG/SR copy only the patient/study module attributes DICOM requires to link them to the source study (highdicom) | **planned (WS6)** |
| Disclosure via storage | Uploaded studies left on disk | Stateless processing; temporary files in tmpfs, deleted after each request; retention configurable, default none | **planned (WS6)** |
| Exfiltration | Container calling out to the internet | No outbound calls except the configured PACS; no telemetry (MLflow telemetry off in `prostatedx/__init__.py`) | telemetry off **in place**; egress policy **planned (WS6)** |
| Spoofing / unauthorised use | Anyone on the network calling `/v1/predict` | Token auth on every endpoint except health checks | **planned (WS6)** |
| Tampering with the model | Swapped weights | Model hash reported in every response and SR; weights loaded read-only; image signed or digest-pinned | **planned (WS6)** |
| Tampering with inputs | Mis-mapped series, wrong units | QC gate with reason codes (`preprocess.qc.Reason`); sequence maps versioned per site | QC gate **in place**; API mapping **planned (WS6)** |
| Supply chain | Vulnerable or unexpectedly licensed dependency | `uv.lock` pinning; SBOM (syft) and vulnerability scan (trivy) in CI; serving image without CUDA wheels | lockfile **in place**; SBOM/trivy **planned (WS6)** |
| Elevation of privilege | Container escape via root process | Non-root user, read-only root filesystem except tmpfs, dropped capabilities | **planned (WS6)** |
| Denial of service | Huge or malformed zip | Upload size limit, per-request timeout, zip-bomb checks | **planned (WS6)** |
| Secret leakage | Modal / HF / MLflow tokens in git | Tokens only via env or `.env` (gitignored); `~/.modal.toml` mounted, never copied | **in place** |

## 3. PHI handling rules (development and service)

1. **Logs:** only salted hashes of identifiers, request IDs, timings, reason codes and model
   version. Never names, IDs, dates, accession numbers, UIDs, free-text descriptions or pixel
   data. Applies to library code too (hard rule 9; no `print` in library code).
2. **Minimum necessary:** the service reads the series it needs (T2W, DWI/ADC per the site
   sequence map) and the attributes needed for geometry and QC. Age is read from the request
   (or `PatientAge` if absent); no other demographic field is used.
3. **No retention by default.** Inputs are processed in memory/tmpfs and discarded. Any
   retention for audit or monitoring is an explicit, documented configuration choice.
4. **Research exports** (e.g. a QC montage for a bug report) go through a de-identification
   step following the DICOM PS3.15 Annex E Basic Application Level Confidentiality Profile, plus
   a PHI-header audit that fails on any remaining identifying attribute. **planned (WS6)**,
   with unit tests on synthetic headers.
5. **Prostate158 per-case outputs** never leave `$PROSTATEDX_DATA`; only aggregate metrics are
   published (data-sharing prohibition).
6. **Cloud GPU (Modal):** only development-fold PI-CAI data is uploaded (`make
   modal-upload-data`, after an explicit ask). Locked test data and Prostate158 are never
   uploaded. No patient data of any other kind would ever be processed there without a BAA
   (§4).

## 4. Organisation-level obligations (stated, not implemented here)

These apply to a real deployment and are outside what a code repository can satisfy:

- **US — HIPAA.** PHI processed on behalf of a covered entity requires a Business Associate
  Agreement with every vendor that touches it (cloud, GPU, logging). The Security Rule requires
  risk analysis, access control, audit controls, integrity and transmission security;
  minimum-necessary use applies. Training on real patient data happens on premises or in a
  HIPAA-eligible environment under a BAA, never on a general-purpose account.
- **EU — GDPR.** Health data is special-category data (Art. 9): it needs a lawful basis and an
  Art. 9(2) condition, a DPIA for large-scale processing, data minimisation, and controller–
  processor agreements. Pseudonymised data is still personal data. The EU AI Act adds data-
  governance and logging duties for high-risk AI (see `REGULATORY_NOTES.md` §5).
- **Security of the product:** FDA expects cybersecurity in the quality system and premarket
  submission (FDA guidance *Cybersecurity in Medical Devices: Quality System Considerations and
  Content of Premarket Submissions*, final, June 2025 revision), including an SBOM; IEC
  81001-5-1 covers the secure health-software lifecycle.
- **Operational:** encryption at rest and in transit (TLS to PACS/DICOMweb), role-based access,
  audit logs retained per hospital policy, incident response, and vulnerability disclosure.

## 5. Verification

| Control | Test |
|---|---|
| No data files in git | `scripts/check_no_data.py` (pre-commit + CI), `tests/unit/test_check_no_data.py` |
| Locked folds cannot be read | `tests/unit/test_test_lock.py`, `tests/unit/test_external.py` |
| `safe_id` never contains the raw value and is stable | `tests/unit/test_logging.py` |
| No PHI in service logs or errors; SEG/SR attribute whitelist; Annex E export; tmpfs cleanup | **planned (WS6)**: tests to be listed in `docs/DEPLOYMENT.md` |
