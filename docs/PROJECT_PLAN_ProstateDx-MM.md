# ProstateDx-MM — Project Plan

**One-line pitch:** A multimodal deep-learning model that takes a biparametric prostate MRI (T2W, DWI/high-b, ADC) plus the patient's PSA and age, measures the gland volume itself, computes PSA density, and estimates the probability of clinically significant prostate cancer (csPCa, ISUP ≥ 2). It also outputs a lesion detection map. It ships as a containerized, PACS-connectable inference service that accepts raw DICOM. It is evaluated on a locked internal fold (PI-CAI fold 4) and on a locked external cohort from a different country and hospital (Prostate158).

> Research use only. Not a medical device. Not for clinical decision-making.

---

## 0. Why this project (the hiring-manager logic)

| Hiring manager asks | This project answers with |
|---|---|
| "Can you handle real clinical MRI, including DICOM?" | Multi-sequence bpMRI from 3 Dutch centers, 7 scanners, 2 vendors. Cross-sequence resampling. A DICOM-native inference path with configurable sequence mapping (the #1 real-world deployment headache in prostate MRI), verified against the training-format data for the same patients |
| "Do you understand the clinical problem?" | Prostate MRI gates biopsy decisions. PSA density is a guideline-endorsed biopsy criterion, especially for equivocal (PI-RADS 3) findings. The model reproduces the clinical reasoning: image evidence plus PSA scaled by gland volume |
| "Is multimodality real or decorative?" | Real. In the public marksheet, PSA density alone gives AUROC ≈ 0.77 for csPCa, while PSA alone gives ≈ 0.63. Ablations quantify the gain over image-only, with a pre-specified PI-RADS-3 analysis where PSAD matters most clinically |
| "Can you avoid leakage and make honest claims?" | Patient-disjoint official folds, an internal test fold locked in code, a pre-registered statistical analysis plan, explicit leakage traps in the marksheet (§2.3), and a locked external test from another country and hospital (Prostate158), evaluated once |
| "Can you use modern tooling and fast compute professionally?" | MONAI, PI-CAI's official evaluation tooling, infrastructure-as-code GPU jobs on Modal, MLflow, ONNX export, and a Grand Challenge-format algorithm container (tested locally) |
| "Can it be deployed at a hospital?" | Docker Compose with Orthanc (an open-source PACS). DICOMweb in; DICOM SEG (detection map) + DICOM Structured Report out. CPU inference, input QC with rejection, no PHI in logs |
| "Do you know the regulatory and reporting landscape?" | Intended use, model card, ISO 14971-style hazard table, FDA GMLP/PCCP-aware change plan, TRIPOD+AI and CLAIM checklists |

---

## 1. Verified facts that shape the design (checked 16 Dec 2026)

Checked against primary sources (repos, data records, challenge pages; see §10). WS0 re-confirms them programmatically into `docs/DATA.md` and `docs/LICENSES.md`.

### 1.1 Dataset: PI-CAI Public Training and Development Dataset

- **Contents:** 1,500 bpMRI studies from 1,476 patients, acquired 2012–2021 at three Dutch centers. Per center: RUMC 800, ZGT 350, PCNN 350. Siemens and Philips scanners.
- **Labels:** 425 csPCa-positive studies and 1,075 negative (benign or ISUP 1).
- **Images:** Zenodo record 6624726 (DOI 10.5281/zenodo.6624726). Five fold-zips, roughly 30 GB in total. MHA format, converted from the original DICOM with `picai_prep`. Sequences: axial, sagittal and coronal T2W; ADC; high-b DWI ("HBV").
- **Labels and clinical data:** GitHub `DIAGNijmegen/picai_labels`.
- **License:** images and labels are **CC BY-NC 4.0** (non-commercial). Model weights we publish inherit that restriction. The code we write is Apache-2.0.
- **ProstateX overlap:** the dataset includes 328 ProstateX cases. The maintainers recommend not combining it with the ProstateX dataset for training.

### 1.2 Clinical marksheet (`clinical_information/marksheet.csv`)

Columns: `patient_id, study_id, mri_date, patient_age, psa, psad, prostate_volume, histopath_type, lesion_PIRADS, lesion_GS, lesion_ISUP, case_ISUP, case_csPCa, center`.

Profiled values:

| Field | Missing (of 1,500) | Median | Single-variable AUROC for csPCa |
|---|---|---|---|
| age | 0 | 66 | 0.62 |
| PSA (ng/mL) | 40 | 8.5 | 0.63 |
| PSAD (ng/mL²) | 451 | 0.14 | **0.77** (n = 1,049) |
| prostate volume (mL) | 27 | 57 | 0.36 (larger gland → lower risk) |

Notes:
- PSA and volume are taken from the radiology report. Volume is usually the ellipsoid estimate.
- Reported PSAD correlates only r ≈ 0.66 with PSA/volume, owing to reporting approximations. PSA and volume are both present for 1,439 studies.

### 1.3 Annotations

- **Human-expert lesion delineations now cover all 1,500 cases:** the original 1,295, plus 205 added in July 2025 (Pooch et al., 2025).
- AI-derived whole-gland masks (Bosma22b) exist for all cases. Zonal delineations are available too.
- **Routine-practice PI-RADS scores were released on 13 July 2026.** The maintainers state they come from a convenience sample and **must not be used to benchmark AI systems.** We use them only for stratification (§2.6).
- **Reference standard:**
  - Positives are histologically confirmed ISUP ≥ 2.
  - Negatives are confirmed either by histology (ISUP ≤ 1) or by MRI alone (PI-RADS ≤ 2, no biopsy), without follow-up.
  - Some negatives are therefore unverified by pathology (partial verification bias); report this as a limitation.

### 1.4 Official splits and evaluation tooling

- **Splits:** `picai_baseline` ships 5 official folds. We checked them: they are **patient-disjoint**, of ≈ 300 studies each, with ≈ 77–90 positives per fold and balanced centers.
- **Evaluation:** `picai_eval` (Apache-2.0) computes case-level AUROC, lesion-level AP, and the challenge ranking score `(AUROC + AP)/2`. Inputs are detection maps (non-overlapping 3D connected components, each carrying one confidence) plus a case-level likelihood. It also implements the challenge's permutation test.
- **Preprocessing:** `picai_prep` (Apache-2.0) converts DICOM archives to MHA (`dcm2mha`, driven by a sequence-mapping config) and MHA to nnU-Net format. The baseline U-Net resamples to 3.0 × 0.5 × 0.5 mm and center-crops 20 × 256 × 256.

### 1.5 Independent evaluation still available

- The **Open Development Phase – Tuning leaderboard** (about 100 hidden cases) and **Testing leaderboard** (the 1,000-case hidden testing cohort, testing by request only) exist, but **this project does not use them** (ADR-0006, 17 Dec 2026). Grand Challenge verifies accounts before allowing algorithm submissions, and as an unaffiliated researcher the author cannot get that verification.
- The Grand Challenge algorithm interface passes a **"Clinical Information Prostate MRI" JSON** alongside the T2W, ADC and HBV images. We still build a container that follows this interface as an optional artifact, tested locally on fixtures only, so the model *could* be scored there by someone with access.
- Context: in the PI-CAI study (Lancet Oncology 2024), an AI ensemble trained on the much larger *private* set reached AUROC 0.91 on the reader-study subset, against 0.86 for radiologists. Our public-data model will be compared with the **public-data baselines**, not with that ensemble.

### 1.6 External DICOM data

- **ProstateX** is on TCIA/IDC as DICOM (T2W, DWI, ADC). It overlaps the PI-CAI training data, so it is **not an external test**. Its value here is as:
  - a DICOM conformance test: same patients, DICOM path vs MHA path
  - realistic demo data for the PACS integration
- No public, non-overlapping bpMRI dataset combines DICOM, PSA and histology. External validation therefore comes from Prostate158 (below); the PI-CAI hidden cohort is not available to this project (§1.5).
- **Prostate158** is the project's **external test** (§2.6):
  - 158 bpMRI studies (T2W, DWI, ADC) from Charité Berlin (Germany), acquired 2016–2020 on two Siemens 3T scanners.
  - Every patient went on to biopsy or surgery, so cancerous lesions are histology-confirmed.
  - Distributed as NIfTI on Zenodo: training 139 studies (record 6481141), test 19 studies (record 6592345). The data article is CC BY 4.0.
  - **No PSA**, so it tests the image-only path, which modality dropout makes possible.
  - Its lesion annotations follow a different convention from PI-CAI's ISUP ≥ 2 delineations; reportedly only PI-RADS ≥ 4 lesions are annotated.
  - WS0 must confirm: the dataset license, how a case-level csPCa (ISUP ≥ 2) label can be derived, the number of positives, and the DWI b-values (for HBV).
  - Checked 17 Dec 2026 against the data article (PMC9679750): 102 histology-verified PCa + 56 controls; grade groups only in aggregate (GGG1 11, GGG2 37, GGG3 24, GGG4 21, GGG5 9), no per-case ISUP; tumor masks for PI-RADS ≥ 4 lesions only; DWI kept at b = 1000 only; no data license, sharing prohibited. **An exact ISUP ≥ 2 case label is not derivable from the release**; the case label is decided in ADR-0007. Counts on the downloaded files come from `make data-facts`.

---

## 2. Design decisions

### 2.1 Clinical domain and dataset

- **Domain:** csPCa detection on biparametric prostate MRI in men with raised PSA or clinical suspicion. This is the target population of the PI-CAI baselines' model cards.
- **Dataset:** PI-CAI public 1,500 for development and the internal locked test. Prostate158 is the locked external test.
- **Why this over alternatives:** the clinical data is strongly predictive and clinically standard (PSA density); the labels are histology-anchored; the benchmark is established and has open tooling; and a public external cohort (Prostate158) is available without permission.

### 2.2 Task

- **Primary endpoint (case level):** csPCa (ISUP ≥ 2) present in the study → `case_csPCa`.
- **Secondary output (lesion level):** a 3D csPCa detection map in PI-CAI format, scored by `picai_eval` AP.
- **Challenge-comparable summary:** ranking score `(AUROC + AP)/2`.

### 2.3 Inputs

**Imaging:** axial T2W, ADC, and high-b DWI (HBV).
- ADC and HBV are resampled onto the T2W grid.
- In the DICOM path, if no acquired high-b series exists, HBV is computed from the available b-values (the same convention PI-CAI uses; verify against `picai_prep`).

**Clinical** (only what is known before the MRI is read; the "biopsy-decision" information set):

| Variable | Source in training | Source at inference |
|---|---|---|
| age | marksheet | request JSON or DICOM `PatientAge` |
| PSA (ng/mL), log-transformed | marksheet | request JSON (lab value) |
| **Gland volume (mL), measured by the model** | the model's own gland head | the model's own gland head |
| **PSA density, model-derived** = PSA / measured volume | computed in-graph | computed in-graph |
| Missing-PSA flag | derived | derived |

- **Why model-derived PSAD:**
  - It removes dependence on a radiologist's manual ellipsoid volume.
  - It fixes the 451 missing PSAD values.
  - It works on any site's DICOM without a radiology report.
  - It is exactly how the multimodality reaches the decision: the image supplies the denominator, the lab supplies the numerator.
- **Ablation:** use the report-based PSAD/volume (marksheet) instead of the model-derived values.

**Leakage traps in the marksheet (never inputs):**
- `histopath_type`: missing *means* a negative MRI, so it encodes the label.
- `lesion_PIRADS`: the radiologist's read of the same images; also excluded by the maintainers' benchmarking caveat.
- `lesion_GS`, `lesion_ISUP`, `case_ISUP`: these are the outcome.
- `mri_date`.
- `center`: recorded for subgroup and site analyses, not an input.
- The marksheet's `prostate_volume` and `psad`: ablation only, never in the primary model.

### 2.4 Model (the one model): ProstateDx-MM

> **Changed by ADR-0015 (31 Dec 2026):** the case score comes from logistic equations on the image-only network's lesion map, with and without clinical data. The
> learned fusion head below is the comparison.

One network with three heads:

```
bpMRI (T2W, ADC, HBV on T2W grid) ─► 3D U-Net (MONAI DynUNet, nnU-Net-style config)
     ├─► Head A: csPCa lesion segmentation ─► detection map (picai_eval lesion extraction)
     ├─► Head B: whole-gland segmentation ─► gland volume (mL) ─► PSAD = PSA / volume
     └─► bottleneck features + lesion-map summary (max prob, top-lesion volume, # candidates) ─► z_img

Clinical [age, log PSA, model PSAD, gland volume, missing flags] ─► small MLP ─► z_clin
[z_img ‖ z_clin] ─► fusion MLP ─► case-level logit ─► post-hoc calibration ─► P(csPCa)
```

- **Head A (lesion):** supervised with the human-expert csPCa delineations, binarized at ISUP ≥ 2. Loss: Dice + focal cross-entropy, the PI-CAI baseline style.
- **Head B (gland):** supervised with the Bosma22b AI whole-gland masks. They are AI-derived, so validate them against the human zonal/whole-gland delineations where available, and report gland-volume agreement (Bland–Altman) against the marksheet's reported volume.
- **Case head:** fusion of image and clinical embeddings. The gland volume enters PSAD through a non-trainable division, so the model's PSAD is an inspectable number.
- **Modality dropout** on the clinical branch (p ≈ 0.3) during training. The service still works without PSA and reports which inputs it used.
- **Lesion-level clinical modulation (ablation, stretch):** rescale each detection's confidence by a logistic model of (lesion confidence, PSAD). This tests whether clinical data improves AP, not just AUROC.
- **Calibration:** Platt scaling on out-of-fold predictions.

**Comparators (not "the model"):**
1. **Clinical-only:** logistic regression on age, log PSA, PSAD (report-based and model-derived variants). The "PSAD rule" sits here too: thresholds 0.15 and 0.20.
2. **Image-only:** the same network with the clinical branch removed.
3. **PI-CAI public baselines:** the official nnU-Net / U-Net baselines trained on the public data. Run their public weights locally on the internal locked fold (and Prostate158) if licensing and weights allow (verify). Their published hidden-cohort numbers are cited as context only, never as a head-to-head comparison, since we have no score on that cohort.
4. **No AI-vs-radiologist headline.** PI-RADS is used only to *stratify* results (below), per the maintainers' caveat.

**Ablations:**
- clinical branch on/off (= multimodal vs image-only)
- model-derived vs report-based PSAD
- with vs without the gland head
- lesion-level clinical modulation
- spacing 3.0 × 0.5 × 0.5 vs native-dominant variants
- crop strategy: gland-centered vs center crop

### 2.5 Preprocessing (one code path for training and serving)

1. **Read:**
   - Training: MHA (PI-CAI).
   - Serving: DICOM series → selected by the **site sequence-mapping config** (SeriesDescription / ImageType / b-value tags; `picai_prep`'s `dcm2mha` config format), then converted with the **same** `picai_prep` routines into the same in-memory images. The output of this step is the shared interface.
2. **Sequence QC:** required sequences present; axial orientation; ADC and HBV cover the T2W field of view; slice thickness ≤ 4 mm; sane ADC value ranges (units vary by vendor, so detect and normalize). Failures get reason codes.
3. **Resample** ADC and HBV onto the T2W grid, then all to **3.0 × 0.5 × 0.5 mm** (z, y, x): linear for images, nearest for masks.
4. **Gland-centered crop:**
   - Training: center the 20 × 256 × 256 crop on the whole-gland mask centroid.
   - Inference: a two-pass approach. Pass 1 runs on a center crop to get the gland mask; pass 2 recrops on its centroid.
   - The center crop alone is an ablation; the baseline's center-crop assumption fails for off-center glands.
5. **Intensity:** per-sequence, per-study z-score normalization (nnU-Net style for MRI), after clipping at the 0.5–99.5 percentiles. Verify on scanners: ADC from different vendors may need unit harmonization *before* any normalization.
6. **Store:** compressed NIfTI per study, plus a JSON sidecar: study_id, source format (MHA or DICOM), DICOM SeriesInstanceUIDs when applicable, original spacings, vendor and field strength if known, preprocessing code version (git SHA), and the sha256 of the arrays.

**Parity tests:**
- Train/serve tensor parity: CI asserts identical hashes on fixture data.
- **DICOM ↔ MHA conformance:** for ProstateX cases also present in PI-CAI, the DICOM-path tensors must match the MHA-path tensors within tolerance. Matching is by patient mapping if available, otherwise by image-content hash.

### 2.6 Splits and evaluation design

- **Locked internal test = official fold 4** (296 studies, 90 positive). The split file is committed with its sha256. Test data is loadable only when `PROSTATEDX_UNLOCK_TEST=1` is set **and** `docs/SAP.md` is committed and tagged `sap-v1`.
- **Development:** official folds 0–3 as 4-fold CV. Model selection and calibration use out-of-fold predictions.
- **Site shift:** leave-one-center-out CV within development (RUMC, ZGT, PCNN).
- **No PI-CAI leaderboard submissions** (tuning or testing; ADR-0006). The evidence is the locked internal fold plus the locked external test below, and the README says so plainly.
- **External test: Prostate158** (§1.6), the main independent check.
  - **Purpose:** a different country, hospital and scanner fleet, with no permission needed.
  - **Scope:** all 158 studies, as a locked external set. Never used for training, tuning, calibration or threshold selection. Covered by the same test lock and SAP as fold 4.
  - **What it validates (ADR-0007):** only what its reference standard supports, each named for what it is.
    1. **Gland segmentation (primary):** head B vs. the reader-1 expert zonal masks (union = whole gland). Dice, HD95, volume agreement (Bland–Altman). Externally validates the volume half of the PSAD pathway.
    2. **Lesion detection (primary):** detection of expert-annotated, histology-linked **PI-RADS ≥ 4** lesions (reader-1 ADC masks; reader 2 secondary and as an inter-reader ceiling). `picai_eval` AP and sensitivity at pre-specified FP/case. Not called csPCa detection.
    3. **Case-level (secondary, conditional):** only if the WS0 audit finds exactly 102 non-empty reader-1 tumor masks (= the article's histology-verified cancers), target *any-grade PCa with a PI-RADS ≥ 4 lesion vs. control*, AUROC with bootstrap CI and PI-CAI-fixed operating points. Otherwise no case-level external metric.
  - **Model:** the final all-1,500 model on the image-only path (no PSA), plus the image-only comparator.
  - **Never:** thresholds, calibration or tuning on Prostate158; head-to-head comparison with fold-4 numbers; calling any of it csPCa validation.
  - **Limitations to state:** n = 158, one center, two scanners (wide CIs); PI-RADS ≤ 3 cancers unannotated; aggregate-only grade groups including GGG1; b = 1000 DWI vs. higher-b HBV in PI-CAI (handling decided in WS2, fixed in the SAP); author-cropped images; data not redistributable.

**Metrics** (95% CIs from 2,000 patient-clustered bootstrap replicates, for fold 4 and Prostate158):
- Case level: AUROC, AUPRC, sensitivity and specificity at pre-specified operating points (90% and 95% sensitivity, set on out-of-fold predictions).
- Lesion level: AP via `picai_eval`; the ranking score.
- Paired comparisons: ΔAUROC multimodal vs image-only vs clinical-only (paired bootstrap; DeLong secondary). Across independently trained instances: the `picai_eval` permutation test.
- **Pre-specified multimodality analyses:**
  - ΔAUROC in the **PI-RADS 3 subgroup** (the clinical gray zone where PSAD drives biopsy decisions)
  - ΔAUROC by PSA availability
  - biopsies avoided at fixed sensitivity, vs the PSAD-rule comparator
- Calibration: reliability diagram, slope and intercept, Brier score.
- Clinical utility: decision curve analysis (net benefit across biopsy thresholds).
- Subgroups: center, age band, PSA band, gland-volume band, histopath type (outcome-defined, reported descriptively only), PI-RADS category (stratification only).
- **Gland head:** Dice vs reference masks; volume agreement vs the reported volume.

---

## 3. Compute strategy

### 3.1 What runs where

| Work | Where | Why |
|---|---|---|
| Coding, unit/integration tests, synthetic DICOM/MHA tests | Mac mini, inside Docker (linux/amd64) | PyTorch stopped shipping macOS x86 wheels after 2.2, so a native install on this Intel Mac is a dead end. The Docker dev image is also the deployment base image: free parity |
| Download all PI-CAI data (~30 GB) + preprocessing of all 1,500 studies | **Mac mini, overnight** | The data is small enough to own locally. Resampling and cropping is CPU work |
| ProstateX DICOM subset download (IDC, s5cmd) + conformance tests | Mac mini | Tens of GB at most; the subset needed for parity is smaller |
| Marksheet profiling, clinical-only baselines, OOF statistics, bootstrap | Mac mini | Tabular, small |
| Training bring-up (tiny crops, 2 batches) | Mac mini | Proves the loop before paying for GPU |
| Full training: 4-fold CV, ablations, final 5-fold refit | **Modal, 1× L40S (48 GB)** or A100-40GB | Real GPU work. Inputs are 3 × 20 × 256 × 256, so modest memory; throughput is the cost driver |
| Locked internal test inference | Modal L4 or Mac CPU | Small: 296 studies |
| Prostate158 external-test inference | Modal L4 or Mac CPU | Small: 158 studies |
| ONNX export validation, CPU latency benchmarks, Compose stack | Mac mini | The Mac doubles as a realistic "hospital CPU inference box" reference |

### 3.2 Why Modal (and how to stay portable)

- Python-native infrastructure-as-code: GPU jobs are defined in `infra/modal_app.py` and versioned in git, with per-second billing, no idle cost, and Volumes for datasets. Starter plan: $0/month with $30/month of free compute credits once a payment method is added.
- Indicative GPU rates (verify at launch): L4 ≈ $0.80/h, A10 ≈ $1.10/h, L40S ≈ $1.95/h, A100-40GB ≈ $2.10/h.
- **Portability rule:** Modal is only a launcher. Every job is `python -m prostatedx.<cmd> +experiment=<name>` inside the same Docker image, so it runs unchanged on AWS/GCP, Lambda, or an on-prem GPU node. The optional Grand Challenge-format container is a third consumer of that same image.
- The preprocessed dataset (~20–30 GB) is uploaded once to a Modal Volume.

### 3.3 Budget (cap: $500; target: ≤ $250)

| Item | Estimate |
|---|---|
| Upload of preprocessed data to a Modal Volume; storage for 2–3 months | $0–10 |
| Dev and ablation runs (~20 runs × 2–4 h on L40S) | $80–160 |
| Final 4-fold CV of the primary config + refit on all 1,500 for the final model | $30–60 |
| Locked-test inference, reruns, ONNX checks | $5–15 |
| Monthly free credits (2–3 months × $30) | −$60 to −$90 |
| Hugging Face, GHCR, GitHub Actions (public repo) | $0 |
| **Expected total** | **≈ $60–160** |

The headroom is deliberate. Spend it on more seeds (the permutation test needs several independently trained instances per method), not on bigger models.

Guardrails: a Modal workspace budget alert at $350, a `timeout` on every job, a `--dry-run` cost estimate before any job over 1 GPU-hour, and a cost ledger in `docs/COST_LEDGER.md`.

### 3.4 Local storage plan (256 GB internal + 1 TB external NVMe)

- External NVMe: `/Volumes/<nvme>/prostatedx/` holds:
  - the PI-CAI raw zips + extracted MHA (~60 GB)
  - preprocessed arrays (~25 GB)
  - the ProstateX DICOM subset
  - `picai_labels`, the MLflow store, and the out-of-fold predictions
- Internal SSD: the repo and Docker images (allot ~40 GB).
- Docker Desktop: give it all 6 cores and 20–24 GB of RAM, and bind-mount the NVMe.

---

## 4. Stack (pin exact versions in `uv.lock`, chosen in WS0)

| Concern | Choice |
|---|---|
| Language / env | Python 3.12, `uv` (lockfile), Docker multi-stage (dev / train-cuda / serve-cpu / grand-challenge) |
| DL | PyTorch 2.x, **MONAI** (DynUNet, transforms, losses, inferers), PyTorch Lightning |
| Config | Hydra (+ OmegaConf) |
| Prostate-MRI tooling | **`picai_prep`** (DICOM→MHA, resampling, cropping), **`picai_eval`** (metrics, lesion extraction, permutation tests); `picai_baseline` for official splits and comparators |
| Imaging I/O | SimpleITK, pydicom (+ pylibjpeg / gdcm decoders), **highdicom** (DICOM SEG and SR output) |
| Data access | Zenodo download with md5 verification (PI-CAI images); git submodule or pinned commit of `picai_labels`; `idc-index` + `s5cmd` (ProstateX DICOM) |
| Tabular / stats | pandas, scikit-learn, statsmodels; `dcurves` or an in-house tested implementation |
| Tracking / registry | **MLflow** (file or SQLite backend) |
| Export / serving | ONNX + ONNX Runtime (CPU EP), FastAPI, Pydantic v2, Uvicorn |
| PACS sandbox | **Orthanc** (Docker, DICOMweb plugin); OHIF viewer optional, for viewing SEG overlays |
| Challenge packaging | Optional Grand Challenge-format algorithm container (`evalutils`-style I/O, following the PI-CAI baseline containers), tested locally only |
| Quality | pytest, hypothesis, ruff, mypy, pre-commit, GitHub Actions |
| Supply chain | `syft` (SBOM), `trivy` (image scan), digest-pinned images, non-root containers |
| Release | Hugging Face Hub (weights under CC BY-NC 4.0 + model card), GHCR (images), GitHub Releases + Zenodo DOI, `CITATION.cff` |
| Stretch | MONAI Deploy App SDK (MONAI Application Package) |

---

## 5. Repository layout

```
prostatedx-mm/
├── CLAUDE.md                      # (= CLAUDE_ProstateDx-MM.md, renamed in the repo)
├── README.md                      # hiring-manager-first: what, results, 5-min quickstart
├── pyproject.toml / uv.lock
├── docker/
│   ├── Dockerfile                 # targets: dev, train (CUDA), serve (CPU, slim, non-root), gc (Grand Challenge)
│   └── compose.yaml               # orthanc + inference API (+ optional OHIF)
├── configs/                       # Hydra: data/, model/, train/, experiment/, serve/, sequence_maps/
├── src/prostatedx/
│   ├── data/                      # Zenodo fetch + md5, marksheet loader + leakage guard, splits, test-lock
│   ├── io/                        # MHA reader, DICOM series selection (site sequence maps), HBV computation
│   ├── preprocess/                # cross-sequence resampling, gland-centered crop, normalization, sidecars
│   ├── clinical/                  # schema, transforms, PSAD computation, missingness
│   ├── models/                    # DynUNet backbone, lesion head, gland head, fusion case head
│   ├── train/                     # Lightning module, datamodule, losses, callbacks
│   ├── evaluate/                  # picai_eval wrappers, bootstrap, calibration, DCA, subgroups, comparators
│   ├── explain/                   # detection-map overlays, PSAD contribution reports
│   ├── export/                    # ONNX export + parity check
│   ├── serve/                     # FastAPI app, DICOMweb client, SEG/SR writers, QC gate
│   ├── gc/                        # optional GC-format entrypoint (reads /input, writes /output); local tests only
│   └── utils/                     # seeding, provenance, PHI-safe logging
├── infra/modal_app.py
├── data_manifests/                # committed: study list, splits + sha256, Zenodo md5s, picai_labels commit
├── tests/                         # unit/, integration/, regression/, conformance/ (DICOM↔MHA)
├── notebooks/                     # figures only
└── docs/
    ├── PROJECT_PLAN_ProstateDx-MM.md (this file)
    ├── INTENDED_USE.md   DATA.md   LABELS.md   PREPROCESSING.md   SEQUENCE_MAPPING.md
    ├── MODEL_CARD.md     SAP.md    RESULTS.md  REPRODUCE.md       DEPLOYMENT.md
    ├── PRIVACY_SECURITY.md   REGULATORY_NOTES.md   TRIPOD_AI_CHECKLIST.md   CLAIM_CHECKLIST.md
    ├── LICENSES.md   COST_LEDGER.md
    └── adr/
```

---

## 6. Workstreams and gates (part-time ≈ 8–9 weeks)

Workstreams WS0–WS7 (formerly Phases 0–7) run **in parallel** where their inputs exist (ADR-0008). **Gates guard results and spend, not code:** reported numbers, GPU jobs beyond bring-up, the `sap-v1` tag, test unlocks and releases wait for the upstream gate; code, tests and docs may run ahead on synthetic data and are marked *provisional* in `docs/STATUS.md` until their upstream gate passes. A failed gate means the dependent provisional work is reworked or dropped and logged as sunk cost. All hard rules in CLAUDE.md are unchanged. Week numbers below are the original sequential estimate.

| WS | Can start code on | Results / spend wait for |
|---|---|---|
| WS0 Foundation | now | — |
| WS1 Labels & clinical baseline | labels repo (available) | GATE 0 |
| WS2 Imaging I/O & preprocessing | synthetic fixtures | GATE 0 (images) |
| WS3 Model & training | synthetic tensors, Mac bring-up | GATE 2 for real-data GPU runs |
| WS4 CV, ablations, SAP | WS3 code | GATE 3 |
| WS5 Locked evaluation | eval code on dev-fold OOF / synthetic | GATE 4 (`sap-v1`) for any unlock |
| WS6 Serving & deployment | dummy weights, synthetic DICOM | GATE 5 for real weights; release asks per rule 13 |
| WS7 Docs & presentation | anytime | GATE 5 for any reported result |

### WS0 — Foundation: scaffold and data (week 1)
- Repo scaffold, Docker dev image on the Mac, CI with lint and unit tests, pre-commit. Modal account with a budget alert, plus a "hello GPU" job running the same image.
- Download the PI-CAI images (md5-verified) and pin `picai_labels` to a commit.
- Download Prostate158 (training + test records, md5-verified). Without inspecting model-relevant content beyond the metadata needed, confirm the §1.6 open items:
  - license
  - case-level label derivation
  - number of positives
  - b-values
  
  Record the results in `DATA.md` and `LICENSES.md`, and commit the Prostate158 study list to the external manifest.
- `make data-facts` → `docs/DATA.md`:
  - marksheet profile: missingness, distributions, single-variable AUROCs
  - fold composition, re-verifying the patient-disjointness of the official splits
  - sequence and spacing inventory per center
  - gland-mask coverage
  - PI-RADS field coverage
- `docs/LICENSES.md`: PI-CAI CC BY-NC 4.0; picai tools Apache-2.0; ProstateX license (verify on TCIA); and the consequences for what we publish.
- ADRs:
  - ADR-0001: dataset and benchmark
  - ADR-0002: endpoint
  - ADR-0003: model-derived PSAD
  - ADR-0004: leakage-trap exclusions
  - ADR-0005: locked fold 4
  - ADR-0006: no PI-CAI leaderboard submissions; Prostate158 as the main external test
- **GATE 0 (WS0):** data complete and verified; the leakage guard is unit-tested; the Prostate158 open items (license, label derivation, positives, b-values) are answered in `DATA.md`.

### WS1 — Labels, splits, clinical baseline (week 2)
- Data loader with a **leakage guard**: the marksheet is loaded through a schema that physically drops the trap columns before anything reaches feature code.
- `docs/LABELS.md`: case labels, the lesion-label binarization (ISUP ≥ 2), the reference-standard caveats, and a TRIPOD-style flow diagram.
- Splits committed; the test lock is implemented and tested.
- Clinical-only logistic regression (report-based PSAD, plus a PSA-only variant) on development CV (Mac). First `RESULTS.md` entry (CV only).
- **GATE 1 (WS1):** the clinical-only CV AUROC is consistent with the §1.2 profile (sanity check of the pipeline).

### WS2 — Imaging I/O, preprocessing, DICOM conformance (weeks 2–3)
- `io/` + `preprocess/`, with tests:
  - synthetic MHA and DICOM fixtures: multi-b-value DWI, missing HBV, vendor ADC units, mis-ordered slices, mismatched fields of view
  - hypothesis geometry tests
  - a golden-hash regression test
- Preprocess all 1,500 studies locally (overnight). Produce a QC montage per study and a QC table with reason codes.
- Gland-mask QC: Dice of the AI masks vs human delineations where available; volume vs reported volume.
- **DICOM conformance:** download the overlapping ProstateX DICOM, write `configs/sequence_maps/prostatex.yaml`, run the DICOM path, and compare it with the MHA path.
- **GATE 2 (WS2):** ≥ 98% of studies pass QC; the parity and conformance tests pass, or differences are explained and bounded.

### WS3 — Training bring-up and first multimodal signal (week 4)
- Lightning module: DynUNet + lesion head + gland head + fusion case head; Mac bring-up on tiny crops.
- On Modal L40S: one fold each of image-only and multimodal, to establish the training recipe: epochs, learning rate, and augmentation. Start from the PI-CAI baseline's augmentation choices and record any departures in an ADR.
- **GATE 3 (WS3):**
  - lesion AP and case AUROC on that fold are in the range of the public baselines' cross-validation results
  - the gland-volume head agrees with the reported volume (pre-set tolerance in ADR-0003)
  - record whether multimodal beats image-only on this fold

### WS4 — Full CV, ablations, SAP freeze (weeks 5–6)
- 4-fold CV of the primary config with 3 seeds; ablations per §2.4 (budget-capped). MLflow logs every run.
- Optional: build the Grand Challenge-format container and prove it end-to-end **locally** on fixtures (development-fold studies laid out in the PI-CAI `/input` interface). It is never submitted.
- Freeze the config (`model-v1-candidate`). Write `docs/SAP.md`, commit it, and tag `sap-v1` **before** unlocking fold 4.
- **GATE 4 (WS4):** frozen config and SAP tagged (the SAP fixes the Prostate158 label derivation, metrics and operating points).

### WS5 — Locked internal and external evaluation (week 7)
- Unlock fold 4 once and run the SAP exactly → `RESULTS.md`:
  - every pre-specified metric
  - figures: ROC/PR with CIs, calibration, decision curves, a subgroup forest plot, the PI-RADS-3 analysis, gland-volume agreement
  - comparators and ablations
- Retrain the final model on all 1,500 studies with the frozen config.
- Run the final model (image-only path) and the image-only comparator once on **Prostate158**, per the SAP. Report it in `RESULTS.md` as the external test.
- Anything not in the SAP is labeled **post hoc**.
- **GATE 5 (WS5):** results are reproducible from the tagged commit plus manifests with one documented command.

### WS6 — Packaging and deployment (weeks 7–8)
- ONNX export with a parity test; CPU latency benchmark on the Mac mini (target: < 60 s per study end to end, including DICOM decode and two-pass cropping).
- FastAPI service:
  - `GET /health`, `GET /ready`, `GET /v1/model-card`
  - `POST /v1/predict`: zip of one study's DICOM + JSON record (age, PSA with units; Pydantic ranges; optional `sequence_map` name)
  - `POST /v1/predict/dicomweb`: Study UID → WADO-RS pull → sequence mapping → inference → STOW-RS push of a **DICOM SEG** (detection map) and a **DICOM SR** (TID 1500). The SR carries case probability, model-measured gland volume, PSAD, and per-lesion confidences and volumes.
- Response JSON: calibrated probability; risk category at operating points; gland volume; PSAD; the lesion list; inputs used; QC flags; model version and hash; a disclaimer.
- **Input QC gate:** reject (HTTP 422 with reason codes) missing or unmappable sequences, a non-axial T2W, ADC/T2 field-of-view mismatch, or implausible ADC units. Out-of-range PSA or age is rejected or flagged.
- Compose demo: `docker compose up` → load ProstateX DICOM studies into Orthanc → `make demo` → SEG + SR appear in Orthanc / OHIF.
- Security: non-root, read-only filesystem except tmpfs, token auth, SBOM + trivy in CI.
- Release, with permission:
  - weights + model card to Hugging Face under **CC BY-NC 4.0**
  - images to GHCR
  - a GitHub Release with a Zenodo DOI
- **GATE 6 (WS6):** a fresh machine runs `docker compose up` + `make demo` and gets SEG + SR back in under 10 minutes, following README only.

### WS7 — Documentation and presentation (week 9)
- README: a 60-second summary, a results table (internal locked fold + Prostate158 external test), an architecture diagram, a demo GIF, a quickstart, and "how to retrain."
- Model card, intended use, regulatory notes, and completed TRIPOD+AI and CLAIM checklists.
- Limitations to state:
  - Dutch, two-vendor data
  - partial verification of negatives
  - AI-derived gland masks used for supervision
  - non-commercial data license
- Optional: a short technical report and a 3-minute narrated demo video.

---

## 7. Privacy, security, and regulatory posture

- **Data is de-identified public data.** The *pipeline* is still built as if inputs could contain PHI, because at a job site they will.
- **Engineering controls in the service:**
  - No PHI in logs: log only salted hashes of UIDs and request IDs, never patient names, IDs, or dates.
  - Stateless processing, with temporary files in tmpfs deleted after each request.
  - No outbound network calls except the configured PACS.
  - Configurable retention (default: none).
  - A PHI-header audit utility and an Annex E de-identification utility for research exports, with tests.
  - SEG/SR outputs copy only the identifiers DICOM requires to link them to the source study.
- **Org-level facts to state, not implement:** in the US, PHI falls under HIPAA. Vendors processing PHI sign BAAs. Production training on real patient data happens in a HIPAA-eligible environment under a BAA, or on-premises. Minimum-necessary access, audit logs, and encryption at rest and in transit are required. In the EU, GDPR applies, and medical-device AI falls under the MDR and the AI Act.
- **Regulatory awareness (docs only):**
  - An intended-use statement (adjunct to the radiologist read in the biopsy-decision pathway), and the reason it would be SaMD if used clinically.
  - FDA GMLP principles mapped to project artifacts.
  - A PCCP-style section: how the model would be retrained and re-validated, e.g., adding a site's sequence map and recalibrating.
  - IEC 62304 and ISO 14971 awareness.
  - A hazard table:
    - false negative → missed csPCa → mitigation: adjunct use only; high-sensitivity operating point
    - gland mis-segmentation → wrong PSAD → mitigation: volume plausibility check, with the volume shown to the user
    - sequence mis-mapping → garbage input → mitigation: QC gate plus a per-site mapping validation
- **Reporting standards:** TRIPOD+AI (2024), CLAIM (2024 update).

---

## 8. Risks and mitigations

| Risk | Mitigation |
|---|---|
| No hidden-cohort score (no Grand Challenge verification for unaffiliated researchers) | Prostate158 is the locked external test; the GC-format container is still built and tested locally; the README states plainly that no leaderboard submission was made |
| Prostate158 is small (n = 158), single-site, and labelled differently | Wide CIs reported, not hidden; label derivation fixed in the SAP before unlock; reported as a site-shift check, not definitive external validation |
| AI-derived gland masks are imperfect → noisy PSAD | QC vs human delineations; report volume agreement; ablate report-based PSAD; a plausibility gate at inference |
| ProstateX ↔ PI-CAI case mapping unavailable | Match by image-content hash after conversion; otherwise conformance-test a documented subset and bound the differences |
| DICOM sequence naming varies by site | Config-driven sequence maps (`SEQUENCE_MAPPING.md`); unmapped → explicit 422, never a guess |
| Vendor ADC unit differences | Detect and normalize in preprocessing; unit-test with synthetic fixtures |
| Small data (1,204 development studies) → variance | Multiple seeds; permutation tests across instances; CIs; no over-tuning |
| Partial verification of negatives | Report as a limitation; a sensitivity analysis restricted to histology-verified cases |
| Non-commercial license misunderstood | `LICENSES.md`, the model card, and the HF card all state CC BY-NC 4.0 for weights |
| Costs creep | Budget alert, timeouts, dry-runs, cost ledger |
| Intel Mac friction | Everything in Docker linux/amd64 |
| Claims of clinical readiness | "Research prototype," "retrospective," "not validated for clinical use" |

---

## 9. What you'll say in the interview

1. *"I built a multimodal csPCa model that does what urologists do: it measures the gland on MRI, combines the volume with the PSA lab value to get PSA density, and fuses that with the image evidence. It takes raw DICOM and returns a DICOM SEG and SR to the PACS."*
2. *"Clinical data adds X AUROC over image-only overall, and Y in PI-RADS 3 cases where PSAD drives the biopsy decision. Here are the CIs and the decision curves."*
3. *"I locked a fold in code, pre-registered the analysis, and tested once on a locked external cohort from a different country and hospital, with the label mapping fixed before I looked."*
4. *"The hardest real-world part was sequence mapping. Here's the config system and the conformance test proving DICOM input gives the same tensors as the training data."*
5. *"To deploy at your site: write and validate your sequence map, run silent-mode local validation, recalibrate, and monitor drift. That's the PCCP-style plan in docs/REGULATORY_NOTES.md."*

---

## 10. Sources for §1 (re-verify in WS0)

- PI-CAI public dataset (images; CC BY-NC 4.0): https://zenodo.org/records/6624726
- PI-CAI labels, marksheet, gland masks, PI-RADS release, reference standard: https://github.com/DIAGNijmegen/picai_labels
- PI-CAI tooling (Apache-2.0): https://github.com/DIAGNijmegen/picai_prep · https://github.com/DIAGNijmegen/picai_eval · https://github.com/DIAGNijmegen/picai_baseline (official splits; U-Net preprocessing 3.0×0.5×0.5 mm, 20×256×256)
- Post-challenge submission policy (tuning leaderboard open; testing by request; not used here, ADR-0006): https://pi-cai.grand-challenge.org/post-challenge-guidelines
- Grand Challenge clinical-information input: https://grand-challenge.org/forums/forum/pi-cai-607/topic/clinical-information-prostate-mrijson-1160
- PI-CAI primary results (Lancet Oncology 2024): https://doi.org/10.1016/S1470-2045(24)00220-1
- Trial registration / dataset description (ProstateX overlap, license): https://clinicaltrials.gov/study/NCT05489341
- Related 2026 work on clinical context in bpMRI AI (positioning): https://arxiv.org/abs/2611.19082
- Prostate158 data article (CC BY 4.0; cohort description): https://doi.org/10.1016/j.dib.2022.108739 · data: https://zenodo.org/record/6481141 (train), https://zenodo.org/records/6592345 (test) · challenge page: https://prostate158.grand-challenge.org/
