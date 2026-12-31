# Regulatory notes — ProstateDx-MM

> **Research use only.** Not a medical device, not cleared, approved or CE marked, and not
> clinically validated. This document shows how the project *would* map onto the regulatory
> framework for AI-enabled medical device software. It is an awareness exercise by an
> individual researcher, not regulatory advice, and no conformity claim is made.

Status: **draft** (WS7). Results-dependent cells say `PENDING (WS5)` and are filled only
from logged runs (hard rule 7). Guidance versions were checked on **17 Dec 2026**; §8 lists
the sources. Intended use: `docs/INTENDED_USE.md`.

## 1. Where the product would sit

- **US:** device software, likely *radiological computer-assisted detection and diagnosis
  software* (21 CFR 892.2090, class II, product code QDQ; a prostate MRI example is Siemens
  Prostate MR AI, K241770, cleared 5 Mar 2025). Route: 510(k) with a predicate, with a PCCP
  (§4) for planned retraining. It is not non-device CDS because it analyses medical images
  (FD&C Act 520(o)(1)(E); FDA *Clinical Decision Support Software* guidance, final, Jan 2026).
- **EU:** MDR class IIb or higher under Annex VIII Rule 11 (`INTENDED_USE.md` §4), notified-
  body conformity assessment, and therefore a high-risk AI system under the AI Act (§5).
- **Quality system:** ISO 13485:2016. In the US, the Quality Management System Regulation
  (21 CFR 820, which incorporates ISO 13485 by reference) has applied since 2 Feb 2026.

## 2. FDA / Health Canada / MHRA Good Machine Learning Practice — mapped to this repo

The ten GMLP guiding principles (FDA, Health Canada and MHRA, Oct 2021; adopted
internationally as IMDRF N88, final, Jan 2025):

| # | Principle (short title) | Where this project addresses it | Gap a manufacturer would still have to close |
|---|---|---|---|
| 1 | Multidisciplinary expertise across the total product life cycle | Clinical rationale in PROJECT_PLAN §0–2; clinical/statistical choices escalated to the owner (CLAUDE.md "How to work"); ADRs record decisions | No radiologist, urologist or pathologist on the team; no clinical advisory review |
| 2 | Good software engineering and security practices | Typed, tested package (ruff, mypy strict, pytest, hypothesis); CI; pinned `uv.lock`; ADRs; provenance per run; `PRIVACY_SECURITY.md` threat model | No formal QMS, design reviews or IEC 62304 documentation set (§3) |
| 3 | Data representative of the intended population | `docs/DATA.md` (centres, vendors, age/PSA distributions); subgroup analyses by centre, age, PSA, volume (`EVALUATION.md`); limitations stated | Dutch, two-vendor data; no race/ethnicity fields; Prostate158 adds one German Siemens site only |
| 4 | Training data independent of test data | Patient-disjoint official folds; fold 4 and Prostate158 locked in code (`utils/test_lock.py`, ADR-0005, ADR-0007); ProstateX never used as test (overlaps PI-CAI) | — |
| 5 | Reference datasets based on best available methods | Histopathology-anchored labels (ISUP ≥ 2); human-expert lesion delineations; reference-standard caveats in `docs/LABELS.md` | Partial verification: some negatives are MRI-only without follow-up; gland masks used for training are AI-derived |
| 6 | Model design tailored to the data and the intended use | Gland-centred crop; model-measured PSAD (ADR-0003); modality dropout so the service works without PSA; leakage-feature exclusion (ADR-0004); recipe from the public baseline (ADR-0010) | — |
| 7 | Focus on the performance of the human–AI team | Intended use is adjunct-only; outputs show measured volume/PSAD and per-lesion confidences for the reader to check | **No reader study.** Human–AI team performance is unknown; this is the largest gap |
| 8 | Testing under clinically relevant conditions | Locked internal test (fold 4) and locked external test (Prostate158) evaluated once under a pre-registered SAP; DICOM-path conformance test; QC refusal paths tested | Retrospective only; no prospective or silent-mode study; external test is image-only and single-site |
| 9 | Clear, essential information for users | `MODEL_CARD.md`, `INTENDED_USE.md`, inputs-used and QC flags in every response/SR, research-use notice | No usability (IEC 62366-1) work |
| 10 | Deployed models monitored; retraining risks managed | Change plan (§4) and monitoring plan (§4.4); model hash in every output | No deployment, so no real monitoring |

Related FDA/HC/MHRA principle sets: *PCCP guiding principles* (Oct 2023) and *Transparency
for ML-enabled medical devices* (Jun 2024). The transparency items (who it is for, how it
performs, its limits, how it was developed) are covered by `MODEL_CARD.md`.

## 3. Software lifecycle and risk management awareness

### IEC 62304 (medical device software lifecycle)

- **Edition in force:** IEC 62304:2006 + A1:2015. Edition 2 (scope widened to health
  software, simplified safety classification, explicit AI/ML lifecycle content) reached the
  FDIS stage in May 2026 with publication scheduled for Aug 2026 (secondary source, §8);
  confirm the edition and any transition period before relying on either.
- **Safety classification (edition 1):** a missed csPCa can contribute to serious injury, and
  external risk controls (the radiologist read) do not remove that, so the software would be
  treated as **class C** unless a documented risk analysis justified class B.
- **What exists here vs. what the standard requires:**

| 62304 activity | In this repo | Missing for compliance |
|---|---|---|
| Development planning (5.1) | PROJECT_PLAN, STATUS.md, workstream gates (ADR-0008) | Formal software development plan, document control |
| Requirements (5.2) | Intended use; API schema with units and ranges (WS6); QC reason codes | Traceable software requirements specification |
| Architecture / detailed design (5.3–5.4) | PROJECT_PLAN §2, ADRs, typed module boundaries | Architecture document with SOUP segregation analysis |
| Unit implementation and verification (5.5) | pytest unit/property tests, CI | Acceptance criteria per unit, review records |
| Integration and system testing (5.6–5.7) | Parity and DICOM↔MHA conformance tests; WS6 end-to-end demo | Traceability matrix requirement → test → result |
| Release (5.8) | Tagged commits, provenance, `sap-v1`; releases only on the owner's approval | Release records, known-anomaly list |
| SOUP management (8) | `uv.lock` pins; `LICENSES.md`; source-verified API notes in CLAUDE.md | SOUP requirements and anomaly evaluation per item (torch, MONAI, picai_prep, picai_eval, highdicom, ONNX Runtime) |
| Problem resolution / maintenance (6, 9) | GitHub issues and PRs | Formal problem reports, post-market feedback loop |

### ISO 14971:2019 (risk management) with ISO/TR 24971:2020 and AAMI TIR34971:2023

ISO 14971 is the process (hazard identification → estimation → evaluation → control →
residual-risk acceptability → production and post-production information); TIR34971 is the
guidance on applying it to machine learning (data quality, bias, overfitting, adaptive
systems, automation bias). The hazard table below is a first pass in that structure.
Severity and probability scales are qualitative; a real file would define them in a risk
management plan, and probabilities would be estimated from the locked-test results, which
are `PENDING (WS5)`.

### Hazard table (first pass)

| ID | Hazard / cause | Hazardous situation → harm | Severity | Risk controls (design / protective / information) | Verification | Residual-risk note |
|---|---|---|---|---|---|---|
| H1 | False negative: csPCa scored low or lesion missed | Reader over-trusts a low score, biopsy omitted → delayed diagnosis, progression | Serious | Adjunct-only intended use; reader always reads the full study; high-sensitivity operating points (90 %/95 %) fixed on OOF; lesion map shown with candidates below threshold available; sensitivity reported with CIs | Fold-4 sensitivity at fixed points `PENDING (WS5)`; PI-RADS 3 subgroup analysis | Unknown until WS5; reader study needed to assess automation bias |
| H2 | False positive | Unnecessary biopsy → pain, infection, sepsis, over-diagnosis of indolent cancer | Moderate–serious | Calibrated probability (Platt on OOF); specificity at operating points reported; outputs framed as decision support, not a recommendation | Specificity, calibration, decision curves `PENDING (WS5)` | — |
| H3 | Gland mis-segmentation | Wrong volume → wrong PSAD → misleading risk | Moderate | Volume and PSAD displayed so the reader can compare with their own estimate; plausibility range check on volume (flag); gland head validated vs expert masks (Prostate158) and vs reported volume (Bland–Altman); gland-mask QC in training: automated flags on every QC-passed development study (`make qc-auto`) and a non-expert review of a sample (`make qc-spotcheck-nonexpert`), ADR-0013 (built; full tier 1 run done 20 Dec 2026: 122 of 1,203 flagged, and the known bad mask `11050_1001070` was not among them; per-slice piece and hole flags added 22 Dec flag it in the 23 Dec run, 155 of 1,203 flagged; a well-formed mask in the wrong place is still not caught; non-expert review of 40 studies finished 30 Dec 2026, `QC_REVIEW_RECORD.md`) | Dice/HD95 and Bland–Altman `PENDING (WS5)`; volume limits for GATE 3 set before any result (ADR-0014); fold-0 mean difference to the report missed its limit (`RESULTS.md` R2) | Training masks are AI-derived (Bosma22b) and **not radiologist-verified**: tier 1 automated flags and a tier 2 non-expert review of a sample (ADR-0013) stand in; the expert review (tier 3) is not performed |
| H4 | Sequence mis-mapping (wrong series used, e.g. low-b as HBV, T2 coronal as axial) | Garbage input → arbitrary output | Serious | Per-site sequence maps, versioned and validated before use; QC gate refuses missing/non-axial/FOV-mismatched series; `SEQUENCE_MAP_UNVERIFIED` warning; `REPEATED_T2W` warning, in the HTTP response and the SR, when several T2W series fit the map (the choice between repeats has no header rule, ADR-0012); DICOM↔MHA conformance test | QC unit tests (in place); ProstateX conformance (WS2, on the Mac) | A new site needs mapping validation (§4.2) |
| H5 | ADC unit or HBV b-value differences between vendors | Systematic input shift → miscalibrated scores | Moderate | Explicit unit detection/conversion with `ADC_UNITS_CONVERTED` / `ADC_UNITS_UNKNOWN`; documented HBV computation convention (ADR-0009) with `HBV_COMPUTED` / `HBV_LOW_B` flags | Synthetic-vendor unit tests (in place) | Effect of b = 1000 HBV measured only on Prostate158 |
| H6 | Wrong or missing PSA (units, transcription, stale value) | PSAD and probability wrong | Moderate | Pydantic schema with units and ranges; non-ng/mL rejected unless converted; PSA optional, image-only path when absent, and the response says which inputs were used | WS6 schema tests | Lab-value provenance is outside the device |
| H7 | Population or site shift (other vendors, protocols, ethnicities, post-treatment glands) | Silent performance degradation | Serious | Intended-use exclusions; site onboarding with silent-mode validation and recalibration (§4.2); drift monitoring (§4.4) | Leave-one-centre-out CV and Prostate158 results `PENDING (WS4/WS5)` | Training data is Dutch, two vendors |
| H8 | Wrong study or patient linkage of SEG/SR | Results attached to another patient's study | Serious | SEG/SR reference the source Study/Series UIDs; DICOMweb pull and push use the same study UID; integration test | WS6 tests | — |
| H9 | Software or model version mix-up | Outputs from an unvalidated model | Moderate | Model hash and version in every response and SR; read-only weights; release tagging | WS6 tests | — |
| H10 | PHI disclosure | Privacy harm | Moderate | `PRIVACY_SECURITY.md` controls | Logging tests (in place), WS6 tests | — |
| H11 | Automation bias / over-reliance | Reader defers to the model | Serious | Labelling; probability shown with calibration information; no autonomous mode | Reader study (not planned) | Main open risk for clinical use |

## 4. PCCP-style change control plan

Modelled on FDA's final guidance *Marketing Submission Recommendations for a Predetermined
Change Control Plan for AI-Enabled Device Software Functions* (issued Dec 2024; the FDA
digital-health guidance list shows the current version dated 18 Aug 2025). A PCCP has three
parts: a **description of modifications**, a **modification protocol** (data management,
retraining, performance evaluation, update procedures), and an **impact assessment**. The
changes below are the ones a hospital deployment of this model would plausibly need; anything
outside them would be a new submission.

### 4.1 Description of modifications

| ID | Planned modification | Bounds (stays within intended use) |
|---|---|---|
| M1 | Add a site's **sequence map** (new SeriesDescription / ImageType / b-value rules) | Same three sequences; same preprocessing code; no model change |
| M2 | **Recalibrate** the case head (Platt parameters only) on a site's silent-mode data | Discrimination unchanged; operating points re-derived by the frozen rule |
| M3 | **Retrain** on additional data with the frozen architecture and recipe (ADR-0010) | Same inputs, outputs, architecture family and loss; same intended population |
| M4 | Update a SOUP dependency (e.g. ONNX Runtime, highdicom) | No change to numerical outputs beyond a pre-set tolerance |

### 4.2 Modification protocol

- **Data management:** new data must meet the INTENDED_USE inclusion criteria; reference
  standard as in `LABELS.md` (histopathology ISUP ≥ 2); split by patient; a sequestered,
  never-trained-on test set per site; provenance (manifests, hashes, label commit) recorded as
  for PI-CAI.
- **M1 sequence map:** validate on ≥ N studies from the site [**N fixed before use**]: 100 %
  correct series selection against a manual review, QC pass rate reported, and the parity of
  the site's DICOM path with a reference conversion. Unmappable studies must be refused, never
  guessed.
- **M2 recalibration:** collect site predictions in silent mode (outputs not shown to
  readers); refit Platt parameters on a calibration split; evaluate calibration slope,
  intercept and Brier on a held-out split; ship only if pre-set acceptance criteria are met.
- **M3 retraining:** run the same CV and pre-registered protocol as `docs/SAP.md`. The released
  model is refit on all 1,500 PI-CAI studies (fold 4 included), and fold 4 and Prostate158 have
  each been evaluated once, so **neither can serve as independent acceptance evidence for an
  update**. Acceptance therefore requires a **fresh, sequestered test cohort** per update (from
  the new site, plus a held-back multi-site set collected for this purpose), never used for
  training, tuning or calibration, with non-inferiority margins against the released model and
  a subgroup floor pre-specified before it is unlocked, and gland-volume agreement within the
  GATE 3 tolerance. Re-running fold 4 or Prostate158 is allowed only as a **regression check**
  (detecting breakage) and is reported as such, never as validation.
- **M4 SOUP update:** ONNX↔PyTorch parity test and the regression golden hashes stay green.
- **Update procedure:** new model version and hash; release notes; labelling updated
  (`MODEL_CARD.md`); users told what changed; rollback to the previous version supported.

### 4.3 Impact assessment

Each modification is checked against the hazard table (§3): M1 affects H4/H5; M2 affects
H1/H2 through operating points; M3 affects all performance hazards and H7; M4 affects H9. A
modification that raises a hazard's residual risk, or that would need a new input, output or
population, falls outside the PCCP.

### 4.4 Post-deployment monitoring

Monitor input drift (QC reason-code rates, sequence-map hits, ADC/HBV intensity statistics,
gland volume distribution), output drift (score distribution, positive rate at each operating
point) and, when pathology becomes available, calibration and sensitivity. Thresholds for
action are set per site at onboarding.

## 5. EU AI Act

- A medical-device AI system that needs notified-body assessment under the MDR is a
  **high-risk AI system** (Art. 6(1), Annex I). Obligations include a risk-management system,
  data governance (training/validation/test data relevance, representativeness, bias
  examination), technical documentation, automatic logging, transparency to deployers, human
  oversight, and accuracy/robustness/cybersecurity — largely integrated into the MDR technical
  file.
- **Timing:** the Digital Omnibus on AI, adopted by Parliament (16 Jun 2026) and Council
  (29 Jun 2026), moves the Annex I (product-embedded, including medical devices) high-risk
  application date to **2 Aug 2028** (from 2 Aug 2027) and Annex III to 2 Dec 2027 (secondary
  sources, §8; check the Official Journal text before relying on it).
- Mapping: risk management → §3; data governance → `DATA.md`, `LABELS.md`, ADR-0004/0005;
  logging → model hash and request IDs (WS6); human oversight → adjunct-only intended use;
  accuracy and robustness → `RESULTS.md` (WS5).

## 6. What a real submission would add (not planned for this project)

A QMS (ISO 13485) with design controls; a 62304 documentation set; a full ISO 14971 file;
usability engineering (IEC 62366-1); a multi-reader multi-case study; multi-site, multi-vendor
standalone testing in the intended population, sized for pre-specified endpoints; cybersecurity
documentation with SBOM; clinical evaluation (MDR) and post-market surveillance plans.

## 7. Reporting standards used

- **TRIPOD+AI** (2024): `docs/checklists/TRIPOD_AI.md`.
- **CLAIM 2024 update**: `docs/checklists/CLAIM_2024.md`.

## 8. Sources (checked 17 Dec 2026)

- FDA, Health Canada, MHRA. *Good Machine Learning Practice for Medical Device Development:
  Guiding Principles* (Oct 2021): https://www.fda.gov/medical-devices/software-medical-device-samd/good-machine-learning-practice-medical-device-development-guiding-principles
- IMDRF AIML WG. *Good machine learning practice for medical device development: Guiding
  principles*, N88 FINAL:2025: https://imdrf.org/sites/default/files/2025-02/IMDRF_AIML%20WG_GMLP_N88%20Final.pdf
- FDA. *Marketing Submission Recommendations for a Predetermined Change Control Plan for
  Artificial Intelligence-Enabled Device Software Functions* (final; Federal Register notice
  4 Dec 2024): https://www.govinfo.gov/content/pkg/FR-2024-12-04/html/2024-28361.htm
- FDA. *Artificial Intelligence-Enabled Device Software Functions: Lifecycle Management and
  Marketing Submission Recommendations* (**draft**, 7 Jan 2025; still draft on the FDA list):
  https://www.fda.gov/news-events/press-announcements/fda-issues-comprehensive-draft-guidance-developers-artificial-intelligence-enabled-medical-devices
- FDA. *Guidances with Digital Health Content* (status of the above, CDS final Jan 2026,
  cybersecurity final Jun 2025): https://www.fda.gov/medical-devices/digital-health-center-excellence/guidances-digital-health-content
- FDA 510(k) K241770, Siemens Prostate MR AI (21 CFR 892.2090, QDQ, class II):
  https://www.accessdata.fda.gov/cdrh_docs/pdf24/K241770.pdf
- IEC 62304 edition 2 status (secondary source):
  https://asd.criticalsoftware.com/en/newsroom/iec-62304-edition-2-changes-august-2026
- EU AI Act Digital Omnibus (secondary sources):
  https://www.gibsondunn.com/eu-ai-act-omnibus-agreement-postponed-high-risk-deadlines-and-other-key-changes/ ·
  https://www.freshfields.com/en/our-thinking/blogs/technology-quotient/eu-ai-act-unpacked-34-the-final-digital-omnibus-on-ai-key-amendments-to-the-a-102nber
- ISO 14971:2019; ISO/TR 24971:2020; AAMI TIR34971:2023; IEC 62304:2006+A1:2015; ISO
  13485:2016; IEC 62366-1:2015+A1:2020; IEC 81001-5-1:2021 (standards, not freely available;
  cited by number).
