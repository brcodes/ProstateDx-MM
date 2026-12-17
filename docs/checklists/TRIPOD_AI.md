# TRIPOD+AI checklist — ProstateDx-MM

> **Research use only.** Not clinically validated.

**Guideline:** Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance
for reporting clinical prediction models that use regression or machine learning methods.
*BMJ* 2024;385:e078378. doi:10.1136/bmj-2023-078378. Current version checked 17 Dec 2026
(27 items, 52 subitems). The official checklist wording is in the paper (open access); item
topics below are short paraphrases. Use the paper's wording when submitting.

**Study type:** development **and** evaluation (D;E) — internal validation by 4-fold CV and a
locked internal test (PI-CAI fold 4), plus a locked external evaluation (Prostate158, image-
only, restricted target per ADR-0007). The TRIPOD+AI for Abstracts checklist applies to any
abstract.

**Status legend:** **ready** = answerable now from design docs (answer location given) ·
**PENDING** = needs results (WS4/WS5) and stays empty until a logged run exists (hard rule
7) · **N/A** = not applicable, with the reason. "Report" means the planned technical report
(`docs/REPORT.md`, WS7 optional) or the README results section.

| Item | Applies | Topic (paraphrase) | Where it is / will be answered | Status |
|---|---|---|---|---|
| 1 | D;E | Title: development/evaluation of a prediction model, population, outcome | Report title; README heading | ready (wording at write-up) |
| 2 | D;E | Abstract per TRIPOD+AI for Abstracts | Report abstract | PENDING |
| 3a | D;E | Healthcare context, rationale, existing models | PROJECT_PLAN §0–1, §1.5 (PI-CAI context) | ready |
| 3b | D;E | Target population, intended purpose, intended users | `INTENDED_USE.md` §1–3 | ready |
| 3c | D;E | Known health inequalities between groups | `MODEL_CARD.md` §3, §8 (no ethnicity data; Dutch population) | ready (to expand with literature at write-up) |
| 4 | D;E | Objectives, development vs evaluation | PROJECT_PLAN §2.2, §2.6; `docs/SAP.md` | ready; SAP at `sap-v1` |
| 5a | D;E | Data sources, separately for development and evaluation; representativeness | `DATA.md` (sources, folds, centres); ADR-0001, ADR-0007 | ready |
| 5b | D;E | Dates of data collection | PI-CAI 2012–2021; Prostate158 2016–2020 (PROJECT_PLAN §1); per-set summaries in `DATA.md` | ready (dates are not used as inputs) |
| 6a | D;E | Setting and number/location of centres | `DATA.md` (3 Dutch centres); Prostate158: Charité Berlin | ready |
| 6b | D;E | Eligibility criteria | `LABELS.md` §1, §4 (study flow); `INTENDED_USE.md` §2 | ready; flow counts PENDING (`make labels-flow`) |
| 6c | D;E | Treatments received and handling | Not recorded in PI-CAI marksheet; intended population is treatment-naïve (`INTENDED_USE.md`) | ready (state as limitation) |
| 7 | D;E | Data preparation and quality checks, consistent across groups | `PREPROCESSING.md`, `SEQUENCE_MAPPING.md`, ADR-0009; QC reason codes; one code path for all studies | ready; QC pass rates PENDING (WS2 run) |
| 8a | D;E | Outcome definition, how and when assessed | `LABELS.md` §1 (ISUP ≥ 2 on histopathology; MRI-only negatives); ADR-0002 | ready |
| 8b | D;E | Qualifications and demographics of outcome assessors | PI-CAI / Prostate158 data descriptors (pathologists, radiologists); not under our control | ready (cite descriptors) |
| 8c | D;E | Blinding of outcome assessment | Retrospective labels assigned before this study; outcome assessors unaware of the model | ready |
| 9a | D | Choice of initial predictors and any pre-selection | PROJECT_PLAN §2.3; ADR-0003, ADR-0004 (leakage exclusions) | ready |
| 9b | D;E | Predictor definitions, how and when measured | `PREPROCESSING.md` (images); `LABELS.md`/marksheet schema (age, PSA in ng/mL); model-derived volume/PSAD (ADR-0003) | ready |
| 9c | D;E | Qualifications of predictor assessors | Images and labs are acquired data; no human-read predictor is used (PI-RADS excluded, hard rule 5) | ready |
| 10 | D;E | Sample size and justification | Fixed by the public data (1,204 dev / 296 test / 158 external); precision justification (expected CI width) in `SAP.md` | PENDING (`SAP.md`) |
| 11 | D;E | Missing data handling | PSA missing → missing flag + modality dropout (ADR-0010); missing report PSAD not used in primary model; image QC failures excluded with reason codes | ready; missing counts in `DATA.md` |
| 12a | D | How data were used (partitioning) | Official patient-disjoint folds; fold 4 locked; ADR-0005; `EVALUATION.md` | ready |
| 12b | D | Predictor handling (transformations, scaling) | ADR-0010 (log PSA, log PSAD, fixed constants); `PREPROCESSING.md` (clip + z-score) | ready |
| 12c | D | Model type, building steps, hyperparameter tuning, internal validation | ADR-0010; `TRAINING.md`; last-epoch checkpoint policy; OOF selection | ready |
| 12d | D;E | Heterogeneity across clusters (centres) | Leave-one-centre-out CV; per-centre subgroup results (`EVALUATION.md`) | ready (method); results PENDING |
| 12e | D;E | Performance measures and plots | `EVALUATION.md`; `SAP.md` | ready; frozen at `sap-v1` |
| 12f | E | Model updating after evaluation | None planned on test sets; Platt recalibration only on OOF (`EVALUATION.md`) | ready |
| 12g | E | How predictions were calculated for evaluation (e.g. image-only path) | `SAP.md`; Prostate158 via image-only path (ADR-0007) | PENDING (`SAP.md`) |
| 13 | D;E | Class imbalance methods and recalibration | Focal + Dice lesion loss; no resampling; Platt on OOF (ADR-0010) | ready |
| 14 | D;E | Fairness approaches | Subgroup analyses (`EVALUATION.md`); no protected attributes available beyond age | ready (method); results PENDING |
| 15 | D | Output type and thresholds, how chosen | Calibrated probability; 90 %/95 % sensitivity thresholds fixed on OOF (`EVALUATION.md`) | ready; numeric thresholds PENDING (`SAP.md`) |
| 16 | D;E | Differences between development and evaluation data | Fold 4: same centres; Prostate158: other country, vendor, b-value, reference standard (ADR-0007) | ready (qualitative); quantitative comparison PENDING |
| 17 | D;E | Ethics approval and consent | Public de-identified data used within licence; source approvals per data descriptors (`MODEL_CARD.md` §8) | ready |
| 18a | D;E | Funding and funder role | Self-funded; cloud spend in `COST_LEDGER.md` | ready |
| 18b | D;E | Conflicts of interest | Report | PENDING (author statement) |
| 18c | D;E | Protocol access | `docs/SAP.md` at tag `sap-v1` (pre-registration in-repo) | PENDING (`sap-v1`) |
| 18d | D;E | Registration | No external registry; the git tag is the time-stamped registration (state explicitly) | ready |
| 18e | D;E | Data availability | PI-CAI public (Zenodo 6624726, CC BY-NC 4.0); Prostate158 public, no redistribution; manifests in `data_manifests/` | ready |
| 18f | D;E | Code availability | This repository (Apache-2.0); weights CC BY-NC 4.0 on release | ready (visibility on owner's approval) |
| 19 | D;E | Patient and public involvement | None; state so | ready |
| 20a | D;E | Participant flow and outcome counts | `LABELS.md` §4 flow (`make labels-flow`); fold counts in `DATA.md` | PENDING (flow run) |
| 20b | D;E | Participant characteristics, incl. subgroups | `DATA.md` (dev folds); fold 4 and Prostate158 characteristics only after unlock | PENDING |
| 20c | E | Evaluation vs development data comparison | `RESULTS.md` table | PENDING (WS5) |
| 21 | D;E | Participants and events in each analysis | `RESULTS.md`, with `n` and `n_used` per metric | PENDING |
| 22 | D | Full model details for reuse | `MODEL_CARD.md`; weights + ONNX + config on release | PENDING (release) |
| 23a | D;E | Performance with CIs, incl. subgroups | `RESULTS.md`; `MODEL_CARD.md` §7 | PENDING (WS5) |
| 23b | D;E | Heterogeneity of performance across clusters | `RESULTS.md` (per centre; LOCO CV) | PENDING (WS4/WS5) |
| 24 | E | Results of model updating | None (no updating on test sets) | N/A — state so |
| 25 | D;E | Overall interpretation, incl. fairness | Report discussion | PENDING |
| 26 | D;E | Limitations | `MODEL_CARD.md` §9; `LABELS.md` caveats; ADR-0007 | ready (to finalise with results) |
| 27a | D | Handling of poor-quality or unavailable inputs at use | QC gate refusals with reason codes (`INTENDED_USE.md` §6); image-only path without PSA | ready |
| 27b | D | User interaction and required expertise | `INTENDED_USE.md` §2 (radiologist adjunct) | ready |
| 27c | D;E | Next steps for applicability/generalisability | `REGULATORY_NOTES.md` §4, §6 (reader study, multi-vendor validation) | ready |
