# CLAIM 2024 checklist — ProstateDx-MM

> **Research use only.** Not clinically validated.

**Guideline:** Tejani AS, Klontzas ME, Gatti AA, et al.; CLAIM 2024 Update Panel. Checklist for
Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update. *Radiol Artif Intell*
2024;6(4):e240300. doi:10.1148/ryai.240300. Current version checked 17 Dec 2026 (44 items).
Item topics below are short paraphrases; use the paper's wording when submitting.

**Status legend:** **ready** = answerable now (answer location given) · **PENDING** = needs
results or a later artefact, left empty until a logged run exists (hard rule 7) · **N/A** with
reason. "Report" = the planned technical report (`docs/REPORT.md`) or README results section.

| # | Section | Topic (paraphrase) | Where it is / will be answered | Status |
|---|---|---|---|---|
| 1 | Title/abstract | Identify as AI study; name the technique | Report title: 3D CNN (DynUNet) multimodal model | ready (wording at write-up) |
| 2 | Abstract | Structured summary | Report abstract | PENDING |
| 3 | Introduction | Scientific and clinical background, intended use and role | PROJECT_PLAN §0–1; `INTENDED_USE.md` | ready |
| 4 | Introduction | Aims, objectives, hypotheses | PROJECT_PLAN §2.2; `SAP.md` (pre-specified hypotheses, e.g. multimodal > image-only) | PENDING (`sap-v1`) |
| 5 | Design | Prospective or retrospective | Retrospective, public datasets | ready |
| 6 | Design | Study goal (e.g. model creation, feasibility, non-inferiority) | Development + internal and external evaluation (`SAP.md`) | ready |
| 7 | Data | Data sources | `DATA.md`; ADR-0001; Zenodo records and pinned label commit | ready |
| 8 | Data | Inclusion/exclusion criteria | `LABELS.md` §4; QC exclusions with reason codes (`PREPROCESSING.md`) | ready; counts PENDING |
| 9 | Data | Preprocessing | `PREPROCESSING.md`, `SEQUENCE_MAPPING.md`, ADR-0009 | ready |
| 10 | Data | Selection of data subsets | Sequences used (T2W/ADC/HBV, DCE excluded); gland-centred crop | ready |
| 11 | Data | De-identification | Provider-de-identified public data; service pipeline PHI rules (`PRIVACY_SECURITY.md`) | ready |
| 12 | Data | Missing data | Missing PSA → flag + modality dropout; missing sequences → QC refusal; counts in `DATA.md` | ready |
| 13 | Data | Image acquisition protocol | `DATA.md` sequence/spacing inventory per centre; PI-CAI and Prostate158 descriptors | PENDING (`make data-facts` image inventory on the Mac) |
| 14 | Reference standard | Definition and how obtained | `LABELS.md` §1–2 (ISUP ≥ 2 histopathology; lesion delineations) | ready |
| 15 | Reference standard | Rationale for the reference standard | ADR-0002; `LABELS.md` caveats (partial verification) | ready |
| 16 | Reference standard | Annotators' source and qualifications | `LABELS.md` §2 (human expert, Pooch25, AI masks); data descriptors | ready |
| 17 | Reference standard | Annotation of test set | Fold 4: same annotation process as development; Prostate158: two readers, PI-RADS ≥ 4 only (ADR-0007) | ready |
| 18 | Reference standard | Inter-/intra-rater variability | Prostate158 reader-2 vs reader-1 ceiling (`EVALUATION.md`); not measurable for PI-CAI | ready (method); values PENDING |
| 19 | Partitions | Assignment to partitions | Official PI-CAI folds; fold 4 test; ADR-0005 | ready |
| 20 | Partitions | Level of disjointness | Patient level, verified (`DATA.md`) | ready |
| 21 | Testing data | Intended test sample size and justification | Fixed by data (296; 158); precision argument in `SAP.md` | PENDING (`SAP.md`) |
| 22 | Model | Detailed model description | ADR-0010; `MODEL_CARD.md` §1 | ready |
| 23 | Model | Software libraries, versions | `uv.lock`; CLAUDE.md training stack; `LICENSES.md` | ready |
| 24 | Model | Parameter initialisation | Library-default random initialisation (MONAI DynUNet; no pretrained weights loaded), seeds via `utils.seeding`; state in `TRAINING.md` | ready |
| 25 | Training | Training approach, hyperparameters | ADR-0010; Hydra configs logged per run | ready |
| 26 | Training | Final model selection | Fixed-epoch last checkpoint; OOF-based config choice; freeze before `sap-v1` | ready |
| 27 | Training | Ensembling | `SAP.md` decides (fold ensemble vs all-data refit, PROJECT_PLAN §6 WS5) | PENDING (`SAP.md`) |
| 28 | Evaluation | Performance metrics | `EVALUATION.md`; `SAP.md` | ready |
| 29 | Evaluation | Statistical significance and uncertainty | Patient-clustered bootstrap, DeLong, permutation test (`EVALUATION.md`) | ready |
| 30 | Evaluation | Robustness / sensitivity analyses | Ablations (PROJECT_PLAN §2.4); histology-verified-only sensitivity analysis; LOCO CV | ready (method); results PENDING |
| 31 | Evaluation | Explainability methods | Lesion detection map + measured volume/PSAD as inspectable outputs; `prostatedx.explain` | PENDING (WS7/WS6 scope decision) |
| 32 | Evaluation | Internal evaluation | Locked fold 4, once, per SAP | PENDING (WS5) |
| 33 | Evaluation | External evaluation | Prostate158 locked, image-only, ADR-0007 targets | PENDING (WS5) |
| 34 | Evaluation | Clinical trial registration | No trial; in-repo pre-registration via `sap-v1` tag | ready (state so) |
| 35 | Results | Numbers included/excluded with reasons | `LABELS.md` flow; QC table | PENDING |
| 36 | Results | Demographic and clinical characteristics per partition | `DATA.md` (dev); fold 4 / Prostate158 after unlock | PENDING |
| 37 | Results | Performance with uncertainty | `RESULTS.md`; `MODEL_CARD.md` §7 | PENDING (WS5) |
| 38 | Results | Diagnostic accuracy estimates at operating points | `RESULTS.md` (sens/spec at OOF-fixed points) | PENDING (WS5) |
| 39 | Results | Failure analysis | Review of false negatives/positives by category (no fold-4 images in public figures beyond SAP-chosen ones) | PENDING (WS5) |
| 40 | Discussion | Limitations | `MODEL_CARD.md` §9 | ready (finalise with results) |
| 41 | Discussion | Implications for practice | `INTENDED_USE.md` §5; `REGULATORY_NOTES.md` §6 | ready |
| 42 | Other | Access to full protocol | `docs/SAP.md` at `sap-v1` | PENDING (`sap-v1`) |
| 43 | Other | Availability of software, model, data | Repo (Apache-2.0); weights CC BY-NC 4.0 on approved release; data sources public | ready |
| 44 | Other | Funding | Self-funded; `COST_LEDGER.md` | ready |
