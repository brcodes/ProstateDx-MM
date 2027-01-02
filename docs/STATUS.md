# STATUS — single tracker for all workstreams (ADR-0008)

Update the row (and the log) in the same PR that changes a workstream. **States:** not started ·
in progress · provisional (built ahead of an unpassed upstream gate) · blocked · gate passed ·
gate failed. "% done" is the share of the workstream's plan items (PROJECT_PLAN §6) that are
done, rounded to 10%.

Gates guard results and spend, not code: numbers, GPU spend beyond bring-up, the `sap-v1` tag,
test unlocks and releases wait for the upstream gate; code, tests and docs may run ahead.

| WS | Workstream | % done | State | Needs (upstream gate) | Own gate | Branch | Last update |
|---|---|---|---|---|---|---|---|
| WS0 | Foundation: scaffold, data, licenses | 90% | gate passed | — | GATE 0 | `ws0-data-manifests` | 2026-12-17 |
| WS1 | Labels, splits, clinical baseline | 100% | gate passed | GATE 0 (passed) | GATE 1 | `ws1-results` | 2026-12-17 |
| WS2 | Imaging I/O, preprocessing, DICOM conformance | 100% | gate passed | GATE 0 (passed) | GATE 2 | `claude/project-thread-vm2i5c` | 2026-12-30 |
| WS3 | Model and training | 90% | gate passed | GATE 2 (passed); GPU spend still needs B's approval | GATE 3 | `claude/project-thread-lctkf1` | 2027-01-02 |
| WS4 | CV, ablations, SAP | 10% | in progress | GATE 3 (passed); GPU spend still needs B's approval | GATE 4 (`sap-v1`) | `ws4-eval` (eval toolkit) | 2027-01-02 |
| WS5 | Locked internal + external evaluation | 20% | provisional | GATE 4; eval code can be built on dev-fold/synthetic data | GATE 5 | `ws4-eval` (eval toolkit) | 2026-12-17 |
| WS6 | Serving and deployment | 60% | provisional | GATE 5 for real weights and release; service code can use dummy weights | GATE 6 | `ws6-serving` | 2026-12-17 |
| WS7 | Docs and presentation | 40% | in progress (result cells provisional) | GATE 5 for any reported result | — | `ws7-docs` | 2026-12-17 |

## What is done / open per workstream

- **WS0** — done: scaffold, dev image definition, CI, pre-commit data guard, `data-fetch`,
  `data-facts`, LICENSES, ADR-0001..0008, Prostate158 fetch/lock/audit; Mac runs of
  `data-fetch`, `data-fetch-p158`, `data-facts` with Zenodo md5s pinned in
  `data_manifests/zenodo/` and `docs/DATA.md` regenerated (17 Dec 2026). **GATE 0 passed**
  (see gate log). Run-summary publishing: `make publish-results` (`prostatedx.publish`) and the
  `results/` data guard (17 Dec 2026). Open (not gating): confirm `make modal-hello` ran on the Mac.
- **WS1** — done: marksheet schema + leakage guard; case-label consistency check and
  lesion-label binarization per source (`data/labels.py`); dev-fold CV splits with patient and
  fold-4 re-checks (`data/splits.py`, `test_lock.assert_none_locked`); `docs/LABELS.md` with the
  study flow generated on the real marksheet (`make labels-flow`); clinical-only LRs + PSAD rules
  on folds 0–3 CV (`make clinical-baseline`), first `docs/RESULTS.md` entry (R1, run at
  `96955d8`). **GATE 1 passed** (see gate log). Carried forward: PSAD is missing for ~99% of
  PCNN dev studies, so the report-based comparator and PSAD rules behave differently by center
  (RESULTS R1, limitation 1); WS4 LOCO analysis should report it.
- **WS2** — done (provisional on GATE 0; synthetic data only): `prostatedx.io` (MHA reader with
  fold-4 guard, DICOM reader via site sequence maps, multi-b DWI split, HBV computation,
  synthetic MHA/DICOM fixtures), `prostatedx.preprocess` (QC gate with reason codes, resample to
  3.0×0.5×0.5, gland / two-pass / centre crop, clip + z-score, NIfTI + provenance sidecar,
  `make preprocess` CLI with QC table), hypothesis geometry tests, golden hash, synthetic
  DICOM↔MHA parity, ProstateX sequence map (verified 20 Dec 2026 by the real conformance run). ADR-0009 (HBV/ADC/crop
  conventions) accepted. First real runs on the Mac (18 Dec 2026, v1.0.0): 3 then 30 studies,
  28/30 passed (one DWI slice-thickness and one DWI-coverage failure). ADR-0011 (proposed):
  QC cutoffs re-derived from PI-RADS v2.1 and PI-CAI practice (thickness error > 6 mm, DWI
  gland coverage error < 85 %, PI-RADS deviations as warnings), neutral fill outside the DWI
  field of view, and robust runs (failure isolation, atomic outputs, hash-verified resume,
  per-study provenance, `make preprocess-verify`); `PREPROCESS_VERSION` 1.1.0. The first full
  v1.1.0 run (4 workers) hung after 200 studies: `max_tasks_per_child` deadlocks on Python 3.12
  (CPython gh-115634); fixed 19 Dec 2026 by recycling whole pools (outputs unchanged). Added a per-study timeout
  (`PROCESSING_TIMEOUT`, default 600 s) and a 60 s heartbeat log so a hung study can't stall a
  run silently. Full v1.1.0 run (19 Dec, run `…-cb6bea`): 1481/1500 passed; the 18
  `NOT_AXIAL` were steep oblique-axial T2W (dev-fold tilts 36.9–40.7°), so ADR-0011
  amendment 1 keeps tilts up to 60° with an `OBLIQUE_T2W` warning (`PREPROCESS_VERSION`
  1.2.0). Full v1.2.0 run (19–20 Dec, `$DATA/preprocessed/v1.2.0/qc_table.csv`): 1499/1500
  passed (99.93 %); the one failure is dev-fold `10715_1000731` (`FOV_MISMATCH`, DWI covers
  83.9 % of the gland vs the 85 % cutoff; rule unchanged). Fold 4: 296/296 passed (QC count
  only, label-blind). Warnings: `SLICE_THICKER_THAN_PIRADS` 524, `CROP_TRUNCATES_GLAND` 110,
  `PARTIAL_DWI_COVERAGE` 62, `OBLIQUE_T2W` 18 (report results by these strata). GATE 2 entry
  below: both criteria met (real ProstateX conformance passed 20 Dec, code `a90a9bc`); B
  signed off on 30 Dec 2026. The real ProstateX
  DICOM↔MHA conformance test is built (`prostatedx.io.conformance`, `make test-conformance`;
  dev-fold matching only, tolerances fixed before the first real run) and tested on synthetic
  pairs. First real run (20 Dec): failed, 14 of 17 compared studies conform exactly, 3 differ
  on T2W values; likely the repeated T2W series some studies hold, so the reader now takes the
  series acquired last (gate log). Visual spot-check tool built (`make qc-spotcheck`, 20 Dec;
  synthetic-tested): dev-fold figures, HTML report and `review.csv`. Three-tier QC review (ADR-0013, 20 Dec): tier 1 `make qc-auto` built
  (automated flags, dev folds, thresholds fixed before any real run). First real run on 30
  studies (v1.0.0) flagged 19; amendment 1 trims tier 1 to simple integrity and size
  checks (v2.0.0), the rest is measured and described, not flagged; tier 2
  `make qc-spotcheck-nonexpert` built, with `make qc-review-check` for the finished sheet (synthetic-tested; `qc-spotcheck` renamed
  `qc-spotcheck-expert`; seven yes/no/unsure questions, crop-box overview, checkerboard, area
  and fluid share per slice; review sample = 40 places: requested, flagged rarest flag first (≤ 33), then unflagged, ADR-0013 amendment 3, 22 Dec (B's first review was drawn under amendment 2); notes optional since 22 Dec); tier 3 (expert review) not performed, B is not a radiologist,
  recorded in the model card and hazard table H3.
  Tier 2 review of the new sample of 40 (amendment 3) finished 30 Dec 2026 (40 studies, `make qc-review-check` passed; totals and how the sheet was made: `docs/QC_REVIEW_RECORD.md`). `make qc-auto` v2.1.0 full run (23 Dec, `$DATA/qc_auto/v1.2.0/qc_auto.csv`): 1,203 measured, 0 not measured, 155 flagged (edge 101, split slice 31, fill 28, ADC 13, holed slice 6, volume vs report 5, volume 1); **the known bad mask `11050_1001070` is now flagged** by both per-slice flags, rule fixed beforehand and not adjusted (ADR-0013). Full `make qc-auto` run (v2.0.0, 20 Dec, code `149aabd`, `$DATA/qc_auto/v1.2.0/summary.json`): 1,203 measured, 0 not measured, 122 flagged (edge contact 101, fill 28, ADC range 13, volume vs report 5, volume 1). **The known bad mask `11050_1001070` was not flagged by v2.0.0** (one piece in 3-D, normal volume, wrong shape): recorded as a limitation of that version, no threshold tuned (ADR-0013).
  ProstateX fetch built (`make data-fetch-prostatex`, idc-index + s5cmd, series pinned by IDC
  uuid + file digest; map checked against the IDC v26 index): run it on the Mac.
- **WS3** — done (GATE 2 passed 30 Dec 2026): `models/prostatedx_mm.py` (MONAI
  DynUNet, lesion + gland heads, soft gland volume → in-graph PSAD, fusion case head, image-only
  switch), multi-task loss with deep supervision, Lightning module (modality dropout on PSA,
  last-epoch checkpoint policy, OOF predictions), datamodule (dev folds only, QC-passed studies,
  lock re-check, augmentation per ADR-0010), dev-fold lesion targets on the crop grid
  (`make train-targets`, parity-tested against the pipeline), Platt calibration, Hydra configs +
  experiments, MLflow (SQLite) + provenance + dataset fingerprint, Modal `train` entrypoint
  (dry run by default, cost guardrail, timeout) and dev-only data upload. `fast_dev_run` on
  synthetic data runs in CI. ADR-0010 (architecture + recipe) accepted by B. 30 Dec 2026, on the Mac:
  `make train-targets` (1,204 studies, 1,203 usable) and `make train-bringup`
  (`$DATA/runs/train/bringup/20261230T150634Z_266bada`, finished). Launch path fixed before any
  paid run: Modal built the torch-free `serve` stage, mid-run checkpoints were never written, and
  preempted jobs restarted from zero (docs/TRAINING.md). Dev-fold data uploaded to Modal and the first
  `gpu_timing` run done (`20261230T163133Z_4b5e31c`): the GPU waited for data (2.79 s between steps, 0.47 s per step), so
  GPU runs now copy the files to local disk first (0.49 s between steps in the second run,
  `20261230T181158Z_38b99cc`). The first `mm_fold0` and `img_fold0` runs missed
  GATE 3 (gate log): both overfit. ADR-0010 amendment 1 (accepted) shortens training to 40 epochs and adds the
  baseline's missing intensity augmentation. Both were rerun and all four runs are published (`docs/RESULTS.md` R2): the multimodal model
  meets three of four limits and no longer declines late in training; the image-only model still overfits, so
  the gap between them is not a clean measure of the clinical inputs. GATE 3 passed on 31 Dec 2026 with the volume miss accepted by B (gate log).
  The image-first test on fold 0 (ADR-0010 amendment 2) is done (R3): it stopped the overfitting but failed two of its
  preset checks, so the training change is dropped. The case equation won rule 1, and ADR-0015 now makes
  equations on the image-only network the case score. Fold 0 is closed for recipe choices. Folds 1-3 are trained once each with the frozen recipe (1 Jan 2027, second launch; the first was
  cancelled by a launcher fault, sunk-cost log) and judged by the rules of ADR-0015 (R4): MRI-only score 0.810, with clinical data 0.838,
  difference +0.027 (95 % CI 0.011 to 0.044), so clinical data add to the image score. Development result, one seed per fold. Open: the
  export bundle and service must apply the case equations instead of the learned head (ADR-0015, Consequences).
- **WS4 / WS5** — done (GATE 3 passed 31 Dec 2026; provisional on GATE 4 for any test
  number; synthetic data only): `prostatedx.evaluate` toolkit (`docs/EVALUATION.md`):
  patient-clustered bootstrap, DeLong, `picai_eval` wrappers (AP, ranking score, lesion
  sensitivity at FP/case, permutation test), OOF-fixed operating points, calibration, decision
  curves, subgroup / PSA-availability / PI-RADS 3 analyses, biopsies avoided vs the PSAD
  rule, gland Dice / HD95 / Bland–Altman, Prostate158 metrics per ADR-0007, figures; 56
  known-answer unit tests. `make fusion-nested` (31 Dec 2026, across-folds case equations of ADR-0015) ran
  on folds 0-3 on 1 Jan 2027 (R4). `make robustness` (2 Jan 2027, rule in `docs/EVALUATION.md`, not yet run on real data): descriptive checks of
  the two case equations against input error, cut-off transfer, subgroups and missed cancers. Exploratory `make fusion-check` (rule in `docs/EVALUATION.md`): does clinical data add to
  the lesion map within one fold (R3, R4). Open: WS4 4-fold CV × 3 seeds (one seed done; more need B's approval) and ablations, the
  CV/OOF driver that writes these outputs with provenance, `make rescore-folds` (folds 0-3 on the service's crop; built 2 Jan 2027, not yet run on real data), `docs/SAP.md` (draft of 2 Jan 2027; twelve choices open for B, nothing frozen) freezing the
  choices listed in EVALUATION.md, `sap-v1`; WS5 the one-time runs after unlock.
- **WS6** — done (provisional on GATE 5; synthetic DICOM and an untrained random-init model
  only): ONNX export with torch-vs-ONNX Runtime parity and a hash-pinned model bundle
  (`prostatedx.export`, `make export-dummy`); FastAPI service (`/health`, `/ready`,
  `/v1/model-card`, `/v1/predict` zip upload, `/v1/predict/dicomweb` WADO-RS pull + STOW-RS
  push) on the shared preprocessing path with the QC gate returning 422 + reason codes;
  Pydantic schemas with units and ranges; highdicom SEG + SR (TID 1500); PHI-safe logs, archive
  safety, token auth; slim non-root `serve` image without torch; `compose.yaml` (Orthanc
  26.12.0 with DICOMweb + OHIF plugins, API, demo profile); `make serve` / `make demo`; CI
  container smoke test, SBOM and trivy report. `docs/DEPLOYMENT.md`. 20 Dec 2026: DICOM
  studies with more than one T2W series that fits the map get a `REPEATED_T2W` QC warning
  (ADR-0012: no header rule reproduces PI-CAI's choice between repeats). Open: first
  `make export-dummy && make serve && make demo` on the Mac (verify the Orthanc settings and the
  OHIF overlay), pin base images by digest, CPU latency on the Mac mini, then after GATE 5:
  trained bundle with calibration + operating points, GATE 6 run, and (with B's go-ahead)
  Hugging Face weights, GHCR images, release + DOI.
- **WS7** — done (structure and design content; every result cell is `PENDING` until GATE 5):
  `INTENDED_USE.md` (intended-use statement, context of use, why it would be SaMD, claims the
  evidence can and cannot support), `PRIVACY_SECURITY.md` (data inventory, STRIDE threat model
  with in-place vs WS6-planned controls, PHI rules, HIPAA/GDPR obligations),
  `REGULATORY_NOTES.md` (GMLP 10-principle mapping, IEC 62304 / ISO 14971 awareness, hazard
  table H1–H11, PCCP-style change plan, EU AI Act timing; guidance versions checked 17 Dec
  2026), `MODEL_CARD.md` (skeleton with placeholders), `checklists/TRIPOD_AI.md` (52 subitems)
  and `checklists/CLAIM_2024.md` (44 items) mapped to where each will be answered, README
  restructure (60-second summary, results table placeholder, architecture, docs index), and
  `tests/unit/test_docs_ws7.py` (notice present, checklists complete, no numbers in the model
  card before RESULTS.md). Open: fill results after GATE 5 (README, model card, checklists),
  demo GIF (after WS6), optional technical report and video, final regulatory/hazard review
  once fold-4 numbers exist.

## Publishing run summaries (all workstreams)

Official runs (not scratch, clean tree) get their aggregate summary committed under
`results/<experiment>/<run_id>/` with `make publish-results RUN_DIR=runs/<experiment>/<run_id>`, in the same
commit as their `docs/RESULTS.md` entry (`results/README.md`). Whoever produces or requests a
run tells B when it is ready to publish. Per-case outputs never enter git; their hashes do.
Fold-4 and Prostate158 results are published once, after `sap-v1`.

| Published run | Workstream | RESULTS.md | Date |
|---|---|---|---|
| `clinical_baseline/20261217T224511Z_96955d8` | WS1 | R1 | 2026-12-17 |
| `mm_fold0/20261230T182413Z_38b99cc` | WS3 | R2 | 2026-12-31 |
| `img_fold0/20261230T182442Z_38b99cc` | WS3 | R2 | 2026-12-31 |
| `mm_fold0/20261231T035303Z_d1237c1` | WS3 | R2 | 2026-12-31 |
| `img_fold0/20261231T035303Z_d1237c1` | WS3 | R2 | 2026-12-31 |
| `mm_fold0_detach/20261231T181139Z_9d71de9` | WS3 | R3 | 2026-12-31 |
| `img_fold0_detach/20261231T181139Z_9d71de9` | WS3 | R3 | 2026-12-31 |
| `fusion_nested/20270101T065551Z_6980f93` | WS4 | R4 | 2027-01-02 |
| `mm_fold1/20270101T022605Z_6980f93` | WS3 | R4 | 2027-01-02 |
| `img_fold1/20270101T022622Z_6980f93` | WS3 | R4 | 2027-01-02 |
| `mm_fold2/20270101T022622Z_6980f93` | WS3 | R4 | 2027-01-02 |
| `img_fold2/20270101T022622Z_6980f93` | WS3 | R4 | 2027-01-02 |
| `mm_fold3/20270101T022622Z_6980f93` | WS3 | R4 | 2027-01-02 |
| `img_fold3/20270101T022622Z_6980f93` | WS3 | R4 | 2027-01-02 |

## Gate log (dated; passes and failures)

| Date | Gate | Result | Evidence |
|---|---|---|---|
| 2026-12-17 | GATE 0 (WS0) | **passed** | Data complete and verified: PI-CAI Zenodo 6624726 (5 fold zips + LICENSE/README) md5-pinned in `data_manifests/zenodo/6624726.json`, each file md5-verified by `fetch.download` before extraction; T2W/ADC/HBV present for all 1,500 studies (`docs/DATA.md` image inventory); `picai_labels` @ `ce4a4723`. Plan §1 facts reproduced in DATA.md (fold sizes 300/298/302/304/296, patient-disjoint, centers, lesion/gland annotation coverage 1,500/1,500, T2W spacing order 3.0×0.5×0.5 > 3.6×0.3×0.3 > 3.0×0.342×0.342). Leakage guard and test locks unit-tested in CI. Prostate158: 158 cases (139 + 19); license field null on both Zenodo records (no data license, `docs/LICENSES.md`); label derivation per ADR-0007; non-empty reader-1 tumor masks 83 + 19 = 102 = the article's PCa count, so the secondary case-level analysis is eligible (56 mask-free controls); DWI is one 3-D volume per case (b = 1000 per the data article; NIfTI headers carry no b-value). |
| 2026-12-17 | GATE 1 (WS1) | **passed** | `docs/RESULTS.md` R1: `make clinical-baseline` at `96955d8` (clean tree; outputs sha256-cited). Pooled OOF AUROC `lr_psa` 0.629, `lr_age_psa` 0.671, `lr_report` 0.765. Like-for-like vs plan §1.2: `lr_psa` 0.629 vs raw PSA 0.633 (plan 0.63); `lr_report` 0.801 vs raw PSAD 0.767 on the 850 studies with PSAD (plan 0.77); all three pre-specified `gate1_sanity` checks pass. Independently recomputed from `oof.csv` (AUROCs, per-fold, rule operating points match; no fold-4 key; folds match the manifest). Study flow (`docs/LABELS.md` §4) adds up to the marksheet (425 positives = 335 dev + 90 fold 4). |
| 2026-12-30 | GATE 2 (WS2) | **passed** | Criterion 1 (≥ 98 % pass QC) met: v1.2.0 run, `$DATA/preprocessed/v1.2.0/qc_table.csv`, 1499/1500 = 99.93 % (dev 1203/1204, fold 4 296/296); only failure `10715_1000731` `FOV_MISMATCH`. `make preprocess-verify` on the Mac (20 Dec, 01:22 UTC): 1500/1500 studies complete in `/data/preprocessed/v1.2.0` (every output matches its sidecar's size and sha256; a QC-failed study counts as complete). QC cutoffs: ADR-0011 + amendment 1 (oblique-axial T2W, set from dev-fold geometry only, before looking). Criterion 2 (parity and conformance): synthetic DICOM↔MHA parity and the golden hash pass in CI; the real ProstateX DICOM↔MHA conformance test (`make test-conformance`) **failed its first real run** (20 Dec, Mac, `$DATA/conformance/prostatex/report.json`, code at the PR #21 merge): 20 ProstateX studies on disk, 17 matched to a dev-fold study, 14 conform exactly (max difference 0 on T2W, ADC, HBV and on the preprocessed tensors), 3 fail on T2W voxel values with an identical grid (ADC and HBV exact), 3 unmatched. Likely cause, to be confirmed by a rerun: 4 of the 20 studies hold two `t2_tse_tra` series with the same slice count (`data_manifests/external/prostatex.json`), and the reader broke that tie arbitrarily. The reader now takes the series acquired last (docs/SEQUENCE_MAPPING.md); pass criteria unchanged. **Second real run, all of ProstateX, also failed** (20 Dec, Mac, same report path, code `cae62ca`, tree dirty): 347 study folders, 246 matched to a dev-fold study, 99 unmatched, 2 without `t2_tse_tra`; 223 conform exactly (largest difference 0 on raw images and tensors, grid origin within 1e-6 mm), 1 rejected by QC on both paths, 22 fail. 21 failures: T2W voxel values differ on an identical grid, all in studies with 2–3 tied `t2_tse_tra` series; of the 53 compared studies with such repeats (same-grid repeats only: a repeat on another grid leaves a study unmatched, and 26 unmatched studies hold repeated T2W series; the report now counts those whose other repeat matches a dev-fold study) the reader's "acquired last" pick is the series the MHA was made from in 32, so PI-CAI did not use that rule (its rule is unknown). ADC and HBV exact in all 21. 1 failure (`10655_1000671`): the DICOM ADC series is rejected with `NON_UNIFORM_SLICES`; checked against IDC v26 directly: exactly one of the 353 ProstateX ADC series has a slice missing (18 instances in the IDC index, one 6 mm gap), so this is an incomplete public copy and the rejection is correct. Pass criteria unchanged; **criterion 2 not met**. The report now compares every repeated T2W series with the MHA (`t2w_repeats`, diagnostic only). Third run (diagnostics, 20 Dec 14:20 UTC, code `19a76a5`, tree dirty): PI-CAI's series is first acquired in 25, last in 27, middle in 1 of 53; no pre-registered rule fits (best 32/53). B's decision: **ADR-0012** judges conversion on PI-CAI's series (the repeat equal to the MHA), reports scan choice apart, and names `10655_1000671` as an input defect. Pass tolerances unchanged. **Fourth run, clean official run under ADR-0012: passed** (20 Dec, Mac, all of ProstateX, code `a90a9bc` = PR #28 merge, `git_dirty: false`, report sha256 `fe672c2b949398d0192694f7c0b6c6ac097bff48f30496f9863f3c4ee4b7fddb`): 347 folders, 246 compared, 245 conform exactly (largest difference 0 on raw images and tensors, grid deltas 0), 1 rejected identically by QC on both paths (`10715_1000731`, `FOV_MISMATCH`), 0 failed, 0 explained crop shifts; 98 unmatched (share within the 40 % limit), 2 without `t2_tse_tra`, 1 named input defect (`10655_1000671`); 61 fold-4 studies refused by the ID map before any voxel read; all six report checks true. Scan choice, reported apart: reader picked PI-CAI's repeat in 32 of 54 studies with repeated T2W (22 judged on PI-CAI's series). ProstateX map set to `verified: true`. **Criterion 2 met.** Both criteria are met. **GATE 2 passed: B signed off on 30 Dec 2026** ("I sign off."), with these limits accepted as documented. Gland masks are not radiologist-verified (tier 3 expert review not performed): tier 1 v2.1.0 flagged 155 of 1,203, and the tier 2 non-expert review of 40 studies is finished (`docs/QC_REVIEW_RECORD.md`). In that sample T2W and ADC did not clearly line up in 20 of 40; it is mostly flagged studies, so this is not a dataset rate, and it is to be watched in training. In 11 of the 17 studies where the outline was judged not inside the crop box, 0 % of the mask is outside. The sign-off opens training on real data; it approves no GPU spending (hard rule 11). |
| 2026-12-31 | GATE 3 (WS3), first attempt | **not passed** | `make eval-fold` on `$DATA/runs/train/mm_fold0/20261230T182413Z_38b99cc` at `38b99cc`, limits from ADR-0014: case AUROC 0.784 (limit 0.80) missed; lesion AP 0.388 (0.34) met; mean volume difference to the report -5.8 mL (±5) missed; limits of agreement ±32.0 mL (36.7) met. Image-only `img_fold0/20261230T182442Z_38b99cc`: AUROC 0.667, AP 0.258; multimodal minus image-only +0.117 (95 % CI 0.050-0.184). Causes and next recipe: ADR-0010 amendment 1. |
| 2026-12-31 | GATE 3 (WS3), second attempt | **passed, with one accepted miss** | `docs/RESULTS.md` R2, `results/mm_fold0/20261231T035303Z_d1237c1/`, limits from ADR-0014 unchanged: case AUROC 0.841 (limit 0.80) met; lesion AP 0.393 (0.34) met; mean volume difference to the report -5.7 mL (±5) **missed**; limits of agreement ±31.7 mL (36.7) met. The AI-made training masks are 6.6 mL below the same reports. Multimodal minus image-only +0.113 (95 % CI 0.060-0.167), but the image-only model still overfits. **B accepted the miss on 31 Dec 2026** ("i accept"), with this reason: the mean gland volume is 5.7 mL below the radiology reports (limit 5 mL). The AI-made training outlines are 6.6 mL below the same reports, so the miss comes from the training reference. The limit is unchanged. The outlines are not radiologist-verified, so we can't say whether they or the reports are closer to the truth. The 40-epoch recipe was chosen after seeing fold 0, so these scores are optimistic until folds 1-3 confirm them. This passes the gate; it approves no GPU spending (hard rule 11). |

## Rework / sunk-cost log

| Date | Failed gate | Dependent work affected | Action (reworked / dropped) | Cost (hours / $) |
|---|---|---|---|---|
| 2026-12-31 | GATE 3, first attempt | `mm_fold0` and `img_fold0` at `38b99cc` (100 epochs) | rerun with the recipe of ADR-0010 amendment 1 (~$3.30); these runs stay on record | ~$8.17 |
| 2026-12-31 | none (preset rule of ADR-0010 amendment 2) | `mm_fold0_detach` and `img_fold0_detach` at `9d71de9` | training change dropped; runs stay on record (RESULTS R3) | ~$3.30 |
| 2026-12-31 | none (launcher fault, ADR-0015) | six fold 1-3 runs, first attempt | cancelled by Modal when the launching Mac lost contact; launcher fixed and tested before each launch | ~$4.10 |
