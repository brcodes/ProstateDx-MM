# Evaluation and statistics toolkit (`prostatedx.evaluate`)

**Status: provisional (built ahead of GATE 3 / GATE 4 on synthetic data only).** No result in
this document; every number reported later must come from a logged run (hard rule 7). This
page describes what the code computes and lists the choices that `docs/SAP.md` must freeze
before any unlock.

## Modules

| Module | What it computes | Plan §2.6 item |
|---|---|---|
| `bootstrap` | Patient-clustered percentile bootstrap (default 2,000 replicates): one metric, a paired difference with a bootstrap p-value, or any statistic of row indices | all CIs |
| `delong` | Fast DeLong (Sun & Xu 2014) AUROC variance, CI and paired test | ΔAUROC, secondary |
| `detection` | `picai_eval` wrappers: softmax → detection map, lesion AP, case AUROC (case head or map max), ranking score, lesion sensitivity at FP/case, patient-clustered CIs, the cross-run permutation test | lesion level, ranking score |
| `operating_points` | Thresholds for 90% / 95% sensitivity fixed on OOF predictions, then applied with CIs | operating points |
| `calibration` | Calibration intercept (slope fixed at 1), slope, Brier, reliability table with Wilson bars. Measures calibration only; the Platt *recalibration* fitted on OOF logits lives in `prostatedx.train.calibration` (WS3) | calibration |
| `decision_curve` | Net benefit for the model, binary rules (PSAD), biopsy-all and biopsy-none; net interventions avoided per 100 | clinical utility |
| `subgroups` | Per-stratum AUROC and paired ΔAUROC (forest-plot rows), PSA-availability ΔAUROC, the PI-RADS 3 ΔAUROC (stratification only), descriptive-only tables for outcome-defined strata | multimodality analyses, subgroups |
| `clinical_utility` | Biopsies avoided and csPCa missed by the model at a fixed threshold vs the PSAD rule, with paired CIs | biopsies avoided vs PSAD rule |
| `gland` | Dice, HD95 (mm), volume (mL), Bland–Altman (bias, LoA, CIs, proportional-bias slope; difference or log-ratio scale) | gland head |
| `prostate158` | ADR-0007 analyses only: gland vs reader-1 whole gland, PI-RADS ≥ 4 lesion detection (reader 1; reader 2 secondary), the inter-reader ceiling, and the conditional case-level analysis that refuses to run unless the 102-mask audit gate passed | external test |
| `case_level` | One-call bundle per model (AUROC/AUPRC with clustered and DeLong CIs, frozen operating points, calibration) and pairwise model comparisons | case level |
| `plots` | ROC (with bootstrap band), PR, reliability, decision curve, forest, Bland–Altman PNGs | figures |
| `fold` | GATE 3 scoring of one trained fold (`make eval-fold`): case AUROC, lesion AP, gland Dice and volume agreement, paired ΔAUROC to another run, checked against the limits in ADR-0014 | GATE 3 |
| `metrics` | WS1 helpers kept for the clinical baseline; `cluster_bootstrap_ci` now delegates to `bootstrap` (same random draws, same output) | — |

## Conventions

- **Clustering.** Every bootstrap resamples patients and keeps all of a patient's studies.
  Prostate158 has one study per patient, so its clusters are the cases.
- **Replicates with one class** are skipped for rank metrics; `n_used` is reported next to
  `n_boot` so that a skipped share is visible.
- **Thresholds are never fitted on a test set.** `operating_points.fix_operating_points` runs
  on OOF predictions; the SAP freezes the numbers; fold 4 and Prostate158 only receive them.
- **Paired comparisons:** the patient-clustered paired bootstrap is primary; DeLong is
  secondary (it assumes independent studies, and a few PI-CAI patients have two).
- **Across trained instances** (seeds × folds), `detection.permutation_test` wraps
  `picai_eval`'s one-sided permutation test on per-run scores.
- **PI-RADS** only selects strata. No function scores PI-RADS as a competitor (hard rule 5).
- **Outcome-defined strata** (`histopath_type`) get counts and score quartiles only.
- **Calibration fits** are unpenalized IRLS. If a fit does not converge, intercept and slope
  are NaN with `calibration_fit_converged: false`.

## `picai_eval` facts checked against the installed source (1.4.13)

- `evaluate(y_det, y_true, subject_list=..., min_overlap=0.10, overlap_func="IoU")`. A
  detection map must have one confidence per connected component; softmax input raises.
- Case score defaults to the maximum of the detection map. Our wrapper can replace it with
  the case-head probability (and the case label with the study label); the summary records
  which source was used.
- `Metrics.bootstrap_score_ci` resamples studies, so we use our own patient-clustered loop.
- `calculate_counts` sets the last point's TP to the previous one ("extend curve to
  infinity"). When no lesion is missed, that drops a real point and `lesion_TPR_at_FPR`
  under-reports. `detection.lesion_sensitivity_at_fp` counts it; the two agree whenever any
  lesion is missed. Both behaviours are pinned by tests.
- The picai_baseline nnU-Net evaluation (pinned `2f31d8e7`) extracts lesion candidates with
  `report_guided_annotation.extract_lesion_candidates(pred, threshold="dynamic")`; we use the
  same.

## Choices the SAP must freeze (current defaults are proposals)

| Choice | Proposed default | Where |
|---|---|---|
| Bootstrap replicates / CI | 2,000, percentile 95% | `bootstrap.N_BOOT_DEFAULT` |
| Sensitivity targets | 90%, 95% on OOF | `operating_points.TARGET_SENSITIVITIES` |
| Lesion extraction | `threshold="dynamic"` | `detection.EXTRACTION_THRESHOLD` |
| Lesion hit criterion | IoU ≥ 0.10 | `detection.MIN_OVERLAP` |
| FP/case points (lesion sensitivity) | 0.25, 0.5, 1.0 | `detection.DEFAULT_FP_PER_CASE` |
| Decision-curve thresholds | 5–30%, step 1% | `decision_curve.DEFAULT_THRESHOLDS` |
| Reliability bins | 10, equal-count | `calibration.reliability_curve` |
| Age / PSA / volume bands | <60, 60–69, ≥70 y · <4, 4–10, 10–20, ≥20 ng/mL · <40, 40–80, ≥80 mL | `subgroups.*_EDGES` |
| Smallest stratum with an AUROC | ≥ 5 positives and ≥ 5 negatives | `subgroups.MIN_PER_CLASS` |
| PSAD-rule comparison threshold | model threshold matched to the rule's OOF sensitivity, plus the 90% / 95% points | `clinical_utility.threshold_matching_rule` |
| HD95 definition | max of the two directed 95th-percentile surface distances (MONAI's) | `gland.hd95` |
| Gland volume agreement scale | difference (mL) primary; log-ratio secondary | `gland.bland_altman` |
| Case score for the ranking score | case-head probability | `detection.evaluate_detection` |

## Tests

`tests/unit/test_eval_*.py`: known answers on hand-built inputs (DeLong vs the naive 1988
definition and a 2 × 2 hand example; AP = 7/12 on a three-case detection set; exact
permutation p = 1/20; net benefit 0.275; Bland–Altman bias and limits; HD95 = slice spacing
for a one-slice shift; calibration slope 0.5 and intercept 0.5 recovered from simulated
miscalibration; patient clustering keeps studies together and does not shrink the CI when
studies are duplicated). All inputs are synthetic.
