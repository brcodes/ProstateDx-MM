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
| `fusion_check` | Exploratory (`make fusion-check`): do age, PSA and model PSAD add to the lesion map of a finished fold run? Cross-fitted logistic ladder, paired ΔAUROC; rule below | exploration, not a gate |
| `ensemble`, `rescore` | Scoring of raw studies with one or more image-only networks on the crop they find themselves, and the comparison of that crop with the supplied-mask crop on folds 0-3 (`make rescore-folds`); rule below | SAP D4, D6 |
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

## Exploratory fusion check (rule fixed 31 Dec 2026, before its first run on real data)

**Question.** On a finished fold run, do age, PSA and the model's own PSA density improve the ranking
of patients beyond what the lesion map already gives? Raised by the fold 0 runs: computed from their `oof.csv`
(`$DATA/runs/train/{img,mm}_fold0/20261231T035303Z_d1237c1`), the lesion map of the image-only
network ranked patients about as well as the multimodal case head (AUROC 0.819 to 0.847 against 0.841), so the gap between the two case heads does not measure what clinical data adds.

**Method** (`prostatedx.evaluate.fusion_check`, `make fusion-check`; CPU, no training on images).
- Image numbers: highest lesion-map value, mean of the top 0.1 % of the map, log(1 + suspicious
  volume in mL). All three always enter together; none is chosen by its score.
- Clinical numbers: age, log PSA. Density numbers: log(PSA / model gland volume), log(model gland
  volume). Report PSAD and report volume are never read (hard rule 4).
- Ladder: `clinical`, `clinical_model_psad`, `image`, `image_clinical`, `image_clinical_psad`. Each
  is the clinical baseline's pipeline (median imputation with missing flags, standardization, L2
  logistic regression, no tuning).
- The run's studies were held out for the network but not for these equations. Each equation is
  therefore cross-fitted inside the fold: patient-grouped, stratified 5-fold cross-validation,
  repeated 20 times with fixed seeds; a study's score is its mean held-out logit.
- Reported: AUROC of each rung and of the run's case head, and paired differences with 95 %
  patient-clustered percentile bootstrap intervals (2,000 replicates). The bootstrap keeps the
  cross-fitted scores fixed, so refitting and retraining variation are not in the interval.

**Primary comparison and reading.** `image_clinical_psad` minus `image` on the image-only 40-epoch
run `img_fold0/20261231T035303Z_d1237c1` (no clinical value ever reached that network). Whole
interval above 0: *gain*. Anything else: *undetermined*. **One fold never reads as "no gain"**: the
larger equation loses more to fitting inside a fold, which pulls the difference below its true value, and the interval
leaves refitting out. Only this comparison on this run carries a reading; all other rungs,
differences and runs are secondary and descriptive.

**Secondary analyses, descriptive only, no reading attached:**
- Specificity at 90 % sensitivity for the primary pair, the share of negatives spared a biopsy, with the threshold
  re-chosen in every bootstrap replicate.
- AUROCs of `image`, `clinical_model_psad` and `image_clinical_psad` among studies whose label rests on histology (`labels.verification`; `histopath_type` is a stratifier
  here and never an input). Biopsy was itself decided from MRI and PSA, so this group is selected
  on both and does not give an unbiased gain either.
- The image-equivocal third: the middle third of the cross-fitted `image` score. Defined from the
  lesion map, not from PI-RADS (hard rule 5). Selecting on the image score lowers the image AUROC
  inside the group by construction, so the difference there overstates the gain; the group answers
  only "can clinical numbers separate patients the image leaves undecided?".
- A group with fewer than 10 positives or 10 negatives is skipped.

**Not included: interaction terms.** A logistic equation already lets clinical numbers move the
probability most where the image is undecided, and one fold (87 positives) is too small to fit more
without adding analyst choices. The equivocal third covers the question descriptively.

**What 300 studies can show.** Idealized simulation (binormal scores, image AUROC 0.84, independent
clinical information, known weights, 29 % prevalence, 3,000 draws, seed 0; `python scripts/fusion_power_sim.py` prints these figures): a
true gain of 0.02 is detected in about 45 % of draws with 300 studies, 89 % with 900 and 96 % with
1,200; a true gain of 0.04 in about 78 % with 300. Real power is lower, because the equations are
fitted. With fully independent information the ceiling is about 0.87 (age and PSA at 0.697) to 0.88
(report PSAD at 0.739, R1), so a realistic gain is 0.01 to 0.04. **One fold can confirm a large gain
but cannot rule out a small one**; an *undetermined* reading is the expected outcome for a true gain
near 0.02 and is not evidence of no gain. The pooled out-of-fold studies of folds 0-3 (about 1,200)
are the adequate sample.

**Status of any result: exploratory.** The finished networks were partly shaped by the case loss
(the multimodal one with clinical inputs behind it), fold 0 guided the recipe, and there is one seed
per run. Results choose the next experiment. They are not performance estimates, change no gate
decision, and are not published under `results/` unless an ADR adopts the method.

**Reference-standard caveat.** Many negatives are MRI-negative studies without biopsy
(`docs/LABELS.md` section 1). Their label depends on an MRI reading, which favours image-based scores
and can understate what PSA adds. These data cannot remove that bias.

## Across-folds case equations (ADR-0015; written 31 Dec 2026, before any fold 1-3 run)

`prostatedx.evaluate.fusion_nested`, `make fusion-nested`. It implements points 3 and 4 of
`docs/adr/0015-image-only-network-and-case-equations.md`, which holds the rule; this section says
how the tool applies it. The within-fold mode above is pinned by ADR-0010 amendment 2 and is
unchanged. The tool had not been run on real data when this was written; the within-fold result on
fold 0 was known. Its one official run is `docs/RESULTS.md` R4 (1 Jan 2027).

- **Inputs, ladder, pipeline:** as above. `RUNS` = one image-only run per development fold.
- **Nested fitting.** The equations for fold *k* are fitted on the out-of-fold rows of the other
  three development folds and applied to fold *k*. No study is scored by an equation fitted on its
  own fold; nothing is tuned.
- **Headline:** the unweighted mean of the AUROCs of folds 1, 2 and 3. Fold 0 guided the recipe, so
  the mean over all four folds is secondary. Fold 0 rows still help to fit the equations of folds
  1-3: "without fold 0" refers to the studies scored, not to the fitting.
- **Differences and intervals:** differences of those means; 95 % percentile bootstrap, 2,000
  replicates, patients resampled within each fold, one set of resamples shared by all scores (so no
  interval depends on which optional scores are present), networks and equations held fixed. The
  intervals leave out retraining and refitting variation and are too narrow by that amount.
- **Primary comparison:** `image_clinical_psad` minus `image`, folds 1-3. Whole interval above 0:
  *gain*; whole interval below 0: *lower*; anything else: *undetermined*. Because the equations are
  held fixed, *lower* means that this fitted multimodal equation scores lower than the image
  equation; the cost of estimating its extra coefficients can cause that without the clinical
  inputs being harmful, so it is not evidence of harm. Only this comparison carries a reading.
  On synthetic studies of the real fold sizes whose PSA carries no signal
  (`scripts/fusion_nested_null_sim.py`, 40 draws, 300 replicates each), the reading was *lower* in
  4 draws, *gain* in none and *undetermined* in 36, with a mean difference of −0.0017.
- **Secondary, descriptive:** all four folds; pooled AUROC; `COMPARE` = the multimodal networks'
  learned case heads on the same folds and studies (`case_head_compare`; contains run-to-run
  variation); `image_clinical_psad_psa_fallback`, where a study without PSA gets the image
  equation's score instead of an imputed PSA.
- **Official run:** clean tree; all four folds; fold 0 from `img_fold0/20261231T035303Z_d1237c1`;
  every run in `RUNS` recorded as image-only (`model.clinical: false`) and trained from a clean
  tree. Otherwise the tool refuses (`ARGS="--experiment scratch"` lifts this for trials, which are
  never cited). The result names each input run with the sha256 of its `oof.csv`.
- **Status of the result:** development folds, one training seed per fold; not a test result. It is
  written as `metrics.json` + `provenance.json` and is published with `make publish-results`.
- **Residual dependence.** The networks of the other folds trained on fold *k*'s studies, so the rows
  an equation is fitted on come from networks that saw fold *k*'s labels. This is the usual
  second-order dependence of stacking and does not put a study's own label into its own score.
- **What it can show:** see ADR-0015, "What this can show". *Undetermined* is a likely result even
  if clinical data help a little, so superiority of the multimodal score is not a claim to
  pre-specify; a non-inferiority margin is a SAP choice (below) and is not applied by the tool.

## Development scores on the service's crop (rule written 2 Jan 2027, before the first real run)

`prostatedx.evaluate.rescore`, `make rescore-folds`. Free, CPU. SAP decision D6 and section 11: every
development score so far used a crop centred on the supplied gland mask, which the service does not have.
Folds 0-3 are scored again from the raw images with the service's crop (the network finds the gland), and
the case equations are refitted across folds on the new numbers. What was known when the rule was
written: R4, and nothing about the new crop.

- **Compared:** the `image` equation and the multimodal equation with the image fallback for studies without
  PSA. Each is fitted on its own crop's rows, as it would be used.
- **Headline:** mean AUROC of folds 1-3, service crop minus mask crop, same studies, 95 % paired patient
  bootstrap. `kept` = the whole interval is above -0.02; `worse` = the whole interval is below -0.02;
  otherwise `undetermined`. 0.02 is the margin proposed in the SAP (D2).
- **Consequence:** if both scores are `kept` and the mean lesion AP of folds 1-3 falls by at most 0.03
  (a judgement, not derived from data), the recipe is unchanged and the extra seeds may start. Anything else
  stops the plan: the causes are looked at and B decides. A new recipe would need its own amendment.
- **Lesion AP:** both crops are scored in this run and judged on the uncropped grid against the same target, so a
  lesion that a crop misses counts as missed. (Changed before the first real run, after review: the first version
  used targets cut to each crop, which hides such lesions.) The AP of `make eval-fold`, whose target is cut to the mask crop,
  is listed for reference. Lesions cut (over 10 % outside) or missed by the service's crop are also counted.
- **Resuming:** a kept study is reused only if its label, annotation, gland mask and images are unchanged and its maps are there.
- **Control:** before each fold, three studies are scored on the training crop and must reproduce the run's own
  `oof.csv` (case logit within 0.1). It shows that checkpoint, data and preprocessing are the same.
- **Descriptive:** gland Dice and volume against the whole supplied mask (gland outside the crop counts as missed), distance between the two crop centres, share of the gland outside the crop,
  number of gland predictions, and how many studies the service's field-of-view check (central box) would flag
  or refuse. All are scored: the governing check is the one of the v1.2.0 run (SAP section 3).
- Several seeds per fold are supported: one crop from the mean gland map, numbers averaged after the
  transformation (SAP section 4). The rule above is for one network per fold.

The case score itself (average, equation, calibration, cut-offs) is `prostatedx.clinical.case_score`: plain
numbers and NumPy, shared by this rescoring, the locked evaluation and the service.

## Robustness checks on the development result (rule written 2 Jan 2027, before their first run)

`prostatedx.evaluate.robustness`, `make robustness`. Descriptive checks of the two main case scores
of ADR-0015 (the `image` and `image_clinical_psad` equations on the image-only networks), folds 1-3,
development data only. The across-folds result (`docs/RESULTS.md` R4) was known when this was
written; none of the numbers these checks produce were. Nothing here carries a reading, changes the
recipe or the equations, or is a claim. Their purpose is to show before the locked tests where the
result is fragile.

- **Equations:** fitted for fold *k* on the other three development folds, as in `fusion_nested`.
- **Cut-off:** per fold and score, the highest threshold with at least 90 % sensitivity on the
  fitting rows, applied unchanged to the held-out fold.
- **1. Cut-off transfer.** Sensitivity and specificity on the held-out folds at that cut-off, mean
  of folds, 95 % patient bootstrap within folds with the cut-offs fixed. It shows whether a frozen
  cut-off keeps its sensitivity on new patients.
- **Checks 2 and 3** concern the multimodal score and only studies with a PSA: a study without one
  has no PSA or density to get wrong, and its imputed values would not move. The number left out is
  reported.
- **2. Systematic input error.** PSA, or the model's gland volume, multiplied by 0.8, 0.9, 1.1 or
  1.2 for every study (for example another assay, or a gland head that measures small). A common
  factor moves the score of every study with a PSA equally, so their AUROC cannot change;
  sensitivity, specificity and the share of flipped calls are reported.
- **3. Random input error.** Each study's PSA, or volume, multiplied by its own log-normal factor
  (median 1, standard deviation of the log 0.1 or 0.2), 200 seeded draws: mean and 2.5-97.5
  percentile range over the draws (a spread, not a confidence interval) of the AUROC change,
  sensitivity, specificity and share of flipped calls.
- **4. Subgroups.** AUROC of both scores and their difference over all studies and by center, label verification
  (histology or MRI only), PSA band, age band, model volume band and each preprocessing warning. A
  stratum counts in a fold only with at least 10 studies of each class; the mean is over the folds
  that count, and the counts are given. No intervals: the strata are many and small, and are read
  as a pattern. The histology stratum is selected on the outcome's pathway (biopsy was decided from
  MRI and PSA), so its AUROC is biased and is read only next to the all-studies value.
- **5. Missed cancers.** Positives below the image score's cut-off: how many, by ISUP grade group,
  with median PSA, model volume and highest lesion-map probability next to the positives it calls,
  how many of them the multimodal score calls, and how many positives the image score calls but the
  multimodal score misses. A median over fewer than 5 studies is withheld.
- Studies without PSA are scored with imputed values here, as in the R4 main analysis, not with the
  image-equation fallback.

`center`, `histopath_type` and `case_ISUP` are used only to form strata of finished predictions;
they never enter an equation (hard rule 4). PI-RADS is not used. The output holds counts and summary
statistics only. Not covered here: the crop found by the model instead of the supplied masks (a
rescoring of the networks, done separately), retraining variation (needs more seeds) and image
perturbations.

## Choices the SAP must freeze (current defaults are proposals)

The draft plan is `docs/SAP.md` (2 Jan 2027, not approved, not frozen). Where the two differ, the plan goes first.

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
| Case score for the ranking score | case-head probability in code; the draft SAP proposes the multimodal equation score (ADR-0015) | `detection.evaluate_detection` |
| Non-inferiority margin, multimodal vs image-only case score (ΔAUROC) | 0.02 (suggestion; B decides) | not in code; `fusion_nested` reports the interval |

## Tests

`tests/unit/test_robustness.py`: density moves with PSA and against volume; cut-offs never use the held-out fold; a common factor leaves the AUROC of studies with a PSA unchanged, also when other studies lack one; the cut-off reaches 90 % on its fitting rows; medians of small groups are withheld; the output is strict JSON; fold-4 rows of the QC table are dropped; counts add up; refusals name no study; the command writes aggregates only.

`tests/unit/test_fusion_nested.py`: a planted gain is found across folds; the headline leaves fold 0 out of scoring but not of fitting; a fold's labels never change its own scores; intervals do not depend on the comparator; studies without PSA get the image equation's score; refusals (repeated, single or locked folds, shared patients, label or study mismatch, runs that are not official) name no study; the command writes aggregates only.

`tests/unit/test_rescore.py`, `test_case_score.py`: the crop follows the network and never the supplied mask; networks share one crop; the service's field-of-view verdict equals the pipeline's without a mask; averaged inputs equal the shared case score; the plain-number equations equal the fitted pipelines, missing values included; a checkpoint that does not reproduce its rows is refused; fold 4 is refused; aggregates only.

`tests/unit/test_fusion_check.py`: a planted clinical gain is found, no planted gain is not read as gain, report columns are never read, locked or mixed-fold files are refused.

`tests/unit/test_eval_*.py`: known answers on hand-built inputs (DeLong vs the naive 1988
definition and a 2 × 2 hand example; AP = 7/12 on a three-case detection set; exact
permutation p = 1/20; net benefit 0.275; Bland–Altman bias and limits; HD95 = slice spacing
for a one-slice shift; calibration slope 0.5 and intercept 0.5 recovered from simulated
miscalibration; patient clustering keeps studies together and does not shrink the CI when
studies are duplicated). All inputs are synthetic.
