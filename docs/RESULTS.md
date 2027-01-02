# RESULTS

Every number here comes from a logged run. The source (run directory, git SHA, output-file
hash) is cited with each entry (hard rule 7). Entries are appended in date order and never edited
after the fact. A correction is a new entry that names the one it supersedes.

**Published summaries.** Each entry's aggregate outputs (`metrics.json`, `provenance.json`, and a
`PUBLISHED.json` with the sha256 of every copied and withheld file) are committed under
`results/<experiment>/<run_id>/` by `make publish-results`, in the same commit as the entry.
Per-case outputs (`oof.csv`, predictions) are never committed; their hashes are. See
`results/README.md`.

**Research use only.** None of this is clinical validation. Development-fold CV numbers
are **not** test-set results: they were used to build and check the pipeline. Locked test numbers
(fold 4, Prostate158) appear only after `sap-v1` (WS5).

---

## R1 — Clinical-only comparators, development CV (WS1, 2026-12-17)

**Purpose:** the GATE 1 sanity check of the label, split and leakage pipeline. These are also
the clinical-only comparators that the multimodal model will be measured against on OOF
predictions. They are not a test result.

**Source.** `make clinical-baseline` on the Mac mini, from a clean tree.

| Field | Value |
|---|---|
| Run directory | `$PROSTATEDX_DATA/runs/clinical_baseline/<UTC stamp>_96955d8/` (`provenance.json` `created_utc` 2026-12-17T22:45:11Z) |
| Published summary | `results/clinical_baseline/20261217T224511Z_96955d8/` (`metrics.json`, `provenance.json`; `oof.csv` withheld, hash in `PUBLISHED.json`) |
| git SHA | `96955d832a7d297e4a94b53006a8252abc1606a4` (`git_dirty: false`) |
| picai_labels | `ce4a4723d7c46d882a6cbaacb40ed6c4be86282f` |
| Split manifest sha256 | `b063aac50fd343ac9204ee81186bc95bb2fbd1d7917804db8fbcf1a7187f6baf` (matches the committed file) |
| Seed, bootstrap | 20261217; 2,000 patient-clustered replicates (percentile CIs) |
| Output sha256 | `metrics.json` `872e1eb8…82bb7` · `oof.csv` `6814f3b7…83b9c` · `provenance.json` `e2062be6…d96d` |

Full hashes: `metrics.json`
`872e1eb8c90df1cd1276b9802db2b6ebb2e804b09247c459b0ba00819fb82bb7`, `oof.csv`
`6814f3b791a5e78d78a8895c07b6a6c1dc3fb85a171a5b1061416b637a283b9c`, `provenance.json`
`e2062be6ed08f57928b5dd6cf2f8e135d23c98fec61cc01af73c8ee9e574d96d`. The outputs are not in git
(hard rule 1).

**Cohort.** PI-CAI development folds 0–3: 1,204 studies, 1,180 patients, 335 csPCa-positive
(27.8%). Flow: `docs/LABELS.md` §4. Fold 4 was not loaded. `oof.csv` holds no fold-4 key; this
was checked against the split manifest.

**Design.** Fit on three folds, predict the fourth (official folds, patient-disjoint), then pool
the out-of-fold predictions. The models were pre-specified in `docs/LABELS.md` §5 with no tuning.
Inputs are report-based (marksheet) values, which the clinical comparator is allowed to use
(hard rule 4).

### Logistic regressions (pooled OOF)

| Model | Inputs | AUROC (95% CI) | AUPRC (95% CI) | Per-fold AUROC (0 / 1 / 2 / 3) | Brier | Cal. slope |
|---|---|---|---|---|---|---|
| `lr_psa` | log PSA | 0.629 (0.593–0.663) | 0.413 (0.363–0.467) | 0.665 / 0.629 / 0.602 / 0.623 | 0.191 | 0.98 |
| `lr_age_psa` | age, log PSA | 0.671 (0.636–0.705) | 0.443 (0.391–0.505) | 0.697 / 0.665 / 0.645 / 0.690 | 0.185 | 0.97 |
| `lr_report` | age, log PSA, log report PSAD, log report volume | 0.765 (0.735–0.795) | 0.547 (0.496–0.605) | 0.739 / 0.749 / 0.783 / 0.800 | 0.166 | 0.94 |

CIs are 95% percentile intervals from a patient-clustered bootstrap of the pooled OOF
predictions with the fitted models held fixed. They don't include refit (training-set)
variance. The AUPRC reference (prevalence) is 0.278. Mean predicted risk matches the observed rate to
within 0.001 for all three models.

### PSAD threshold rules (biopsy if report PSAD ≥ t; missing PSAD ⇒ biopsy)

| Rule | Sensitivity | Specificity | PPV | NPV | Biopsies avoided | csPCa missed |
|---|---|---|---|---|---|---|
| PSAD ≥ 0.10 | 0.958 | 0.241 | 0.327 | 0.937 | 18.5% | 14 / 335 |
| PSAD ≥ 0.15 | 0.830 | 0.440 | 0.363 | 0.870 | 36.5% | 57 / 335 |
| PSAD ≥ 0.20 | 0.722 | 0.547 | 0.381 | 0.836 | 47.2% | 93 / 335 |

n = 1,204. 354 studies had no reported PSAD and were referred. Their effect is shown below:
the same rules restricted to the 850 studies with PSAD (236 csPCa+). Those figures were
derived from `oof.csv` above by row filtering.

| Rule (PSAD present, n = 850) | Sensitivity | Specificity | PPV | NPV | Biopsies avoided | csPCa missed |
|---|---|---|---|---|---|---|
| PSAD ≥ 0.10 | 0.941 | 0.340 | 0.354 | 0.937 | 26.2% | 14 / 236 |
| PSAD ≥ 0.15 | 0.758 | 0.622 | 0.436 | 0.870 | 51.6% | 57 / 236 |
| PSAD ≥ 0.20 | 0.606 | 0.774 | 0.507 | 0.836 | 66.8% | 93 / 236 |

The rules have no fitted parameters, so they are evaluated on all development studies rather
than per fold. No CIs are shown for the rules in this entry.

### GATE 1 sanity check (`gate1_sanity`, pre-specified in LABELS.md §5)

| Check | Value | Result |
|---|---|---|
| `lr_psa` within 0.03 of raw PSA AUROC | 0.629 vs 0.633 (n = 1,173 with PSA) | pass |
| `lr_report` ≥ raw PSAD AUROC − 0.05, on studies with PSAD | 0.801 vs 0.767 (n = 850) | pass |
| `lr_report` < 0.90 (leakage ceiling) | 0.765 | pass |

Compared like for like with the PROJECT_PLAN §1.2 profile on all 1,500 studies:
- `lr_psa` (0.629) vs raw PSA (0.633 here; 0.63 in §1.2).
- `lr_report` on studies with PSAD (0.801) vs raw PSAD (0.767 here; 0.77 in §1.2, n = 1,049).

The pooled `lr_report` AUROC (0.765) also covers the 354 studies without PSAD.

### Independent checks of this run (cloud session, 2026-12-17)

- AUROC, per-fold AUROC and every rule operating point above were recomputed from `oof.csv`
  with separate code (scikit-learn `roc_auc_score`, plain counting). All of them match `metrics.json`.
- Fold assignments in `oof.csv` match the committed split manifest. No study key is in fold 4,
  and no key is duplicated.

### Limitations and observations (read before using these numbers)

1. **Missing PSAD is almost entirely one center.** PSAD is missing for 99% of PCNN development
   studies, against 7% at RUMC and 15% at ZGT. This is a descriptive count. `center` is not a
   model input. So in `lr_report` the PSAD-missing indicator acts mostly as a PCNN indicator,
   and the PSAD rules refer nearly every PCNN patient to biopsy. The "biopsies avoided" share
   therefore comes almost entirely from RUMC and ZGT.

   csPCa prevalence is the same with and without PSAD (28.0% vs 27.8%), so the indicator carries
   little label information. On the 354 studies without PSAD, `lr_report` reaches AUROC 0.662,
   against 0.801 on studies with PSAD. This center/report-practice dependence is why the
   primary model derives PSAD from the images (ADR-0003). Per-center analysis is planned for
   WS4 (leave-one-center-out).
2. Report PSAD and volume are radiologist ellipsoid estimates. Their agreement with PSA/volume
   is only moderate (`docs/DATA.md`).
3. The reference-standard caveats in `docs/LABELS.md` §1 apply: MRI-only negatives without
   follow-up, and biopsy sampling error.
4. Development CV only. Fold 4 is untouched, so these numbers are no estimate of performance on
   new data.

**GATE 1:** passed on this evidence. The entry is recorded in the `docs/STATUS.md` gate log.

---

## R2 — First multimodal and image-only models, fold 0 (WS3, 2026-12-31)

**Purpose:** the GATE 3 check of the training recipe on one development fold. Two recipes were run,
one seed each. Neither is a test result, and neither is an estimate of performance on new patients.

**Source.** Trained on Modal (L40S) and scored on the Mac mini with `make eval-fold`, all from clean
trees. Data fingerprint, configuration and seed are in each `provenance.json`; the sha256 of every
copied and withheld file is in each `PUBLISHED.json`.

| Attempt | Recipe | Multimodal | Image-only |
|---|---|---|---|
| 1 (`38b99cc`) | 100 epochs (ADR-0010) | `results/mm_fold0/20261230T182413Z_38b99cc/` | `results/img_fold0/20261230T182442Z_38b99cc/` |
| 2 (`d1237c1`) | 40 epochs, full baseline intensity augmentation (ADR-0010 amendment 1) | `results/mm_fold0/20261231T035303Z_d1237c1/` | `results/img_fold0/20261231T035303Z_d1237c1/` |

**Cohort.** Trained on folds 1-3, scored on fold 0: 300 studies, 295 patients, 87 csPCa-positive, 91
lesions. The report gives a gland volume for 296 of them. Fold 4 was not loaded.

### Scores (95 % CI, 2,000 patient-clustered bootstrap replicates)

| | Limit (ADR-0014) | Multimodal, attempt 1 | Multimodal, attempt 2 | Image-only, attempt 1 | Image-only, attempt 2 |
|---|---|---|---|---|---|
| Case AUROC | ≥ 0.80 | 0.784 (0.728-0.836) | **0.841 (0.795-0.885)** | 0.667 (0.596-0.736) | 0.728 (0.666-0.788) |
| Lesion AP | ≥ 0.34 | 0.388 (0.283-0.512) | **0.393 (0.289-0.520)** | 0.258 (0.163-0.373) | 0.312 (0.227-0.438) |
| Mean volume, model − report (mL) | within ±5 | −5.8 (−7.7 to −3.9) | **−5.7 (−7.6 to −3.9)** | −5.5 (−7.4 to −3.7) | −5.4 (−7.3 to −3.5) |
| 95 % limits of agreement, half-width (mL) | ≤ 36.7 | 32.0 | **31.7** | 32.1 | 32.3 |
| Mean gland Dice against the training masks | none | 0.919 | 0.919 | 0.918 | 0.912 |

The limits apply to the multimodal model. Attempt 2 meets three of the four and misses the mean volume
difference by 0.7 mL. The intervals hold the trained model fixed; they do not include seed-to-seed
variation.

### Multimodal minus image-only, same 300 studies

| | ΔAUROC | Paired bootstrap 95 % CI | DeLong p |
|---|---|---|---|
| Attempt 1 | +0.117 | 0.050 to 0.184 | 0.0007 |
| Attempt 2 | +0.113 | 0.060 to 0.167 | 0.00004 |

The gap between these two trained models is larger than chance in the choice of patients explains.
**It is not a clean measure of what PSA and age add**, because the image-only model still overfits
(next section). There is one seed per model, so variation between training runs is not covered either.

### Is there still a late decline?

Case head on the 300 fold-0 studies during attempt 2 (MLflow databases
`$PROSTATEDX_DATA/mlflow/modal/20261231T035303Z_d1237c1_{mm,img}_fold0.db`):

| Epoch | Multimodal AUROC | Multimodal case loss, training / held-out | Image-only AUROC | Image-only case loss, training / held-out |
|---|---|---|---|---|
| 5 | 0.791 | 0.508 / 0.513 | 0.675 | 0.559 / 0.572 |
| 10 | 0.820 | 0.467 / 0.464 | 0.789 | 0.502 / 0.516 |
| 15 | 0.831 | 0.441 / 0.446 | 0.817 | 0.447 / 0.478 |
| 20 | 0.850 | 0.427 / 0.425 | 0.785 | 0.396 / 0.499 |
| 25 | 0.847 | 0.411 / 0.442 | 0.793 | 0.329 / 0.530 |
| 30 | 0.841 | 0.383 / 0.441 | 0.743 | 0.181 / 0.719 |
| 35 | 0.850 | 0.359 / 0.435 | 0.737 | 0.083 / 0.960 |
| 40 (scored) | 0.841 | 0.289 / 0.450 | 0.728 | 0.042 / 1.018 |

- **Multimodal: no material decline.** The AUROC stays between 0.841 and 0.850 from epoch 20, and the
  held-out loss is nearly flat.
- **Image-only: yes.** The AUROC falls from 0.817 at epoch 15 to 0.728, while the training loss goes
  toward zero and the held-out loss doubles. The case head still memorizes the training studies.
- Only the last epoch counts as a result. The higher values along the way were picked by looking at
  the held-out studies and must not be quoted as performance.

### Gland volume

The AI-made training masks are themselves 6.6 mL smaller than the reports on average (95 % CI 4.7 to
8.4; half-width of their limits of agreement 31.7 mL). The attempt 2 multimodal model is 0.8 mL larger than those masks
(95 % CI 0.3 to 1.4; limits of agreement −9.4 to +11.1 mL). So the miss comes from the training
reference, not from the volume head. No radiologist has verified the masks, and report volumes are
usually ellipsoid estimates, so these data cannot say which of the two is closer to the truth. Smaller
volumes make the model's PSA density higher than one computed from the report volume.

### Limitations (read before using these numbers)

1. **Attempt 2 is optimistic.** Its epoch number was chosen after looking at fold-0 curves of attempt 1.
   Folds 1-3 had no part in that choice and are the check of this recipe.
2. One fold and one seed per model. Attempt 2 changed epochs and augmentation together, so these runs
   cannot say which one helped.
3. The clinical-only models reached 0.697 (age, PSA) and 0.739 (with report PSAD and volume) on this
   fold (R1). No paired comparison with them has been made.
4. T2W and ADC did not clearly line up in 20 of the 40 mostly flagged studies of the non-expert review
   (`docs/QC_REVIEW_RECORD.md`). The effect on lesion detection is unknown.
5. The reference-standard caveats in `docs/LABELS.md` §1 apply.

**GATE 3:** passed on 31 Dec 2026 with the volume miss accepted by B; the reason is in the
`docs/STATUS.md` gate log.

---

## R3 — Image-first test on fold 0 (WS3, 2026-12-31)

**Purpose:** the test of ADR-0010 amendment 2: the case loss no longer reshapes the image encoder, and a plain
case equation competes with the learned case head. The rules were committed before the runs (PR 48). Fold 0 is the
exploration fold; none of these numbers is a performance estimate of the final model.

**Source.** Trained on Modal (L40S) at `9d71de9`, scored on the Mac mini with `make score-runs` at `83a21f2`, clean trees.
The equation tool is unchanged since `e164adc`, the version fixed in the amendment.

| | Multimodal | Image-only |
|---|---|---|
| This test (seed 20261217 / 20261218) | `results/mm_fold0_detach/20261231T181139Z_9d71de9/` | `results/img_fold0_detach/20261231T181139Z_9d71de9/` |
| Reference: amendment 1 runs (R2), scores | `results/mm_fold0/20261231T035303Z_d1237c1/` | `results/img_fold0/20261231T035303Z_d1237c1/` |
| Reference: their `fusion_check.json`, made at `e5f32c9`, not in git | `$PROSTATEDX_DATA/runs/train/mm_fold0/20261231T035303Z_d1237c1/`, sha256 `0e2bb8133b399e40303f3e45f7b24aef80e6fdde3b91d5d10158044f55468dc1` | `$PROSTATEDX_DATA/runs/train/img_fold0/20261231T035303Z_d1237c1/`, sha256 `aadd751b74f9eeb9a67e5ccc5cf2348ae5149672c6657b9536964d50f069af5a` |

Same cohort as R2: 300 studies, 295 patients, 87 csPCa-positive. Intervals are 95 %, 2,000 patient-clustered bootstrap replicates,
with trained models and cross-fitted scores held fixed.

### Case AUROC

| | Multimodal, this test | Multimodal, amendment 1 | Image-only, this test | Image-only, amendment 1 |
|---|---|---|---|---|
| Learned head | 0.848 (0.802-0.893) | 0.841 | 0.837 (0.784-0.887) | 0.728 |
| Equation, lesion map only | 0.811 (0.751-0.870) | 0.838 | **0.795 (0.732-0.857)** | **0.833** |
| Equation, lesion map + age, PSA, model density and volume | **0.844 (0.791-0.890)** | **0.852** | 0.827 (0.772-0.876) | 0.848 |

Bold: the equation of that setting in the rules. All of them are cross-fitted inside fold 0.

### Rule 1: which case score is primary

| Setting | Learned head | Equation | Head minus equation | More than 0.02? |
|---|---|---|---|---|
| Image-only | 0.837 | 0.795 | +0.041 (0.014 to 0.073) | yes |
| Multimodal | 0.848 | 0.844 | +0.004 (−0.023 to 0.029) | no |

The head had to win in both settings. **The equation is primary.**

### Rule 2: is the training change kept

| Check | Limit | Value | |
|---|---|---|---|
| Lesion AP, multimodal | ≥ 0.34 | 0.347 (0.251-0.478); amendment 1: 0.393 | pass |
| Lesion AP, image-only | ≥ 0.34 | 0.324 (0.233-0.443); amendment 1: 0.312 | **fail** |
| Limits of agreement, half-width, multimodal | ≤ 36.7 mL | 31.4 mL | pass |
| Mean volume, model − report, multimodal | within ±6.7 mL | −4.9 mL | pass |
| Primary case score, multimodal | ≥ 0.80 | 0.844 | pass |
| Multimodal equation against amendment 1 | at most 0.02 lower | 0.844 against 0.852 (−0.008) | pass |
| Image equation against amendment 1 | at most 0.02 lower | 0.795 against 0.833 (−0.038) | **fail** |

**Rule 2 fails, so the training change is dropped** and the amendment 1 recipe stands. The learned head stays its case score until
B accepts a new amendment.

**The retained recipe is not better on every point.** Its image-only lesion AP (0.312) misses the same limit, so the change did not
lower image-only detection. Its image-only learned head still overfits (0.728), so the difference between its two learned heads stays
skewed. The change was dropped by the preset rules, not because it was shown to be harmful.

### What the test showed

- **The change did stop the overfitting.** The image-only case loss ends at 0.402 in training and 0.435 on held-out
  studies, its lowest value (ratio 1.00; amendment 1: 2.13). Its AUROC stays between 0.831 and 0.848 from epoch 20 (MLflow databases
  `$PROSTATEDX_DATA/mlflow/modal/20261231T181139Z_9d71de9_{mm,img}_fold0_detach.db`).
- **The two learned heads now differ by 0.012** (95 % CI −0.021 to 0.045, DeLong p = 0.47), against 0.113 in amendment 1. This suggests that most
  of the earlier gap came from the image-only head's overfitting, not from PSA and age.
- **The equation on the lesion map ranked patients less well in both runs** than in their amendment 1 counterparts (0.811 against 0.838, 0.795 against
  0.833). The case loss may have helped the map, or this may be chance.
- **Fold 0 is closed for recipe choices.** Apart from the overfit image-only head, the main case scores of the two recipes lie
  too close together for 300 studies and one seed to rank them.
- **Run-to-run variation is visible.** The two runs of this test train their image networks on the same losses with different seeds, and differ by
  0.023 in lesion AP and 0.016 in the lesion-map equation. Margins of 0.02 on single runs are therefore weak evidence.

### Descriptive only

- Adding clinical numbers to the image equation: +0.032 (0.000 to 0.066) on the image-only run and +0.033 (0.003 to 0.066) on the multimodal
  run. Amendment 1 runs: +0.014 (−0.010 to 0.041) and +0.014 (−0.008 to 0.038). `docs/EVALUATION.md` gives a reading only to
  the amendment 1 image-only run (*undetermined*), so the word "gain" that the tool prints for `mm_fold0_detach` is not a finding (it prints
  "undetermined" for `img_fold0_detach`). All four are the same 300 patients, and a weaker image equation leaves more room for a gain.
- Specificity at 90 % sensitivity, biopsy-verified studies and the image-equivocal third are in the `fusion_check.json` files. All their
  intervals for the clinical difference include 0.

**Limitations.** One seed per run and one fold that has now guided three recipes. The limitations of R2 apply.

## R4 — Folds 1-3: what clinical data add to the MRI score (WS3/WS4, 2027-01-01)

**Purpose:** the comparison of ADR-0015, whose rules were merged before the runs (PR 50). The 40-epoch recipe was frozen after fold 0
and trained once on each of folds 1, 2 and 3. Both main scores are logistic equations on the **image-only** network.

**Result: clinical data add to the image score.** Mean AUROC 0.838 against 0.810, difference **+0.027 (95 % CI 0.011 to 0.044)**.
This is a development result with one seed per fold, not a test result.

**Source.** Trained on Modal (L40S) and scored on the Mac mini (`make score-folds`) at `6980f93`, clean trees, seed 20261217, no resumed run.

| | Multimodal | Image-only |
|---|---|---|
| Fold 1 | `results/mm_fold1/20270101T022605Z_6980f93/` | `results/img_fold1/20270101T022622Z_6980f93/` |
| Fold 2 | `results/mm_fold2/20270101T022622Z_6980f93/` | `results/img_fold2/20270101T022622Z_6980f93/` |
| Fold 3 | `results/mm_fold3/20270101T022622Z_6980f93/` | `results/img_fold3/20270101T022622Z_6980f93/` |
| Fold 0 (secondary analysis and equation fitting) | `results/mm_fold0/20261231T035303Z_d1237c1/` | `results/img_fold0/20261231T035303Z_d1237c1/` |

Comparison: `results/fusion_nested/20270101T065551Z_6980f93/`. Every number below comes from these folders unless a source is named.

Cohort: folds 1-3, 903 studies, 248 csPCa-positive (fold 1: 298 / 77; fold 2: 302 / 88; fold 3: 303 / 83). Intervals are 95 %, 2,000 bootstrap
replicates, patients resampled within folds, trained networks and fitted equations held fixed.

### Headline and primary comparison

| Score | Mean AUROC, folds 1-3 | Fold 1 | Fold 2 | Fold 3 |
|---|---|---|---|---|
| **Image-only** (three lesion-map numbers) | **0.810 (0.778 to 0.842)** | 0.827 | 0.789 | 0.815 |
| **Multimodal** (+ age, log PSA, model PSA density, model volume) | **0.838 (0.809 to 0.867)** | 0.835 | 0.830 | 0.847 |
| Difference | **+0.027 (0.011 to 0.044)** | +0.008 | +0.041 | +0.032 |

The interval is entirely above 0, which ADR-0015 words as: *clinical data add to the image score*. Only this comparison carries a reading.
Everything below is descriptive.

### Where the difference comes from (folds 1-3)

| Equation | Mean AUROC | Step |
|---|---|---|
| Age, PSA | 0.668 (0.629 to 0.706) | |
| Age, PSA, model PSA density and volume | 0.790 (0.756 to 0.822) | |
| Lesion map | 0.810 (0.778 to 0.842) | |
| Lesion map, age, PSA | 0.819 (0.787 to 0.850) | +0.008 (−0.008 to 0.025) over the lesion map |
| Lesion map, age, PSA, model PSA density and volume | 0.838 (0.809 to 0.867) | +0.019 (0.006 to 0.033) over the line above |

Most of the difference appears when PSA is combined with the gland volume that the network measures. The volume itself is read from
the MRI, so this step is not purely clinical information.

### Other secondary analyses

| | Folds 1-3 | All four folds |
|---|---|---|
| Image-only equation | 0.810 (0.778 to 0.842) | 0.820 (0.792 to 0.846) |
| Multimodal equation | 0.838 (0.809 to 0.867) | 0.845 (0.821 to 0.868) |
| Difference | +0.027 (0.011 to 0.044) | +0.025 (0.011 to 0.039) |
| Learned head of the multimodal network | 0.797 (0.765 to 0.828) | 0.808 (0.781 to 0.834) |
| ... minus the multimodal equation | −0.040 (−0.068 to −0.013) | −0.036 (−0.059 to −0.015) |
| ... minus the image-only equation | −0.013 (−0.044 to 0.018) | −0.012 (−0.035 to 0.013) |
| Learned head of the image-only network | 0.738 (0.699 to 0.778) | 0.736 (0.702 to 0.769) |
| Image-only equation for studies without PSA, minus imputation | −0.000 (−0.002 to 0.001) | −0.000 (−0.002 to 0.001) |

- Fold 0 guided the recipe, so the four-fold column is never the headline.
- Comparisons with the multimodal network's learned head contain run-to-run variation, because that head belongs to another network.
- PSA is missing in 24 of the 903 studies, too few to judge the fallback.
- Pooled AUROC, all four folds: image-only 0.807, multimodal 0.842, learned multimodal head 0.803.

### Lesion detection and gland volume per fold

| | Fold 1 mm / img | Fold 2 mm / img | Fold 3 mm / img | GATE 3 limit (decides nothing here) |
|---|---|---|---|---|
| Lesion AP | 0.361 / 0.320 | 0.370 / 0.275 | 0.315 / 0.331 | ≥ 0.34 |
| ... 95 % CI, mm | 0.257 to 0.482 | 0.272 to 0.490 | 0.217 to 0.441 | |
| ... 95 % CI, img | 0.224 to 0.441 | 0.189 to 0.388 | 0.228 to 0.457 | |
| Learned head AUROC | 0.808 / 0.729 | 0.812 / 0.734 | 0.772 / 0.751 | ≥ 0.80 |
| Mean volume, model − report (mL) | −5.5 / −4.0 | −8.5 / −7.4 | −5.5 / −5.7 | within ±5 |
| Limits of agreement, half-width (mL) | 29.8 / 30.3 | 31.9 / 31.2 | 30.8 / 30.8 | ≤ 34.2 / 34.6 / 34.8 |
| Mean volume, model − training mask (mL) | −0.8 / +0.7 | −0.9 / +0.1 | −0.0 / −0.3 | none |
| Mean gland Dice against the training masks | 0.921 / 0.917 | 0.916 / 0.915 | 0.911 / 0.911 | none |

- **Lesion detection is the weak point.** Mean AP is 0.349 (multimodal) and 0.309 (image-only). The image-only network, whose lesion map feeds both
  main scores, is below 0.34 in every fold.
- Volumes again follow the AI-made training masks, which are 4.7, 7.6 and 5.4 mL smaller than the reports in folds 1, 2 and 3.

### Overfitting

The image-only learned head overfits in every fold, as on fold 0: its held-out case loss ends between 1.44 and 1.87 times its lowest value
among epochs 5, 10, ... 40, and its AUROC ends below its value at epoch 20. The multimodal head's loss also rises late (1.30 to 1.63 times), which fold 0 did not
show. Source: MLflow databases `$PROSTATEDX_DATA/mlflow/modal/<run name>_<experiment>.db`. The equations do not use either head, and the recipe is not
changed because of this (ADR-0015 point 5).

### Within-fold secondary analyses, image-only network

From each run's `fusion_check.json`. These equations are cross-fitted inside one fold, on far fewer studies, so they differ from
the scores above. Compare rows only within this table.

| | Fold 1 | Fold 2 | Fold 3 |
|---|---|---|---|
| All studies (positives) | 298 (77) | 302 (88) | 303 (83) |
| ... image / multimodal equation AUROC | 0.792 / 0.823 | 0.757 / 0.814 | 0.736 / 0.845 |
| ... difference | +0.031 (0.004 to 0.063) | +0.057 (0.017 to 0.100) | +0.109 (0.062 to 0.160) |
| Biopsy-verified studies (positives) | 189 (77) | 208 (88) | 206 (83) |
| ... image / multimodal equation AUROC | 0.724 / 0.740 | 0.683 / 0.718 | 0.692 / 0.781 |
| ... difference | +0.016 (−0.017 to 0.046) | +0.035 (−0.010 to 0.082) | +0.089 (0.041 to 0.141) |
| Image-equivocal third, difference | +0.050 (−0.042 to 0.147) | +0.061 (−0.034 to 0.152) | −0.018 (−0.117 to 0.070) |
| Specificity at 90 % sensitivity, image / multimodal equation | 0.149 / 0.489 | 0.112 / 0.481 | 0.095 / 0.577 |
| ... difference | +0.339 (−0.145 to 0.514) | +0.369 (−0.157 to 0.516) | +0.482 (0.068 to 0.592) |

- **Both scores are lower among biopsy-verified studies** than over all studies of the same fold, by 0.044 to 0.074 (image) and 0.064 to 0.096
  (multimodal). Many negatives are MRI-negative and were never biopsied, and those are the easier ones.
- **At 90 % sensitivity the image score alone spares few negatives** (specificity 0.10 to 0.15). The multimodal equation reaches 0.48 to 0.58. The
  intervals are very wide, and only fold 3 excludes 0.
- The fold 3 image equation does much worse when fitted inside the fold (0.736) than when fitted across folds (0.815), which inflates every fold 3
  difference in this table. The word "gain" that the tool prints for these runs is not a finding; the reading comes from the primary comparison only.

### Limitations

1. **One seed per fold.** The intervals leave out training variation and are too narrow by that amount. GATE 4 asks for three seeds.
2. Small optimistic bias from stacking: the networks that supply the fitting rows trained on the scored fold (ADR-0015 point 3).
3. Fold 0, the exploration fold, guided the recipe and supplies a third of the fitting rows.
4. Negatives without biopsy depend on an MRI reading, which favours image scores (`docs/LABELS.md` §1).
5. No statement that clinical data do no harm is made here, and none about clinical use. The locked tests have not been opened.
6. The gland masks are AI-made and not verified by a radiologist.
