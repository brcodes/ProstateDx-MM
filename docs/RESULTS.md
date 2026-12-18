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
