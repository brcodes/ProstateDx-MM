# Statistical analysis plan for the locked tests

> **DRAFT, not frozen, not approved.** Nothing here is in force until B has decided the open choices in section 1 and the file is tagged
> `sap-v1`. The locked data (PI-CAI fold 4, Prostate158) stay closed until then. Everything marked **Proposed** is a recommendation.
> Research use only.

Written 2 Jan 2027, after the development results R1 to R4 were known and before any model score on locked data existed. Three things about fold 4 were
already known: its counts (`docs/LABELS.md` §4); its preprocessing QC results; and its share in the single-variable figures that PROJECT_PLAN §1.2 gives for all 1,500 PI-CAI studies
(AUROC of PSA density, PSA, age and volume for csPCa). That cannot be undone. On QC: an early run rejected a
fold 4 study for thick slices, and the first full run rejected five for a tilted scan plane. Both limits were later relaxed for every study alike (ADR-0011), without reading fold 4 labels, and all
296 studies now pass. The proposals below rest on the development results.

## 1. Choices for B

| # | Choice | Proposed | Main alternative and what it costs |
|---|---|---|---|
| D1 | Main claim | Three steps in a fixed order (section 5): the multimodal score beats age and PSA alone; it is not worse than MRI alone; it beats MRI alone | Make "beats MRI alone" the only claim: about 43 % chance of success even if the development gain is real |
| D2 | Margin for "not worse than MRI alone" | 0.02 AUROC | 0.03: easier to pass (97 % against 88 % at the development gain), but allows a loss as large as the gain found |
| D3 | Cut-offs | 90 % sensitivity on development predictions as the main one, 95 % as the second | 95 % as the main one: fewer missed cancers, fewer biopsies avoided |
| D4 | Model that is tested | The cross-validation networks averaged | One network refitted on folds 0-3: faster to run, but its scores were never seen on held-out studies, so the equations and cut-offs would come from other networks |
| D5 | Training seeds before the freeze | Two more seeds of the image-only network on folds 0-3: 8 runs, about $13 at list rates going by the ~$1.64 per run in the ledger. **Not approved** | Also two more seeds of the multimodal network: 16 runs, about $26. Or stay at one seed and change GATE 4 by ADR |
| D6 | Crop on the test sets | The crop the service uses: the network finds the gland itself | The crop from the supplied AI gland masks, as in training: closer to development, but not available in use |
| D7 | Studies without PSA | Scored with the MRI-only equation | Imputed median PSA, as in the R4 main analysis. R4 found no visible difference, with few such studies |
| D8 | Prostate158 high-b image | Its b = 1000 image goes into the high-b channel, with the mismatch stated | Leave the channel out: the network was never trained without it |
| D9 | Model that is released | The one that was tested | Refit on all 1,500 studies as in PROJECT_PLAN §6: more data, but the released weights would have no internal test result |
| D10 | The `picai_eval` permutation test of PROJECT_PLAN §2.6 | Drop it: it compares separately trained methods, and both main scores here come from the same networks | Keep it for the multimodal against the image-only network: needs D5 with both networks (16 runs) |
| D11 | Key secondary result | Specificity at 90 % sensitivity, multimodal against MRI-only (section 6, first item) | Keep it among the other secondary analyses |
| D12 | Public PI-CAI baseline as a comparator (PROJECT_PLAN §2.4) | Include it only if, before the tag, its licence allows it and we can confirm which of its networks never saw fold 4; only that network may score fold 4. Otherwise drop it by ADR | Drop it now: less work, but no outside yardstick on the same patients |

D4, D6, D9 and D10 change PROJECT_PLAN §2.6 and §6 and need an ADR once decided.

## 2. Questions

1. On the locked internal test, how well does the multimodal score separate patients with csPCa (ISUP ≥ 2) from those without?
2. Does it do better than age and PSA alone? Is it at least as good as the MRI-only score, and is it better?
3. Do gland segmentation and lesion detection carry over to another hospital (Prostate158)?

## 3. Data

| | PI-CAI fold 4 | Prostate158 |
|---|---|---|
| Role | internal test, same three Dutch centres | external test, Charité Berlin |
| Studies | 296 (296 patients), 90 positive (`docs/LABELS.md` §4) | 158 (ADR-0007) |
| Reference | csPCa per study (`docs/LABELS.md` §1) | whole-gland outline; annotated PI-RADS ≥ 4 lesions. Never called csPCa |
| PSA | yes, with gaps | none: MRI-only path |

- **Unlock:** environment flag plus tag `sap-v1` (`utils.test_lock`). Both sets are scored in one session with the same frozen code, and the
  results of one do not change anything about the other.
- **Who is scored, fold 4:** the governing QC is the ADR-0011 rule as already applied in the v1.2.0 run, which measures DWI coverage inside the supplied gland mask. All
  296 studies passed (`docs/STATUS.md`), so all 296 are scored and every AUROC uses all 296. The service has no such mask and measures coverage over
  a central box, so it might refuse some of them. In the evaluation that check only sets a flag and does not stop the scoring. The number flagged is reported.
- **Who is scored, Prostate158:** the governing QC is the service's rule (central box). AUROC, AP and the gland measures use the studies that pass; the number refused is
  listed with reasons.
- **What refusals would do.** *Referral policy:* sensitivity, specificity and biopsies avoided are repeated with every refused or flagged study sent to biopsy. This
  describes a way of working; it is not a lower bound. *Bound, Prostate158 case level only:* AUROC with the refused studies ranked in the worst possible way.
- Tier 1 mask flags (ADR-0013) may be computed on fold 4 after the unlock and are descriptive. They exclude nothing.

## 4. Scores

**Networks.** The image-only network of ADR-0015 (40 epochs, frozen), one per development fold and seed. None has seen a locked study.

**Case scores.** The two logistic equations of ADR-0015, `image` and `image_clinical_psad`, fitted once on the out-of-fold rows of folds 0-3.
Each network's numbers go through the equation and the log-odds are averaged. With several seeds, each network's numbers are first put in the form the equation uses
(logarithms of volumes and PSA density, `fusion_check.build_features`) and only then averaged over seeds, before the equations are fitted. Raw volumes are never averaged. On this form the
equations are linear, so averaging their inputs or their log-odds gives the same result.

**One crop for all networks.** The gland is found as in the service (centre crop, predict, re-centre, at most three predictions), using the mean
gland map of all networks at each step. All networks then see the same crop, so their maps share one grid.

**Studies without PSA.** If D7 is accepted, "the multimodal score" means `image_clinical_psad_psa_fallback` of `prostatedx.evaluate.fusion_nested` everywhere in this plan: the MRI-only
log-odds for a study without PSA, the multimodal equation for all others. Calibration, cut-offs and every comparison use this one version, on development and test data alike.

**Lesion map.** The mean of the networks' probability maps on that crop, then lesion extraction with `threshold="dynamic"`. Gland volume for reporting: from the mean gland
map. The volume inside the equation stays the per-network value, as in fitting.

**Calibration.** Platt scaling fitted on the nested out-of-fold log-odds of folds 0-3. Averaging networks can make scores less extreme than the
out-of-fold scores they were calibrated on. This affects the calibration **and the cut-offs**: the sensitivity reached with a "90 %" cut-off can differ from 90 % for this
reason alone. With several seeds, part of the shift can be measured on development data before the tag (one seed against the average of three). The averaging over
folds cannot be checked there, because each development study is unseen by only one fold's networks. Nothing is refitted after the unlock.

**Comparators**, fitted on folds 0-3:

| Name | Inputs | Use |
|---|---|---|
| Age and PSA (`lr_age_psa`) | the clinical inputs the multimodal score also gets | step 1 of the main claim |
| Report-based clinical model (`lr_report`) | age, PSA, report PSA density and volume | important secondary |
| Age, PSA and the model's own PSA density and volume (`clinical_model_psad`) | as the multimodal score, without the lesion map | secondary: what the lesion map adds |
| PSA density rules | report PSA density ≥ 0.10, 0.15, 0.20; missing means biopsy | biopsies avoided |
| Learned head of the multimodal network | end-to-end fusion | descriptive |
| Public PI-CAI baseline network (D12) | MRI | descriptive: AUROC and lesion AP |

The report-based model is the harder opponent (0.765 against 0.671, R1). It is not in step 1, because it needs a radiologist's volume, which is missing at
almost every study of one centre, and because 296 studies are too few for a fair chance (section 9). Its result is reported beside step 1 whichever way it goes.

## 5. Main analysis (fold 4)

**Headline number:** AUROC of the multimodal score with its 95 % interval. It is reported whatever the steps below give.

**Claims, tested in this order.** Each uses the two-sided 95 % interval of a paired AUROC difference. Testing stops at the first step that fails, so
the chance of any false claim stays at about 5 % without further correction; later steps are then only described.

| Step | Difference | Passes if the lower end is | Wording if it passes | Wording if not |
|---|---|---|---|---|
| 1 | multimodal − age and PSA | above 0 | adding MRI improves on age and PSA alone | not shown |
| 2 | multimodal − MRI-only | above −0.02 (D2) | with clinical data the score is not worse than MRI alone by more than 0.02 | not shown; this is not evidence of harm |
| 3 | multimodal − MRI-only | above 0 | clinical data add to the MRI score on the locked test | not shown; this is not evidence of no gain |

**Intervals:** percentile bootstrap, 2,000 replicates, patients resampled, seed 20261231, networks and equations held fixed. DeLong is
given beside each difference as a check and decides nothing.

## 6. Secondary analyses (fold 4, no claims)

**Key secondary result (D11): specificity at 90 % sensitivity, multimodal minus MRI-only**, with its 95 % interval. It answers a practical question: at equal
sensitivity, how many men without csPCa does each score spare a biopsy? For this comparison each score's threshold is set on fold 4 itself, at 90 % sensitivity, and again in every bootstrap
replicate, because fixed cut-offs would reach different sensitivities and make the pair incomparable. These thresholds are for the comparison only and are never
used or released as cut-offs. What is known from development (R4, within-fold, image-only network):

| | Fold 1 | Fold 2 | Fold 3 |
|---|---|---|---|
| MRI-only / multimodal | 0.149 / 0.489 | 0.112 / 0.481 | 0.095 / 0.577 |
| Difference (95 % CI) | +0.339 (−0.145 to 0.514) | +0.369 (−0.157 to 0.516) | +0.482 (0.068 to 0.592) |

The intervals are very wide and only one excludes 0. Fold 4 is about as large as one of these folds, so a similarly wide interval is expected. The result is reported with
its interval and carries no claim.

Other secondary analyses:

1. **Cut-offs (D3).** Sensitivity, specificity, predictive values and biopsies avoided at the two thresholds. Each score has its own pair.

   | Score | 90 % sensitivity | 95 % sensitivity |
   |---|---|---|
   | Multimodal | to be filled from a logged development run before the tag | to be filled |
   | MRI-only | to be filled | to be filled |

   The sensitivity reached on fold 4 is whatever it turns out to be, also because of the averaging (section 4).
2. **MRI-only score** AUROC; multimodal minus the report-based clinical model; multimodal minus
   the clinical model with the model's own PSA density; multimodal minus the learned head.
3. **AUPRC**, next to the share of positives.
4. **Lesions:** AP, sensitivity at 0.25, 0.5 and 1 false positives per study, overlap IoU ≥ 0.10, and the ranking score (AUROC + AP) / 2 with the multimodal score as
   case score.
5. **Calibration:** intercept, slope, Brier score, reliability in 10 equal-count bins.
6. **Use:** decision curve for thresholds 5 to 30 %; biopsies avoided and cancers missed against each PSA density rule, at the threshold with the same
   development sensitivity as the rule.
7. **Biopsy-verified studies only:** AUROC of both scores and their difference. R4 found clearly lower values there, so this is reported next to the
   headline. This group is selected by MRI and PSA, so it is not an unbiased estimate either.
8. **Subgroups,** AUROC and multimodal minus MRI-only: centre, age (< 60, 60-69, ≥ 70), PSA (< 4, 4 to < 10, 10 to < 20, ≥ 20 ng/mL), model gland volume (< 40, 40 to < 80,
   ≥ 80 mL), PSA present or missing, scanner vendor, PI-RADS 3, and the
   image-quality warnings of ADR-0011 (thick slices, partial DWI coverage, oblique T2W). Groups with fewer than 5 positives or 5 negatives get counts only. PI-RADS only forms groups and is never a competitor.
9. **Gland:** Dice and HD95 against the AI-made masks (not verified by a radiologist) and volume against the report (Bland-Altman).
10. **Sensitivity analyses:** crop from the supplied masks instead of D6; imputed PSA instead of D7; the referral policy of section 3.

No correction for the number of secondary analyses. They are described, not tested.

## 7. External test (Prostate158, ADR-0007)

Estimates with 95 % intervals, no hypothesis tests, never compared head to head with fold 4.

1. **Gland (main):** Dice, HD95 and volume difference against the reader 1 whole gland.
2. **Lesions (main):** AP and sensitivity at 0.25, 0.5 and 1 false positives per study for annotated PI-RADS ≥ 4 lesions, reader 1. Reader 2 second, with the
   agreement between readers as the ceiling.
3. **Case level (secondary):** AUROC of the MRI-only score for "any-grade cancer with a PI-RADS ≥ 4 lesion against control". Allowed because the audit found exactly 102
   tumour masks (`docs/DATA.md`). Sensitivity and specificity at the MRI-only thresholds fixed on PI-CAI.

State with every result: one centre, two Siemens 3T scanners, b = 1000, images cropped by the authors, and lesions of PI-RADS ≤ 3 not annotated.

## 8. Rules for the run

- **Once.** One run per locked set, from the tagged commit, all results published (`make publish-results`), good or bad.
- **A crash before any result is visible** may be rerun with the same code and is logged. If a fault is found after results are seen, both the original and the
  corrected results are published, with the reason. The publisher (`prostatedx.publish`) and hard rule 3 allow one published run per locked set today, so this needs B's
  agreement and a code change before the tag (section 11). The original record is never replaced.
- **After the unlock** no network, equation, threshold, calibration or rule changes. Anything not in this plan is labelled **post hoc**.
- No fold 4 image appears in public figures, except two per outcome group (true and false positives and negatives) at the main cut-off, picked as the studies with the
  median score of their group. No Prostate158 image is ever shown.

## 9. What 296 studies can show

The size is fixed by the data. Figures from `python scripts/sap_precision.py`, which scales the interval widths of the published folds 1-3 comparison
(`results/fusion_nested/20270101T065551Z_6980f93/`) to 296 studies. They assume that fold 4 resembles those folds and leave out training variation, so the real
chances are lower.

- AUROC: about ±0.05 (multimodal) and ±0.06 (MRI-only).
- Multimodal minus MRI-only: about ±0.03.

| If the true gain over MRI-only is | Step 2, margin 0.01 | **margin 0.02** | margin 0.03 | margin 0.05 | Step 3 |
|---|---|---|---|---|---|
| 0 | 10 % | 26 % | 51 % | 91 % | 3 % |
| 0.014 (fold 0) | 36 % | 62 % | 83 % | 99 % | 15 % |
| 0.027 (folds 1-3) | 69 % | **88 %** | 97 % | 100 % | 43 % |

These are the chances of each comparison alone; steps 2 and 3 also need the steps before them. **Step 3 will more likely than not fail even if the gain is real.** That is why it comes
last, and why the development result (R4) stays the main evidence for the size of the gain.

- Step 1: the development difference was about 0.17 (0.838 against 0.668, R4). A true difference of 0.15 would pass in about 97 % of cases. This uses the interval of MRI-only minus age and PSA as a stand-in,
  because the exact pair was not published.
- Against the report-based model, a true difference of 0.07 would be confirmed in only about 44 % (same stand-in).
- An observed sensitivity of 0.90 on 90 positives has an interval of about 0.82 to 0.95; a specificity of 0.50 on 206 negatives about 0.43 to 0.57.

## 10. Limits known in advance

1. Fold 4 comes from the same centres and scanners as the development data. It is not an external test.
2. Many negatives were never biopsied (`docs/LABELS.md` §1). This favours scores that agree with the MRI reading.
3. The clinical gain can only be tested on fold 4, because Prostate158 has no PSA.
4. The margin was proposed after the development gain was known.
5. Intervals hold the trained networks fixed.
6. Fold 4 was not fully unseen: single-variable figures on all 1,500 studies and its QC results were known before this plan, and two QC limits were relaxed after studies
   failed them, some in fold 4 (see the top of this page).

## 11. Before the tag

- [ ] B decides D1 to D12; an ADR records D4, D6, D9, D10 and, if dropped, D12
- [ ] Extra seeds trained and scored, if approved (D5)
- [ ] Development folds scored with the service's crop (D6). **All results so far used the crop from the supplied masks**, so the equations, calibration and
      thresholds must be refitted on service-style crops, and any loss reported, before they are applied to the test sets
- [ ] Final equations, calibration and thresholds fitted in one logged run and entered in section 6
- [ ] The evaluation command written and rehearsed on development folds and synthetic Prostate158 cases, including averaging of networks
- [ ] Robustness checks on the existing development predictions, by rules written before they are run (separate pull request): PSA and gland volume
      entered 10 to 20 % off; results by hospital, by image-quality warning and among biopsy-verified patients; and which cancers the MRI-only score misses. They describe the
      model and do not change the recipe, the equations or this plan's claims
- [ ] The service demo run on the Mac with real ProstateX DICOM, from Orthanc to the returned SEG and SR (`make serve`, `make demo`), and its outcome recorded in
      `docs/DEPLOYMENT.md`
- [ ] B decides whether a corrected run may be published beside the original; if so, the publisher and the rule are changed
- [ ] Leave-one-centre-out analysis and the planned ablations run, or dropped by ADR (PROJECT_PLAN §6, WS4)
- [ ] B approves the final text; commit, then tag `sap-v1`
