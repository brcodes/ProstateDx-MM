# 0015 — Case score from equations on the image-only network; how folds 1-3 are judged

- Status: accepted by B on 31 Dec 2026 for what the decision card named (marked *B* below). The other details were written
  afterwards and before any fold 1-3 run; B accepts them by merging the pull request that adds this file
- Date: 2026-12-31

## Context
On fold 0 (`docs/RESULTS.md` R2, R3) the case head of the image-only network overfits under the ADR-0010 amendment 1 recipe (AUROC 0.728), while a
plain logistic equation on the same network's lesion map reaches 0.833. Comparing the two networks' case heads therefore
mostly measures overfitting, not what age and PSA add. Two separately trained networks also differ by chance. Fold 0
guided three recipes and cannot rank further choices.

## Decision
**1. Training (*B*).** Folds 1, 2 and 3, multimodal and image-only, one run each: `mm_fold1`-`3` and `img_fold1`-`3`, six runs, about $10 at
list rates going by the measured 0.65 h of the fold 0 runs (the dry run, with its safety allowance, prints about $12). The recipe is ADR-0010 with amendment 1, the same code path and seed as the fold 0 runs `20261231T035303Z_d1237c1`. Only the held-out
fold differs.

**2. Case scores (*B*).** Both main scores come from the **image-only network** and share one lesion map:

| Score | Equation of `prostatedx.evaluate.fusion_check` | Inputs |
|---|---|---|
| Image-only | `image` | the three lesion-map numbers |
| Multimodal | `image_clinical_psad` | those, age, log PSA, log(PSA / model volume), log(model volume) |

The method of the equations is the one fixed at `e164adc` (imputation, missing flags, standardization, L2 penalty, no tuning). The multimodal network's learned case
head (end-to-end fusion) is the comparison. The image-only network's own case head is not used as a score; its loss stays in training because
the recipe is frozen. This replaces the learned head as the case score (amendment 2, "until B accepts a new amendment") and changes PROJECT_PLAN §2.4.

**3. Fitting.** The equations for fold *k* are fitted on the out-of-fold rows of the other three development folds and applied to fold *k*. Fold 0 rows
come from `img_fold0/20261231T035303Z_d1237c1`. The networks behind the fitting rows have seen the labels of fold *k* in training, as in
any stacked model, so a small optimistic bias remains; removing it would need networks trained without both folds.

**4. Comparisons, fixed before any of the six runs starts.**

*Headline:* mean of the AUROCs of **folds 1, 2 and 3** for each of the two scores.

*Primary comparison:* multimodal minus image-only, the mean of the three per-fold differences, with a 95 % percentile bootstrap interval (2,000
replicates, patients resampled within each fold, trained networks and fitted equations held fixed).

| Interval | Wording |
|---|---|
| entirely above 0 | clinical data add to the image score |
| entirely below 0 | the fitted multimodal equation scores lower than the image equation |
| includes 0 | undetermined; the difference and interval are reported, and neither "no gain" nor "no harm" is claimed |

An interval below 0 is not evidence that clinical data harm: the larger equation estimates four more coefficients plus missing flags, and that alone can cost a
little on new studies, while the bootstrap holds the fitted equations fixed.

*Secondary, descriptive:*
- the same two results over all four folds; fold 0 guided the recipe, so this is never the headline. The equations for folds 1-3 are fitted partly on
  fold 0 rows, so "without fold 0" refers to the studies scored, not to the fitting;
- the multimodal network's learned head minus the multimodal equation, and minus the image-only equation. This contains run-to-run variation. It does not
  change which score is primary;
- lesion AP of both networks per fold, and gland volume agreement;
- studies without PSA scored with the image-only equation instead of imputed values, the proposed behaviour of the service;
- pooled AUROC. Scores from different networks share no scale, so the mean of per-fold values goes first;
- the secondary analyses of the exploratory fusion check (`docs/EVALUATION.md`).

**5. No selection afterwards.** A finished run is reported, whatever its result. The recipe, the equations and these rules do not change because of the results of
folds 1-3. A run that crashes is repeated with the same code, seed and configuration only after B approves the cost, and both are listed. The GATE 3
limits (ADR-0014) are printed for each fold but were set for fold 0 and decide nothing here.

**6. Order of work.** This record and the six configurations are merged before launch. The scoring code for points 3 and 4 is
`make fusion-nested` (separate pull request), merged before any of the six runs is scored; `make fusion-check`, the within-fold method, stays unchanged.

**First attempt, cancelled (31 Dec 2026).** All six runs were launched at 21:45 UTC and cancelled by Modal at 22:01 UTC, about 16 minutes in, because the
container on the Mac that had launched them died and the launcher used a call type that Modal cancels with its caller. No out-of-fold prediction was made and
no score was seen, so these rules are unchanged. A repeat needs B's approval under point 5. It starts from the beginning instead of continuing from the
saved epochs, because a continued run restarts its shuffling and augmentation and would no longer be trained like fold 0. The training code is the same; only the launcher
changed.

**Outcome (added 2 Jan 2027; the rules above are unchanged).** B approved one new launch from zero on 31 Dec 2026; all six runs finished, once each, none
resumed. Mean AUROC of folds 1-3: image-only 0.810, multimodal 0.838; difference +0.027 (95 % CI 0.011 to 0.044), entirely above 0. Wording by point 4:
*clinical data add to the image score*. Details and limits: `docs/RESULTS.md` R4, `results/fusion_nested/20270101T065551Z_6980f93/`.

## What this can show
On fold 0 the gain was 0.014 with an interval of −0.010 to 0.041 (300 studies; `docs/RESULTS.md` R3, from the `fusion_check.json` of `img_fold0/20261231T035303Z_d1237c1`, whose
sha256 is given there), a standard error of about 0.013. Scaled by the square root of the
sample size, a true gain of 0.014 gives an interval above 0 in about 46 % of samples with 900 studies and 58 % with 1,200 (normal
approximation). *Undetermined* is therefore a likely result even if clinical data help a little.

A statement that clinical data do **not harm** needs a margin chosen in advance. That margin is B's choice for the SAP and applies to the locked test only
(suggestion: 0.02 AUROC). No such statement is made from folds 1-3.

## Alternatives considered
- Training both recipes on folds 1-3 (~$20): reopens a change that failed its preset rules.
- Comparing the two learned heads as the main test: mixes the clinical gain with overfitting and run-to-run variation.
- Equations on the multimodal network: its encoder was trained with clinical inputs behind the case loss, so its "image-only" score is not image-only.
- All four folds as the headline: more studies, but fold 0 guided the recipe.
- Fitting the equations inside each fold, as on fold 0: fewer positives per fit, and not how a deployed model works.

## Consequences
- One seed per fold: the intervals leave out training variation. GATE 4 still asks for three seeds (PROJECT_PLAN §6); more seeds need a separate approval.
- The export bundle and the service must later apply the equations to the image-only network's outputs instead of its case head, and Platt calibration must be
  refitted on the equation scores. Both wait for these results.
- PSA density is still derived by the model (ADR-0003): the volume now comes from the image-only network's gland head.
