# 0014 — GATE 3 limits, set before any trained model exists

- Status: partly accepted. B accepted the case AUROC and lesion AP limits on 30 Dec 2026, before any
  trained model or result existed. The two gland-volume limits and the rule 4 use of
  `prostate_volume` are still proposed.
- Date: 2026-12-30

## Context
PROJECT_PLAN §6 says GATE 3 passes when, on fold 0, lesion AP and case AUROC are "in the range of
the public baselines' cross-validation results" and the gland-volume head "agrees with the reported
volume (pre-set tolerance in ADR-0003)". Neither the range nor the tolerance was ever written down.
They have to be fixed before `mm_fold0` is scored, or they could be fitted to the result.

**Published cross-validation of the public baselines** (posts on the PI-CAI forum,
[topic 1199](https://grand-challenge.org/forums/forum/pi-cai-607/topic/question-about-validating-the-pre-trained-nnunet-1199),
read 30 Dec 2026; not peer reviewed; `picai_baseline` itself publishes no numbers in text):

| Model | Data | Case AUROC | Lesion AP |
|---|---|---|---|
| nnU-Net, semi-supervised (a challenge organizer) | fold 0 | 0.8185 | 0.3388 |
| nnU-Net, semi-supervised (a participant) | fold 0 | 0.826 | 0.495 |
| U-Net, semi-supervised, re-scored through `picai_eval` (a participant) | reported as an average | 0.797 | 0.478 |

Two participants first posted much lower U-Net values for fold 0 (AUROC 0.72 and 0.75, AP 0.28 and
0.30). One of them suspected an error in that evaluation and posted the re-scored line above, so the
low values are not used as a limit. For orientation, our clinical-only model with the report's PSA
density reaches a pooled AUROC of 0.765 on folds 0-3 (`docs/RESULTS.md` R1).

**Volume agreement in the literature** ([PMC10017633](https://pmc.ncbi.nlm.nih.gov/articles/PMC10017633/),
124 patients, reference: manual planimetry): ellipsoid estimates by two radiologists differ by −3.8
and −3.1 mL on average, with 95 % limits of about ±16 mL. So a report volume, usually an ellipsoid
estimate, carries that much disagreement with any correct outline.

## Decision
For `mm_fold0`, scored by `make eval-fold` (`prostatedx.evaluate.fold`; the constants live there):

| Check | Limit | State | Reason |
|---|---|---|---|
| Case AUROC | ≥ 0.80 | accepted | the lowest credible baseline value above, rounded |
| Lesion AP | ≥ 0.34 | accepted | the lowest baseline value on this fold, rounded |
| Mean volume difference, model − report | within ±5 mL | proposed | a little more than the ellipsoid offset above |
| 95 % limits of agreement, model vs report | half-width at most 5 mL more than that of the training masks vs report on the same studies | proposed | separates the head's own error from the report's |

Multimodal minus image-only AUROC is recorded with its paired CI and has no limit: one fold and one
seed cannot settle it. All point estimates are judged as they are; CIs are reported beside them.
The limits do not change after a result is seen. If a check fails, the options are a recipe change
recorded in ADR-0010 and a new run, or B accepting the miss in the gate log with the reason.

Proposed: the marksheet's `prostate_volume` is read as a **reference value** for this check, development folds
only, through `data.marksheet.report_volumes`. It is not a model input. This extends the uses listed
in hard rule 4.

## Alternatives considered
- AUROC ≥ 0.75 and AP ≥ 0.30 (the first U-Net posts): easier to pass, but built on values their
  author doubted, and below our own clinical-only model for AUROC.
- The best posted values (0.83 and 0.50): nnU-Net trains 1,000 epochs; not a fair pass mark for a
  first 100-epoch recipe run.
- Judging the lower CI bound: with about 300 studies the interval is wide, and most sound models
  would fail.
- A fixed ±16 mL limit of agreement: mixes the head's error with the reports', which here come from
  three centers and unknown methods.

## Consequences
- Baseline numbers are only a rough yardstick: other training labels (AI-made labels were added),
  crop and scoring region.
- With about 300 studies the AUROC estimate moves by several points by chance, so a model as good as
  the baselines can miss a limit. A miss starts a review, it does not end the project.
- Lesions are scored inside the crop; a lesion part outside it counts for neither side.
- The training masks are AI-made and not radiologist-verified (ADR-0013), so agreement with them
  shows that the head learned its target, not that the outline is right.
