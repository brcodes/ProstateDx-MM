# Model iterations

One row per change to the model or its training recipe, in order. This page is an index: the reasons are
in the ADRs, the numbers in `docs/RESULTS.md`, the gate decisions in `docs/STATUS.md`, the money in
`docs/COST_LEDGER.md`. Rows are never deleted, including failed attempts. Add the row, with the reason and
the keep-or-drop rule, before the runs start, and fill in the result afterwards.

Development folds only. Research use only.

| # | Date | What changed | Why | Result on fold 0 (multimodal / image-only) | Outcome | Cost (list rates) | Links |
|---|---|---|---|---|---|---|---|
| 1 | 2026-12-30 | Starting recipe: 100 epochs, light augmentation | First trained models | AUROC 0.784 / 0.667; lesion AP 0.388 / 0.258 | GATE 3 not passed; both models overfit | ~$8.17 | [ADR-0010](adr/0010-model-and-training-recipe.md), [RESULTS R2](RESULTS.md), runs [mm](../results/mm_fold0/20261230T182413Z_38b99cc/) and [img](../results/img_fold0/20261230T182442Z_38b99cc/), [PR 44](https://github.com/brcodes/ProstateDx-MM/pull/44) |
| 2 | 2026-12-31 | 40 epochs; all intensity augmentation of the public baseline | Overfitting in iteration 1 | AUROC 0.841 / 0.728; lesion AP 0.393 / 0.312 | GATE 3 passed with one accepted miss (gland volume); image-only still overfits | ~$3.30 | ADR-0010 amendment 1, RESULTS R2, runs [mm](../results/mm_fold0/20261231T035303Z_d1237c1/) and [img](../results/img_fold0/20261231T035303Z_d1237c1/), [PR 45](https://github.com/brcodes/ProstateDx-MM/pull/45) |
| 3 | 2026-12-31 | Image-first: case loss no longer reshapes the image encoder; a plain case equation is compared with the learned case head; second seed for the image-only run | Image-only overfitting in iteration 2 skews the comparison | Learned head AUROC 0.848 / 0.837; case equation 0.844 / 0.795; lesion AP 0.347 / 0.324 | Training change dropped: 2 of 7 preset checks failed (image-only lesion AP and image equation). Overfitting stopped. The case equation won rule 1, but the learned head stays the case score until B accepts a new amendment | ~$3.30 | ADR-0010 amendment 2, [RESULTS R3](RESULTS.md), runs [mm](../results/mm_fold0_detach/20261231T181139Z_9d71de9/) and [img](../results/img_fold0_detach/20261231T181139Z_9d71de9/), experiments `mm_fold0_detach` and `img_fold0_detach`, code in [PR 46](https://github.com/brcodes/ProstateDx-MM/pull/46) |
| 4 | 2026-12-31 | Recipe of iteration 2 frozen and trained on folds 1-3; case score from equations on the image-only network, with and without clinical data | Measure what clinical data add on one shared lesion map, on studies that did not guide the recipe | **Folds 1-3, not fold 0.** Mean AUROC of the case equations 0.838 with clinical data / 0.810 MRI only, difference +0.027 (95 % CI 0.011 to 0.044); learned heads 0.797 / 0.738; mean lesion AP 0.349 / 0.309 | Clinical data add to the image score, by the rule set before the runs. Recipe and equations unchanged | ~$9.72, plus ~$4.10 for a first attempt cancelled by a launcher fault | [ADR-0015](adr/0015-image-only-network-and-case-equations.md), [RESULTS R4](RESULTS.md), [comparison](../results/fusion_nested/20270101T065551Z_6980f93/), experiments `mm_fold1`-`3`, `img_fold1`-`3` |

Fold 0 is the exploration fold: it guides the recipe, so its scores are optimistic and are not quoted as the
performance of the final model. Folds 1-3, trained once with the frozen recipe, are the development result.
