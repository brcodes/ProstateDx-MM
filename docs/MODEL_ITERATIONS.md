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
| 3 | proposed | Case loss no longer reshapes the image encoder | Image-only overfitting in iteration 2 skews the comparison | not run | on hold: B asked for a wider look at how the image model learns first; it may keep, change or replace this | ~$3.30 expected | ADR-0010 amendment 2 (with the keep-or-drop rule), [PR 46](https://github.com/brcodes/ProstateDx-MM/pull/46) |

Fold 0 guided iterations 2 and 3, so its scores are optimistic. Folds 1-3 are the check of the final recipe.
