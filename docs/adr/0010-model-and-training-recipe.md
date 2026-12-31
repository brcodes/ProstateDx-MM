# 0010 — Model architecture and starting training recipe (WS3)

- Status: accepted (the recipe may still be tuned by the WS3 fold-0 GPU runs before GATE 3; any
  change is recorded here)
- Date: 2026-12-17
- Decided by: B (approved ADR-0010, 17 Dec 2026)

## Context
PROJECT_PLAN §2.4 fixes the model's shape (one 3D U-Net, lesion head A, gland head B → volume →
in-graph PSAD, fusion case head C, modality dropout, Platt calibration) and §6 WS3 asks to start
from the PI-CAI baseline's choices and record departures here. The baseline recipe was read from
`picai_baseline` @ `2f31d8e7` (`unet/train.py`, `training_setup/default_hyperparam.py`,
`loss_functions/focal.py`, `augmentations/nnUNet_DA.py`). Library APIs were checked against the
installed versions: torch 2.15.0, MONAI 1.6.2, Lightning 2.6.6, Hydra 1.3.8, MLflow 3.18.2.

## Decision

**Architecture** (`prostatedx.models.prostatedx_mm`)
- MONAI `DynUNet`, 3 input channels (T2W, ADC, HBV), 2 output channels (lesion, gland; each a
  sigmoid), instance norm, leaky ReLU, deep supervision on 2 decoder levels.
- nnU-Net-style plan for 3.0 × 0.5 × 0.5 mm voxels: kernels (1,3,3) ×2 then (3,3,3); strides
  (1,1,1), (1,2,2), (1,2,2), (2,2,2), (2,2,2), (1,2,2); filters 32–64–128–256–320–320 (~31 M
  parameters). In-plane-only convolution and downsampling until voxels are near isotropic.
  20 × 256 × 256 → bottleneck 5 × 8 × 8. *Departure from the baseline* (MONAI `UNet`, strides
  (2,2,2) first, filters up to 1024): the baseline halves z on the first layer although z is
  6× coarser than x/y.
- Bottleneck features are read by walking DynUNet's own modules (`unet_forward`); a unit test
  asserts the output equals `DynUNet.forward`, so a MONAI change cannot silently alter it.
- Gland volume = Σ sigmoid(gland logit) × voxel volume (soft, mL). PSAD = PSA / max(volume,
  1 mL), a parameter-free division (ADR-0003).
- Case head: [mean+max pooled bottleneck → 64] ‖ lesion-map summary (max prob, top-0.1 % mean,
  suspicious volume mL) ‖ clinical MLP over [age, log PSA, log PSAD, log volume, age-missing,
  PSA-missing] → MLP → logit. Clinical scaling constants are fixed round numbers, not fitted
  on data. The image-only comparator is the same network with `model.clinical=false`.
- **Gradients from the case loss do not reach the gland or lesion heads** through volume, PSAD
  or the lesion summary (`detach_volume`, `detach_lesion_summary`, both on). Volume stays a
  measurement supervised only by gland masks, so it can be validated against reference volumes
  (GATE 3) and Prostate158 (ADR-0007). The case head can still use shared encoder features.

**Losses** (`prostatedx.train.losses`)
- Lesion: Dice + focal (γ 1.0, α 0.75 as in the baseline), batch Dice; positives with no human
  lesion annotation are masked out of the lesion loss (they still train gland and case).
- Gland: Dice + BCE on Bosma22b masks. Case: BCE. Weights 1 / 0.5 / 1. Deep-supervision levels
  weighted 1, ½, ¼ (normalized), targets nearest-downsampled.

**Optimization** (baseline unless noted): Adam (AMSGrad), lr 1e-3, polynomial decay (0.95),
batch 8, 100 epochs, gradient clipping 12 (nnU-Net), mixed precision on GPU. Modality dropout:
PSA (hence PSAD) hidden per sample with p = 0.3.

**Checkpoint policy — departure from the baseline.** The baseline keeps the best-validation
checkpoint. Our validation fold is the out-of-fold set used for model selection and Platt
calibration, so selecting an epoch on it would leak. Each fold trains for a fixed number of
epochs and the **last** checkpoint is the fold model; validation metrics are logged only.

**Augmentation** (`prostatedx.train.data.train_transform`), departures from the baseline's
nnU-Net DA:

| Baseline | Ours | Why |
|---|---|---|
| mirror on all 3 axes | left–right only (p 0.5) | AP or SI flips create anatomy that never occurs |
| rotation ±30° about all axes, p 0.2 | ±30° in-plane only, p 0.2 | 3 mm slices make out-of-plane rotation mostly interpolation |
| scaling 0.7–1.4, p 0.2 | **off** | zoom rescales the gland the model measures (up to 0.34–2.7× in volume) and so corrupts PSAD for the case head; can be re-enabled (`data.augment.scale_range`) for an image-only ablation |
| gamma 0.7–1.5, p 0.3, retain stats | same | — |
| elastic off | off | — |

**Lesion targets.** Preprocessing is label-blind, so `python -m prostatedx.train.targets`
resamples binarized picai_labels lesion masks onto each study's crop grid for development folds
only, with the pipeline's own resampler (a unit test asserts equality with the pipeline's
`extra_masks` path). Negatives without a mask get an empty target.

**Tracking.** MLflow 3 with a SQLite backend (`$DATA/mlflow/mlflow.db`); the plain file store
is refused by MLflow 3 without an opt-in. On Modal the DB is written locally in the container and
copied to the Volume per run (SQLite on a network volume is unsafe). Telemetry is off.

## Alternatives considered
- Separate 1×1 output blocks for lesion and gland: equivalent to one 2-channel block.
- End-to-end gradient through PSAD: could improve AUROC but lets the case loss bend the volume
  measurement; kept as an ablation switch (`model.detach_volume=false`).
- Fitting clinical normalization on the training fold: small gain, adds a fitted, fold-specific
  preprocessing artifact to export; fixed constants suffice for an MLP.
- Best-epoch selection on a separate inner split: costs training data; revisit only if
  last-epoch training proves unstable.

## Consequences
- The fold-0 GPU runs (`mm_fold0`, `img_fold0`) validate this recipe; any change they lead to is
  recorded here as a dated amendment before GATE 3.
- Cost estimates use an assumed 0.8 s/step until bring-up measures it (`timing.json`).
- PyPI torch wheels carry CUDA libraries, so the dev image (~6 GB venv) also trains on Modal;
  the serving image stays torch-free (ONNX Runtime).

## Amendment 1 (31 Dec 2026, accepted: B merged it and launched both runs): shorter training and the baseline's full intensity augmentation

**What the first fold-0 runs showed** (`$DATA/runs/train/mm_fold0/20261230T182413Z_38b99cc` and
`$DATA/runs/train/img_fold0/20261230T182442Z_38b99cc`; curves from their MLflow databases, all 300
fold-0 studies at every validation):

| | Multimodal | Image-only |
|---|---|---|
| Case AUROC, last epoch (patient bootstrap 95 % CI) | 0.784 (0.728-0.836) | 0.667 (0.596-0.736) |
| Highest case AUROC during training (epoch) | 0.850 (35) | 0.838 (25) |
| Case loss at the end, training / held-out | 0.015 / 1.025 | 0.002 / 1.453 |
| Lesion AP, last epoch | 0.388 | 0.258 |

The case head memorized the training studies in the second half of training. The table above also
missed that our port lacks most intensity changes of the baseline: noise, blur, brightness,
contrast, simulated low resolution and inverted gamma, and that it drew one gamma for all three MRI
sequences together instead of one for each.

**Change**
- 40 epochs instead of 100, last checkpoint as before. The learning-rate decay ends at epoch 40 too.
- All intensity changes of the baseline with its settings (`prostatedx.train.intensity`,
  `data.augment.baseline_intensity=true`). One departure: linear instead of cubic upsampling after
  the simulated low resolution, for speed.
- Everything else, including the GATE 3 limits (ADR-0014), stays.

**What this costs in rigor.** The epoch number was chosen after seeing fold-0 curves, so later
fold-0 results are optimistic and the highest values above must not be reported as performance.
Folds 1-3 had no part in the choice and are the check of this recipe in WS4. Both changes come
together, so the runs cannot say which one helped. The recipe is run once per model; further tuning
on fold 0 needs a new amendment.

**Not addressed.** The volume limit was missed because of the training masks: on fold 0 they are
6.6 mL smaller than the reports on average, and the model is 0.8 mL larger than the masks. A new
recipe will not change that. B decides at the GATE 3 review (ADR-0014 allows accepting a miss with
the reason).

**Outcome (31 Dec 2026, `docs/RESULTS.md` R2).** The multimodal model reached a case AUROC of 0.841 on
fold 0 and no longer declines late in training. The image-only model reached 0.728 and still overfits: its
case training loss ends at 0.042 against 1.018 on held-out studies. The recipe is therefore not equally
suited to both models. The comparison between them has to say so, or the case head needs a change that is
fixed in a new amendment before folds 1-3 are trained.

## Amendment 2 (31 Dec 2026, accepted by B for one test on fold 0): image-first training, two ways to form the case score

B chose "Image-first, test both ways" on 31 Dec 2026: two test runs, about $3.30. This text, with the rules below, is
committed before either run starts. Folds 1-3 are not approved by that choice.

**Why.** After amendment 1 the image-only model still memorizes its training studies (`docs/RESULTS.md`
R2), so the comparison with the multimodal model is skewed. The case loss has one label per study
(about 900 in training) but can reshape the whole encoder (~31 M parameters). That is the likely cause; it is untested.

**Training change, the same for both models.** `model.detach_image_features=true`: the case head reads the
pooled bottleneck features, but its gradient stops there. The encoder learns from the lesion and gland
losses only, as already holds for the volume and the lesion summary. Experiments
`mm_fold0_detach` and `img_fold0_detach`; everything else is as in amendment 1, except the seed.

**Seeds.** `mm_fold0_detach` keeps seed 20261217 and `img_fold0_detach` uses 20261218. Both image networks now learn from
the same losses, so the difference in lesion AP between the two runs shows run-to-run variation. Two runs give a
first impression of it, not an estimate. The price is that the case AUROC difference between the two learned heads
also contains that variation.

**Two ways to form the case score, compared on the same runs.**
- *Learned head:* the case head of the network, as before.
- *Case equation:* a logistic regression on three lesion-map numbers that always enter together: the maximum, the mean of
  the top 0.1 %, and log(1 + suspicious volume in mL). The multimodal equation adds age, log PSA, log(PSA / model gland volume) and
  log(model gland volume). The tool is `make fusion-check`, fixed at commit `e164adc` ([PR 47](https://github.com/brcodes/ProstateDx-MM/pull/47)), which
  is merged before either run starts. Its method: median imputation with missing flags, standardization, L2 logistic
  regression with the clinical baseline's settings and no tuning; patient-grouped, stratified 5-fold cross-fitting, 20 repeats, seed
  20261231. The two equations are its rungs `image` and `image_clinical_psad`. If the method changes after the runs, both versions are reported and
  the one fixed here decides.

**Rules, set before the runs.** One run of each model.

*Rule 1, which case score is primary.* The equation, unless the learned head beats it by more than 0.02 AUROC in both
settings: image-only (head of `img_fold0_detach` against the image equation on that run) and multimodal (head of
`mm_fold0_detach` against the full equation on that run). The equation is judged on its cross-fitted score. Cross-fitting inside one fold
biases that score low, so this margin slightly favours the learned head.

*Rule 2, whether the training change is kept.* All of these must hold:
- lesion AP ≥ 0.34 in both runs;
- multimodal run: limits-of-agreement half-width within the ADR-0014 limit (36.7 mL on fold 0), and mean volume
  difference to the report within ±6.7 mL, which is 1 mL beyond the miss B accepted at GATE 3, because the training masks are
  unchanged;
- case AUROC of the primary case score ≥ 0.80 in the multimodal setting;
- no loss against amendment 1. If the equation is primary: in both settings, its AUROC is at most 0.02 below that of the
  same equation on the matching amendment 1 run (`20261231T035303Z_d1237c1`). If the learned head is primary: image-only AUROC
  ≥ 0.728, that head's amendment 1 score;
- only if the learned head is primary: image-only held-out case loss (`val/case`) at the last epoch at most 1.25 × its
  lowest value over the validations every 5 epochs (amendment 1: 1.018 / 0.478 = 2.13). The equation does not
  use that head. The value is reported either way.

If rule 2 fails, the training change is dropped and the amendment 1 recipe stands with its skew stated. Its case score
stays the learned head, whatever rule 1 said, until B accepts a new amendment.

With one seed per run, a difference of about 0.02 can be chance. The rules settle which recipe goes on; they do not prove that it is better.

**Publishing.** `fusion_check.json` holds aggregates only and decides rule 1, so it is added to the files that may be
published under `results/`. The per-case checks apply to it unchanged, and the publisher also requires that it names the run and was
made from a clean tree at a commit in this history. `make fusion-check` therefore runs before the two new runs are published.
The amendment 1 runs are already published and published folders are never edited, so `docs/RESULTS.md` cites their equation
values by run path, code version and file sha256.

**What fold 0 is for.** Fold 0 is the exploration fold: it guides the recipe, and none of its scores is quoted as
the performance of the final model. Folds 1-3, trained once with the frozen recipe, are the development result. This replaces the
earlier plan of allowing no further recipe on fold 0; any further one needs its own row in `docs/MODEL_ITERATIONS.md` and rules set
beforehand.

**Consequence if the equation becomes primary.** The case head of the model changes from the design in PROJECT_PLAN §2.4, which needs its own ADR
before folds 1-3.

**Outcome (31 Dec 2026, `docs/RESULTS.md` R3).** Rule 1: the equation is primary (the head wins by 0.041 image-only, but by only 0.004
multimodal). Rule 2 fails on image-only lesion AP (0.324, limit 0.34) and on the image equation (0.038 below amendment 1, limit
0.02). The training change is dropped and the amendment 1 recipe stands, with the learned head as its case score until B accepts a new
amendment. Fold 0 is closed for recipe choices. The change did stop the image-only overfitting, which is recorded but does not
overturn the rule.
