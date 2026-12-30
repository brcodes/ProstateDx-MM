# Training (WS3)

Status: built and tested on synthetic data only. GATE 2 passed on 30 Dec 2026, so real-data runs may
start; GPU runs beyond bring-up still wait for the cost ask in hard rule 11. Design and
recipe: ADR-0010. No results are reported here.

## Pipeline

```
make preprocess        (WS2, label-blind)  -> $DATA/preprocessed/v1.2.0/<key>_{t2w,adc,hbv,gland}.nii.gz + <key>.json
make train-targets     (dev folds only; training refuses to start without its manifest or with targets built on a different preprocessed image)    -> $DATA/targets/v1.2.0/<key>_lesion.nii.gz + lesion_targets.csv
python -m prostatedx.train +experiment=<name> [hydra overrides]
                                           -> $DATA/runs/train/<name>/<UTC>_<sha7>/
                                              provenance.json  oof.csv  timing.json  mlflow.json  checkpoints/last.ckpt
```

MLflow: `sqlite:///$DATA/mlflow/mlflow.db`, artifacts in `$DATA/mlflow/artifacts`. Browse with
`mlflow ui --backend-store-uri sqlite:///$DATA/mlflow/mlflow.db` inside `make shell`.

## Experiments (`configs/experiment/`)

| Name | Data | Where | Purpose |
|---|---|---|---|
| `scratch` | synthetic | CPU | `fast_dev_run`; the only experiment allowed from a dirty tree; never cited |
| `bringup` | real dev folds, 16×128×128 centre sub-crops, 2+2 batches | Mac CPU | prove the loop on real data; `timing.json` gives CPU s/step |
| `mm_fold0` | val = fold 0 | Modal L40S | recipe run, multimodal |
| `img_fold0` | val = fold 0 | Modal L40S | recipe run, image-only comparator (`model.clinical=false`) |

`data.val_fold=null` trains on all four development folds (final refit, no OOF output).

## What a run records (hard rule 7)

`provenance.json` (also MLflow tags `prov.*` and artifacts): experiment, seed, git SHA and dirty
flag (on Modal: the SHA passed by the launcher, `$PROSTATEDX_GIT_SHA`), `picai_labels` and
`picai_baseline` commits, split-manifest sha256, **dataset fingerprint** (sha256 over every
loaded study's key, WS2 image and gland-mask hashes, lesion-target file hash and source, age,
PSA and case label), the data summary (counts,
exclusions by reason) and the full resolved config.

`oof.csv`: one row per held-out study: uncalibrated `case_logit`, model `gland_volume_ml`,
`psad_model`, lesion-map summary, whether PSA was used. Platt calibration
(`prostatedx.train.calibration.PlattCalibrator`) is fitted later on the pooled OOF logits of
folds 0–3 (WS4), never on fold 4 or Prostate158.

## Modal (GPU)

```
make modal-upload-data                          # dev folds only; fold-4 files and marksheet rows never leave the Mac
make modal-train-dry EXP=mm_fold0               # always first: prints the cost estimate
modal run infra/modal_app.py::train --experiment=mm_fold0 --no-dry-run [--confirm-cost]
```

`train` is a dry run unless `--no-dry-run` is given. Above 1 GPU-hour or $5 it also needs
`--confirm-cost`, given only after the user agreed to the printed estimate. The job's `timeout`
is 1.5 × the estimate. The estimate's s/step is a guess (0.8 s) until replaced by a measured
value (`cost.sec_per_step=<x> cost.sec_per_step_measured=true`). Log every paid run in
`COST_LEDGER.md`.

## Known limits (provisional)

- Soft gland volume is underestimated when the gland is cut by the crop (WS2 records
  `gland_fraction_outside`; QC warns above 1 %).
- Lesion-map summary uses differentiable proxies; connected-component counts come from
  `picai_eval` lesion extraction in WS4.
- Data loading reads compressed NIfTI per step; caching is a WS4 throughput decision.
