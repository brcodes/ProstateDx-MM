# Training (WS3)

Status: Mac bring-up on real development-fold data ran end to end on 30 Dec 2026 (run
`bringup/20261230T150634Z_266bada`, CPU, small crops and a small network); the first GPU timing run finished the same day. GPU
runs need the cost ask in hard rule 11. Design and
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
| `gpu_timing` | val = 40 studies of fold 0, 1 epoch | Modal L40S | s/step and peak GPU memory for the cost estimate; never cited |
| `mm_fold0` | val = fold 0 | Modal L40S | recipe run, multimodal |
| `img_fold0` | val = fold 0 | Modal L40S | recipe run, image-only comparator (`model.clinical=false`) |
| `mm_fold1`-`3`, `img_fold1`-`3` | val = folds 1, 2, 3 | Modal L40S | same recipe and seed as fold 0, once each (ADR-0015); `make train-folds` |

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
make modal-train EXP=gpu_timing                 # short paid run: measures s/step on the GPU
make modal-train EXP=mm_fold0 ARGS="--confirm-cost"
make modal-fetch-run EXP=mm_fold0 NAME=<run name the launch printed>   # copy it back to $DATA
```

After fetching a run, `make eval-fold RUN_DIR=runs/train/<exp>/<run>` scores it on the Mac against
the GATE 3 limits (ADR-0014).

`make modal-upload-dry` prints the number and size of the files first and uploads nothing.
Modal builds the **last** stage of `docker/Dockerfile` (it has no `target` option), so `dev` must
stay last. Jobs reserve 8 CPU cores and 24 GiB (billed on top of the GPU, in the estimate) and run
detached and spawned, so they should continue if the Mac disconnects. Both parts are needed: Modal cancels a waiting `.remote()` call
within two minutes after its caller disappears, even in a detached app ([docs](https://modal.com/docs/guide/function-invocation-methods)). That ended the
first launch of folds 1-3 on 31 Dec 2026. `make train-folds` now tests it on a small CPU container before it starts anything paid.

**Preemption.** Modal can stop any GPU job and restart it with the same input. The launcher fixes
`run_name`, so the restart continues from `checkpoints/last.ckpt` (written every
`checkpoint.every_n_epochs` = 5 epochs and once more after the last epoch) and lists the restart in
`provenance.json` under `resumed`. A resumed run is not bit-identical to an uninterrupted one. It
refuses to continue if the code, data or config changed. The job stops if a weight
becomes NaN or infinite, or after 20 batches in a row without a finite loss.

**Data loading speed.** The first `gpu_timing` run (`20261230T163133Z_4b5e31c`, L40S, one epoch)
measured 0.47 s for the training step itself but 2.79 s from step to step: the GPU waited for data
most of the time. The likely cause is the time to open each file on the Modal Volume. With 8 workers
and batches of 8, 2.79 s per step is 2.79 s per study for five files, while the same work takes
about 0.2 s from a local disk (synthetic files of the same size). Building the study list, which
opens small files one by one, took about 9 minutes. GPU experiments therefore set
`data.local_copy`: all files of the run are first copied, unchanged and many at once, to a
temporary folder of this run on the container's own disk. The dataset fingerprint must come out the same. `timing.json` records
`data_setup_seconds` (copy plus study list). The second `gpu_timing` run (`20261230T181158Z_38b99cc`)
confirmed it: 0.491 s from step to step for a 0.489 s step; copying 7,220 files (12 GB) took 12.5 s.

`train` is a dry run unless `--no-dry-run` is given. Above 1 GPU-hour or $5 it also needs
`--confirm-cost`, given only after the user agreed to the printed estimate. The job's `timeout`
is 1.5 × the estimate. The estimate's 0.4915 s/step is `sec_per_step_wall` of
the second `gpu_timing` run (L40S, this recipe). After a change to the model, batch size or GPU,
measure again (another GPU or batch size counts as unmeasured and needs `--confirm-cost`) and
pass the new value, with `cost.measured_on.gpu` / `.batch_size` if they changed, as
`ARGS='--overrides "cost.sec_per_step=<x> cost.sec_per_step_measured=true"'` to both
`make modal-train-dry` and `make modal-train`. Log every paid run in
`COST_LEDGER.md`.

## Known limits (provisional)

- Soft gland volume is underestimated when the gland is cut by the crop (WS2 records
  `gland_fraction_outside`; QC warns above 1 %).
- Lesion-map summary uses differentiable proxies; connected-component counts come from
  `picai_eval` lesion extraction in WS4.
- Data loading decompresses NIfTI per step on the CPU workers (see *Data loading speed*).
