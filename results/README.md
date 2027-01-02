# results/ — published run summaries (aggregates only)

Each official run's summary is committed here so the git history is the project's provenance and
narrative trail: which code (git SHA), which data pins, which numbers, in what order.

Layout: `results/<experiment>/<run_id>/` with at most

| File | What |
|---|---|
| `provenance.json` | git SHA (clean tree), seed, data pins, split hash, `locked_cohorts` (required) |
| `metrics.json` | the run's aggregate metrics (baseline and evaluation runs) |
| `fusion_check.json` | aggregates of `make fusion-check`: case equation against the learned case head (ADR-0010 amendment 2) |
| `timing.json`, `mlflow.json` | training-run timing and the MLflow run ID (training runs) |
| `PUBLISHED.json` | written by the publisher: sha256 of every copied file **and** of every withheld file |

`run_id` = provenance `created_utc` as `YYYYMMDDTHHMMSSZ` + `_` + the 7-character git SHA.

**Never here:** per-case outputs (`oof.csv`, per-study predictions or scores), checkpoints,
weights, images, MLflow stores. They stay in `$PROSTATEDX_DATA/runs/` (hard rule 1); their
sha256 in `PUBLISHED.json` still pins them. `scripts/check_no_data.py` (pre-commit + CI) refuses
any other file name, any PI-CAI study key and any non-JSON content under `results/`.

**How to publish** (on the Mac): `make publish-results RUN_DIR=runs/<experiment>/<run_id>`
(the path is relative to `$PROSTATEDX_DATA`; training runs are under `runs/train/<experiment>/`;
add `ARGS="--dry-run"` to check first), then add a `docs/RESULTS.md` entry that cites the
`results/...` path, and commit both together:
`exp: publish <experiment> <run_id>`. The publisher (`prostatedx.publish`) refuses scratch runs,
dirty-tree runs, runs whose commit is not in the branch's history, per-case content, re-publishing
an existing run ID, and locked-cohort runs (fold 4, Prostate158) unless the test lock is open and
that cohort has never been published. Runs declare their locked cohorts in provenance
(`provenance.collect` writes `locked_cohorts` and `test_unlocked`); an evaluation on fold 4 or
Prostate158 must pass `locked_cohorts=["picai_fold4"]` / `["prostate158"]`. Locked results are published exactly once, after `sap-v1`.

Research use only. Development-fold CV numbers are not test results.

## Index

| Run | What | RESULTS.md |
|---|---|---|
| `clinical_baseline/20261217T224511Z_96955d8` | Clinical-only comparators, dev CV folds 0–3 (WS1, GATE 1). Backfilled from the copy of the Mac run directory; file hashes match those cited in R1. | R1 |
| `mm_fold0/20261230T182413Z_38b99cc` | Multimodal, fold 0, 100 epochs (WS3, GATE 3 first attempt) | R2 |
| `img_fold0/20261230T182442Z_38b99cc` | Image-only, fold 0, 100 epochs (WS3) | R2 |
| `mm_fold0/20261231T035303Z_d1237c1` | Multimodal, fold 0, 40 epochs + full intensity augmentation (WS3, GATE 3 second attempt) | R2 |
| `img_fold0/20261231T035303Z_d1237c1` | Image-only, fold 0, 40 epochs + full intensity augmentation (WS3) | R2 |
| `mm_fold0_detach/20261231T181139Z_9d71de9` | Multimodal, fold 0, case loss kept out of the image encoder (WS3, ADR-0010 amendment 2) | R3 |
| `img_fold0_detach/20261231T181139Z_9d71de9` | Image-only, fold 0, same change, own seed (WS3, ADR-0010 amendment 2) | R3 |
| `fusion_nested/20270101T065551Z_6980f93` | Case equations across folds: MRI only against MRI + clinical data, primary comparison of ADR-0015 (WS4) | R4 |
| `mm_fold1/20270101T022605Z_6980f93` | Multimodal, fold 1, frozen 40-epoch recipe (WS3, ADR-0015) | R4 |
| `img_fold1/20270101T022622Z_6980f93` | Image-only, fold 1, same recipe (WS3, ADR-0015) | R4 |
| `mm_fold2/20270101T022622Z_6980f93` | Multimodal, fold 2 (WS3, ADR-0015) | R4 |
| `img_fold2/20270101T022622Z_6980f93` | Image-only, fold 2 (WS3, ADR-0015) | R4 |
| `mm_fold3/20270101T022622Z_6980f93` | Multimodal, fold 3 (WS3, ADR-0015) | R4 |
| `img_fold3/20270101T022622Z_6980f93` | Image-only, fold 3 (WS3, ADR-0015) | R4 |
