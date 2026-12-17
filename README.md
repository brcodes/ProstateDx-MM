# ProstateDx-MM

Multimodal detection of clinically significant prostate cancer (csPCa, ISUP ≥ 2) from
biparametric MRI (T2W, ADC, high-b DWI) plus PSA and age, trained on the public PI-CAI dataset.

> **Research use only. Not a medical device and not clinically validated.**
> Intended use, limits and regulatory reasoning: [`docs/INTENDED_USE.md`](docs/INTENDED_USE.md).

## In 60 seconds

- **What it does:** reads a prostate MRI (raw DICOM or MHA) plus age and PSA, measures the
  gland volume itself, computes PSA density in-graph, and returns a calibrated csPCa
  probability and a lesion detection map. As a service it returns DICOM SEG + SR to a PACS.
- **Why multimodal:** PSA density is a guideline biopsy criterion; the image supplies the
  denominator (volume), the lab supplies the numerator (PSA), and both feed the case head.
- **How it is evaluated:** a locked internal test (official PI-CAI fold 4, 296 studies) and a
  locked external test from a different country and hospital (Prostate158, 158 studies,
  image-only path), each evaluated once under a pre-registered analysis plan (`sap-v1`).
  Prostate158 has no PSA and no per-case grade, so it externally validates gland segmentation
  and detection of expert-annotated PI-RADS ≥ 4 lesions, not csPCa classification
  ([ADR-0007](docs/adr/0007-prostate158-case-label.md)). No PI-CAI leaderboard submissions are
  made ([ADR-0006](docs/adr/0006-no-leaderboard-submissions.md)).

**Status:** see [`docs/STATUS.md`](docs/STATUS.md) (parallel workstreams WS0–WS7). **No
results yet.** Every number that appears here later cites the logged run it came from.

## Results

_Pending the locked evaluation (WS5). Filled only from logged runs; each cell will link its
MLflow run or output file. Full tables in `docs/RESULTS.md` and
[`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) §7._

| Test set | Model | Case AUROC (95 % CI) | Lesion AP (95 % CI) | Source |
|---|---|---|---|---|
| PI-CAI fold 4 (locked internal) | ProstateDx-MM (multimodal) | pending | pending | — |
| PI-CAI fold 4 (locked internal) | Image-only comparator | pending | pending | — |
| PI-CAI fold 4 (locked internal) | Clinical-only comparator | pending | — | — |
| Prostate158 (locked external) | ProstateDx-MM, image-only path | see ADR-0007 targets | PI-RADS ≥ 4 lesions: pending | — |

## Architecture

```
DICOM (site sequence map) ─┐
                           ├─► same in-memory images ─► QC gate ─► resample 3.0×0.5×0.5 mm ─► gland-centred crop 20×256×256 ─► normalise
MHA (PI-CAI)  ─────────────┘
                                                                                                  │
                     ┌──────────────── 3D U-Net (MONAI DynUNet) ◄────────────────────────────────┘
                     ├─► head A: lesion segmentation ─► detection map ─► DICOM SEG
                     ├─► head B: gland segmentation ─► volume (mL) ─► PSAD = PSA / volume
                     └─► bottleneck + lesion summary ─┐
  age, PSA, PSAD, volume, missing flags ─► MLP ───────┴─► fusion ─► logit ─► Platt ─► P(csPCa) ─► DICOM SR
```

Design: [`docs/PROJECT_PLAN_ProstateDx-MM.md`](docs/PROJECT_PLAN_ProstateDx-MM.md) §2 and
[ADR-0010](docs/adr/0010-model-and-training-recipe.md).

## Demo

_Pending WS6: `docker compose up` + `make demo` loads ProstateX DICOM into Orthanc and gets SEG +
SR back. A GIF goes here; serving details in `docs/DEPLOYMENT.md`._

## Quickstart (dev)

Only Docker Desktop and `make` are needed on the host; every Python tool, including the Modal
CLI, runs inside the dev image.

```bash
cp .env.example .env          # set PROSTATEDX_DATA to your data drive
make build                    # Docker dev image (linux/amd64); rebuild after pulling dependency changes
make test                     # unit tests in the container
make data-fetch               # download + md5-verify PI-CAI, Prostate158; pin picai_labels
make data-facts               # regenerate docs/DATA.md
make modal-setup              # one-time Modal login (token saved to ~/.modal.toml on the host)
make modal-hello              # Modal hello-GPU smoke test (L4, a few cents)
```

### macOS setup notes

- **External drive (`/Volumes/...`):** Docker Desktop needs macOS **Full Disk Access** to
  bind-mount it. Open System Settings → Privacy & Security → Full Disk Access, turn on
  Docker (Docker.app), then restart Docker Desktop. Without it, `make data-fetch` fails with
  a mount or "operation not permitted" error.
- **Docker resources:** Settings → Resources: all 6 CPUs and 20–24 GB of memory.
- **`.env` format:** it is read by both `make` and `docker run --env-file`, so write plain
  `KEY=value` lines: no quotes, no `export`, no spaces around `=`.
- **Modal credentials:** run `make modal-setup` once (recommended); the token lands in
  `~/.modal.toml`, which every container run mounts. Env vars in `.env` also work, but they take
  precedence over the toml, so leave them out (or fully commented) unless you use them.
  `make modal-check` shows what the container sees without printing secrets.

All Python runs inside the Docker `dev` image (`make shell`); see `CLAUDE.md` for the rules
of the project and `docs/PROJECT_PLAN_ProstateDx-MM.md` for the design and roadmap.

## Documentation

| Topic | Document |
|---|---|
| Plan, design, roadmap | [`docs/PROJECT_PLAN_ProstateDx-MM.md`](docs/PROJECT_PLAN_ProstateDx-MM.md) |
| Progress tracker | [`docs/STATUS.md`](docs/STATUS.md) |
| Data facts, labels, licences | [`docs/DATA.md`](docs/DATA.md) · [`docs/LABELS.md`](docs/LABELS.md) · [`docs/LICENSES.md`](docs/LICENSES.md) |
| Preprocessing and DICOM mapping | [`docs/PREPROCESSING.md`](docs/PREPROCESSING.md) · [`docs/SEQUENCE_MAPPING.md`](docs/SEQUENCE_MAPPING.md) |
| Training and evaluation | [`docs/TRAINING.md`](docs/TRAINING.md) · [`docs/EVALUATION.md`](docs/EVALUATION.md) · `docs/SAP.md` (at `sap-v1`) · `docs/RESULTS.md` (WS5) |
| Intended use and model card | [`docs/INTENDED_USE.md`](docs/INTENDED_USE.md) · [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) |
| Privacy, security, regulatory | [`docs/PRIVACY_SECURITY.md`](docs/PRIVACY_SECURITY.md) · [`docs/REGULATORY_NOTES.md`](docs/REGULATORY_NOTES.md) |
| Reporting checklists | [TRIPOD+AI](docs/checklists/TRIPOD_AI.md) · [CLAIM 2024](docs/checklists/CLAIM_2024.md) |
| Deployment | `docs/DEPLOYMENT.md` (WS6) |
| Decisions | [`docs/adr/`](docs/adr/) |

## How to retrain

_Pending GATE 5: one documented command from the `sap-v1` commit plus the committed manifests.
Until then, the training entry points are listed in [`docs/TRAINING.md`](docs/TRAINING.md)._

## Limitations

Retrospective Dutch two-vendor training data; MRI-only negatives without follow-up (partial
verification); gland head supervised by AI-derived masks; external test is single-site,
image-only and uses a different reference standard; no reader study. Full list in
[`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) §9.

## Licenses

Code: Apache-2.0 (`LICENSE`). PI-CAI images and labels: CC BY-NC 4.0, so any published weights
are CC BY-NC 4.0. Details in `docs/LICENSES.md`.
