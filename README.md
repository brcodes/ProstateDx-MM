# ProstateDx-MM

Multimodal detection of clinically significant prostate cancer (csPCa, ISUP ≥ 2) from
biparametric MRI (T2W, ADC, high-b DWI) plus PSA and age, trained on the public PI-CAI dataset.

> **Research use only. Not a medical device and not clinically validated.**

**Evaluation design:** a locked internal test (official PI-CAI fold 4, 296 studies) and a
locked external test from a different country and hospital (Prostate158, 158 studies, image-only
path), each evaluated once under a pre-registered analysis plan. No PI-CAI leaderboard
submissions are made (see `docs/adr/0006-no-leaderboard-submissions.md`).

**Status:** Phase 0 (scaffold and data). No results yet. Every number
that appears here later will cite the logged run it came from.

## Quickstart (dev)

```bash
cp .env.example .env          # set PROSTATEDX_DATA to your data drive
make build                    # Docker dev image (linux/amd64)
make test                     # unit tests in the container
make data-fetch               # download + md5-verify PI-CAI, Prostate158; pin picai_labels
make data-facts               # regenerate docs/DATA.md
```

All Python runs inside the Docker `dev` image (`make shell`); see `CLAUDE.md` for the rules
of the project and `docs/PROJECT_PLAN_ProstateDx-MM.md` for the design and roadmap.

## Licenses

Code: Apache-2.0 (`LICENSE`). PI-CAI images and labels: CC BY-NC 4.0, so any published weights
are CC BY-NC 4.0. Details in `docs/LICENSES.md`.
