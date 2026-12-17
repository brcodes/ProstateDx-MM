# ProstateDx-MM

Multimodal detection of clinically significant prostate cancer (csPCa, ISUP ≥ 2) from
biparametric MRI (T2W, ADC, high-b DWI) plus PSA and age, trained on the public PI-CAI dataset.

> **Research use only. Not a medical device and not clinically validated.**

**Evaluation design:** a locked internal test (official PI-CAI fold 4, 296 studies) and a
locked external test from a different country and hospital (Prostate158, 158 studies, image-only
path), each evaluated once under a pre-registered analysis plan. Prostate158 has no PSA and no
per-case grade, so it externally validates gland segmentation and detection of expert-annotated
PI-RADS ≥ 4 lesions, not csPCa classification (`docs/adr/0007-prostate158-case-label.md`). No PI-CAI leaderboard
submissions are made (see `docs/adr/0006-no-leaderboard-submissions.md`).

**Status:** see `docs/STATUS.md` (parallel workstreams WS0–WS7; WS0 foundation in progress). No results yet. Every number
that appears here later will cite the logged run it came from.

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

## Licenses

Code: Apache-2.0 (`LICENSE`). PI-CAI images and labels: CC BY-NC 4.0, so any published weights
are CC BY-NC 4.0. Details in `docs/LICENSES.md`.
