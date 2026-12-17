# STATUS — single tracker for all workstreams (ADR-0008)

Update the row (and the log) in the same PR that changes a workstream. **States:** not started ·
in progress · provisional (built ahead of an unpassed upstream gate) · blocked · gate passed ·
gate failed. "% done" is the share of the workstream's plan items (PROJECT_PLAN §6) that are
done, rounded to 10%.

Gates guard results and spend, not code: numbers, GPU spend beyond bring-up, the `sap-v1` tag,
test unlocks and releases wait for the upstream gate; code, tests and docs may run ahead.

| WS | Workstream | % done | State | Needs (upstream gate) | Own gate | Branch | Last update |
|---|---|---|---|---|---|---|---|
| WS0 | Foundation: scaffold, data, licenses | 80% | in progress | — | GATE 0 | `phase0-scaffold` | 2026-12-17 |
| WS1 | Labels, splits, clinical baseline | 70% | provisional | GATE 0 (data verified) | GATE 1 | `ws1-labels` | 2026-12-17 |
| WS2 | Imaging I/O, preprocessing, DICOM conformance | 50% | provisional | GATE 0 (images downloaded) | GATE 2 | `ws2-imaging` | 2026-12-17 |
| WS3 | Model and training | 0% | not started | GATE 2 for real-data GPU runs; code can start on synthetic data | GATE 3 | `ws3-model` | — |
| WS4 | CV, ablations, SAP | 10% | provisional | GATE 3 | GATE 4 (`sap-v1`) | `ws4-eval` (eval toolkit) | 2026-12-17 |
| WS5 | Locked internal + external evaluation | 20% | provisional | GATE 4; eval code can be built on dev-fold/synthetic data | GATE 5 | `ws4-eval` (eval toolkit) | 2026-12-17 |
| WS6 | Serving and deployment | 0% | not started | GATE 5 for real weights and release; service code can use dummy weights | GATE 6 | `ws6-serve` | — |
| WS7 | Docs and presentation | 10% | in progress | GATE 5 for any reported result | — | `ws7-docs` | 2026-12-17 |

## What is done / open per workstream

- **WS0** — done: scaffold, dev image definition, CI, pre-commit data guard, `data-fetch`,
  `data-facts`, LICENSES, ADR-0001..0008, Prostate158 fetch/lock/audit. Open: Mac runs of
  `make build`, `make data-fetch`, `make data-fetch-p158`, `make data-facts` (commit manifests +
  DATA.md); `make modal-hello`; confirm Prostate158 audit (102-mask gate).
- **WS1** — done (provisional on GATE 0): marksheet schema + leakage guard; case-label
  consistency check and lesion-label binarization per source (`data/labels.py`, values checked
  against the picai_labels README at the pinned commit); dev-fold CV splits with patient and
  fold-4 re-checks (`data/splits.py`, `test_lock.assert_none_locked`); `docs/LABELS.md`
  (definitions, caveats, lesion sources, flow generator `make labels-flow`); clinical-only LRs
  (`lr_psa`, `lr_age_psa`, `lr_report`) + PSAD rules on folds 0–3 CV with patient-clustered
  bootstrap CIs and the GATE 1 sanity check (`make clinical-baseline`); run provenance
  (`utils/provenance.py`, written next to outputs until MLflow arrives in WS3). Open, waiting
  for GATE 0: run `make labels-flow` and `make clinical-baseline` on the Mac from a clean tree,
  first `RESULTS.md` entry (CV only, citing the run dir), GATE 1 review.
- **WS2** — done (provisional on GATE 0; synthetic data only): `prostatedx.io` (MHA reader with
  fold-4 guard, DICOM reader via site sequence maps, multi-b DWI split, HBV computation,
  synthetic MHA/DICOM fixtures), `prostatedx.preprocess` (QC gate with reason codes, resample to
  3.0×0.5×0.5, gland / two-pass / centre crop, clip + z-score, NIfTI + provenance sidecar,
  `make preprocess` CLI with QC table), hypothesis geometry tests, golden hash, synthetic
  DICOM↔MHA parity, ProstateX sequence-map stub (unverified). ADR-0009 (HBV/ADC/crop
  conventions) accepted. Open: run on 3 → 30 → all studies; QC montages; gland-mask QC;
  ProstateX real conformance test.
  ProstateX fetch built (`make data-fetch-prostatex`, idc-index + s5cmd, series pinned by IDC
  uuid + file digest; map checked against the IDC v26 index): run it on the Mac.
- **WS4 / WS5** — done (provisional on GATE 3 for real predictions, GATE 4 for any test
  number; synthetic data only): `prostatedx.evaluate` toolkit (`docs/EVALUATION.md`):
  patient-clustered bootstrap, DeLong, `picai_eval` wrappers (AP, ranking score, lesion
  sensitivity at FP/case, permutation test), OOF-fixed operating points, calibration, decision
  curves, subgroup / PSA-availability / PI-RADS 3 analyses, biopsies avoided vs the PSAD
  rule, gland Dice / HD95 / Bland–Altman, Prostate158 metrics per ADR-0007, figures; 56
  known-answer unit tests. Open: WS4 4-fold CV × 3 seeds and ablations (after GATE 3), the
  CV/OOF driver that writes these outputs with provenance, `docs/SAP.md` freezing the
  choices listed in EVALUATION.md, `sap-v1`; WS5 the one-time runs after unlock.
- **WS7** — done: README skeleton. Open: everything else.

## Gate log (dated; passes and failures)

| Date | Gate | Result | Evidence |
|---|---|---|---|
| — | — | — | — |

## Rework / sunk-cost log

| Date | Failed gate | Dependent work affected | Action (reworked / dropped) | Cost (hours / $) |
|---|---|---|---|---|
| — | — | — | — | — |
