# CLAUDE.md — ProstateDx-MM

> In the repo, this file lives at the root as `CLAUDE.md` so Claude Code loads it automatically.

You are working on **ProstateDx-MM**: a multimodal model that detects clinically significant prostate cancer (csPCa, ISUP ≥ 2) from **biparametric prostate MRI (T2W, ADC, high-b DWI) + PSA and age**. The model measures the prostate gland volume itself and computes **PSA density** in-graph. It outputs a case-level probability and a lesion detection map, and ships as a containerized, PACS-connectable service that accepts raw DICOM and returns DICOM SEG + SR.

This is a **portfolio project for a clinical-imaging ML job search**. Every artifact must look like something a regulated medical-imaging company would accept: reproducible, provenance-tracked, honestly evaluated, and deployable. It is **research use only — never describe it as clinically validated.**

Full design rationale, verified data facts, and phased roadmap: **`docs/PROJECT_PLAN_ProstateDx-MM.md`** (read §1 "Verified facts" and the current phase before starting work). Architecture decisions live in `docs/adr/`.

---

## Hard rules (never violate)

1. **No data in git.** No MHA/DICOM/NIfTI, arrays, weights, predictions on images, or MLflow runs. Commit only manifests (study IDs, splits, hashes, Zenodo md5s, the pinned `picai_labels` commit) under `data_manifests/`, and published run summaries (aggregate JSON only, via `make publish-results`) under `results/`; never per-case outputs such as `oof.csv`. `.gitignore` and a pre-commit hook enforce this; don't weaken them.
2. **The test fold is locked.** The internal test set is **official PI-CAI fold 4** (296 studies). Never load, preprocess-for-training, embed, inspect, summarize, or compute anything on fold-4 studies unless `PROSTATEDX_UNLOCK_TEST=1` is set **and** the git tag `sap-v1` exists. The only exceptions are counts and IDs in manifests, and the generic preprocessing QC run that treats all studies identically without looking at labels. The guard lives in `src/prostatedx/utils/test_lock.py`. Never bypass it or mock it in non-test code. Model selection uses out-of-fold predictions from folds 0–3 only.
3. **External-test discipline.** **Prostate158** is the project's external test. It is locked exactly like fold 4: same unlock condition, never used for training, tuning, calibration or thresholds, and evaluated **once** per the SAP. There are **no PI-CAI leaderboard submissions** (tuning or testing; ADR-0006: Grand Challenge doesn't verify unaffiliated researchers). The Grand Challenge-format container is an optional artifact tested locally on development-fold fixtures only; never submit it, and never cite PI-CAI hidden-cohort numbers as a comparison to ours.
4. **No leakage features.** Inputs are limited to images, age, PSA, and quantities the model derives itself (gland volume, PSAD). The marksheet columns `histopath_type` (missing ⇒ negative, so it encodes the label), `lesion_PIRADS`, `lesion_GS`, `lesion_ISUP`, `case_ISUP`, `mri_date`, and `center` must **never** reach feature code. They are dropped by the schema in `prostatedx.data.marksheet`. The marksheet's `psad` and `prostate_volume` are allowed **only** in the report-based ablation and the clinical-only comparator, never in the primary model. (`prostate_volume` is also read by `make qc-auto` to raise a QC flag, dev folds only, never as a model input or exclusion rule: ADR-0013; and by `make eval-fold` as the reference for the gland-volume check, dev folds only: ADR-0014.)
5. **PI-RADS is stratification-only.** Per the dataset maintainers, routine-practice PI-RADS must not be used to benchmark AI. Never write "beats radiologists" from these data.
6. **Splits are by patient** (official folds are patient-disjoint; keep it that way in any derived split).
7. **Never fabricate or "estimate" results.** Every number in docs comes from a logged run (MLflow run ID, output file path, or leaderboard URL cited next to it).
8. **One preprocessing code path.** Training (MHA) and serving (DICOM) converge on the same in-memory images, then call the same `prostatedx.preprocess` functions. Never re-implement preprocessing in `serve/` or `gc/`. Parity and DICOM↔MHA conformance tests must stay green.
9. **PHI-safe by default.** Treat DICOM as if it held PHI: no patient names, IDs, dates, or raw UIDs in logs (use `utils.logging.safe_id()`). SEG/SR outputs copy only the identifiers needed to link them to the source study.
10. **Licenses.** PI-CAI images and labels are **CC BY-NC 4.0**, so published weights carry CC BY-NC 4.0 and say so. Our code is Apache-2.0. Record every third-party license in `docs/LICENSES.md`.
11. **Cost guardrails.** Before any Modal job expected to exceed 1 GPU-hour or $5: print a dry-run cost estimate, set `timeout=`, and ask me to confirm. Log paid runs in `docs/COST_LEDGER.md`. Hard budget: $500; alert at $350.
12. **Verify, don't guess, external APIs and facts.** Check the installed version's docs or source for MONAI, picai_prep, picai_eval, highdicom, Modal, Orthanc, and the Grand Challenge I/O before coding against them. If the data contradicts PROJECT_PLAN §1, stop and tell me.
13. **Ask before irreversible or external actions:** pushing to Hugging Face or GHCR, making the repo public, releases or DOIs, deleting Modal Volumes, emailing challenge organizers, or leaderboard submissions.

---

## Environment facts

- **Dev machine:** Mac mini 2018, Intel i5 6-core, 32 GB RAM, **no usable GPU**, 256 GB SSD plus 1 TB external NVMe (data root: `$PROSTATEDX_DATA`, on the NVMe).
- **PyTorch has no macOS x86_64 wheels after 2.2.** Do **not** install torch natively on the Mac. All Python runs inside the Docker `dev` image (linux/amd64): `make shell`. Docker Desktop has 6 CPUs and ~22 GB RAM.
- **Local data:** the full PI-CAI dataset (~30 GB zipped) lives on the NVMe, and **all preprocessing runs locally** (overnight is fine).
- **GPU:** Modal (`infra/modal_app.py`). The `modal` CLI is in the lockfile and runs inside the dev image, never on the host. Modal is only a launcher. Every job is `python -m prostatedx.<command> +experiment=<name>` in the same image. Default GPU: `L40S` for training; `L4` or Mac CPU for test inference.
- **Data sources:**
  - PI-CAI images: Zenodo record 6624726, md5-verified.
  - Labels and marksheet: `DIAGNijmegen/picai_labels` at a pinned commit.
  - Official splits: `picai_baseline`.
  - ProstateX DICOM (conformance tests and demo only): IDC via `idc-index` + `s5cmd`.
  - Prostate158 (locked external test only; NIfTI, no PSA): Zenodo records 6481141 + 6592345, md5-verified.

## Commands (keep this section current)

```bash
make build             # build the Docker dev image (linux/amd64)
make shell             # dev container with repo + $PROSTATEDX_DATA mounted at /data
make lint              # ruff + mypy
make test              # unit tests (fast, CPU, synthetic data) — run before every commit
make test-integration  # small real-data subset from development folds
make test-conformance  # real ProstateX DICOM vs PI-CAI MHA (dev folds only; first 40 studies; in `make shell`: `python -m prostatedx.io.conformance --limit 0` for all) → $PROSTATEDX_DATA/conformance/prostatex/report.json
make data-fetch        # download + md5-verify PI-CAI + Prostate158 (pins Zenodo md5s on first run); pin picai_labels
make data-fetch-p158   # Prostate158 only (md5-verified); data-facts then audits it (counts/metadata only)
make data-fetch-prostatex # ProstateX DICOM via idc-index+s5cmd (T2W/ADC/HBV/DWI only; ARGS="--limit 20" default, "--dry-run"); pins series digests in data_manifests/external/prostatex.json
make modal-setup       # one-time Modal login in the dev container (token → host ~/.modal.toml)
make modal-check       # which Modal credentials the container sees (no secrets printed)
make modal-hello       # Modal hello-GPU smoke test in the dev container (L4, ~cents)
make data-facts        # marksheet profile, fold composition, sequence inventory → docs/DATA.md
make labels-flow       # check case labels (dev folds) + write the study flow into docs/LABELS.md (after GATE 0)
make clinical-baseline # clinical-only LR + PSAD rules, folds 0–3 CV → $PROSTATEDX_DATA/runs (clean tree; ARGS="--experiment scratch" otherwise)
make publish-results RUN_DIR=runs/<experiment>/<run_id>  # aggregates of an official run -> results/<exp>/<run_id>/ (ARGS="--dry-run"); then a RESULTS.md entry, one commit
make preprocess        # preprocess locally: ARGS="--limit 3", then 30, then all (+ --workers 4); writes NIfTI + sidecars + qc_table.csv; resumable; per-study timeout --study-timeout 600 (ADR-0011)
make preprocess-verify # check every preprocessed study against its sidecar (sizes + sha256), no processing
make qc-auto           # automated QC flags (tier 1, ADR-0013) for every QC-passed dev-fold study: mask form (3-D and, since 2.1.0, slice by slice) and size, gland ADC range, fill in the gland (ADC↔T2W shift, fluid share and slice profile are measured and described, not flagged) → $PROSTATEDX_DATA/qc_auto/v<ver>/{qc_auto.csv,summary.json,index.html} (ARGS="--limit 3", then 30, then all with "--workers 4"); flags only, excludes nothing; label-blind, refuses fold 4
make qc-spotcheck-nonexpert  # NON-EXPERT review (tier 2, ADR-0013; after qc-auto): a review of 40 studies (`--max-studies`): requested keys, then tier 1 flagged studies rarest flag first (≤ 33 places), the rest unflagged studies of the expert sample by a fixed rule (`--extra` 7, `--all-candidates`; ADR-0013 amendment 3), figure with crop-box overview, T2W/ADC checkerboard, area and fluid share per slice, review.csv with 7 yes/no/unsure questions that need no anatomy → $PROSTATEDX_DATA/qc_review_nonexpert/v<ver>/<run_id>/ (ARGS="--keys <key>...", "--check-review <review.csv>", "--merge-answers <old review.csv> --into <new review.csv>"); notes are optional and start with their question number ("Q4: ..."); unsure = needs expert; label-blind, refuses fold 4
make qc-review-check REVIEW=<sheet>  # check a finished non-expert review.csv from anywhere on the host: finds the report with the same studies, checks each row's figure (`image_sha256`) in the report named in `figure_run_id`, prints totals, exit 0 when complete (findings included); writes final_review.csv + review_summary.json into that report
make qc-spotcheck-expert  # EXPERT review (tier 3; needs a radiologist; recorded as NOT performed; `make qc-spotcheck` is the old name): figures + HTML report + review.csv for a seeded sample of preprocessed dev-fold studies → $PROSTATEDX_DATA/qc_review/v<ver>/<run_id>/ (ARGS="--keys <key>... [--only-keys]"; ARGS="--check-review <review.csv>" validates a filled review); label-blind, refuses fold 4
make train-targets     # lesion targets on the crop grid, dev folds only (after preprocess)
make train-smoke       # CPU fast_dev_run on synthetic data (experiment=scratch)
make train-bringup     # Mac CPU bring-up on real dev-fold data (tiny crops, 2 batches; measures s/step)
python -m prostatedx.train +experiment=<name> [overrides]          # any experiment in configs/experiment/
make modal-upload-dry  # count and size of that upload; uploads nothing
make modal-upload-data # dev-fold data + dev-only marksheet to the Modal Volume (ask first)
make modal-train-dry EXP=<name>                                    # = modal run infra/modal_app.py::train --experiment=<name> --dry-run
make modal-train EXP=<name> [ARGS="--confirm-cost"]                # PAID launch, detached; only after I approve the estimate (--confirm-cost above 1 GPU-h or $5)
make train-folds       # PAID: the six fold 1-3 runs of ADR-0015 side by side, once each; estimate only without ARGS="--confirm-cost"; skips runs already launched
make modal-fetch-run EXP=<name> NAME=<run name>  # copy one Modal run to $PROSTATEDX_DATA/runs/train/<name>/ and its MLflow DB to mlflow/modal/
make eval-fold RUN_DIR=runs/train/<exp>/<run> [COMPARE=runs/train/<exp>/<run>]  # score a fetched run on its held-out dev fold (Mac CPU) → metrics.json with the GATE 3 checks (ADR-0014) + eval_cases.csv (never committed)
make fusion-check [RUNS="runs/train/<exp>/<run> ..."]  # EXPLORATORY, CPU, minutes: do age, PSA and model PSAD add to the lesion map of finished fold runs? Cross-fitted logistic ladder on oof.csv + marksheet age/PSA, paired ΔAUROC with patient bootstrap; rule fixed in docs/EVALUATION.md; default = the two 40-epoch fold 0 runs → fusion_check.json in each run folder (aggregates); refuses fold 4
make fusion-nested RUNS="runs/train/<exp>/<run> ..." [COMPARE="..."]  # across folds, CPU, minutes (clean tree; ARGS="--experiment scratch" otherwise): ADR-0015 points 3-4: RUNS = the image-only run of each dev fold (all four; fold 0 = the 40-epoch run); each fold's case equations are fitted on the other folds' out-of-fold rows; headline = mean AUROC of folds 1-3, all four folds secondary; paired differences, patient bootstrap within folds; COMPARE = the multimodal runs (learned heads) on the same folds → $PROSTATEDX_DATA/runs/fusion_nested/<stamp>_<sha>/{metrics.json,provenance.json} (aggregates; publish with make publish-results); refuses fold 4
make rescore-folds     # free, CPU, a few hours, resumable: dev folds 0-3 scored again from the raw images with the service's crop (the network finds the gland) against the supplied-mask crop, equations refitted across folds; trial on 6 studies per fold first; rule in docs/EVALUATION.md → rescore_folds.tar.gz (gitignored; aggregates only) and $PROSTATEDX_DATA/runs/rescore_service_crop/<stamp>_<sha>/ (networks.csv there = input of the final fit, never committed)
make robustness RUNS="runs/train/<exp>/<run> ..." [QC=preprocessed/v<ver>/qc_table.csv]  # DESCRIPTIVE, CPU, minutes (clean tree; ARGS="--experiment scratch" otherwise): the four image-only runs as for fusion-nested; for the two case equations on folds 1-3: sensitivity/specificity at a 90 %-sensitivity cut-off set on the other folds, PSA or model volume off by 10-20 % (same factor for all, or random per study), AUROC by center / verification / PSA, age, volume band / QC warning, and the cancers the image score misses (counts by ISUP) → $PROSTATEDX_DATA/runs/robustness/<stamp>_<sha>/{metrics.json,provenance.json} (aggregates; no claims); rule in docs/EVALUATION.md; refuses fold 4
make score-runs MM=<exp>/<run> IMG=<exp>/<run>  # after a pair of Modal runs, free: fetch both, eval-fold (each against the other), fusion-check, summaries + curves → scores_<mm exp>_<run>.tar.gz in the repo folder (gitignored; aggregates only); repeatable after an interruption
make score-folds       # after make train-folds, free, ~3 h: score-runs for each fold pair, then the across-folds comparison of ADR-0015 → scores_folds123.tar.gz (gitignored; aggregates only); repeatable after an interruption
make gc-build          # optional: build the GC-format container; gc-test runs it locally on fixtures (never submitted)
make export-dummy      # UNTRAINED random-init ONNX bundle (+ parity check) → $PROSTATEDX_DATA/models/dummy-untrained
python -m prostatedx.export --checkpoint <ckpt> --calibration <platt.json> --operating-points <op.json> --out <dir>  # trained bundle (after GATE 5)
make serve             # docker compose: orthanc (DICOMweb + OHIF) + inference API on 127.0.0.1 (needs PROSTATEDX_API_TOKEN, ORTHANC_PASSWORD in .env)
make demo              # load ProstateX DICOM into Orthanc → /v1/predict/dicomweb → SEG + SR back (ARGS="--limit 3")
make serve-logs / make serve-down
```

If a command here doesn't exist yet, create it in the `Makefile` when you build the feature, and update this list.

---

## Architecture (summary — details in PROJECT_PLAN §2)

- **Endpoints:** case-level `case_csPCa` (primary); lesion detection map scored by `picai_eval` AP; ranking score `(AUROC + AP)/2`.
- **Splits:** official PI-CAI folds; **fold 4 = locked internal test**; folds 0–3 = 4-fold CV; leave-one-center-out within development as a site-shift analysis.
- **Preprocessing:**
  - (MHA | DICOM via site sequence map → `picai_prep` conversion) → sequence QC
  - ADC/HBV resampled to the T2W grid → all at **3.0 × 0.5 × 0.5 mm** (z, y, x)
  - **gland-centered crop 20 × 256 × 256** (training: mask centroid; inference: two-pass)
  - per-sequence percentile clip + z-score → NIfTI + JSON provenance sidecar
- **Model:** a MONAI DynUNet (nnU-Net-style config) with three heads:
  - **A** lesion segmentation → detection map
  - **B** whole-gland segmentation (supervised by the Bosma22b AI masks) → volume (mL) → **PSAD = PSA / volume**, computed in-graph
  - **C** case head: fuses [bottleneck features + lesion-map summary] with the clinical MLP [age, log PSA, PSAD, volume, missing flags] → logit → Platt calibration
  - Modality dropout on the clinical branch.
- **Comparators:** clinical-only logistic regression (+ PSAD-threshold rules), image-only model, PI-CAI public baselines. PI-RADS for stratification only.
- **Serving:** FastAPI + ONNX Runtime (CPU).
  - `/v1/predict` takes a DICOM zip + JSON (age, PSA).
  - `/v1/predict/dicomweb` pulls via WADO-RS and returns **DICOM SEG + SR** via STOW-RS, using highdicom.
  - An input QC gate rejects unmappable or inconsistent studies with reason codes.
- **Grand Challenge-format container (optional, local only):** reads the T2W, ADC and HBV images plus the clinical-information JSON from `/input`, and writes the detection map and case likelihood to `/output`. It is a thin adapter over the same package.

## Repo map

`src/prostatedx/{data,io,preprocess,clinical,models,train,evaluate,explain,export,serve,gc,utils}` · `configs/` (Hydra; `sequence_maps/` per site) · `infra/modal_app.py` · `docker/` · `data_manifests/` · `tests/{unit,integration,regression,conformance}` · `docs/` · `notebooks/` (figures only — never the source of truth).

---

## How to work

- **Work in parallel workstreams; gates guard results and spend, not code** (ADR-0008). At the start of a session, read `docs/STATUS.md`. Code, tests, configs and docs may advance in any workstream whose inputs exist (synthetic fixtures count). Still wait for the upstream gate: any reported number (DATA, LABELS, RESULTS, README, model card), GPU jobs beyond bring-up/hello-world, the `sap-v1` tag, test unlocks, releases. Mark work built ahead of an unpassed gate **provisional** in STATUS.md with its dependency; if the gate fails, rework or drop it and log it in the sunk-cost log. If a gate fails, apply the plan's fallback or stop and propose options; don't silently change scope.
- **Branches:** one per workstream (`ws1-labels`, `ws2-imaging`, …) off `master`, merged through PRs with green CI; each PR updates its STATUS.md row.
- **Plan → test → implement.** For non-trivial changes, state a short plan first. Write tests alongside code. Geometry and sequence handling get property-based tests (hypothesis) and synthetic fixtures (`prostatedx.io.synthetic`: multi-b DWI, missing HBV, vendor ADC units, mismatched fields of view).
- **Small, verifiable steps.**
  - Prove the training loop on the Mac (tiny crops, 2 batches, `trainer.fast_dev_run`) before any GPU job.
  - Prove preprocessing on 3 studies, then on 30, then on all.
  - Run one fold before full CV.
- **Publish official run summaries to git** (`results/README.md`). When a run you produced or asked B to run is official (not scratch, `git_dirty: false`) and its numbers will be cited, end your reply with: "Run ready to publish: `make publish-results RUN_DIR=runs/<experiment>/<run_id>`", then add the `docs/RESULTS.md` entry citing the `results/...` path and commit both as `exp: publish <experiment> <run_id>`. Only aggregates are committed (allowlist enforced by the publisher and `check_no_data.py`); per-case outputs, checkpoints and images stay in `$PROSTATEDX_DATA/runs`. Fold-4 and Prostate158 results are published exactly once, after `sap-v1`, with `locked_cohorts` (`picai_fold4`, `prostate158`) declared in the run's provenance.
- **Every run is reproducible.** Hydra config + seed + git SHA + data manifest hash + `picai_labels` commit are logged to MLflow automatically (`utils.provenance`). Refuse to launch from a dirty tree unless `+experiment=scratch`. Use ≥ 3 seeds for any method you'll compare formally (the `picai_eval` permutation test compares across trained instances).
- **Decisions → ADRs** in `docs/adr/NNNN-title.md`: context, decision, alternatives, consequences.
- **Model iterations → `docs/MODEL_ITERATIONS.md`:** one row per change to the model or recipe, added with its reason and keep-or-drop rule before the runs, result filled in after. An index to the ADRs, RESULTS, gate log and ledger.
- **Docs move with code.** Update DATA, LABELS, PREPROCESSING, SEQUENCE_MAPPING, MODEL_CARD, DEPLOYMENT, etc. in the same commit as behavior changes.
- **Commits:** Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `chore:`, `exp:`). Never commit secrets (Modal, HF, Grand Challenge, and MLflow tokens come from env or `.env`, which is gitignored).
- **When unsure about a clinical or statistical choice,** explain the trade-off briefly and ask me rather than picking silently.

## Code conventions

- Python 3.12, `uv` (always update `uv.lock`), ruff (format + lint), mypy strict on `src/`.
- Type hints and docstrings on public functions. Geometry docstrings state units and axis order (SimpleITK x, y, z vs numpy z, y, x) and the physical spacing.
- Pure functions for transforms; no hidden global state; randomness via `utils.seeding`.
- pytest markers: `unit` (default, < 1 s), `integration`, `conformance`, `slow`, `gpu` (skipped on the Mac), `regression`.
- Logging via `utils.logging` (structured JSON, PHI-safe). No `print` in library code.
- Service code: Pydantic v2 schemas with units and valid ranges (PSA in ng/mL; reject other units unless converted explicitly); explicit error codes; no stack traces in HTTP responses.

## Domain notes and gotchas (append as you learn)

- **Marksheet:** 1,500 studies / 1,476 patients; 425 positive. Missing: PSA 40, PSAD 451, volume 27. Reported PSAD ≠ PSA/volume exactly (r ≈ 0.66), because of reporting approximations; never "fix" one from the other silently.
- **Reference standard:** positives are ISUP ≥ 2 on histology. Negatives are histology ISUP ≤ 1 **or** MRI-only PI-RADS ≤ 2 with no biopsy (no follow-up). A patient can have a negative earlier study and a positive later one; labels are per study.
- **Lesion labels:** the original human annotations carry values 2–5 (= ISUP); the Pooch25 annotations and AI annotations carry binary 1. Binarize to ISUP ≥ 2 consistently and test it.
- **Prefer `human_expert/resampled`** (on the T2W grid) for training targets. Add Pooch25 for the 205 cases that previously had only AI annotations, and record which source each case uses.
- **Gland masks (Bosma22b) are AI-derived and can fail** (e.g., case `11050_1001070`). QC them; never trust them blindly. `make qc-auto` (v2.0.0, full run 20 Dec 2026) does **not** flag `11050_1001070`: tier 1 finds broken or implausibly sized masks, not a well-formed mask of the wrong shape. v2.1.0 adds per-slice piece and hole flags (`SLICE_FRAGMENTS`, `SLICE_HOLES`; amendment 3); the full 2.1.0 run (23 Dec 2026) flags it with both, rule fixed beforehand (155 of 1,203 flagged). One known case is not a sensitivity estimate. QC review has three tiers (ADR-0013): `make qc-auto` flags, a non-expert visual review, an expert review. B is not a radiologist: the expert tier is recorded as not performed, and nothing may claim the masks are radiologist-verified.
- **Spacing:** T2W spacing varies (3.0×0.5×0.5 is most common, then 3.6×0.3×0.3 and 3.0×0.342×0.342). The baseline's naive center crop misses off-center glands; we crop on the gland.
- **ADC units and HBV availability differ by vendor/site.** Normalize units explicitly. Compute HBV from multi-b DWI only by the documented convention.
- **ProstateX ⊂ PI-CAI** (328 cases). Use ProstateX DICOM only for conformance tests and demos, never as extra training data or as an "external test."
- **Prostate158:** Charité Berlin, Siemens 3T, 158 studies, **no PSA**, so it is evaluated through the image-only path. Per the data article (PMC9679750): 102 histologically verified PCa patients + 56 controls; grade groups reported only in aggregate (GGG1 11, GGG2 37, GGG3 24, GGG4 21, GGG5 9), **no per-case ISUP**; tumor masks only for PI-RADS ≥ 4 lesions; DWI is b = 1000 only (PI-CAI HBV is usually higher); data sharing prohibited. So an exact ISUP ≥ 2 case label is not derivable. **ADR-0007 (accepted):** primary external analyses are gland segmentation (vs reader-1 zonal masks) and detection of annotated PI-RADS ≥ 4 lesions; a case-level metric (any-grade PCa with PI-RADS ≥ 4 lesion vs control) only if the audit finds exactly 102 non-empty tumor masks; never call any of it csPCa validation. The only pre-unlock reader is `prostatedx.data.external.audit_prostate158` (IDs + aggregate counts); everything else uses `load_case`, which requires the unlock. Don't compare its lesion AP naively with PI-CAI's.
- `picai_eval` expects detection maps with non-overlapping connected components and **one confidence per component**. Use its lesion-extraction utility to convert softmax maps.
- **picai_eval 1.4.13 (verified from installed source):** `import picai_eval` and `import report_guided_annotation` print banners (import via `evaluate.detection._quiet_import`). `Metrics.bootstrap_score_ci` resamples studies, not patients; use `evaluate.detection.bootstrap_detection`. `calculate_counts` overwrites its lowest-threshold point, so `lesion_TPR_at_FPR` under-reports when no lesion is missed; `lesion_sensitivity_at_fp` doesn't. The permutation test is one-sided, on per-run scores. picai_baseline's nnU-Net eval extracts lesions with `threshold="dynamic"`.
- **picai_prep 2.1.13 (verified from installed source):** `dcm2mha` only maps and converts series (it reads a folder holding one series, sorted by GDCM); it has **no HBV computation** and no multi-b DWI splitting, so both are ours (ADR-0009). `resample_img` takes spacing in (z, y, x) and defaults to B-spline for scans; we always pass the interpolator. `crop_or_pad` crops with `floor((n - w) / 2)`. Its `_collect_metadata_pydicom` fallback keys metadata by tag, not name; we use the SimpleITK header read, which keys by name. `import picai_prep` prints one line to stdout.
- **ProstateX in IDC v26** (idc-index 0.14.0): 346 patients, 349 studies; MR series license CC BY 3.0 (TCIA DOI 10.7937/K9TCIA.2017.MURS5CL). Fetching only the mapped series is ~190 MB for 20 patients, ~3.5 GB for all (the whole collection is ~16.5 GB, mostly DCE). Some `CALC_BVAL` series are b = 1000 (e.g. ProstateX-0000), most b = 1400. picai_labels publishes a ProstateX→PI-CAI map (`additional_resources/ProstateX-mapping.json`, keys `ProstateX-NNNN_MM-DD-YYYY`; 328 studies = 267 dev + 61 fold 4); conformance still matches by T2W grid and may only consider dev-fold (0–3) MHA studies. PI-CAI's choice among repeated `t2_tse_tra` series is undocumented and no header rule reproduces it (our reader agrees in 32 of 54, clean run 20 Dec 2026; ADR-0012). The ProstateX map is `verified: true` since that run passed.
- `sitk.GetArrayViewFromImage(<temporary image>)` dangles once the temporary is freed (it read garbage in the DWI-FOV mask); use `GetArrayFromImage` unless the image is bound to a name.
- **Python 3.12 `ProcessPoolExecutor(max_tasks_per_child=N)` hangs forever** after workers × N tasks (no replacement workers once all retire; CPython gh-115634, fixed in 3.13 only). Recycle by starting a fresh pool instead (`preprocess.run._run_pool`).
- **Sub-micron grid differences can move the crop by one voxel.** DICOM and MHA of the same acquisition differ by ~1e-7 mm in origin/direction; nearest-neighbour mask resampling has exact ties when the spacing ratio is rational (0.6→0.5, 3.6→3.0 mm), and a centroid exactly on x.5 ties in the crop rounding. `io.conformance` reports this as *explained* (crop shift ≤ 1 voxel and tensors equal on the MHA grid), never as conforming.
- Two-pass gland cropping is iterated (≤ 3 gland predictions) because a first centre crop that cuts the gland off biases the centroid toward the crop.
- **Training stack (verified 17 Dec 2026):** torch 2.15.0 (2.16 drops `torch.jit.interface`, which MONAI 1.6.2 imports; pinned `<2.16`), MONAI 1.6.2, Lightning 2.6.6, Hydra 1.3.8, MLflow 3.18. PyPI torch wheels include CUDA libraries, so one image serves CPU dev and Modal GPU (download.pytorch.org is not reachable from the cloud sessions). MLflow 3 refuses the file store without an opt-in: use SQLite; never put the SQLite DB on a Modal Volume while running. MLflow telemetry is disabled in `prostatedx/__init__.py`.
- **Modal (verified from modal 1.7.1 source and docs, 30 Dec 2026):** `Image.from_dockerfile` has no `target` and builds the last stage, so `dev` stays last in `docker/Dockerfile`. GPU functions are always preemptible and restart on the same input. Default CPU is 0.125 core: reserve cores for data loading. CPU and memory are billed on top of the GPU. `--detach` alone does not protect a run: a `.remote()` call is cancelled within two minutes after its client dies (six runs lost, 31 Dec 2026), so launch with `.spawn()`. Reading many small files from a Volume is slow per file (first `gpu_timing` run: 2.79 s between steps for a 0.47 s step), so GPU experiments set `data.local_copy`.
- Lightning 2.6 `ModelCheckpoint(save_last=True, save_top_k=0)` writes only at the end of training, never during it.
- DynUNet bottleneck needs > 1 voxel under instance norm in training: test inputs must be at least 2× the stride product (default plan: 8 × 64 × 64).
- **Serving (verified 17 Dec 2026):** torch 2.15 `torch.onnx.export` defaults to the dynamo exporter (needs `onnx` + `onnxscript`); gland volume parity needs a relative tolerance (float32 sum over ~10^6 voxels). highdicom 0.29.1 `ReferencedSegment.from_segmentation` fails on a one-segment SEG (no per-frame SegmentIdentificationSequence), so the SR references segments by hand. `extract_lesion_candidates(threshold="dynamic")` takes minutes on an untrained noise map; untrained bundles use `dynamic-fast`. Starlette 1.10's TestClient wants `httpx2`. highdicom SEG/SR share DataElement objects with the source datasets: replace elements, never assign `.value`/`setattr`, or the sources change too. Our JSON logger doesn't propagate and binds stderr early, so tests capture logs with an added handler (`json_logs` fixture), not capfd.
- Grand Challenge input folder names follow the PI-CAI interface (e.g., `/input/images/transverse-t2-prostate-mri`, `/input/clinical-information-prostate-mri.json`). Copy the exact names and keys from the official baseline container code, not from memory.

## Definition of done (for any feature)

Code + tests green (`make lint test`) · docs updated · provenance logged (if it produces results) · no data/secrets committed · `docs/STATUS.md` row updated (mark provisional work and its gate).

---

## Status tracker

**`docs/STATUS.md` is the single tracker** (per-workstream % done, state, gate dependency, gate log, sunk-cost log). Workstreams WS0–WS7 = former Phases 0–7 (ADR-0008); their content and gates are in PROJECT_PLAN §6.

Current notes / blockers:
- WS0 (17 Dec 2026): scaffold, dev Dockerfile, CI, pre-commit data guard, `data-fetch`, `data-facts`, LICENSES, ADR-0001..0005, leakage guard + test lock (with unit tests) are in. Plan §1 re-verified against picai_labels @ ce4a4723 and picai_baseline folds (counts and patient-disjointness match).
- 17 Dec 2026: **GATE 0 passed** (data pinned + verified on the Mac, DATA.md regenerated, Prostate158 102-mask check passed; evidence in `docs/STATUS.md` gate log). WS0 left (not gating): confirm `make modal-hello`.
- 17 Dec 2026: **GATE 1 passed** (clinical-only CV, `docs/RESULTS.md` R1). PSAD is missing for ~99% of PCNN dev studies: report-PSAD comparators are center-dependent.
- 17 Dec 2026: dropped all PI-CAI leaderboard submissions and the access request (ADR-0006). Evidence = locked fold 4 + Prostate158.
- Prostate158 WS0 code in (fetch target, lock, audit, ADR-0007 proposed). ADR-0007 accepted (what Prostate158 validates). Open: run `make data-fetch-p158 && make data-facts` after PI-CAI finishes and commit `data_manifests/external/prostate158.json`, `data_manifests/zenodo/*`, `docs/DATA.md`.
- Docker Desktop on macOS needs Full Disk Access to bind-mount `/Volumes/...` (README).
- WS2 (17 Dec 2026, branch `ws2-imaging`, provisional on GATE 0): `prostatedx.io` (MHA + DICOM readers, sequence maps, HBV) and `prostatedx.preprocess` (QC gate, resample, gland/two-pass/center crop, normalization, sidecars, CLI) built and tested on synthetic data only. HBV/ADC conventions in ADR-0009 (accepted). Not yet run on real data.
- WS3 (17 Dec 2026, branch `ws3-model`, provisional on GATE 2): model, losses, Lightning module, datamodule, lesion targets, Platt calibration, Hydra configs, MLflow (SQLite) provenance, Modal `train` (dry run by default) built and tested on synthetic data. ADR-0010 accepted. See docs/TRAINING.md.
- Dev-fold PSAD vs PSA/volume r = 0.606 (n = 842), vs 0.66 on all 1,500 in plan §1 — different subset, not a contradiction.
- WS6 (17 Dec 2026, branch `ws6-serving`, provisional on GATE 5): ONNX export + bundle, FastAPI service, QC-gate 422s, highdicom SEG/SR, DICOMweb, slim `serve` image (no torch), `compose.yaml` with Orthanc 26.12.0, `make serve`/`make demo`, CI container smoke test. Synthetic DICOM + untrained model only; see docs/DEPLOYMENT.md ("To verify on the first real run").
- WS4/WS5 eval toolkit (17 Dec 2026, branch `ws4-eval`, provisional): `prostatedx.evaluate` (clustered bootstrap, DeLong, picai_eval wrappers, operating points, calibration, DCA, subgroups/PI-RADS 3, PSAD-rule comparison, gland Dice/HD95/Bland–Altman, Prostate158 per ADR-0007, figures) on synthetic data only. Choices the SAP must freeze are listed in `docs/EVALUATION.md`.
- WS7 docs (17 Dec 2026, branch `ws7-docs`): INTENDED_USE, PRIVACY_SECURITY, REGULATORY_NOTES (GMLP, PCCP-style plan, 62304/14971, hazard table), MODEL_CARD skeleton, TRIPOD+AI and CLAIM 2024 checklists under `docs/checklists/`; every result cell is PENDING until GATE 5. `tests/unit/test_docs_ws7.py` guards the research-use notice and checklist completeness.
- 30 Dec 2026: **GATE 2 passed** (B's sign-off; evidence and accepted limits in the `docs/STATUS.md` gate log). The non-expert QC review of 40 studies is finished (`docs/QC_REVIEW_RECORD.md`); the expert tier is not performed. GPU spend still needs B's approval (rule 11).
