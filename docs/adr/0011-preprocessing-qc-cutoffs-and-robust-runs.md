# 0011 — Preprocessing QC cutoffs and robust preprocessing runs

- Status: proposed
- Date: 2026-12-18
- Asked for by: B ("you are my expert: research and set the cutoffs"; "this ought to be robust")

## Context
- The first real run (`make preprocess ARGS="--limit 30 --workers 4"`, Mac mini, 18 Dec 2026)
  finished 27 new studies in about 15 s and passed 28/30. The speed is plausible: one study is
  four small MHA/NIfTI reads, two resamplings and a 20 × 256 × 256 crop (~2 s per study per
  worker). The two failures were:
  `10018_1000018` (fold 4) `SLICE_TOO_THICK` on ADC and HBV (z spacing > 4.0 mm), and
  `10028_1000028` `FOV_MISMATCH` (ADC/HBV cover 93.6 % of the gland mask, limit was 95 %).
- The v1.0.0 cutoffs (DWI ≤ 4 mm, ≥ 95 % coverage) were set from PI-RADS acquisition advice,
  not from what the model needs. Sources checked on 18 Dec 2026:
  - **PI-RADS v2.1 technical specifications** (Turkbey et al., Eur Urol 2019; table reproduced
    in [PMC8978249](https://pmc.ncbi.nlm.nih.gov/articles/PMC8978249/table/T1)): T2W 3 mm, no
    gap; DWI ≤ 4 mm, no gap; T2W FOV "should encompass the entire prostate gland and seminal
    vesicles"; no coverage rule is stated for DWI.
  - **PI-CAI** (Saha et al., Lancet Oncol 2024,
    [PMC11587881](https://pmc.ncbi.nlm.nih.gov/articles/PMC11587881/)): exams were excluded only
    for incomplete reporting or "diagnostically insufficient image quality" (severe metal,
    rectal-gas susceptibility or motion artefacts that impeded reading). Non-compliance with
    PI-RADS acquisition specs was **not** an exclusion criterion, and readers used PI-RADS 1,
    2 and 2.1. So every public PI-CAI study was read clinically as acquired.
  - **picai_prep 2.1.13 / the PI-CAI baselines** (verified from source, see CLAUDE.md): resample
    ADC/HBV to the T2W grid and crop; they exclude nothing for slice thickness or coverage, and
    voxels outside the DWI field of view become 0.
- A raw 0 in ADC is the lowest possible value, i.e. it looks like maximally restricted
  diffusion (the main csPCa sign). Zero-filled ADC outside a partial DWI field of view is
  therefore not neutral: it is a fake lesion signal at the apex/base.
- Hard rule 2: fold-4 exclusions must be a pre-specified, label-blind rule applied identically
  to every study, counted and reported.

## Decision
**Principle:** reject a study only when the pipeline cannot build a trustworthy input; keep
studies that a radiologist would still read, and flag the deviations for stratified reporting.
That matches PI-CAI's own inclusion (diagnostic quality, not protocol compliance).

1. **Slice thickness.** Error `SLICE_TOO_THICK` only above **6.0 mm** in any sequence (twice the
   3.0 mm target grid: beyond that every other target slice is pure interpolation, and no
   prostate protocol in PI-RADS v1–2.1 goes that thick). Above the PI-RADS v2.1 values (T2W
   3.0 mm, DWI 4.0 mm, +0.05 mm tolerance for rounded headers) the study is kept with the
   warning `SLICE_THICKER_THAN_PIRADS`, for subgroup reporting. Many PI-CAI T2W series are
   3.3–3.6 mm, so this warning is expected to be common; it is a stratum, not a defect.
2. **DWI coverage of the gland.** Coverage is measured over the Bosma22b gland mask on the T2W
   grid (over the central half of the T2W FOV when no mask is given, as in serving). Error
   `FOV_MISMATCH` below **0.85**; warning `PARTIAL_DWI_COVERAGE` from 0.85 to 0.99. 0.85 allows
   roughly one to two missing DWI end slices (apex or base caps hold little gland volume) but
   rejects studies where a large part of the gland has no diffusion data.
3. **Neutral fill.** ADC and HBV voxels inside the T2W field of view but outside the DWI field of
   view are excluded from the percentile/z-score statistics and set to **0 after z-scoring**
   (the crop mean), instead of a raw 0. Studies with full coverage are bit-identical to v1.0.0
   (golden hash unchanged). The filled fraction per channel is recorded in the sidecar and QC
   table (`dwi_fov_filled_fraction`). `PREPROCESS_VERSION` → **1.1.0**.
4. **Fold 4 and Prostate158 (for the SAP).** The QC rule above is frozen before the full run and
   applied blindly to every study. Studies failing QC are **non-evaluable**: they are counted
   and listed by reason code and fold, never silently dropped. The SAP should state (a) the
   primary analysis on QC-passed studies, and (b) an intention-to-diagnose sensitivity analysis
   in the STARD 2015 sense (non-evaluable = test positive, i.e. sent to biopsy), so excluding a
   study can never make the model look better. No fold-4 labels are read to set or check these
   cutoffs.
5. **Robust runs** (what production imaging pipelines do):
   - *Failure isolation:* one study raising becomes a `PROCESSING_ERROR` row plus
     `errors/<key>.json` (traceback); the run continues and exits non-zero at the end. If a
     worker process dies (e.g. out of memory), the pool is rebuilt; the studies that were in
     flight (`.inflight/<key>` markers) are re-run one at a time so only the culprit is charged,
     and a study whose worker dies twice is recorded as an error, so one bad study cannot stall
     the night or take healthy neighbours down with it.
   - *Hang watchdog:* every study has a time limit (`--study-timeout`, default 600 s, about
     100× a normal study). The worker of a study past it is killed, which is handled like any
     worker death; a study that times out again when re-run alone is recorded as
     `PROCESSING_TIMEOUT` (distinct from `PROCESSING_ERROR`, never dropped, retried on the next
     run); only a study identified alone or by its own timeout is charged. If the pool stops
     making progress (a killed worker survives 60 s, no study finishes for the timeout + 60 s,
     or workers won't exit at shutdown; typically uninterruptible I/O), the run kills every
     worker and stops loudly (exit code 3, `stopped` in the run summary) rather than wait
     forever. The watchdog only signals this pool's own worker processes, and a lock on
     `<out>/.lock` refuses a second run on the same folder (exit code 4). A
     `preprocess heartbeat` log line every 60 s shows the run is alive. All runs use
     isolated workers, `--workers 1` included; `--in-process` is for debugging only.
   - *Atomic, idempotent outputs:* NIfTIs are written to temp names and renamed; the sidecar is
     written last (fsync + rename) and is the commit marker. Reprocessing a study removes its
     old sidecar first.
   - *Verified resume:* a study is skipped only if its sidecar parses, has the current schema
     and exactly the current config (incl. version), and every listed output exists with the
     recorded size and sha256, and the input files on disk still match the recorded names and
     sizes (so a study that failed for a missing input is redone once the input appears).
     Anything else is reprocessed. `--fast-resume` checks sizes only;
     `--verify` (`make preprocess-verify`) checks without processing. QC-failed studies are
     final for a given config; changing a cutoff changes the config, so they are re-run.
   - *Incremental record:* `qc_progress.csv` gets one flushed line per finished study;
     `qc_table.csv` is rebuilt atomically at the end from every sidecar in the folder;
     `runs/<run_id>.json` keeps each run's config, code SHA, counts and duration.
   - *Per-study provenance:* the sidecar gains `run` (run id, code SHA), `input_files` (name,
     size, sha256 of each input MHA and gland mask) and `files` (size, sha256 of each output).
   - Workers use the `spawn` start method (SimpleITK is multi-threaded; `fork` can deadlock)
     and are recycled every 50 studies by replacing the whole pool (not with
     `max_tasks_per_child`, which hangs on Python 3.12 once every worker has retired: CPython
     gh-115634; the first full Mac run stalled at study 200 = 4 workers × 50).

## Amendment 1 (19 Dec 2026): oblique-axial T2W
- *Context.* The full v1.1.0 run (run `20261219T214126112335Z-cb6bea`) passed 1481/1500. 18
  failed `NOT_AXIAL` (|slice normal · z| < 0.8, tilt > ~36.9°), 5 of them in fold 4. The rule
  for this amendment was written down before any angle was looked at, and only the 13
  dev-fold studies' T2W geometry (direction cosines from their sidecars) was read; no fold-4
  data and no labels. Their tilts were 36.9–40.7°, each a rotation about the left-right axis
  (direction rows ≈ [1, 0, 0], [0, cos, sin], [0, −sin, cos]): textbook oblique-axial
  prostate planning (slices perpendicular to the gland's long axis), not a sagittal or coronal
  series.
- *Decision.* `NOT_AXIAL` only above 60° (`min_axial_cosine` 0.5: closer to coronal/sagittal
  than axial, so a wrong series or a bad header); 37–60° is kept with an `OBLIQUE_T2W`
  warning (`warn_axial_cosine` 0.8), provided the tilt is mainly about the left-right axis
  (slice normal's L-R component ≤ 0.34 = sin 20°; the dev studies' was ≤ 0.045), as in
  oblique-axial planning; a steep tilt toward left or right stays `NOT_AXIAL`. No resampling to true axial: every step already works in
  the T2W's own grid (ADC/HBV are resampled onto it, the crop follows it), PI-CAI kept these
  studies, and neither the PI-CAI baseline nor nnU-Net reorients; reslicing would interpolate
  across 3 mm slices and blur. `PREPROCESS_VERSION` → **1.2.0** (QC change; outputs for
  studies that already passed are unchanged; golden hash unchanged). The same rule applies
  to every study, fold 4 included, and to the serving QC gate.
- *Consequences.* The 18 studies are expected to pass on the v1.2.0 run, which needs a full
  re-run into `preprocessed/v1.2.0`. Report results by the `OBLIQUE_T2W` stratum, so any drop
  in performance on steep obliques is visible. Lesion targets move to `targets/v1.2.0`
  (`TARGETS_VERSION` 1.2.0) and training reads `preprocessed/v1.2.0`; the serving bundle must
  be re-exported (`make export-dummy`), because it refuses another preprocessing version.

## Alternatives considered
- **Keep the PI-RADS v2.1 values as hard cutoffs** (v1.0.0). Rejected: excludes studies that
  were read clinically and that PI-CAI itself included, and turns protocol variation (a site
  effect we want to measure) into missing data.
- **Coverage of the whole T2W FOV.** Rejected: DWI FOV routinely differs from T2W outside the
  pelvis centre; only the gland matters for the task.
- **Keep the raw-0 fill** (picai_prep behaviour). Rejected for the reason in Context; it costs
  nothing for fully covered studies.
- **An extra "DWI valid" input channel.** Better in principle, but changes the model input and
  ADR-0010; revisit if `PARTIAL_DWI_COVERAGE` turns out common.
- **Write-ahead log or a database of run state.** Overkill for one machine; the sidecar as
  commit marker plus file hashes gives the same guarantees.

## Consequences
- Expected exclusion rate: in the first 30 studies, both v1.0.0 failures should now pass with
  warnings (0/30 excluded), unless `10018_1000018`'s DWI is thicker than 6 mm, which the QC
  detail will show. The real rate comes from the full run's `qc_table.csv`; GATE 2 needs
  ≥ 98 % passing. This is a projection from 30 studies, not a measured rate.
- Partial-coverage studies carry less DWI information at the apex/base; sensitivity there may be
  lower. Report results by `PARTIAL_DWI_COVERAGE` and `SLICE_THICKER_THAN_PIRADS` strata.
- The serving QC gate gets the same cutoffs (one code path, hard rule 8): fewer 422s.
- `v1.0.0` outputs are stale; the default output folder is now `preprocessed/v1.1.0`.
- Lesion targets record the preprocessing version and the sha256 of the preprocessed image they
  were built on (`TARGETS_VERSION` 1.1.0, `targets/v1.1.0`), and training refuses a QC-passed
  study whose target row is missing or was built on a different image, so studies newly passing QC can't train without lesion supervision.
- Two runs on the same folder are refused by a lock on `<out>/.lock` (exit code 4).
