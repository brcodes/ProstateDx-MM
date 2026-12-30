# Preprocessing

One code path for training (PI-CAI MHA) and serving (DICOM): both readers return a `RawStudy`
(`prostatedx.io.study`), and `prostatedx.preprocess.pipeline.preprocess_study` does the rest
(CLAUDE.md hard rule 8). Status: **provisional** (built and tested on synthetic data only;
not yet run on PI-CAI — GATE 0/GATE 2).

## Steps
1. **Read.** MHA: `<images>/<pid>/<pid>_<sid>_{t2w,adc,hbv}.mha` (`io.mha`). DICOM: site sequence
   map → series → picai_prep `DICOMImageReader` (`io.dicom`, see SEQUENCE_MAPPING.md).
2. **Sequence QC** (reason codes below; cutoffs and their sources in ADR-0011): sequences
   present, 3-D, finite, not constant; slice thickness ≤ 6 mm (thicker than PI-RADS v2.1, i.e.
   T2W > 3 mm or DWI > 4 mm, is a warning only); T2W axial or oblique-axial (|slice normal · z| ≥ 0.5, i.e. tilt ≤ 60°; 37–60° is a warning, ADR-0011 amendment 1); ADC units
   detected and converted to 1e-6 mm²/s (ADR-0009); ADC and HBV cover ≥ 85 % of the region of
   interest (the gland mask if given, else the central half of the T2W field of view), with a
   warning below 99 %.
3. **Resample** ADC and HBV onto the T2W grid (linear; masks nearest), then everything to
   **3.0 × 0.5 × 0.5 mm** (z, y, x) with picai_prep `resample_img` (interpolator passed
   explicitly; picai_prep's default is B-spline).
4. **Crop 20 × 256 × 256** (z, y, x) = 60 × 128 × 128 mm, zero-padded where it leaves the image:
   - `gland` (training): centred on the whole-gland mask centroid (Bosma22b);
   - `two_pass` (inference): centre crop → gland model → re-centre, repeated until the crop
     stops moving (≤ 3 predictions, ADR-0009);
   - `center` (ablation / baseline): identical to picai_prep `crop_or_pad` (unit-tested).
5. **Intensity:** per sequence, clip at the 0.5/99.5 percentiles of the crop, then z-score
   with the clipped mean and std. ADC/HBV voxels inside the T2W field of view but outside the
   DWI field of view are left out of these statistics and set to 0 after z-scoring (neutral),
   not to a raw 0, which would read as restricted diffusion (ADR-0011).
6. **Write:** `<key>_{t2w,adc,hbv,gland}.nii.gz` on the crop grid + `<key>.json` sidecar.

## Sidecar (`<key>.json`)
`study_key`, `source_format`, `config` (all knobs + `version`), `code` (package version, git SHA,
dirty flag), `inputs` (size/spacing/origin/direction per sequence), `reader_meta` (vendor, field
strength, salted series tokens, HBV source/b-values), `adc_units`, `fov_coverage`, `crop`
(strategy, start index, centre in LPS mm, gland fraction outside), `normalization` (percentiles,
mean, std), `dwi_fov_filled_fraction` (share of crop voxels neutrally filled per DWI channel),
`output_geometry`, `sha256` of every output array (dtype+shape+bytes), `qc`. Schema 2 adds
`files` (size + sha256 of each written NIfTI; the resume check), `input_files` (size + sha256
of each input MHA and gland mask) and `run` (run id, code SHA).

## QC reason codes (`prostatedx.preprocess.qc.Reason`)
| Code | Kind | Meaning |
|---|---|---|
| MISSING_T2W / MISSING_ADC / MISSING_HBV | error | sequence absent (and HBV not computable) |
| HBV_NOT_COMPUTABLE | error | no acquired HBV and < 2 DWI b-values ≥ 50 |
| NOT_3D | error | fewer than 2 slices or not 3-D |
| NON_UNIFORM_SLICES / DUPLICATE_SLICES | error | DICOM slice positions uneven / repeated |
| MIXED_STUDIES | error | the selected DICOM series do not share one StudyInstanceUID and PatientID |
| NON_FINITE | error | NaN or Inf voxels |
| CONSTANT_IMAGE | error | no intensity variation (input or crop) |
| SLICE_TOO_THICK | error | z spacing > 6 mm in any sequence |
| PROCESSING_ERROR | error | the study raised during preprocessing (traceback in `errors/<key>.json`); retried on the next run |
| PROCESSING_TIMEOUT | error | the study ran past `--study-timeout` (default 600 s) twice, the second time alone; its worker was killed (`errors/<key>.json`); retried on the next run |
| NOT_AXIAL | error | T2W slice normal > 60° from patient z (closer to coronal/sagittal than axial: wrong series or header) |
| ADC_UNITS_UNKNOWN | error | ADC median fits no known unit |
| FOV_MISMATCH | error | ADC or HBV covers < 85 % of the ROI |
| GLAND_MASK_EMPTY / GLAND_MASK_MISSING | error | training crop has no gland mask |
| HBV_COMPUTED | warning | HBV extrapolated from DWI (ADR-0009) |
| HBV_LOW_B | warning | acquired HBV has b < 1400 s/mm² (kept, flagged; e.g. some ProstateX CALC_BVAL series are b = 1000) |
| ADC_UNITS_CONVERTED | warning | ADC was not in 1e-6 mm²/s |
| GLAND_NOT_FOUND | warning | two-pass model found no gland; centre crop kept |
| CROP_TRUNCATES_GLAND | warning | > 1 % of gland voxels outside the crop |
| SEQUENCE_MAP_UNVERIFIED | warning | DICOM read with an unverified site map |
| SLICE_THICKER_THAN_PIRADS | warning | T2W > 3 mm or ADC/HBV > 4 mm (PI-RADS v2.1), but ≤ 6 mm |
| PARTIAL_DWI_COVERAGE | warning | ADC or HBV covers 85–99 % of the ROI; uncovered voxels filled neutrally |
| REPEATED_T2W | warning | DICOM only: more than one T2W series fits the site map (a repeated acquisition) and the reader's tie-breakers chose one (`docs/SEQUENCE_MAPPING.md`). No header rule reproduces PI-CAI's curated choice between repeats (ADR-0012), so the radiologist should confirm the analysed series (the SR names it) |
| OBLIQUE_T2W | warning | T2W slice normal 37–60° from patient z, tilted about the left-right axis (steep oblique-axial); processed on its own grid. Tilted that far toward left/right instead: `NOT_AXIAL` |

## Running it (Mac, inside the dev image)
```bash
make preprocess ARGS="--limit 3"     # then --limit 30, then all with --workers 4
make preprocess-verify               # check every output against its sidecar (no processing)
```
Defaults: images `$DATA/picai/images`, masks `$DATA/picai_labels/.../whole_gland/AI/Bosma22b`,
output `$DATA/preprocessed/v<version>/`.

Robustness (ADR-0011): a study that raises is recorded (`PROCESSING_ERROR`,
`errors/<key>.json`) and the run goes on; the command exits non-zero if any study raised, and
re-running the same command retries only those. A worker process that dies (e.g. out of memory)
is replaced; the studies that were in flight are re-run one at a time so only the culprit is
charged, and a study whose worker dies twice is recorded as an error. A study still running
after `--study-timeout` seconds (default 600, about 100× a normal study; `0` = no limit) has
its worker killed and is retried alone; a second timeout records it as `PROCESSING_TIMEOUT`,
so a hung read can no longer stall the run. Only a study timed out in its own right is
charged, never a neighbour that shared its pool. If the pool itself stops making progress (a killed
worker still alive 60 s later, no study finishing for the timeout + 60 s, or workers that
won't exit at shutdown; typically uninterruptible I/O on a stalled drive), the run kills every
worker, records the timed-out study as `PROCESSING_TIMEOUT`, lists it and any interrupted
studies under `stopped` in `runs/<run_id>.json` and exits with code 3; check the drive, then re-run to resume. While a pool works, a `preprocess heartbeat` line
is logged every 60 s (studies finished in this pool, in flight, oldest in-flight age). Every
run uses isolated worker processes, `--workers 1` included; `--in-process` (debugging only)
runs studies in the main process with no timeout, heartbeat or crash isolation. Outputs are written to temp names and renamed,
sidecar last, so an interrupted run (Ctrl-C, sleep, power loss) never leaves a half-written
study that looks finished. A re-run skips a study only if its sidecar has the current config and
version, every output file matches its recorded size and sha256, and the input files still
match the recorded names and sizes (`--fast-resume`: sizes
only; `--overwrite`: redo everything). Files: `qc_table.csv` (whole folder, rebuilt at the end),
`qc_progress.csv` (one line per finished study, appended as it goes), `runs/<run_id>.json`
(config, code SHA, counts, duration per run). Workers use `spawn` and are recycled every 50
studies by starting a fresh pool (`max_tasks_per_child` hangs on Python 3.12 after
workers × 50 studies, CPython gh-115634). One run per output folder at a time, enforced by a lock on `<out>/.lock` (a second run exits with code 4).
This is the label-blind generic QC run (hard rule 2 exception): every study, fold 4 included,
goes through the same pipeline; no csPCa labels or lesion annotations are read. Training code
must still drop fold 4 (`utils.test_lock.drop_locked`).

## Automated QC flags (`make qc-auto`, tier 1 of ADR-0013)
QC review has three tiers (ADR-0013): automated flags, a visual review a non-radiologist can
do, and an expert review. This is the first. `prostatedx.preprocess.autoqc` measures every
QC-passed **development-fold** study and raises *flags*: reasons for a person to look. It
excludes nothing and changes no output; exclusions stay with ADR-0011.

| Group | Flags | What is measured |
|---|---|---|
| Mask form | `MASK_EMPTY`, `MASK_FRAGMENTS`, `MASK_HOLES`, `MASK_SLICE_GAP`, `MASK_TOUCHES_VOLUME_EDGE` | pieces, enclosed holes, missing slices, contact with the scan volume's faces |
| Mask form, slice by slice (since 2.1.0) | `SLICE_FRAGMENTS`, `SLICE_HOLES` | in any slice with at least 100 outlined voxels: the largest piece holds < 98 % of that slice's outline, or enclosed holes are > 0.5 % of the filled slice outline (the same two limits as the 3-D checks). An outline can be split within a slice and still be one body in 3-D |
| Mask size | `VOLUME_IMPLAUSIBLE`, `VOLUME_VS_REPORT` | volume against 10–250 mL and against the radiology report's volume (ratio 0.5–2.0) |
| ADC units | `GLAND_ADC_IMPLAUSIBLE` | the gland's median ADC against 500–2500 × 10⁻⁶ mm²/s |
| Fill | `FILL_IN_GLAND` | share of the outline outside the ADC or HBV field of view (neutral-filled, ADR-0011) |
| Run | `NOT_MEASURED` | the study could not be measured; the run exits with code 1 |

These are simple integrity and size sanity checks of the kind segmentation pipelines apply
(ADR-0013, amendment 1); the exact rules are this project's choices and are not validated. Thresholds are in ADR-0013 and `autoqc.Thresholds`; they were fixed
before the first real run and are not tuned on the data.

**Measured, not flagged.** The tool also measures the in-plane shift that best matches the
stored ADC to the stored T2W around the gland (mutual information, translation only), the
share of outlined voxels with a free-fluid ADC (≥ 2500), and the slice-to-slice change of the
outline (area jump, number of peaks, sideways step). These were flags in version 1 and were
withdrawn: they are this project's own, unvalidated ideas. They stay in `qc_auto.csv`, and
`summary.json` (`described`) holds each number's 5th percentile, median and 95th percentile
when at least 20 studies were measured. Misalignment between T2W and diffusion images is a known property of PI-CAI; the
shift distribution describes it and excludes nothing.

The mask and the ADC are re-derived on the full resampled T2W grid with the pipeline's own
functions, so a gland cut by the crop is measured whole; the shift uses the stored crop.

```bash
# in the host terminal, in the repo: 3 studies, then 30, then all (about 1,200; resumable)
make qc-auto ARGS="--limit 3"
make qc-auto ARGS="--limit 30"
make qc-auto ARGS="--workers 4"
```

Outputs under `$DATA/qc_auto/v<version>/` (never committed): `index.html` (flag counts, histograms, the flagged
studies), `qc_auto.csv` (one row per study: every number and its flags), `summary.json`
(aggregate counts, thresholds and code version, no study key; the docs cite its numbers with its sha256) and
`studies/<key>.json` (resume cache, reused only for the same tool version, preprocessing
version, thresholds and sidecar; the report volume is joined on every run, not cached).
If a study raises, it becomes a `NOT_MEASURED` row and the run goes on; it is tried again on
the next run. `ARGS="--keys <key>..."` measures named studies;
`--no-report-volume` skips the report comparison.

**What it cannot show.** No automated check establishes that the outline is on the prostate, or
that it is right at the apex and base. A flag is not an error either: cysts, a catheter or a
very large gland can raise one on a correct mask. The expert review (tier 3) has not been
performed; see ADR-0013.

**First full run** (version 2.0.0, 20 Dec 2026, code `149aabd`,
`$DATA/qc_auto/v1.2.0/summary.json`, since the 2.1.0 run under `previous/autoqc-v2.0.0/`): 1,203 studies measured, 0 not measured, 122 flagged
(`MASK_TOUCHES_VOLUME_EDGE` 101, all in the slice direction; `FILL_IN_GLAND` 28;
`GLAND_ADC_IMPLAUSIBLE` 13; `VOLUME_VS_REPORT` 5; `VOLUME_IMPLAUSIBLE` 1). The known bad mask
`11050_1001070` is **not** flagged: it is one piece of normal volume, only flat and wide.
Tier 1 finds broken or implausibly sized masks, not a well-formed mask of the wrong shape or
in the wrong place. Recorded as a limitation; no threshold was tuned on that case (ADR-0013).

**Full run of version 2.1.0** (23 Dec 2026, `$DATA/qc_auto/v1.2.0/qc_auto.csv`): 1,203 measured,
0 not measured, 155 flagged (the version 2.0.0 flags unchanged on every study, plus
`SLICE_FRAGMENTS` 31 and `SLICE_HOLES` 6). `11050_1001070` is flagged by both per-slice flags;
the rule was fixed before the run and not adjusted. A well-formed mask in the wrong place is
still not found.

**Guards.** Development folds only (fold-4 keys refused outright, Prostate158 never read).
Label-blind: images, the whole-gland mask, the sidecar and, for `VOLUME_VS_REPORT` only, the
marksheet's `prostate_volume` through `data.marksheet.report_volumes` (three columns, QC use
approved in ADR-0013; it reaches no model input). The output folder may not be inside the
repository.

## Non-expert visual review (`make qc-spotcheck-nonexpert`, tier 2 of ADR-0013)
For a reviewer who is not a radiologist. Run it after `make qc-auto`.
`prostatedx.preprocess.spotcheck_nonexpert` draws a review of 40 studies (`--max-studies`): requested keys, then the
QC-passed studies tier 1 flagged, rarest flag first (then most flags), for up to 33 places, and
studies without a flag from the expert tool's seeded sample (same rule and seed) for the rest
(below; how many flagged studies were left out is in the manifest, the report and the
review summary). It writes under
`$DATA/qc_review_nonexpert/v<version>/<run_id>/`: `index.html` (self-contained: instructions,
every question with a drawn yes/no example, the situations met on real data, every figure),
`studies/<key>.png`, `review.csv`, `manifest.json`. The tier 1 table must come from the same
preprocessing version (read from its `summary.json`), and the per-slice fluid share is shown
only from a cache entry made from the same sidecar, tool version and thresholds.

Each figure: the full T2W in three planes with the outline and the cyan crop box; then detail
rows (6 by default, `--slices`; always including the first and the last outlined slice, head
end at the top when the geometry says which end that is) with T2W, ADC and HBV with the
yellow whole-gland outline (magenta = no diffusion data, neutrally filled) and a T2W/ADC
checkerboard without outline; on the right the outlined area of every crop slice (bars) and
the tier 1 fluid share per slice (blue dots, from the `make qc-auto` cache, shown only when the
cache was made from the same sidecar). The header lists the study's tier 1 flags in plain words
and states that organ identity is not judged.

`review.csv` has seven questions, answered `yes`, `no` or `unsure` (yes = fine):

| Column | Question |
|---|---|
| `q1_images_complete` | Do T2W, ADC and HBV each show a picture on every row? (All-magenta ADC/HBV rows running unbroken from the figure's first or last row, in a `PARTIAL_DWI_COVERAGE` study, are not a no; Q7 covers them.) |
| `q2_outline_one_shape` | Is the yellow outline one closed shape per row, without islands or holes? |
| `q3_outline_in_box` | Top row: are the yellow lines inside the cyan box in all three views? |
| `q4_outline_changes_gradually` | In the bar chart (one bar per crop slice), do the bars change gradually, without a sudden jump, drop or gap? Size only: the rows skip slices, so they are not compared, and a sideways move of the outline is not covered (tier 1 measures it as `max_centroid_step_mm`, without a flag). |
| `q5_sequences_overlay` | In the checkerboard, do edges run on across the tile borders? |
| `q6_outline_free_of_fluid` | On ADC, is the inside of the outline free of a large, uniformly white area? |
| `q7_fill_outside_outline` | Does the magenta area stay outside the outline (yes if nothing is magenta)? An all-magenta ADC/HBV row is a no. |

None asks where an organ is (unit-tested). `unsure` is a proper answer and marks the study as
needing an expert. The check sorts every `no`: one the study's own warning
predicts (`q3_outline_in_box` with `CROP_TRUNCATES_GLAND`, `q7_fill_outside_outline` with
`PARTIAL_DWI_COVERAGE` or `FILL_IN_GLAND`) goes to `confirms_warning`; one about the outline's
shape (`q2_outline_one_shape`, `q4_outline_changes_gradually`, `q6_outline_free_of_fluid`) goes to
`needs_expert`, since only an expert can say whether that shape is wrong; any other goes to
`pipeline_findings`.

```bash
# from the repo on the host (each make target starts its own container)
make qc-spotcheck-nonexpert                                 # the review of 40 studies
make qc-spotcheck-nonexpert ARGS="--keys <key>"            # one-off: also draw a named study
make qc-review-check REVIEW=~/Downloads/review.csv         # check the finished sheet, wherever it is saved
make qc-spotcheck-nonexpert ARGS="--merge-answers <old>/review.csv --into <new>/review.csv"  # carry answers over
```

Each row of `review.csv` names the picture it was answered from: `image_sha256` and, right of it,
`figure_run_id`, the folder name of the report that holds that picture. `--merge-answers` carries
both along with the answers, so one sheet can hold answers given on several reports. It lists rows
that are only partly answered and whose new picture differs: finish those from the earlier picture.
`review_completed` is the day the row was finished (the last day, if it took several).

`make qc-review-check` finds the report with exactly the sheet's studies (of several, the newest one
that a row names), checks that the
sheet is complete and that every row's picture is unchanged in the report the row names, and prints
the totals and the reports used (`figure_runs` in the summary). A complete review
exits normally even with findings; only an incomplete or altered one fails. For a `q3_outline_in_box`
`no` without a crop warning it prints the share of the outline outside the crop: the warning needs
more than 1 %, the question asks for any crossing. The sheet is kept as `final_review.csv` in that
report's folder, with `review_summary.json`; an earlier, different final sheet is kept under its
hash. The sheet needs today's columns; a report it
names may have been drawn before they were numbered (recorded as `question_names_differ` under `figure_runs`).

**How the first review was done.** It ran over several days (from 21 Dec 2026) while the checks
themselves were being engineered, so its answers come from more than one report; `figure_run_id`
says which. Only minor differences are expected between the earlier figures and the final ones
(a column title and header text). Some question wording also changed on the way, and Q7 was
derived from the Q1 pass, not answered separately: see ADR-0013, "The review ran while the checks
were being engineered".

**The review sample** (ADR-0013 amendment 3; B's first review was drawn under amendment 2,
with up to 60 candidates). A review has 40 places (`--max-studies`). Up to 33 go to requested
keys and then to flagged studies from the whole table, rarest flag first. The rest (7,
`--extra`, or more when fewer studies are flagged) go to studies without a flag from the seeded
sample: one at random from each sample group, then the rest at random (seed 20261221, ranked
by sha256, so it is the same on every machine). When more than 33 studies are flagged, some
flagged studies are not in the review; the report says how many, and they stay in
`qc_auto.csv`. The files are the usual ones, with fewer rows.
`manifest.json` lists the candidates under `review_sample`, and `--all-candidates` draws them
all. `--merge-answers` copies answers from an earlier report's `review.csv` into a new one. It
copies only for studies in both and only into rows with no answer yet (a reviewer and date alone
don't count), keeps added columns, and records what it did in `merged_answers.json`, including any
new study the earlier report did not draw (none, when the inputs are the same).
After the merge it prints how many studies still have a question without an answer, and which. `--old-report <folder>` names the earlier report when its CSV was saved elsewhere. Both sheets need
today's columns; the merge refuses a sheet without them.

**Notes.** One `notes` column serves all seven questions. Notes are
optional; one on a `no` or `unsure` tells a later expert which slice to look at. The summary lists
the `no` rows without one (`answered_no_without_note`). Start each part with its question number:
`Q4: bar much shorter at slice 12; Q6: bright blob top left`. The check warns when a note on a row with
two or more `no` names none of them.

`11050_1001070` is the mask the dataset maintainers call completely off. It is added by key,
whether or not tier 1 flags it: a known failure in the sample shows whether the
non-expert questions catch it at all. It is listed in the report as `requested`, so the
reviewer knows it was added on purpose; record what the questions show, as for any other
study.

The check writes `review_summary.json` and exits 0 when the review is complete without a
pipeline finding, 1 when findings are recorded (a pipeline finding, a failed automated grid
check or a study that could not be drawn), 2 when incomplete. **This review does not establish
that the outline is on the prostate or that the whole gland is in the crop**; the summary says
so and records the expert review as not performed. Guards as below: development folds only,
label-blind (it reads the images, the mask, the sidecar and the tier 1 flags and per-slice
cache, never the marksheet itself; the one tier 1 flag derived from it, `VOLUME_VS_REPORT`, is
shown like the others), output outside the repository. `ARGS="--no-qc-auto"` runs without
the tier 1 table (seeded sample only). Either command's `--check-review` accepts either tier's
`review.csv` and tells them apart by the manifest.

## Expert visual spot-check (`make qc-spotcheck-expert`, tier 3 of ADR-0013)
Two of this report's four questions (is the mask on the gland, is the gland inside the crop)
need a radiologist. It has not been performed by one and is recorded as not performed; the
report and its review summary (`reviewer_must_be: radiologist`) say so. The gland masks are
therefore not radiologist-verified (`MODEL_CARD.md` §9, `REGULATORY_NOTES.md` H3).
`make qc-spotcheck` is the old name and still works for one release.

The QC table says which studies were flagged; this tool shows what they look like, so a person
can confirm the pipeline did what the numbers claim. `prostatedx.preprocess.spotcheck` draws a
documented sample of **development-fold** studies and writes, under
`$DATA/qc_review/v<version>/<run_id>/` (derived image data, never committed):

| File | What it is |
|---|---|
| `index.html` | the report: sampling rule, summary table, one figure per study. One self-contained file (static, no scripts, figures embedded), so it opens from the host even where the browser may not read the `studies/` folder; `--no-embed` links the figures instead |
| `studies/<key>.png` | upper row: full resampled T2W (axial, sagittal, coronal) with the gland mask and the crop box; below: 4 crop slices × T2W, ADC, HBV, T2W + HBV overlay |
| `review.csv` | the template the reviewer fills in (the audit trail) |
| `manifest.json` | rule, seed, `qc_table.csv` sha256, code SHA, per-study figure and output hashes, automated checks |
| `review_summary.json` | written by `--check-review`: completeness, counts, hashes of the review and manifest |

**Sample rule** (`SampleRule`; QC-passed development studies only; a study taken by an earlier
group is skipped by later ones):

| Group | Default | Rule |
|---|---|---|
| `requested` | – | `--keys <key>...` (add `--only-keys` to draw nothing else) |
| `truncated` | 12 | `CROP_TRUNCATES_GLAND`, largest `gland_fraction_outside` first |
| `partial_dwi` | 8 | `PARTIAL_DWI_COVERAGE`, lowest ADC/HBV gland coverage first |
| `oblique` | 6 | `OBLIQUE_T2W`, random |
| `other` | 12 | none of the three warnings above, random (thick-slice-only, converted-ADC-unit and low-b studies are in this pool, so every QC-passed study can be drawn) |

Random draws use `numpy.random.default_rng([seed, group number])` over the sorted keys still
available to the group, without replacement (default seed 20261220; `--seed`, `--n-truncated`,
`--n-partial-dwi`, `--n-oblique`, `--n-other`). The worst-first groups do not depend on the
seed. The same QC table, seed, counts and requested keys always give the same sample; all four
are recorded in `manifest.json`.

**What the reviewer checks** (columns of `review.csv`; `pass`, `fail` or `na`):

| Column | Question | Where to look |
|---|---|---|
| `mask_on_gland` | Is the yellow outline on the prostate? | T2W column |
| `gland_in_crop` | Is the gland (dashed = silhouette of the whole mask) inside the cyan crop box? | upper row, all three views |
| `adc_hbv_aligned` | Does the same outline fit the gland on ADC and HBV? | ADC, HBV and overlay columns |
| `fill_neutral` | Does magenta (outside the DWI field of view, set to 0) cover only where there is no DWI signal, and not the gland? `na` if nothing is magenta | ADC and HBV columns |

Then `overall` (`pass`/`fail`), `notes` (optional), `reviewer` and `reviewed_on`
(YYYY-MM-DD). `make qc-spotcheck-expert ARGS="--check-review <path>/review.csv"` validates the filled
file (every study present, every figure unchanged by sha256, valid values) and exits 0 = complete
and all pass, 1 = complete with a failed study (marked by the reviewer, or an automated check
failed, or a selected study could not be drawn), 2 = incomplete. It reads the file as a
spreadsheet saves it (byte-order mark, `;` delimiter, capitals, `N/A`); keep `reviewed_on` as
text so the date stays YYYY-MM-DD.

**Automated checks.** The upper row is re-derived from the raw MHA with the pipeline's own
functions (hard rule 8), which gives five consistency checks per study, shown in the report and
stored in the manifest: `crop_grid` (the crop box on the re-derived grid has the stored image's
geometry), `crop_centre` (a box centred on the re-derived gland centroid starts where the sidecar
says), `gland_mask` (stored crop mask = re-derived mask), `gland_fraction_outside`
(recomputed = sidecar) and `neutral_fill` (every ADC/HBV voxel outside the DWI field of view is
exactly 0; filled share = sidecar). Outputs are also re-verified against their sidecar hashes
before drawing. The command exits 1 if any automated check fails or a selected study could not
be drawn (it is listed under `not_drawn`; the others are still drawn). The checks support the
visual review; they do not replace it. `--crop-only` skips the raw images (no upper row, no
checks). Every report goes to a new, empty folder, and a folder inside the repository is
refused (hard rule 1).

**Guards.** Only keys in the committed development folds are accepted. Fold-4 keys are refused
outright, even after the unlock (post-unlock figures are an SAP matter, not this tool), and so
is anything that is not a PI-CAI development key (Prostate158). Fold-4 rows of `qc_table.csv`
are dropped as the table is read. The tool is label-blind: it opens the images, the whole-gland
mask and the sidecar only; no marksheet, label or lesion annotation (a unit test checks the
module's imports). The figures contain no burned-in identifiers beyond the PI-CAI study key.

## Tests
`tests/unit/test_{geometry,hbv,intensity,dicom_io,preprocess_pipeline,mha_and_cli,golden_hash,spotcheck,spotcheck_nonexpert,autoqc}.py`:
hypothesis geometry properties (crop placement, picai_prep crop parity, centroid, resampling
extent, crop centring), synthetic fixtures for multi-b DWI, missing HBV, vendor ADC units,
mis-ordered slices, mismatched FOV, oblique slices and off-centre glands, a DICOM↔MHA parity
test on synthetic data, and a golden hash (`test_golden_hash.py`; bump `PREPROCESS_VERSION`
when outputs change on purpose).

## Open (WS2)
- Run on all PI-CAI studies with v1.2.0; review `qc_table.csv` (GATE 2 needs ≥ 98 % pass).
  v1.1.0 full run (19 Dec 2026, run `20261219T214126112335Z-cb6bea`,
  `$DATA/preprocessed/v1.1.0/qc_progress.csv`): 1481/1500 passed, 18 `NOT_AXIAL` (all
  oblique-axial; fixed in v1.2.0), 1 `FOV_MISMATCH`.
  Done: 3 and 30 studies with v1.0.0 (18 Dec 2026; 28/30 passed, both failures motivated
  ADR-0011).
- Gland-mask QC in three tiers (ADR-0013). Tier 1 `make qc-auto` is built (synthetic data
  only before); the first full run is done (20 Dec 2026: 122 of 1,203 flagged; the acceptance
  case `11050_1001070` is not flagged, a recorded limitation). Tier 2 (`make qc-spotcheck-nonexpert`) is built; B's first review of 40 studies
  is finished (22 Dec 2026, drawn under ADR-0013 amendment 2), and so is the review of the sample
  drawn after the `make qc-auto` 2.1.0 run (40 places, amendment 3; 30 Dec 2026), with 31 studies
  carried over. Totals: `QC_REVIEW_RECORD.md`. Tier 3 (expert review of the `make qc-spotcheck-expert` sample) is not performed: B is not a
  radiologist.
- Real DICOM↔MHA conformance on ProstateX: the test is built (`make test-conformance`,
  SEQUENCE_MAPPING.md); run it on the Mac, then verify `prostatex.yaml`.

Sidecars record the git SHA from `git rev-parse`; images built without `.git` (the serve image) take it from `PROSTATEDX_GIT_SHA`, set at build time.
