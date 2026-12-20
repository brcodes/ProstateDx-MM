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

## Tests
`tests/unit/test_{geometry,hbv,intensity,dicom_io,preprocess_pipeline,mha_and_cli,golden_hash}.py`:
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
- QC montages per study; gland-mask QC (AI vs human Dice, volume vs reported volume).
- Real DICOM↔MHA conformance on ProstateX: the test is built (`make test-conformance`,
  SEQUENCE_MAPPING.md); run it on the Mac, then verify `prostatex.yaml`.

Sidecars record the git SHA from `git rev-parse`; images built without `.git` (the serve image) take it from `PROSTATEDX_GIT_SHA`, set at build time.
