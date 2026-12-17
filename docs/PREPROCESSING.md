# Preprocessing

One code path for training (PI-CAI MHA) and serving (DICOM): both readers return a `RawStudy`
(`prostatedx.io.study`), and `prostatedx.preprocess.pipeline.preprocess_study` does the rest
(CLAUDE.md hard rule 8). Status: **provisional** (built and tested on synthetic data only;
not yet run on PI-CAI — GATE 0/GATE 2).

## Steps
1. **Read.** MHA: `<images>/<pid>/<pid>_<sid>_{t2w,adc,hbv}.mha` (`io.mha`). DICOM: site sequence
   map → series → picai_prep `DICOMImageReader` (`io.dicom`, see SEQUENCE_MAPPING.md).
2. **Sequence QC** (reason codes below): sequences present, 3-D, finite, not constant; slice
   thickness ≤ 4 mm; T2W axial (|slice normal · z| ≥ 0.8); ADC units detected and converted to
   1e-6 mm²/s (ADR-0009); ADC and HBV cover ≥ 95 % of the region of interest (the gland mask if
   given, else the central half of the T2W field of view).
3. **Resample** ADC and HBV onto the T2W grid (linear; masks nearest), then everything to
   **3.0 × 0.5 × 0.5 mm** (z, y, x) with picai_prep `resample_img` (interpolator passed
   explicitly; picai_prep's default is B-spline).
4. **Crop 20 × 256 × 256** (z, y, x) = 60 × 128 × 128 mm, zero-padded where it leaves the image:
   - `gland` (training): centred on the whole-gland mask centroid (Bosma22b);
   - `two_pass` (inference): centre crop → gland model → re-centre, repeated until the crop
     stops moving (≤ 3 predictions, ADR-0009);
   - `center` (ablation / baseline): identical to picai_prep `crop_or_pad` (unit-tested).
5. **Intensity:** per sequence, clip at the 0.5/99.5 percentiles of the crop, then z-score
   with the clipped mean and std.
6. **Write:** `<key>_{t2w,adc,hbv,gland}.nii.gz` on the crop grid + `<key>.json` sidecar.

## Sidecar (`<key>.json`)
`study_key`, `source_format`, `config` (all knobs + `version`), `code` (package version, git SHA,
dirty flag), `inputs` (size/spacing/origin/direction per sequence), `reader_meta` (vendor, field
strength, salted series tokens, HBV source/b-values), `adc_units`, `fov_coverage`, `crop`
(strategy, start index, centre in LPS mm, gland fraction outside), `normalization` (percentiles,
mean, std), `output_geometry`, `sha256` of every output array (dtype+shape+bytes), `qc`.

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
| SLICE_TOO_THICK | error | z spacing > 4 mm in any sequence |
| NOT_AXIAL | error | T2W slice normal > ~37° from patient z |
| ADC_UNITS_UNKNOWN | error | ADC median fits no known unit |
| FOV_MISMATCH | error | ADC or HBV covers < 95 % of the ROI |
| GLAND_MASK_EMPTY / GLAND_MASK_MISSING | error | training crop has no gland mask |
| HBV_COMPUTED | warning | HBV extrapolated from DWI (ADR-0009) |
| HBV_LOW_B | warning | acquired HBV has b < 1400 s/mm² (kept, flagged; e.g. some ProstateX CALC_BVAL series are b = 1000) |
| ADC_UNITS_CONVERTED | warning | ADC was not in 1e-6 mm²/s |
| GLAND_NOT_FOUND | warning | two-pass model found no gland; centre crop kept |
| CROP_TRUNCATES_GLAND | warning | > 1 % of gland voxels outside the crop |
| SEQUENCE_MAP_UNVERIFIED | warning | DICOM read with an unverified site map |

## Running it (Mac, inside the dev image)
```bash
make preprocess ARGS="--limit 3"     # then --limit 30, then all with --workers 4
```
Defaults: images `$DATA/picai/images`, masks `$DATA/picai_labels/.../whole_gland/AI/Bosma22b`,
output `$DATA/preprocessed/v<version>/` with `qc_table.csv`. Re-runs skip finished studies.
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
- Run on 3 → 30 → all PI-CAI studies; review `qc_table.csv` (GATE 2 needs ≥ 98 % pass).
- QC montages per study; gland-mask QC (AI vs human Dice, volume vs reported volume).
- ProstateX DICOM download, verify `prostatex.yaml`, real DICOM↔MHA conformance
  (`make test-conformance`).

Sidecars record the git SHA from `git rev-parse`; images built without `.git` (the serve image) take it from `PROSTATEDX_GIT_SHA`, set at build time.
