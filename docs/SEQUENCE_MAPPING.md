# Sequence mapping (DICOM → T2W / ADC / HBV)

Serving and the ProstateX conformance test read DICOM. A **site sequence map**
(`configs/sequence_maps/<site>.yaml`) says which series is which. Code:
`prostatedx.io.sequence_map`, `prostatedx.io.dicom`.

## Format
The `mappings` block is picai_prep's `dcm2mha` format (verified against picai_prep 2.1.13):

```yaml
site: prostatex
verified: false                      # set true only after checking the site's real DICOM
values_match_func: lower_strip_regex # picai_prep variants: [lower_][strip_]{equals|contains|regex}
hbv_target_b: 1400
mappings:
  t2w: {seriesdescription: ["^t2_tse_tra"]}
  adc: {seriesdescription: ["^ep2d_diff_tra.*_adc$"]}
  hbv: {seriesdescription: ["^ep2d_diff_tra.*calc_bval$"]}   # acquired/scanner-computed high b
  dwi: {seriesdescription: ["^ep2d_diff_tra_dyndist$"]}      # raw multi-b DWI, for computed HBV
```

- Mapping names: `t2w` and `adc` required; at least one of `hbv` or `dwi`.
- Keys are picai_prep metadata names (lower-case keywords from `picai_prep.utilities.dicom_tags`,
  e.g. `seriesdescription`, `imagetype`, `protocolname`, `diffusionbvalue`) or raw `gggg|eeee`
  tags. A series matches when **every** key matches **one** of its values
  (`picai_prep.dcm2mha.Series.metadata_matches`; a unit test checks we agree with picai_prep).
- Several matching series → picai_prep's tie-breakers: most slices, then smallest pixel area.
  If they still tie (a repeated acquisition on the same grid), the series **acquired last** is
  read (highest SeriesNumber, then latest SeriesTime), because a sequence is repeated when the
  first attempt was inadequate (typically motion). picai_prep's own last tie-breaker is the
  file path, which carries no information about the images. `meta["series_candidates"]`
  records how many series fitted each mapping. This rule was set on 20 Dec 2026 on that
  clinical convention, after the first real conformance run failed on repeated T2W series and
  before knowing which repeat the PI-CAI MHA files were made from; the pass criteria were not
  changed. The full run (20 Dec) showed PI-CAI did not follow it: in 32 of 53 compared
  studies with repeats the last series is the one the MHA was made from (repeats on the same
  grid only; a repeat on another grid leaves the study unmatched, which the report counts as
  `n_unmatched_with_another_repeat_matching`). The rule stays as the
  serving convention; it is not claimed to reproduce PI-CAI's selection. The conformance
  report lists every repeated T2W series against the MHA (`t2w_repeats`: acquisition order,
  seconds after the first, ImageType, match), as a diagnostic that decides nothing.
- **Looking for PI-CAI's rule (B's choice, 20 Dec 2026).** These candidate rules were fixed
  before the diagnostic run that shows which repeat each PI-CAI MHA was made from; the report
  scores each one (`summary.t2w_repeats.pick_rules`, over compared studies and over studies
  left unmatched because the reader's pick sits on another grid than PI-CAI's; a study counts
  for a rule only where exactly one series matches the MHA and the rule's choice is not a
  tie): first acquired; last acquired;
  picai_prep's tie-breakers (most slices, then finest pixels) followed by first acquired, by
  last acquired (the current reader), or by the SeriesNumber as text (what picai_prep's final
  path tie-breaker gives if the series folders started with the SeriesNumber; that layout is
  an assumption). A rule is adopted only if it picks PI-CAI's series in **every** decidable
  study, because anything less is not the rule PI-CAI used; adopting it would also need a
  reason that does not come from these data. If none qualifies, the choice between judging
  conversion on PI-CAI's series and recording the failure goes back to B. The pass criteria
  are not changed by any of this. Neither the ProstateX documentation nor the PI-CAI forum
  threads checked on 20 Dec 2026 say how repeats were chosen.
- **Outcome (ADR-0012, 20 Dec 2026).** No candidate rule fitted (best: our reader, 32 of 53;
  first acquired 25, last acquired 27). The conformance test therefore judges conversion on
  PI-CAI's series, identified as the one repeat whose voxels equal the MHA exactly, and
  reports the reader's scan choice apart (`summary.selection`); it is never a pass condition.
  `10655_1000671`, whose public ADC copy lacks a slice, is reported as an input defect outside
  the pass count while it fails exactly that way.
- **Clean official run (20 Dec 2026, code `a90a9bc`): passed.** 245 of 246 compared studies
  conform exactly, 1 is rejected identically by QC on both paths, none fail. The reader picked
  PI-CAI's repeat in 32 of 54 studies with repeated T2W series (ADR-0012, Result). The
  ProstateX map is now `verified: true`.
- An unverified map is usable but every study read with it gets `SEQUENCE_MAP_UNVERIFIED`.

## b-values
Read per file, first hit wins: `(0018,9087)` DiffusionBValue; Siemens `(0019,100C)`;
GE `(0043,1039)` first value minus 10⁹; Philips `(2001,1003)`. A DWI series holding several
b-values is split into one volume per b-value.

## HBV
Acquired b ≥ 1400 → used as is; otherwise computed from the `dwi` series by a mono-exponential
fit over b ≥ 50 extrapolated to `hbv_target_b` (ADR-0009, accepted).

## Reading
Each selected series (or b-value group) is staged into a private temp folder and read with
picai_prep's `DICOMImageReader` (GDCM sorts slices by position, so file order doesn't matter).
Uneven or duplicate slice positions → `NON_UNIFORM_SLICES` / `DUPLICATE_SLICES`. All DICOM
metadata is stripped from the in-memory images; logs and sidecars carry only salted tokens
(`utils.logging.safe_id`) of series and study UIDs.

## Sites
| Site | File | Verified | Notes |
|---|---|---|---|
| ProstateX (TCIA/IDC) | `prostatex.yaml` | **no** (descriptions checked) | Patterns checked against every MR SeriesDescription in the IDC v26 index: 344/349 studies map all four. Becomes verified when the real conformance test passes. Conformance/demo only. |

## Fetching ProstateX (`make data-fetch-prostatex`)
`prostatedx.data.prostatex` selects ProstateX patients by sorted PatientID (`--limit`, default
20; `--patients`; `--limit 0` = all), keeps only the MR series whose SeriesDescription matches
`prostatex.yaml`, and downloads them from IDC's public bucket with idc-index + s5cmd into
`$PROSTATEDX_DATA/prostatex/dicom/<PatientID>/<StudyUID>/<SeriesUID>/`. Each series is pinned in
`data_manifests/external/prostatex.json` by its IDC `crdc_series_uuid` (an immutable series
version) with a digest of its files; per-file md5s stay in
`$PROSTATEDX_DATA/prostatex/files_md5.json`. A later fetch that differs from a pin stops.
`--dry-run` prints the size without downloading (20 patients ≈ 190 MB; all ≈ 3.5 GB in IDC v26).

**Fold-4 caveat.** picai_labels publishes a ProstateX → PI-CAI map
(`additional_resources/ProstateX-mapping.json` at the pinned commit; 328 studies, 267
development and 61 fold 4; an earlier version of this page said no such map existed). The
conformance test refuses every study the map names as fold 4 from its DICOM headers, before
any voxel is read, and reports it as unmatched (`refused_fold4`). It still matches by T2W grid,
only against development-fold (0–3) MHA studies, and records whether the map agrees
(`id_map_agrees`). Unmatched studies get no pass-check use; the one diagnostic exception is
the pick-rule scoring above, and only when the map confirms the development study.

**Conformance test** (`make test-conformance`, `prostatedx.io.conformance`). For each
ProstateX study: read the DICOM through this map; match it by T2W grid (size, spacing, origin
within 0.05 mm, direction) to a development-fold MHA study (fold-4 keys are refused outright,
even after an unlock; only T2W headers are read to build the index); compare the raw T2W, ADC
and HBV (grids equal to 1e-3 mm in origin and 1e-5 in spacing and direction, tighter than the
matching step so a slightly-off reader is compared and fails; largest voxel difference ≤ 0.1 %
of the image's robust range); then run
both through `preprocess_study` with the same Bosma22b mask and compare QC verdict, crop
position and tensor (≤ 1e-3). The run passes only if no study raised, at most 5 % of the
studies tried had no readable T2W or an ambiguous match, at most 40 % of the readable ones
found no development-fold match (about a quarter is expected from fold 4 and non-PI-CAI
cases; a reader with wrong geometry would also show as "no match"), no compared study failed,
at least 5 studies had their tensors compared (studies QC-rejected identically on both
paths are counted apart and are not evidence), and every compared study used the
gland-centred crop. A crop that moves by one voxel only because the two grids differ in the last
digits is reported separately as *explained* (it must agree once the DICOM images are put on
the MHA grid). Tolerances were fixed on 20 Dec 2026, before the first real run. The per-study
report stays in `$PROSTATEDX_DATA/conformance/prostatex/report.json`; its `summary` block has
no identifiers. When it passes, set `verified: true` in `prostatex.yaml` and cite the run.
