# 0013 — Three-tier QC review: automated flags, non-expert review, expert review

- Status: accepted
- Date: 2026-12-20
- Asked for by: B, who wrote: "i have a phd in bioengineering but i am not a radiologist. I
  think i need a second qc-spotcheck-nonexpert, alongside the current but now to be renamed
  qc-spotcheck-expert, which only gives nonexpert tasks. [...] anything that can be done a
  priori (programmatically with or without researched methods that support it) should be done
  by you. All documented." B approved the design proposal as written ("Proceed with QC plan").
- Does not change: ADR-0011 (which studies are excluded), the GATE 2 wording, any hard rule.

## Context

`make qc-spotcheck` (PR #22) asks a reviewer four questions per study. Two of them need a
radiologist: "is the mask on the gland" and "is the gland inside the crop". The person running
this project is not one. At the base of the gland, for example, a whole-gland outline that
grows from one slice to the next can be a correct outline of a gland that widens there, or an
outline that has leaked into the bladder; telling these apart is a reading skill. Reported
agreement between radiologists is itself lowest there: in a study of seven radiologists
outlining 40 prostates, Dice agreement was 0.95 at mid-gland, 0.90 at the apex and 0.87 at the
base (Montagne et al. 2021, PMC8179870; see also Becker et al. 2019, PMID 31707168).

The whole-gland masks (Bosma22b) are AI-derived. The dataset maintainers write in the
`picai_labels` README (pinned commit `ce4a4723`) that "AI-derived annotations can be
susceptible to errors or faulty segmentations (e.g. whole-gland segmentation for case
`11050_1001070`)". (Until 22 Dec 2026 this paragraph quoted other words, "weird and
systematic issues" and "completely off"; they are not in that README and I could not find
their source again, so they are withdrawn.)
The masks drive the crop centre and supervise the gland head, whose volume feeds PSA density.

A review signed by someone who cannot make the judgment would be worse than no review. The
honest position is: measure everything that can be measured without anatomy, let a non-expert
review only what a non-expert can see, keep the expert review available, and write down that
the expert review has not been done.

## Decision

QC review has three tiers. Each tier is a separate command and a separate record.

| Tier | Command | Who | What it can establish |
|---|---|---|---|
| 1 | `make qc-auto` | code | Version 2 (amendment 1): the mask is one plausible-sized solid; the gland's ADC is in a physiological range; nothing in the gland was filled. (Version 1 also flagged shape, fluid and ADC-to-T2W shift.) |
| 2 | `make qc-spotcheck-nonexpert` | a careful non-radiologist | The images are complete and readable, the sequences visibly overlay each other, the drawn overlays match the numbers |
| 3 | `make qc-spotcheck-expert` (formerly `qc-spotcheck`, kept as an alias for one release) | a radiologist | The outline is on the prostate, and the whole gland is in the crop |

**The split rule.** A question goes to tier 2 only if a correct answer needs no knowledge of
where an organ ends. Everything that needs that knowledge is tier 3. Tier 2 answers are
yes / no / unsure, and "unsure" is a valid recorded answer that sends the study to tier 3.

**Tier 3 is recorded as not performed.** The model card and the hazard table will say that the
gland masks are AI-derived and were not verified by a radiologist (step 4 of the build order).
No tier 1 or tier 2 result may be described as showing the outline is on the prostate.

**Flags, not exclusions.** Tier 1 excludes no study and changes no preprocessed output. A flag
is a reason for a person to look. Which studies are excluded stays with ADR-0011, a
pre-specified, label-blind rule. Turning any tier 1 flag into an exclusion would need a new
decision, made before looking at how it changes results.

**Development folds only.** Tier 1 and tier 2 read PI-CAI development folds 0–3. Fold-4 keys
are refused outright (the allowlist in `spotcheck.require_dev_keys`), Prostate158 is never
read. Whether the same checks run on fold 4 after the unlock is a question for the SAP.

**Label-blind.** Tier 1 reads the images, the whole-gland mask, the preprocessing sidecar and
one marksheet column (below). No csPCa label, lesion annotation, PI-RADS score or centre.

**The report's `prostate_volume`, for QC only.** Hard rule 4 allows the marksheet's
`prostate_volume` only in the report-based ablation and the clinical-only comparator. B
approved one more use: tier 1 compares the mask's volume with it and raises a flag when they
disagree. The value is read by `data.marksheet.report_volumes`, which keeps three columns
(`patient_id`, `study_id`, `prostate_volume`) of the requested rows and refuses fold-4 keys,
also after the unlock. It reaches no model
input, no training target and no exclusion rule. `--no-report-volume` turns the check off.

**Thresholds are fixed before the first real run** (`autoqc.Thresholds`, tool version 1.0.0)
and are not tuned on the data. A change is a new tool version with its reason recorded here.
The first real run's flag counts are reported whatever they are.

## Tier 1 checks, thresholds and where they come from

> **Version 1, superseded in part.** Amendment 1 (below) withdraws the slice-profile, fluid,
> shift and cohort-outlier flags; those numbers are still measured. The table is kept as the
> record of version 1.

The grid is the full resampled T2W grid (3.0 × 0.5 × 0.5 mm), re-derived with the pipeline's
own functions, so a gland cut by the crop is still measured whole. ADC is in 10⁻⁶ mm²/s.

Where a published number exists it is cited. Where none does, the threshold is an engineering
choice, marked **(choice)**, set from the geometry of the check and from synthetic phantoms.
Those are the thresholds most likely to need a second version after the first real run.

| Flag | Raised when | Basis |
|---|---|---|
| `MASK_EMPTY` | the mask has no voxel | by definition |
| `MASK_FRAGMENTS` | the largest connected piece (26-connected) holds < 98 % of the mask | A gland is one body. 2 % allows stray voxels from nearest-neighbour resampling **(choice)** |
| `MASK_HOLES` | enclosed 3-D holes > 0.5 % of the filled mask | A whole-gland mask has no cavity **(choice)** |
| `MASK_SLICE_GAP` | a slice between the first and last outlined slice has no outline | by definition |
| `MASK_TOUCHES_VOLUME_EDGE` | the mask reaches a face of the scanned volume | The gland may be cut off by the scan, or the mask is not on the gland |
| `VOLUME_IMPLAUSIBLE` | volume outside 10–250 mL | Wider than the 15–199 mL range of a 40-patient reader cohort (Montagne 2021), so normal and very large glands pass **(choice of margin)** |
| `VOLUME_VS_REPORT` | mask volume / report volume outside 0.5–2.0 | The report's volume is typically an ellipsoid estimate from three diameters, so some disagreement is expected; a factor of two is not **(choice)**. In this dataset report PSAD and PSA/volume correlate only r ≈ 0.66, so report values are approximate |
| `SLICE_AREA_JUMP` | outlined area changes between neighbouring slices by > 50 % of the largest slice | With 3 mm slices a smooth body changes gradually; the first and last slice are not compared with an empty neighbour, since a gland can end on a large slice at the base **(choice)** |
| `SLICE_PROFILE_MULTIPEAK` | the area-per-slice profile has more than one peak of prominence ≥ 15 % of the largest slice | One convex body has one peak; a second peak suggests two structures in one outline **(choice)** |
| `SLICE_CENTROID_STEP` | the outline's centre moves > 10 mm in-plane between neighbouring slices | Far more than the tilt of a gland across 3 mm **(choice)** |
| `FLUID_IN_MASK` | > 5 % of outlined voxels inside the DWI field of view have ADC ≥ 2500 | Urine ADC is reported at 3.50 ± 0.43 × 10⁻³ mm²/s (El-Assmy et al. 2008), prostate tissue well below 2.0; 2500 is more than two standard deviations under urine and above tissue. 5 % allows cysts and partial volume **(choice of share)** |
| `FLUID_IN_SLICE` | > 25 % of one slice's outline (slices with ≥ 100 measured voxels) has ADC ≥ 2500 | Same cutoff; catches a leak confined to the top or bottom slices **(choice of share)** |
| `GLAND_ADC_IMPLAUSIBLE` | median ADC inside the outline outside 500–2500 | Catches unit and scaling errors, and a mask that sits in fluid or outside tissue **(choice of range)** |
| `DWI_SHIFT` | ADC best matches T2W after an in-plane shift > 3 mm | DWI-to-T2W misregistration of the prostate is reported at a mean of 1.8 mm and up to 9 mm (Donato et al. 2014). 3 mm is six in-plane voxels and one slice thickness **(choice)** |
| `ALIGNMENT_NOT_ESTIMATED` | the shift estimate did not run | reported, never silently skipped |
| `FILL_IN_GLAND` | > 1 % of the outline lies outside the ADC or the HBV field of view (each is measured; the flag uses their union) | ADC and HBV there are filled with a neutral value (ADR-0011), so the model sees no diffusion signal for that part of the gland |
| `OUTLIER:<metric>` | modified z-score > 3.5 against the other studies (median and MAD), for 9 numbers, when ≥ 30 studies have the number and the MAD is not zero (two-sided; metrics the rule could not be applied to are listed in `summary.json`) | Iglewicz and Hoaglin's recommended cutoff. Cohort-relative checks follow the idea of MRQy (Sadri et al. 2020) |
| `NOT_MEASURED` | the study could not be measured | the run then exits with code 1 |

The shift estimate is a rigid, translation-only registration of the stored ADC crop to the
stored T2W crop (Mattes mutual information, 32 bins, a region 10 mm around the outline, x and
y only, fixed sampling seed). It is an estimate and can itself be wrong; it only raises a flag.
A through-plane shift is not estimated, because slices are 3 mm thick.

## Tier 2 questions

Each is answered yes / no / unsure from the figure alone; yes is the good answer. A unit test
checks that no question, hint or special-case note names an organ. The checkerboard (tiles of
two co-registered images side by side) is the usual visual check of registration; the rest
are judgments of drawn shapes, colours and overlaps.

| Column | Question | Why a non-expert can answer it |
|---|---|---|
| `q1_images_complete` | Do T2W, ADC and HBV each show a picture on every row? | blank, striped or scrambled panels are visible as such |
| `q2_outline_one_shape` | Is the yellow outline one closed shape per row, without islands or holes? | shape, not location |
| `q3_outline_in_box` | Top row: are the yellow lines inside the cyan crop box in all three views? | overlap of two drawn overlays. It shows the *outline* is in the crop, not that the *gland* is (that needs the outline to be right: tier 3) |
| `q4_outline_changes_gradually` | In the area bars (one per crop slice), do the bars change gradually, without a sudden jump, drop or gap? | size over slices, not location |
| `q5_sequences_overlay` | In the T2W/ADC checkerboard, do edges run on across the tile borders? | continuity of edges, not what the edges are |
| `q6_outline_free_of_fluid` | On ADC, is the inside of the outline free of a large, uniformly white area? | brightness, not anatomy (free fluid is bright on ADC); the tier 1 fluid share per slice is drawn beside it |
| `q7_fill_outside_outline` | Does the magenta area (no diffusion data) stay outside the outline? | overlap of two drawn overlays |

These are the six questions of the approved design plus the fluid question, which reads a
number tier 1 already measures. **Sample:** the expert tool's seeded sample (same rule and
seed, so both tiers look at the same studies), then the QC-passed studies tier 1 flagged, rarest
flag first (then most flags, then key; so studies with a flag few studies raise are seen first, before
a common flag fills the cap), up to 60 candidates in total (reduced to the review sample by
amendment 2; since amendment 3 a review has 40 places and no cap of 60); the counts of flagged studies drawn and left out
by the cap are in the manifest, the report and the review summary. **Figure:** the full T2W in
three planes with the crop box; detail rows that always include the first and the last
outlined slice (where outline errors are most likely); the area per slice and the tier 1
fluid share per slice; the study's tier 1 flags in plain words; a fixed line that organ
identity is not judged. The report gives a drawn (not patient) yes/no example for every
question and the situations a reviewer will meet on real data (a crop that cuts the outline,
zero padding, filled tiles, per-study brightness scaling).

**Outcome.** A `no` (a note is optional since 22 Dec 2026, see below) is sorted into one of three lists. `confirms_warning`: the
study's own warning predicts it (`q3_outline_in_box` with `CROP_TRUNCATES_GLAND`;
`q7_fill_outside_outline` with `PARTIAL_DWI_COVERAGE` or tier 1 `FILL_IN_GLAND`), so the default
sample, which deliberately holds such studies, can be reviewed honestly without failing.
`needs_expert`: a `no` on a question about what the outline looks like (one shape, gradual
change, fluid), because tier 2 cannot turn that into a verdict on the mask (a widening at the
base can be correct); every `unsure` goes here too. `pipeline_findings`: any other `no`
(missing or scrambled images, broken registration, an unpredicted overlay), which exits 1
("findings recorded") with failed automated grid checks and studies that could not be drawn. A
study counts as all yes only when every answer is `yes`. The summary always records "expert review: not
performed". Tier 3 (`make qc-spotcheck-expert`) stays built; its report and its review summary
say it is for a radiologist and has not been performed by one.

## What tier 1 cannot show

(Written for version 1. Under amendment 1 fluid share is measured but no longer flags, so
tier 1 shows less than this section assumes.)

- That the outline is on the prostate. A smooth, single, plausible-sized blob over the wrong
  organ passes every form check. Fluid share and median ADC make the bladder unlikely, not
  impossible, and say nothing about rectum or muscle.
- That the outline is accurate at the apex and base, where experts also disagree most.
- That a flagged study is wrong. Cysts, a catheter, seminal vesicles, a prior TURP cavity or a
  very large gland can raise a flag on a correct mask.

`11050_1001070`, the failure named by the maintainers, is the acceptance case for the first
real run: tier 1 is expected to flag it. If it does not, that is recorded as a limitation of
tier 1 and not fixed by tuning a threshold on that case. Outcome (20 Dec 2026, version 2.0.0): not flagged;
see "First full run of version 2.0.0, and the acceptance case" below.

## Alternatives considered

- **Sign the existing review anyway.** Rejected: it would record judgments the reviewer cannot
  make.
- **Drop the visual review.** Rejected: a non-expert can still catch missing, corrupt, flipped
  or visibly misaligned images, and the expert report costs nothing to keep.
- **A second segmentation model as a cross-check** (for example TotalSegmentator MRI,
  arXiv 2405.19492). Not adopted now: whether its public model covers the prostate and under
  which licence is unverified, agreement between two AI masks is not ground truth, and it adds
  a large dependency. It can be revisited as its own decision.
- **Compare against the human gland annotations.** PI-CAI publishes no human whole-gland masks.
  Prostate158 has reader zonal masks but is locked (ADR-0007).
- **Turn flags into exclusions.** Rejected for now (see Decision).

## Consequences

- New module `prostatedx.preprocess.autoqc` and `make qc-auto`; outputs under
  `$PROSTATEDX_DATA/qc_auto/v<version>/`. Only `summary.json` (aggregate counts, thresholds,
  code version, no study key) was meant for git, after B's run. As done: the file is not
  committed (`results/` takes only what `make publish-results` writes); the docs cite its
  numbers with its path and sha256, like the conformance report.
- `data.marksheet.report_volumes` is a second, narrow reader of the marksheet. A unit test
  checks that `autoqc` imports nothing else from `data.marksheet` and nothing from the label,
  external-data or training modules.
- Tier 2 is `prostatedx.preprocess.spotcheck_nonexpert` (second PR), with the rename to
  `qc-spotcheck-expert` (`qc-spotcheck` kept as an alias for one release). Either command's
  `--check-review` accepts either review file and tells them apart by the manifest.
- The limitation "gland masks AI-derived, not radiologist-verified" is in the model card
  (§9) and the hazard table (H3), added with tier 2 because tier 3 is not performed whatever
  tiers 1 and 2 find. After B's tier 1 run and tier 2 review, the GATE 2 entry cites their
  evidence. The gate criteria themselves do not change.

## Amendment 1 (20 Dec 2026): tier 1 flags only simple integrity and size checks

- Status: accepted (B chose "Trim to mainstream checks" on the decision card, 20 Dec 2026)
- Asked for by: B, after the first real run: "Do research to figure out what the automated
  check should have. Remember that this project should not be self-important, just be
  scientifically upright, clinically useful (as a raw model) [...] The auto checks should not
  be anything other people are not doing, in general."

**This is a change made after seeing a real run**, so the run is recorded first. Tool version
1.0.0 (the code at the PR #29 merge; the version is not in the printed output), B's Mac, 20 Dec 2026 19:14 UTC, the first 30 QC-passed development studies in key order
(`make qc-auto ARGS="--limit 30"`, stdout): 30 measured, 19 flagged, 0 not measured.
`DWI_SHIFT` 9, `OUTLIER:fluid_share` 12, `SLICE_AREA_JUMP` 3, `OUTLIER:extent_cc_mm` 3,
`OUTLIER:gland_adc_median` 3, `OUTLIER:volume_ml` 3, `FLUID_IN_MASK` 2, `FLUID_IN_SLICE` 2,
`MASK_TOUCHES_VOLUME_EDGE` 2, `FILL_IN_GLAND` 1, `OUTLIER:shift_inplane_mm` 1.

**What others do** (what I found on 20 Dec 2026; a short search, not a systematic review):

- Dataset integrity: files present, image and mask on one grid, finite values, sequences
  resampled to one spacing (nnU-Net's dataset checks; `picai_prep`, which documents resampling
  and an optional centre crop and no registration). Ours is the preprocessing QC of ADR-0011.
- The PI-CAI organizers suggest using the provided AI gland masks as they are ("Crop to the
  prostate, using the provided automatic prostate segmentations"). I found no published
  per-case QC of them.
- Simple mask sanity is common in segmentation work: not empty, one main piece, plausible
  size. (nnU-Net evaluates keeping the largest connected component, as post-processing of
  predictions; that is a related habit, not a QC of input masks.)
- Misalignment between T2W and diffusion images is a known property of this dataset. In the
  two sources I read it is handled in training, not flagged per case. The organizers write that "a significant part of the
  PI-CAI Training and Development dataset contains cases with severe misalignment" and that
  they registered only the validation and test cases by hand. Kovacs et al. 2023 use
  misalignment augmentation or registration.
- Learned segmentation QC exists (Sunoqrot et al. 2020) but needs manual reference masks and
  is a research method, not routine practice.

Not found: rules on the area-per-slice profile, a fluid share inside the mask,
a per-case registration-based shift flag, cohort outlier rules on such numbers. Those were
this project's own additions, with thresholds marked "(choice)" above and no validation.

**Decision.** Tool version 2.0.0:

| | Flags |
|---|---|
| Kept, thresholds unchanged | `MASK_EMPTY`, `MASK_FRAGMENTS`, `MASK_HOLES`, `MASK_SLICE_GAP`, `MASK_TOUCHES_VOLUME_EDGE`, `VOLUME_IMPLAUSIBLE`, `VOLUME_VS_REPORT`, `GLAND_ADC_IMPLAUSIBLE`, `FILL_IN_GLAND`, `NOT_MEASURED` |
| Withdrawn as flags, still measured and reported as distributions | `SLICE_AREA_JUMP`, `SLICE_PROFILE_MULTIPEAK`, `SLICE_CENTROID_STEP`, `FLUID_IN_MASK`, `FLUID_IN_SLICE`, `DWI_SHIFT`, `ALIGNMENT_NOT_ESTIMATED` |
| Removed | `OUTLIER:<metric>` (12 of 30 studies were outliers on fluid share; the likely cause is that the modified z-score misbehaves on a number that is mostly zero, not checked on per-study values) |

The reason is scope, not the counts: a check this project invented and cannot validate should
not be presented as a quality control. The kept flags are not validated either, and several
(holes, slice gap, contact with the scan edge, the comparison with the report, the ADC range,
fill) are this project's own rules with thresholds marked "(choice)". They are kept because
they are plain integrity and size checks of the kind others apply, not because each one is
documented elsewhere. No threshold of a kept flag was changed, and none was
tuned on the run. The withdrawn numbers stay in `qc_auto.csv`; `summary.json` reports each
number's 5th percentile, median and 95th percentile (for runs of at least 20 studies), so the amount of ADC-to-T2W
shift in the development folds is described, as a property of the data and with the caveat
that the estimate is not validated.

**Consequences.** Tier 1 says less: a mask that leaks into fluid, or changes shape abruptly,
is measured but not flagged. `11050_1001070` remains the acceptance case; if no kept flag
raises it, that is recorded as a limitation. Whether training should use misalignment
augmentation is a question for the training recipe (ADR-0010), not decided here.

### First full run of version 2.0.0, and the acceptance case

Run: B's Mac, 20 Dec 2026 20:59 UTC, `make qc-auto ARGS="--workers 4"`, code `149aabd`
(clean tree), preprocessing v1.2.0. Numbers from `$DATA/qc_auto/v1.2.0/summary.json`
(sha256 `63ecc62de4258ee648e2169cf23c2cb362274ad1264bcfed3b0a0f078435e0e2`) and, where a
per-study number is given, from `qc_auto.csv` of the same run (not committed).

1,203 studies measured (every QC-passed development study), 0 not measured, 122 flagged
(10.1 %): `MASK_TOUCHES_VOLUME_EDGE` 101, `FILL_IN_GLAND` 28, `GLAND_ADC_IMPLAUSIBLE` 13,
`VOLUME_VS_REPORT` 5, `VOLUME_IMPLAUSIBLE` 1. No mask is empty, in pieces, holed or gapped.
Described, not flagged (5th percentile, median, 95th percentile): in-plane ADC-to-T2W shift
0.54, 1.97, 6.50 mm; volume 25.0, 50.2, 116.0 mL.

What the flags are, as far as the numbers show (no image was looked at):

- All 101 edge contacts are in the slice direction: the outline reaches the first or last
  slice of the scan. That says the scan may not cover the whole gland, or the mask runs on
  past it; the numbers cannot tell which.
- 27 of the 28 fill flags are on studies that preprocessing already warned about
  (`PARTIAL_DWI_COVERAGE`).
- The 13 ADC flags have a median ADC of 2,550 to 3,050 inside the outline, about twice the
  cohort median of 1,418. Either the ADC values of these studies are on another scale or the
  outline sits in fluid. Not resolved here. The model input is unaffected by a pure scale
  factor (ADC is normalized per study). They should be looked at in the tier 2 review; its
  sample is capped, so they are in it only if added by key.

**The acceptance case is not flagged.** `11050_1001070`, the mask the maintainers call
"completely off", raises no kept flag: one piece, no hole, no gap, away from the scan edge,
49.2 mL (1.76 times the report volume, inside 0.5 to 2.0), median ADC 1,193. Its shape
stands out: 86.5 mm left to right (the widest; 95th percentile 66.5), 76 mm
front to back (95th percentile 61), and only 27 mm top to bottom over 9 slices (5th
percentile 36), so the widest in-plane extent is 3.2 times the height, where the next
highest study has 1.9. A flat, wide slab with a normal volume passes every integrity and size
check.

Version 1's `SLICE_CENTROID_STEP` (> 10 mm) would probably have raised it (the same number is
17.8 mm in this run; version 1 was not rerun), together with 45 other studies of this run. That flag was withdrawn in amendment 1 as an unvalidated rule of
this project, before this result was known, and it is not brought back because of this one
case.

As decided beforehand, this is **recorded as a limitation of tier 1 and no threshold is
tuned on this case**: tier 1 finds broken or implausibly sized masks; it does not find a
well-formed mask of the wrong shape or in the wrong place. The study stays in the cohort
(tier 1 excludes nothing) and should be added by key to the tier 2 review. A gland mask that is wrong
in this way gives a wrong crop centre, gland target and PSAD for that study; the model card
(§9) and hazard H3 already state that the masks are not radiologist-verified.

## Amendment 2 (21 Dec 2026): the review sample is the targeted studies plus 7; notes name their question

**Context.** A report of up to 60 studies with 7 questions each is a long review for one
person. B decided that the official review is the targeted studies plus 7
others.

**Decision.** `make qc-spotcheck-nonexpert` first selects the candidates exactly as before
(the expert tool's seeded sample, requested keys, then flagged studies rarest flag first, up
to `--max-studies` 60). It then draws only the review sample
(`spotcheck_nonexpert.reduce_to_review`):

- **Targeted:** every candidate requested by key or flagged by tier 1, whatever group drew it.
- **7 others** (`--extra`): first one from each expert-sample group present (truncated,
  partial DWI, oblique, other), so each warning type is seen, then the rest at random.
  "At random" is a ranking by `sha256("20261221:<stage>:<key>")`, which does not change with
  library versions.
- The rule was committed before it was applied to any real report. It reads only groups,
  flags and keys, so it is label-blind. The review sample is always a subset of the candidates,
  so it is a subset of an earlier full report from the same inputs.

The report has the same files as before (`index.html`, `review.csv`, `manifest.json`,
`studies/`), only fewer rows. `manifest.json` records the candidates and the rule under
`review_sample`. `--all-candidates` draws every candidate. The check and the outcome rules are
unchanged. `--merge-answers <old review.csv> --into <new review.csv>` copies answers already
given in an earlier report into the new sheet:

- It copies only for studies in both, and only into rows not yet answered.
- It lists any study whose figure differs from the one that was answered.
- It writes `merged_answers.json`.

**Notes.** `review.csv` has one `notes` column for all seven questions. A `no` still needs a
note. On `unsure` a note helps the expert, and on `yes` none is needed. Each part starts with
its question number (`Q4: outline jumps at slice 12; Q6: ...`). When a row has two or more
`no` and the note does not name each, the check warns. The warning does not make the review
incomplete. (Notes became optional on 22 Dec 2026, see below.)

**Alternatives.** Choosing the 7 by eye (not pre-stated). `--max-studies 40` (it would change
which flagged studies are drawn, because the seeded sample is never dropped). One notes column
per question (seven more columns in a spreadsheet that is already wide).

### Clarification of Q1 and Q7 (22 Dec 2026, after B had answered Q1 and Q2)

B answered `q1_images_complete` "no" on 13 studies whose ADC and HBV panels are all magenta
on one end slice; all 13 carry `PARTIAL_DWI_COVERAGE` (merged sheet, project files
`qc-tier2/merged-2026-12-22/review.csv`). Q1 is meant for missing or broken images. Its "no"
text already exempted a magenta area with a straight edge, but it did not say what to do when
the whole panel is magenta. So it is now explicit:

- **Not a Q1 `no`:** all-magenta ADC and HBV panels on rows that run unbroken from the first
  or the last row of the figure, in a study with `PARTIAL_DWI_COVERAGE`. The figure's rows span
  only the outlined slices, so its last row can be labelled e.g. "slice 14 of 20"; what counts
  is the figure's first or last row. (Magenta is drawn on ADC and HBV only.)
- **Still a Q1 `no`:** an all-magenta row with a normal row above and below it, or one in a
  study without that warning.
- **Q7:** `q7_fill_outside_outline` now says that such a row is a Q7 `no` (its rows always have
  an outline). The study's warning predicts it, so the check records it as confirming the
  warning.

No question was added, and no figure, sample or outcome rule changed. Reports drawn before
this date carry the old wording in their manifest and page. B's 13 Q1 answers are changed to
`yes` only after B confirms, keeping B's notes; the change is recorded here.

### Notes became optional (22 Dec 2026, partway through the review)

Until now the check rejected a `no` without a note. B decided that the review is the
yes/no/unsure answers and that notes are optional, to keep the time it takes in proportion. This
changed after B had answered Q1 and Q2 (with notes). The expert check (tier 3) no longer
requires a note on a `fail` either.

- **What is lost:** without a note, a later expert gets the study and the question, not the
  slice or what was seen. `review_summary.json` lists those rows under
  `answered_no_without_note`.
- **What is kept:** every answer, the sorting of each `no`, and the meaning of the exit codes (a
  `no` without a note no longer makes the review incomplete). The question-number warning now
  appears only when a note names none of its row's `no` answers.
- **How blanks were filled:** B works one column at a time and types only the exceptions. Blanks
  become `yes` only in columns B says are finished (Q1 and Q2 so far). The check itself never
  reads a blank as `yes`.

### Numbered question columns (22 Dec 2026)

The question columns are now `q1_images_complete` to `q7_fill_outside_outline`, so the sheet, the
page and the `Q4:` style notes use the same number. The questions did not change. Sheets
with the earlier unnumbered names are not supported: the checks and `--merge-answers` refuse them.
`--check-review` also refuses a report drawn with those names; `make qc-review-check` (below)
accepts its figures and records the difference.

### Q4 is judged from the bars only (22 Dec 2026, before B had answered it)

Q4 asked the reviewer to compare neighbouring picture rows as well as the bars. B pointed out
that the rows are a sample of the slices (6 by default), so a jump between two
rows can be the skipped slices: a false positive built into the question. Q4 now uses only the bars, which show the
outlined area of all 20 crop slices.

- **Not covered by tier 2:** a sideways move of the outline between slices, since the bars show
  size and not position. Tier 1 measures it on every slice (`max_centroid_step_mm`) and
  reports it without a flag (amendment 1). No check was added.
- **Outside the crop:** slices of the mask beyond the crop have no bar, and a slice cut at the side has
  a shorter one; `CROP_TRUNCATES_GLAND` and Q3 cover that. If the only jump is at cut slices,
  the answer is unsure.

### One command to check a finished sheet (22 Dec 2026)

`make qc-review-check REVIEW=<sheet>` replaces the redraw, merge and check steps (B: "no clinician
would paste that"). It matches the sheet to its report by study and figure hash (since 23 Dec by
study, with each figure checked in the report its row names), so the check runs
against the pictures that were actually answered, also when that report was drawn with the earlier
question names. A complete review with findings exits 0, because findings are results.
### The review ran while the checks were being engineered (23 Dec 2026)

The non-expert review was carried out over several days (from 21 Dec 2026) while the QC checks and
the review report were still being built. So its sheet mixes answers given on different reports.
Each row now names its picture: `image_sha256` and `figure_run_id` (the report's folder name).
`reviewed_on` became `review_completed`, one date per row, the most recent. `make qc-review-check`
checks every row's picture in the report it names, and `--merge-answers` keeps both columns.
What differed along the way:

- **Figures.** For the 31 studies carried over, Q1 and Q2 were answered in report
  `20261221T150937Z-be53c7` and Q3 to Q6 in `20261221T174242Z-be05e9`. The figures of the studies
  in both reports have identical hashes; the sheet, whose
  figure columns were filled in by hand for these rows, names the later one. The studies new to the
  final sample are drawn in
  `20261223T183537Z-f83779` (not yet answered when this was written). Between the code of the last two reports,
  the drawing differs in one column title (`Q1 Q2 Q4  T2W` became `Q1 Q2  T2W`), and the
  header text differs where a study gained a flag or its selection reason was counted anew.
- **Question wording.** Q1 and Q7 were reworded for all-magenta rows after Q1 and Q2 had been
  answered, and Q4 was reworded to use the bars only (sections above). The sheet used for
  Q3 to Q6 belongs to a report whose page still shows the earlier text; the reviewer had been told
  the new Q4 rule before sending it and, partway through Q5, to judge only the main outlined organ's border: `unsure`
  for a break at one or two tiles, `no` for a break at most tiles or a shift of the whole picture.
- **Q7 was derived, not answered separately,** for the carried studies: the all-magenta slices
  noted in the Q1 pass became Q7 "no", and Q1 became "yes", at the reviewer's instruction.
- **Blanks** in finished columns were filled with "yes", as the reviewer stated.

## Amendment 3 (22 Dec 2026): piece and hole checks slice by slice; a review has 40 places

- Status: accepted (B, 22 Dec 2026: "should'nt we fix qc though so it can find the weird case
  programmatically?-- i want to run that", and "it shouldn't start with 60, but 40")
- Tool versions: `make qc-auto` 2.1.0. No threshold is new or changed.

**This is a change made after seeing real results, and it is recorded as one.** Version 2.0.0
did not flag `11050_1001070`, the mask the dataset's authors name as faulty (first full run,
above). In the non-expert review of 40 studies, B answered "no" to "the outline is one shape"
on three studies, where the outline is in two islands within one slice: `11050_1001070`
and two others (named in the review sheet, which is not committed). Tier 1's piece and hole
checks had passed all three,
because they work in 3-D: two islands in one slice are one body when the neighbouring slices
join them, and a ring in one slice is not an enclosed cavity when it is open above or below.

**Decision 1: the same two checks, applied to each slice.**

| Flag | Raised when | Basis |
|---|---|---|
| `SLICE_FRAGMENTS` | in any slice with at least 100 outlined voxels, the largest 8-connected piece holds < 98 % of that slice's outline | the 2-D counterpart of `MASK_FRAGMENTS`; the same 98 % |
| `SLICE_HOLES` | in any slice with at least 100 outlined voxels, enclosed holes are > 0.5 % of the filled slice outline | the 2-D counterpart of `MASK_HOLES`; the same 0.5 % |

- No number was chosen for this amendment. 98 % and 0.5 % are the limits of the 3-D checks
  since version 1, and 100 voxels (25 mm² on the 0.5 mm grid) is the existing
  `min_slice_voxels`, below which a slice was already not judged for fluid. The three are
  reused so that nothing could be fitted to the three studies above.
- The rule was committed before it was computed on any real study. I did not measure the
  three studies, or any other, with it first; the per-slice numbers did not exist in the
  version 2.0.0 table.
- `11050_1001070` remains the acceptance case. If version 2.1.0 does not flag it, that is
  recorded and the rule is not adjusted.
- It is a flag: it excludes nothing, is label-blind and reads development folds only. A split
  or ringed slice can be correct anatomy or a harmless effect of resampling, most likely at
  the ends of the gland, so many flagged studies may be fine. How many studies raise it is not
  known until the run; a common flag is a result to report, not a reason to change the limits.
- This is a rule of this project, not a documented practice elsewhere, like the other kept
  mask-form flags (amendment 1). It is kept in tier 1 because it is the existing "one piece,
  no hole" check made per slice, which is how the masks are drawn and looked at.
- The number of split and holed slices per study is also described in `summary.json`.
- A run of a new tool version first copies the previous version's `qc_auto.csv`,
  `summary.json` and `index.html` to `previous/autoqc-v<old>/`, so the table a review was drawn
  from stays on disk next to the new one.

**Decision 2: a review has 40 places** (`--max-studies`, default 40; it was a cap of 60
candidates, reduced afterwards, under amendment 2).

- **Targeted, up to 33 places** (40 minus `--extra` 7): every requested key, then tier 1
  flagged studies, taken from all flagged QC-passed development studies, rarest flag first
  (then most flags, then key; the ranking of amendment 2, unchanged). A flagged study that
  the seeded sample also drew is ranked like any other and is not targeted just for being
  drawn.
- **Others, the remaining places** (7 when 33 are targeted, more when fewer studies are
  flagged): studies **without a tier 1 flag** from the expert tool's seeded sample, one from
  each group first, then at random, by the sha256 ranking of amendment 2 (same seed).
- So the review never grows with the number of flagged studies. Requested keys are never
  dropped. `--all-candidates` draws the whole seeded sample plus the targeted studies.
- Consequence, stated plainly: when more than 33 studies are flagged, a flagged study can be
  left out of the review. It is still in `qc_auto.csv` with its flag; the report states how
  many flagged studies it does not show. Whether `11050_1001070` gets a place depends on how
  many studies share its rarest flag, and the rule is not bent for it. The documented command
  no longer names it with `--keys`.
- Fixed before any report was drawn with it.

**B's first review** (40 studies, finished 22 Dec 2026, drawn from the version 2.0.0 table
under amendment 2) stays as the record it is. After the version 2.1.0 run a new sample of 40
is drawn; `--merge-answers` carries the answers over for studies in both and lists the
studies that still have a question to answer. The finished sheet is then checked with
`make qc-review-check`, as before.

### First full run of version 2.1.0: the acceptance case is flagged (23 Dec 2026)

Run: B's Mac, 23 Dec 2026, finished 17:18 UTC, `make qc-auto ARGS="--workers 4"` after the
merge of amendment 3 (master `f21e850`). Numbers from the run's printed output and from
`$DATA/qc_auto/v1.2.0/qc_auto.csv` (sha256
`c4d6d8da36f6948328448daf16e43017c73cfeead09dc72f1b381a2fcdfcd2c1`, not committed). I have
not seen this run's `summary.json`, so the code version is taken from the order of events,
not read from the file.

1,203 studies measured, 0 not measured, 155 flagged (12.9 %): `MASK_TOUCHES_VOLUME_EDGE` 101,
`SLICE_FRAGMENTS` 31, `FILL_IN_GLAND` 28, `GLAND_ADC_IMPLAUSIBLE` 13, `SLICE_HOLES` 6,
`VOLUME_VS_REPORT` 5, `VOLUME_IMPLAUSIBLE` 1.

- **`11050_1001070` is flagged**, by both new flags: two slices are split, with the largest
  piece holding 60 % of the slice's outline (limit 98 %), and two slices have holes, up to
  2.4 % of the filled outline (limit 0.5 %). The rule was fixed before this run and was not
  adjusted after it.
- The flags of version 2.0.0 (five of its nine were raised) are unchanged on every study (compared study by study
  with the version 2.0.0 table). 36 studies raise a new flag; 33 of them had no flag before.
- Of the three studies where B's review found an outline in two islands, all three raise
  `SLICE_FRAGMENTS`. One of them is at 97.9 % against the 98 % limit, so the rule only just
  catches it; the limit stays where it was. That study gets no targeted place in the review.
- Among the 31 `SLICE_FRAGMENTS` studies the largest piece holds a median of 76 % of the
  split slice; 27 have one split slice, 4 have two. Hole shares of the 6 `SLICE_HOLES` studies
  run from 0.6 % to 21.9 %.
- What this does not show: that the 36 studies have wrong masks, or that masks without a flag
  are right. One known faulty mask is one case; it is not a sensitivity estimate. Tier 1 still
  cannot find a well-formed mask in the wrong place.
- For the review of 40 places (decision 2): `11050_1001070` ranks 7th of the 155 flagged
  studies, through `SLICE_HOLES`, and takes a targeted place by the rule. The 33 targeted
  places go to 13 ADC, 8 fill, 6 hole, 5 volume-vs-report and 1 volume study (by rarest
  flag); 122 flagged studies are not in the review, among them most `SLICE_FRAGMENTS`
  studies and all that have only the edge flag. They are in `qc_auto.csv`.

### Tier 2 result (30 Dec 2026)

The review of the 40 places is finished and `make qc-review-check` accepted the sheet: 31 studies
carried over from the first review, 9 answered from the new report. Totals, what they do and do not
show, and how the sheet was assembled: `docs/QC_REVIEW_RECORD.md`. Nothing was
changed after the 9 new studies were answered. Earlier answers did lead to changes: the per-slice
flags (amendment 3) and the wording of Q1 and Q7. No threshold value changed and no study was
excluded. Tier 3 stays not performed.

## Sources

- Montagne S, et al. Challenge of prostate MRI segmentation on T2-weighted images:
  inter-observer variability and impact of prostate morphology. Insights Imaging 2021.
  PMC8179870.
- Becker AS, et al. Variability of manual segmentation of the prostate in axial T2-weighted
  MRI: a multi-reader study. Eur J Radiol 2019. PMID 31707168.
- El-Assmy A, et al. Diffusion-weighted MR imaging in diagnosis of superficial and/or invasive
  urinary bladder carcinoma. Eur Radiol 2008 (urine ADC).
- Donato F Jr, et al. Geometric distortion in diffusion-weighted MR imaging of the prostate:
  contributing factors and strategies for improvement. Acad Radiol 2014.
- Sadri AR, et al. MRQy: an open-source tool for quality control of MR imaging data. Med Phys
  2020.
- Iglewicz B, Hoaglin DC. How to Detect and Handle Outliers. ASQC Quality Press 1993.
- de Rooij M, et al. PI-QUAL version 2. Eur Radiol 2024 (image-quality scoring is an expert
  task; not attempted by tier 1 or 2).
- PI-CAI organizers, forum topic "Data Preparation and Training Resources" (misalignment;
  cropping with the provided masks), read 20 Dec 2026.
- Kovacs B, et al. Addressing image misalignments in multi-parametric prostate MRI for
  enhanced computer-aided diagnosis of prostate cancer. Sci Rep 2023. PMC10643562.
- Sunoqrot MRS, et al. A Quality Control System for Automated Prostate Segmentation on
  T2-Weighted MRI. Diagnostics 2020. PMC7555425.
- Isensee F, et al. nnU-Net. Nat Methods 2021.
- PI-CAI maintainers on the AI-derived gland masks (challenge forum post, read 20 Dec 2026; the
  failing case is also in CLAUDE.md, domain notes).
