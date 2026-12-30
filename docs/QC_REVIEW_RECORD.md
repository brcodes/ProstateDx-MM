# Non-expert QC review: how the review sheet was made

How the sheet of the non-expert QC review (tier 2, ADR-0013) was put together, what Claude (an AI
assistant) did, and how to rebuild it. Research use only. This file lists no
study's answers, only totals; the filled sheets are not in git.

**Status (30 Dec 2026):** finished. `make qc-review-check` accepted the final sheet: 40 studies,
reviewer BR, every figure unchanged.

## Who did what

- **Reviewer (BR, not a radiologist):** looked at the figures and gave every `yes`, `no` or
  `unsure`, or stated the rule for the cells left blank.
- **Claude:** joined the reviewer's partial sheets, filled blanks by the reviewer's rule, moved
  answers between questions when told to, and carried answers over to the final sample. It worked
  from the CSV files only. It looked at no figure for this and gave no answer of its own.
- **Model:** the 23 and 30 Dec sheets were assembled by Claude Opus 5.6. The model for the 22 Dec steps
  was not recorded at the time. Commits made in the same working session name Claude Opus 5.5
  shortly after step 1 and Claude Opus 5.6 before and after step 2, so those are the likely ones.

## Reports and sheets

Folder names under `$PROSTATEDX_DATA/qc_review_nonexpert/v1.2.0/`:

| Report | Studies | Used for |
|---|---|---|
| `20261221T150937Z-be53c7` | 60 | Q1 and Q2 answered in its `review.csv` |
| `20261221T174242Z-be05e9` | 40, all among the 60, identical figures | Q3 to Q6 answered in its `review.csv` |
| `20261222T154921Z-543cc3` | 40 | drawn, no answers used |
| `20261223T183537Z-f83779` | 40, of which 31 are in `be05e9` | the final sample; its 9 new studies are answered here |

Expert reports drawn on 20 Dec were not answered.

## Steps

**1. Q1 and Q2 (22 Dec).** The blank `be05e9` sheet, with Q1, Q2 and notes copied from the
`be53c7` sheet by `study_key`. The reviewer had finished both columns and typed only `no`, so blanks
in them became `yes`.

**2. Q3 to Q7 (22 Dec), giving `final-review.csv`.** Q3 to Q6 and their notes came from the
reviewer's `be05e9` sheet; blanks became `yes`, as the reviewer stated. Every Q1 `no` was about a
slice that is all magenta (no diffusion data), which the reworded questions count under Q7. On the
reviewer's instruction, Q7 took the old Q1 answers, Q1 was reset, and the notes were relabelled from
`Q1:` to `Q7:`. So Q7 was not answered separately for these studies. Format changes in this step: the question columns got their `q1_` to
`q7_` prefixes, answers were lower-cased, notes from both sheets were joined with `; ` in question
order (a trailing `;` dropped), reviewer `BR` and `reviewed_on` 2026-12-22 were filled in, and two
columns with per-question dates were added at the end (not used after this step).

**3. `review-to-finish-v2.csv` (23 Dec).** This sheet was sent to the reviewer. It differs from
the `review.csv` that `make qc-spotcheck-nonexpert` wrote:

1. Start from the blank `review.csv` of `f83779`.
2. Match it to `final-review.csv` by `study_key`: 31 studies are in both, 9 are new. (One of
   the 9 was also drawn in `be53c7`, with another figure; nothing from there was used for it.)
3. For the 31, copy Q1 to Q7, notes and reviewer. `image_sha256` is the hash of the figure that was
   answered, from `final-review.csv`, not of the redrawn one. `figure_run_id` is
   `20261221T174242Z-be05e9` and the date is 2026-12-22, the later of the two days.
4. For the 9, keep the `f83779` hash, set `figure_run_id` to `20261223T183537Z-f83779` and leave
   answers, reviewer and date blank.
5. Take `group`, `selection_reason`, `warnings`, `tier1_flags`, `automated_checks` and `image_file`
   from the `f83779` sheet for all 40.
6. Add the column `figure_run_id` right of `image_sha256`, and rename `reviewed_on` to
   `review_completed`. Put the 9 unanswered rows first; both groups keep the report's order.
   This reordering caused the error in step 4.

**4. The row-order error (23 Dec).** By putting the 9 unanswered rows first, Claude broke the match
between the sheet's rows and the numbered figures in `index.html`. The reviewer worked down the page
and the sheet together, so the answers in the first 9 rows describe items 1 to 9 of the page, not
the studies named in those rows. The reviewer noticed that the study keys differed for items 4 to 6
and reported it. No key or hash in the sheet was wrong, and the 31 earlier rows came back unchanged.

- The 9 returned rows are not used as labelled. A draft made from them was withdrawn, and so were
  the questions Claude had raised from them.
- Items 1 to 8 had already been answered on 22 Dec, so the reviewer looked at them twice. Counting
  blanks as `yes`, the two passes agree in 49 of 56 answers and differ in 7, all in Q4 to Q6. The
  22 Dec answers stay the record.
- Item 9 is one of the 9 new studies. The reviewer confirmed that the ninth row describes it, so its
  answers were moved to the right row in step 5.

**5. `review-to-finish-v3.csv` (23 Dec).** The v2 sheet as sent, with the rows back in the
order of the `f83779` report's own `review.csv` and `index.html`. The only cells changed are those
of item 9: the answers and note from the returned sheet's ninth row, lower-cased, two blanks set to
`yes`, reviewer `BR` and date 2026-12-23. Items 11, 12, 18 to 22 and 40 stayed blank for the
reviewer.

**6. `final-review.csv` (30 Dec).** The reviewer returned the v3 sheet with the 8 studies answered and
the other 32 rows unchanged. Some `yes` answers were typed too. In those 8 rows only, `No`
was lower-cased, 24 blanks became `yes`, one typing error (`sunsure`) was read as `unsure`, and
reviewer `BR` and date 2026-12-30 were filled in. Notes are as typed. This is the final sheet.

The sheets of steps 1 to 3, 5 and 6 were checked by script against the files (23 and 30 Dec 2026):
every cell follows from the rules above.
Line endings differ: the withdrawn draft, the v3 sheet as sent and the final sheet use LF, the other CSV
files CRLF. The hashes are of the files as stored.

## Result

`make qc-review-check` on the final sheet, 30 Dec 2026, on the reviewer's Mac. Source: the command's
printed output; it also writes `review_summary.json` into the report's folder
(`$PROSTATEDX_DATA/qc_review_nonexpert/v1.2.0/20261223T183537Z-f83779/`). 31 studies were answered
from figures in `be05e9` and 9 from figures in `f83779`.

| Question | yes | no | unsure |
|---|---|---|---|
| Q1 images complete | 40 | 0 | 0 |
| Q2 outline is one shape | 33 | 7 | 0 |
| Q3 outline inside the crop box | 22 | 17 | 1 |
| Q4 outline changes gradually | 34 | 0 | 6 |
| Q5 T2W and ADC line up | 20 | 6 | 14 |
| Q6 outline free of fluid | 20 | 9 | 11 |
| Q7 missing diffusion data stays outside the outline | 32 | 8 | 0 |

The check also sorts the studies. A study can be in more than one of the last three groups:

| Group | Studies |
|---|---|
| every answer `yes` | 3 |
| a `no` that the study's own warning predicts | 11 |
| an answer that only an expert could settle (any `unsure`, or a `no` on Q2, Q4 or Q6) | 29 |
| a `no` that no warning predicts (Q3 or Q5) | 13 |

What the answers say:

- **Images (Q1).** No missing or broken picture in the 40 studies.
- **Outline shape (Q2).** The 7 `no` are exactly the 7 studies in the sample with a tier 1 per-slice
  flag (`SLICE_FRAGMENTS` or `SLICE_HOLES`). This is not independent confirmation for all of them:
  the sheet shows the flags, and only 2 of the 7 were answered before those flags existed.
- **Crop (Q3).** 6 `no` are masks that the crop really cuts, all with the warning. The other 11 have
  0 % of the mask outside the crop: they only touch its edge (last section).
- **Alignment (Q5).** Half of the studies are not a clear `yes`. Misalignment between T2W and
  diffusion images is known in this dataset (ADR-0013, sources). Nothing was corrected or excluded.
- **Fluid (Q6).** Bright areas inside the outline were seen in 9 studies and suspected in 11. Whether
  they are bladder, cysts or normal tissue needs an expert.
- **Missing diffusion data (Q7).** All 8 `no` carry the warning `PARTIAL_DWI_COVERAGE` or the tier 1
  flag `FILL_IN_GLAND`.

The sample is mostly flagged studies on purpose, so these shares do not describe the dataset. No study
was excluded because of the review. It does not show that an outline is on the prostate or that the
whole gland is inside the crop. That needs a radiologist (tier 3, not performed).

## Files

The sheets hold per-study answers, so they stay with the project's working files and not in git.
These SHA-256 hashes identify them:

| File | SHA-256 |
|---|---|
| `be53c7` sheet, Q1 and Q2 answered | `83ec49cd11b24f7101fca42f7ac959d9b0760ac15351aee8d3dafdf0f4bcedf4` |
| `be05e9` sheet, blank | `7edffe6bcd255aa1d6955d553e90acf700f9e973104d95eb4dda91a1b8726ec7` |
| Step 1 result (`merged-2026-12-22/review.csv`) | `feea12c795c649a3d8f4071a71f26251ab89883fed6839afbcc5c722e8f9c3e3` |
| `be05e9` sheet, Q3 to Q6 answered | `0613a89fe2c5fe6597dce4d82d47c1ef6ffc2874e3261458c96509816a5327b9` |
| `final-review.csv` of 22 Dec (step 2) | `af2854e1602d77d31e6a1d4ed92a148be6fa209d712a77b1617215afeb68eabb` |
| `f83779` sheet, blank | `35c8e4371a027543218c3127f397fea853b48bc435d76e9f27c4f3ec6553e6b6` |
| `review-to-finish-v2.csv` as sent (step 3) | `6913f549af2aceb11a380ca10f9a3f8db516afeb8be62905d535f5e62e2b3e7b` |
| `review-to-finish-v2.csv` as returned, first 9 rows mislabelled (step 4) | `93b6797d9d9dc017f83afbe37f95c6269406d6f17b1307b955dd92bba100cffd` |
| Draft made from the returned sheet, withdrawn (step 4) | `1292b69102e74a1a3cd97fb05c2556e7cd8ca654e87951a51d237137635685ef` |
| `review-to-finish-v3.csv` as sent (step 5) | `57959df60b0689ec612cdd9b6da6b1badc2ab042711cb376e545c23802d2142f` |
| `review-to-finish-v3.csv` as returned | `d1631cf4abd14780b86147f3f26dfdd1df8b8adbf7903014dd8b61863e9796b2` |
| `final-review.csv` of 30 Dec, **the final sheet** (step 6) | `dd7c59b047e0700b3fd1da69bcec638f4dcfa501a4e1d9e5adbfd64ea0b3f1ab` |

## How to read a Q3 "no"

Q3 asks whether the outline is inside the crop box. A `no` does not always mean that the crop cuts
the outline off. The contour is drawn along the outer edge of the mask's voxels and the box along
the outer edge of the crop's voxels. When the mask reaches the crop's first or last slice, the two
lines coincide in the sagittal and coronal views, and touching looks like crossing.

To see which it is, use `gland_fraction_outside` in `qc_table.csv`: 0 means that no voxel of the
mask is outside the crop. `CROP_TRUNCATES_GLAND` is raised above 1 %.

The crop of all 40 studies was recomputed from the published masks (`picai_labels` at `ce4a4723`)
with the pipeline's own geometry functions, and compared with the final sheet on 30 Dec 2026. Every
`no` is explained: the mask is either more than 1 % outside the crop, with the warning raised, or
wholly inside and touching the crop's first or last slice. The one `unsure` is also a mask that
touches. Every `yes` is a mask that is inside and touches nothing. The answers stay as given. Script
and output are in the project's working files, `qc-tier2/new-sample-2026-12-23/q3-crop-check/`
(`output.txt` SHA-256 `3e420e1dc42f8927f79a205afca9e5ed0818ac03697a263116605bc46d456ec3`).
