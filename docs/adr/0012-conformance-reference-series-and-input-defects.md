# 0012 — Conformance: judge conversion on PI-CAI's series; report scan choice apart

- Status: accepted
- Date: 2026-12-20
- Asked for by: B. On the decision card B first chose to look for PI-CAI's rule. Once none
  fit, B wrote: "we could go with their choice as experts, and note it does not come from a
  hard rule". For the missing-slice study B chose "input defect, correctly rejected", named
  here. B then said "go for the prs".
- Amends: the pass criteria of the ProstateX DICOM↔MHA conformance test
  (`prostatedx.io.conformance`, PR #21), which were fixed before the first real run. **This is
  a change made after seeing failed runs.** It is recorded here, with both runs, so the change
  can be judged on its reasons.

## Context
- **What the test is for.** GATE 2 criterion 2 asks whether a hospital DICOM study read by the
  service becomes the same tensor the model was trained on from PI-CAI's MHA files (hard rule
  8: one preprocessing path). It is a check of conversion and preprocessing. It was never
  meant to check which scan a reader should choose when a sequence was acquired twice.
- **Run 1** (20 Dec 2026, Mac; 20 ProstateX studies, code at the PR #21 merge): 14 of 17
  compared studies conformed exactly and 3 failed on T2W voxel values with an identical grid.
- **Run 2** (20 Dec 2026, Mac; all 347 ProstateX studies, code `cae62ca`, report
  `$DATA/conformance/prostatex/report.json`):
  - 246 studies were compared, 223 conformed exactly (largest difference 0 on raw images and
    tensors) and 22 failed.
  - 21 of the failures are studies holding 2–3 `t2_tse_tra` series on the same grid, where
    PI-CAI's MHA was made from a different repeat than the one the reader selects.
  - The 22nd is `10655_1000671`. Its DICOM ADC series is rejected with `NON_UNIFORM_SLICES`.
    Checked against IDC v26 directly: the public series holds 18 instances with one 6 mm gap,
    the only incomplete series among the 353 ProstateX ADC series.
- **Run 3** (20 Dec 2026, Mac; code `19a76a5` with the PR #24 diagnostics; report received
  14:20 UTC) compared every repeat with the MHA:
  - In 53 compared studies with repeats, PI-CAI's series was the first acquired in 25, the
    last in 27 and a middle one in 1.
  - In 52 of 53, the repeats have the same ImageType and slice count.
- **Search for PI-CAI's rule (B's choice).** Candidate rules were committed (`4fe4fc3`,
  14:11 UTC) before run 3 arrived. A rule would be adopted only if it picked PI-CAI's series in
  every study. Scores against PI-CAI's pick, out of 53:

  | Rule | Agrees |
  |---|---|
  | First acquired | 25 |
  | Last acquired | 27 |
  | SeriesNumber as text | 23 |
  | Our reader (picai_prep tie-breakers, then last acquired) | 32 |
  | SeriesInstanceUID as text (added after the position counts were seen, scored once) | 30 |

  The first four were pre-registered. No rule fits. Neither the ProstateX documentation nor
  the PI-CAI forum threads checked on 20 Dec 2026 say how repeats were chosen. So PI-CAI's
  pick is a curated choice, whether by a person or by file order in their archive, and no
  rule lies behind it that a reader could reproduce.

## Decision
1. **Reference series.** For a study with repeated T2W series, PI-CAI's series is the one
   repeat whose voxels equal the MHA T2W exactly: same grid and largest absolute difference 0
   (`matches_mha` in the `t2w_repeats` diagnostic; the looser pass tolerance is shown as
   `within_tolerance` and never picks the reference, so a small conversion error cannot
   choose it). An exact voxel match on the wrong series cannot happen by chance. In run 3
   all 53 matching repeats were exact (difference 0).
2. **Conversion is judged on the reference series.**
   - If the reader selected it, nothing changes.
   - If the reader selected another repeat, the study is compared again with the reference
     series in place of the reader's, under the unchanged tolerances. The study's verdict is
     that comparison (`judged_on: "picai_series"`). The reader's own comparison is kept in the
     report under `selected_series`.
   - If the reader's repeat sits on another grid than PI-CAI's, the study used to be left
     unmatched. It is now compared on PI-CAI's repeat, but only when the published ID map
     confirms the development study.
   - If no single repeat matches the MHA, nothing changes and the study is judged on the
     reader's selection, as before.
3. **Scan choice is reported apart and is never a pass condition** (`summary.selection`).
   Agreement of the reader's pick with PI-CAI's curated pick (32 of 53 in run 3) is a known
   limitation. DEPLOYMENT.md and the model card cite it from the clean official run (32 of 54; see Result).
   That run's denominator also includes studies whose reader-selected repeat sits on another
   grid than PI-CAI's (compared on PI-CAI's repeat when the ID map confirms the study; one
   such study in run 2), so its figure can differ slightly from run 3's 32 of 53. The service flags repeated T2W so a
   person confirms the scan (separate PR).
4. **Named input defects.** `KNOWN_INPUT_DEFECTS` lists, one by one, studies whose public
   DICOM copy is itself defective. Its only entry is `10655_1000671` (ADC: 18 of 19 slices in
   IDC v26). Such a study is reported as `input_defect`, outside the pass count. That holds
   only while its failure is exactly the recorded one: the reader rejects that sequence with
   the recorded code, and every other sequence conforms. Any other failure still fails. This
   rule, too, was written after seeing the data, which is why it names the study rather than
   a class of failures.
5. **Unchanged:** every tolerance, every other pass check, development-fold-only matching, and
   the fold-4 refusal before any voxel is read (PR #26).

## Alternatives
- **Keep the rule and record the failure.** No rule changes after seeing data, but GATE 2
  would carry a failure that no reader can fix, because the reference choice follows no rule.
- **Adopt a pick rule fitted to these data**, e.g. "first acquired" for a subset. Rejected:
  that is tuning on the test, and no rule scored near 53 of 53 anyway.
- **Exclude studies with repeats entirely.** Rejected: it would throw away 21 studies that
  conform exactly once the same scan is compared, and hide the selection finding.

## Result (clean official run)
Run 4 (20 Dec 2026, Mac, all of ProstateX; code `a90a9bc` = PR #28 merge, `git_dirty: false`;
`$DATA/conformance/prostatex/report.json`, sha256
`fe672c2b949398d0192694f7c0b6c6ac097bff48f30496f9863f3c4ee4b7fddb`) **passed** every
pre-specified check with tolerances unchanged:
- 347 study folders: 246 compared with a development-fold study, 98 unmatched, 2 without
  `t2_tse_tra`, 1 named input defect (`10655_1000671`, failing exactly as recorded). 61 studies
  that the ID map places in fold 4 were refused from headers before any voxel read.
- Of the 246: 245 conform exactly (largest difference 0 on raw T2W, ADC, HBV and on the
  preprocessed tensors; grid deltas 0), 1 is rejected identically by QC on both paths
  (`10715_1000731`, `FOV_MISMATCH`), 0 fail, 0 needed the one-voxel "explained" class.
- Scan choice, reported apart: 54 compared studies have repeated T2W series with one exact
  match; the reader selected PI-CAI's series in **32 of 54**, and 22 were judged on PI-CAI's
  series. PI-CAI's pick was the first acquired in 26, the last in 27, in between in 1. The
  denominator is 54, not run 3's 53, because the study whose reader-selected repeat sits on
  another grid is now compared (decision 2). Rule scores out of 54, from the report's
  `summary.t2w_repeats.pick_rules` (the in-code variants, all applying picai_prep's
  tie-breakers before the order rule except the first two): first acquired 26, last acquired
  27, tie-breakers then SeriesNumber as text 30, tie-breakers then first acquired 32, our reader
  (tie-breakers then last acquired) 32. Run 3's table above was scored offline on plain
  variants (no tie-breakers), so its SeriesNumber-as-text 23 is not the same rule.

## Consequences
- The test now answers the question GATE 2 asks. Scan choice is a separately reported number,
  and the service makes it visible per study instead of guessing silently.
- The next official run must come from a clean tree (`git_dirty: false`). Its report, not the
  three runs above, is what GATE 2 cites.
- Adding a study to `KNOWN_INPUT_DEFECTS` needs evidence from the public archive and B's
  agreement, recorded as an amendment to this ADR.
