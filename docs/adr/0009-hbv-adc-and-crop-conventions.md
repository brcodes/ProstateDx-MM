# 0009 — HBV computation, ADC units and two-pass cropping

- Status: accepted
- Date: 2026-12-17
- Decided by: B (approved the HBV rule and the iterated two-pass crop, 17 Dec 2026)

## Context
- The plan (§2.3) says that when a DICOM study has no acquired high-b series, HBV is computed
  "by the same convention PI-CAI uses; verify against `picai_prep`". Checked against the
  installed `picai_prep` 2.1.13 source: `dcm2mha` only maps and converts series. It has no HBV
  computation and does not split multi-b DWI series. PI-CAI's HBV images are the acquired or
  scanner-computed high-b images (typically b ≥ 1400 s/mm²); no public PI-CAI code computes
  them from lower b-values. So "the PI-CAI convention" doesn't exist as code; we must choose.
- ADC maps come in different units by vendor/export (1e-6 mm²/s in PI-CAI MHA and Siemens;
  1e-3 mm²/s or mm²/s elsewhere). z-scoring per study hides scale, but QC ranges, the
  conformance comparison and any ADC threshold do not.
- The plan's two-pass inference crop (centre crop → gland model → re-centre) is biased when the
  first centre crop cuts the gland off: the predicted mask's centroid is pulled toward the crop.

## Decision
1. **HBV.** If any acquired b ≥ 1400 s/mm² image exists, use the highest one unchanged.
   Otherwise fit `ln S(b) = ln S0 − b·ADC` per voxel by least squares over all acquired
   b ≥ 50 s/mm² (b = 0 excluded to limit perfusion), clamp ADC ≥ 0, and extrapolate to
   b = 1400. Needs ≥ 2 such b-values, else `HBV_NOT_COMPUTABLE`. Computed HBV is flagged
   (`HBV_COMPUTED` warning; `hbv_source`, `hbv_fit_b_values` in the sidecar).
2. **ADC units.** Detect from the median of positive voxels: [100, 10 000] → 1e-6 mm²/s;
   [0.1, 10] → 1e-3 mm²/s; [1e-4, 1e-2] → mm²/s; otherwise reject (`ADC_UNITS_UNKNOWN`).
   Convert to 1e-6 mm²/s before resampling; record the detected unit (`ADC_UNITS_CONVERTED`).
3. **Two-pass crop, iterated.** Repeat "predict gland → re-centre" until the crop stops moving,
   at most 3 predictions (`max_gland_passes`). An empty first prediction keeps the centre
   crop and adds `GLAND_NOT_FOUND`.

## Alternatives considered
- HBV from the two highest b-values only (simpler, noisier); kurtosis/bi-exponential fits (need
  more b-values than most sites acquire). Including b = 0 in the fit (biases ADC upward).
- Target b = 2000 (closer to some PI-CAI acquisitions) instead of 1400 (PI-RADS v2.1 minimum
  recommended computed b-value and the most common PI-CAI value).
- Trust DICOM unit tags for ADC: vendors rarely fill them consistently.
- Strict two-pass (one re-centre): simpler, but fails exactly on the off-centre glands the
  gland-centred crop exists to fix.

## Consequences
- Training data (PI-CAI MHA) always has an acquired HBV; computed HBV only occurs in the
  DICOM/serving path and in conformance tests. The ProstateX conformance comparison will show
  how far computed HBV is from PI-CAI's HBV where both exist; report it as a bounded
  difference (GATE 2), not hide it.
- Prostate158 provides only b = 1000 DWI, so its HBV can't be computed by this rule (one
  b-value ≥ 50 left after excluding b = 0 is not enough, and none is ≥ 1400). How to feed it
  (b = 1000 as HBV with a documented shift, or image-only without HBV) is a separate WS5
  decision.
