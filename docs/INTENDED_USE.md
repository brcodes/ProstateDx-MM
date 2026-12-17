# Intended use — ProstateDx-MM

> **Research use only.** ProstateDx-MM is a research prototype built on public, retrospective
> data. It is **not a medical device**, has **not been clinically validated**, has no
> regulatory clearance, approval or CE mark, and must not be used for diagnosis, biopsy
> decisions or any other patient care.

This page states what the software is *designed* to do, so that the evaluation, the hazard
analysis (`REGULATORY_NOTES.md`) and the model card (`MODEL_CARD.md`) can be judged against
it. It is written the way a manufacturer would write an intended-use statement, because that
is the exercise; writing it does not make the software fit for that use.

Status: **draft** (WS7). The statement is fixed before `sap-v1` so that the SAP tests the
claim written here, not a claim fitted to the results afterwards.

## 1. Intended-use statement (as it would read for a regulated product)

ProstateDx-MM is software that analyses a biparametric prostate MRI examination (axial T2W,
ADC and high-b-value diffusion-weighted images) together with the patient's age and serum PSA
to provide:

1. an estimated probability that the examination contains clinically significant prostate
   cancer (csPCa, defined as ISUP grade group ≥ 2 on histopathology);
2. a lesion detection map marking regions suspicious for csPCa, each with a confidence;
3. the prostate gland volume measured by the software and the PSA density derived from it.

It is intended to be used by **radiologists** reading prostate MRI, **as an adjunct** to their
own read, in men referred for MRI because of a raised PSA or other clinical suspicion of
prostate cancer, who have not had prostate cancer treatment. Its outputs are not intended to
be the sole basis for a biopsy decision or any other management decision.

## 2. Context of use

| Element | Designed for | Out of scope (not designed or evaluated for) |
|---|---|---|
| Patients | Adult men, biopsy-naïve or with prior negative biopsy, referred for MRI because of raised PSA or suspicion of PCa | Active surveillance follow-up; prior prostatectomy, radiotherapy, focal or hormonal therapy; staging of known cancer; recurrence; patients < 18 y |
| Images | 1.5 T / 3 T bpMRI with axial T2W, DWI (high b acquired or computable) and ADC, slice thickness ≤ 4 mm | Contrast-enhanced (DCE) sequences (ignored); endorectal-coil-specific behaviour not studied; non-axial-only acquisitions; scanners or vendors with no validated sequence map |
| Clinical inputs | Age (years); PSA in ng/mL (optional: the image-only path runs without it and says so) | Free PSA, PSA kinetics, PHI/4Kscore, family history, DRE, prior biopsy results (not used) |
| User | Radiologist trained in PI-RADS reading | Use by non-radiologists, by patients, or as an autonomous triage/rule-out tool |
| Setting | Secondary or tertiary care, reading workflow, PACS-integrated | Screening programmes, population triage, autonomous reporting |
| Output use | Second look and decision support during the read; volume and PSAD as measured quantities | Replacing PI-RADS assessment; deciding to omit biopsy without radiologist judgement |

## 3. Clinical pathway position

```
raised PSA / suspicion ─► bpMRI ─► radiologist read (PI-RADS) ─┬─► biopsy / no biopsy (MDT, urologist, patient)
                                       ▲                         │
                        ProstateDx-MM outputs (adjunct)          └─ PSA density is one input to this decision
```

The software sits beside the read, not before or after it. It does not change the pathway
and does not issue a recommendation to biopsy or not. Operating points (90 % / 95 %
sensitivity, fixed on development out-of-fold predictions; `docs/EVALUATION.md`) exist for
evaluation; a deployed product would have to justify any categorical output separately.

## 4. Why this would be a medical device if used clinically

- **EU (MDR 2017/745):** software intended to provide information used to take decisions for
  diagnostic purposes is a medical device. Under Annex VIII Rule 11 such software is class IIa,
  rising to IIb if the decisions may cause a serious deterioration of health or a surgical
  intervention, and to III if they may cause death or an irreversible deterioration. A missed
  csPCa or an unnecessary biopsy puts it at least in IIb; the final class would need a
  documented justification. It would also be a high-risk AI system under the EU AI Act because it is (a safety
  component of) a device needing notified-body assessment (see `REGULATORY_NOTES.md` §5).
- **US (FDA):** it analyses medical images, so it does not meet the first criterion for
  non-device clinical decision support software in section 520(o)(1)(E) of the FD&C Act; it is
  device software. Comparable products are regulated as *radiological computer-assisted
  detection and diagnosis software* (21 CFR 892.2090, class II, product code QDQ), for example
  Siemens Prostate MR AI (K241770). Product classification is a regulatory judgement; this is
  the author's reading, not advice.

## 5. What the evidence in this repository can and cannot support

| Claim | Supported by | Not supported |
|---|---|---|
| Discrimination of csPCa on retrospective Dutch PI-CAI data | Locked internal test, official PI-CAI fold 4, evaluated once per `docs/SAP.md` (WS5) | Prospective performance; performance at other sites, vendors or populations |
| Gland segmentation and detection of PI-RADS ≥ 4 lesions at another hospital | Prostate158 locked external test, image-only path (ADR-0007) | csPCa (ISUP ≥ 2) case-level validation at that site; any PSA-based output there |
| Value of PSA/PSAD over images alone | Pre-specified ablations on fold 4 (multimodal vs image-only vs clinical-only) | A claim of improved patient outcomes or of a benefit when used by radiologists |
| Comparison with radiologists | **None.** Routine PI-RADS is used only to stratify (hard rule 5) | Any "better than radiologists" statement |

A clinical claim would need, at minimum: a reader study (human–AI team performance, GMLP
principle 7), multi-vendor and multi-site validation in the intended population, prospective
or silent-mode evaluation, and a quality management system (`REGULATORY_NOTES.md`).

## 6. Required inputs and refusal behaviour

The service refuses (HTTP 422 with reason codes) rather than guesses when inputs fall
outside the designed context: missing or unmappable sequences, non-axial T2W, ADC/T2W field-of-
view mismatch, unknown ADC units, slices thicker than 4 mm, non-finite or constant images. The
reason codes are defined once in `prostatedx.preprocess.qc.Reason` and documented in
`docs/PREPROCESSING.md`; the serving contract is in `docs/DEPLOYMENT.md` (WS6). PSA in units
other than ng/mL is rejected unless explicitly converted; implausible PSA or age values are
rejected or flagged (exact ranges are fixed in the WS6 request schema).

## 7. Users must be told

Every API response, DICOM SR and the model card carry: the research-use-only notice; which
inputs were used (with or without PSA); QC warnings (e.g. computed HBV, converted ADC units,
unverified sequence map); the model version and hash; and that performance outside the
evaluated populations is unknown.
