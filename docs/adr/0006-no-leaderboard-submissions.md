# 0006 — No PI-CAI leaderboard submissions; Prostate158 is the external test

- Status: accepted (supersedes the independent-evaluation part of 0001)
- Date: 2026-12-17

## Context
The original plan sought independent evaluation from the PI-CAI hidden cohorts on Grand
Challenge: a few tuning-leaderboard checks and one testing-leaderboard submission, the latter by
request. Grand Challenge verifies accounts before allowing algorithm submissions, and the author
is an unaffiliated researcher, so verification and therefore any submission is not available.

## Decision
- Make **no** PI-CAI tuning- or testing-leaderboard submissions, and send no access request.
- The evidence is (1) the **locked internal test, official fold 4**, and (2) **Prostate158 as the
  main external test** (no longer a fallback): Charité Berlin, Siemens 3T, 158 studies,
  image-only path because it has no PSA. Both are locked by `prostatedx.utils.test_lock` and
  evaluated once per the SAP tagged `sap-v1`.
- Keep the **Grand Challenge-format container** as an optional artifact. It follows the PI-CAI
  `/input`→`/output` interface and is tested locally on development-fold fixtures only; it is
  never submitted.
- PI-CAI public-baseline hidden-cohort numbers may be cited as context, never as a head-to-head
  comparison. Public baseline weights, if licensed, are run locally on fold 4 and Prostate158.

## Alternatives considered
- Request access anyway: blocked by account verification.
- Find an affiliated collaborator to submit: adds a dependency and authorship questions; can be
  revisited later without changing the code, since the container exists.
- Another external cohort with PSA: none public, non-overlapping and histology-backed (plan §1.6).

## Consequences
- The multimodal (PSA) gain is measured only on fold 4; the external test checks the image-only
  path under site shift. Prostate158 CIs will be wide (n = 158) and its labels follow a different
  convention, so the SAP must fix the case-label derivation before unlock.
- Fewer external dependencies and no waiting on access decisions in Phase 0.
- The draft access request is kept in `docs/access/` marked unused.
