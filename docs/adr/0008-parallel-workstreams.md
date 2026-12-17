# 0008 — Parallel workstreams: gates guard results and spend, not code

- Status: accepted
- Date: 2026-12-17
- Decided by: B ("push forward everything that can be pushed forward simultaneously, accepting
  sunk cost if a gate fails, without things getting messy")

## Context
The plan ran strictly phase by phase: no phase started before the previous gate passed. Much of
the work (I/O code, model code, evaluation code, serving, docs) only needs synthetic fixtures,
not the upstream gate's *result*, so strict sequencing left it idle while data downloaded.

## Decision
1. **Phases become workstreams** WS0–WS7 (same content and gates; Phase N = WSN, GATE N = gate of
   WSN). ADRs 0001–0007 keep their original "Phase/P" wording; this mapping applies.
2. **Gates guard results and spend, not code.** Code, tests, configs and docs may advance in any
   workstream whose *inputs* exist (synthetic fixtures count). What still waits for the upstream
   gate:
   - any reported number in `DATA.md`, `LABELS.md`, `RESULTS.md`, README or the model card;
   - GPU jobs beyond bring-up / hello-world (and every cost ask under hard rule 11);
   - the `sap-v1` tag, any test unlock (fold 4, Prostate158), and any release.
   All 13 hard rules are unchanged.
3. **Provisional work is labelled.** Anything built ahead of an unpassed upstream gate is marked
   *provisional* in `docs/STATUS.md` with the gate it depends on. If that gate fails, the
   dependent work is reworked or dropped, and the cost is logged in the rework / sunk-cost log.
4. **One tracker:** `docs/STATUS.md` (per-workstream % done, state, gate dependency, last update,
   dated gate log, sunk-cost log). The CLAUDE.md phase tracker becomes a pointer to it.
5. **One branch per workstream** (`ws1-labels`, `ws2-imaging`, …) off the default branch
   (`master`), merged through PRs, so parallel work stays reviewable. Each PR updates STATUS.md
   for its workstream. CI must be green before merge.

## Alternatives considered
- Keep strict sequencing: lowest rework risk, slowest; idle while waiting on data and GPU.
- Fully free-form parallel work: fastest, but results could leak upstream (e.g. numbers reported
  from unvalidated preprocessing) and the test locks would be easier to erode.

## Consequences
- Faster progress; some rework risk, made visible in STATUS.md instead of hidden.
- Reviewers can tell at a glance which code is provisional and why.
- `phase0-scaffold` should be merged to `master` before workstream branches start, so they share
  the scaffold.
