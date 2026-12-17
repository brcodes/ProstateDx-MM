> **UNUSED (17 Dec 2026).** Not sent and not planned: Grand Challenge does not verify unaffiliated researchers, so the project makes no leaderboard submissions (ADR-0006). Kept for reference only.

# DRAFT — PI-CAI Open Development Phase: Testing leaderboard access request

> Status: **draft for B's review, not sent** (CLAUDE.md rule 13). Fill the bracketed fields.
> Per the post-challenge guidelines, a request goes to the organizers with "a brief supporting
> document (including contact details and the scope of their project)". The page does not name a
> channel; send it via the PI-CAI forum / contact on pi-cai.grand-challenge.org as directed there.

---

**Subject:** Request for Testing-leaderboard access — ProstateDx-MM (independent research project)

Dear PI-CAI organizers,

I am requesting access to submit one algorithm to the Open Development Phase – Testing
leaderboard.

**Contact.** [Full name], [affiliation or "independent researcher"], [email],
Grand Challenge username: [username].

**Project scope.** ProstateDx-MM is a non-commercial research project that detects clinically
significant prostate cancer (ISUP ≥ 2) from biparametric MRI (T2W, ADC, high-b DWI) combined with
the clinical information provided by the PI-CAI interface (patient age and PSA). The model
segments the prostate gland, derives gland volume and PSA density internally, and fuses these
with image features to produce a case-level likelihood and a lesion detection map in the PI-CAI
output format. It is trained only on the PI-CAI Public Training and Development Dataset, under
its CC BY-NC 4.0 license, and is not intended for clinical use.

**Evaluation protocol (pre-registered).**
- Development uses the official `picai_baseline` folds 0–3 for cross-validation. Fold 4 is held
  out as a locked internal test, unlocked only after a statistical analysis plan is frozen and
  tagged in our public repository.
- The Tuning leaderboard is used at most a few times as an end-to-end check of the container,
  never for hyperparameter search.
- We will make **exactly one** Testing-leaderboard submission: the frozen configuration retrained
  on all 1,500 public studies. We will report the result whatever it is, alongside the public
  baselines, and will not describe it as comparable to the PI-CAI AI ensemble trained on private
  data or to radiologists.

**Why the hidden cohort matters for us.** It is the only available independent test that pairs
bpMRI with PSA and histopathology across external sites, so it is the one place a multimodal
model can be assessed fairly.

**Code and documentation.** [repository URL, once public], including the statistical analysis
plan, data provenance and model card.

Thank you for maintaining the challenge and its post-challenge infrastructure.

Kind regards,
[Name]
