# Cost ledger

Hard budget **$500**; alert at **$350** (CLAUDE.md rule 11). Log every paid run here.

| Date | Job | GPU | Wall time | Cost (USD) | Run / link | Running total |
|---|---|---|---|---|---|---|
| 2026-12-30 | train gpu_timing @ 4b5e31c | L40S | 0.26 h | ~0.67 (0.26 h at list rates; dashboard figure to confirm) | gpu_timing/20261230T163133Z_4b5e31c | ~0.67 |
| 2026-12-30 | train gpu_timing @ 38b99cc | L40S | 0.03 h | ~0.08 (0.03 h at list rates; dashboard figure to confirm) | gpu_timing/20261230T181158Z_38b99cc | ~0.75 |
| 2026-12-30 | train mm_fold0 @ 38b99cc | L40S | 1.61 h | ~4.11 (list rates; dashboard figure to confirm) | mm_fold0/20261230T182413Z_38b99cc | ~4.86 |
| 2026-12-30 | train img_fold0 @ 38b99cc | L40S | 1.59 h | ~4.06 (list rates; dashboard figure to confirm) | img_fold0/20261230T182442Z_38b99cc | ~8.92 |
| 2026-12-31 | train mm_fold0 @ d1237c1 | L40S | 0.65 h | ~1.66 (list rates; dashboard figure to confirm) | mm_fold0/20261231T035303Z_d1237c1 | ~10.58 |
| 2026-12-31 | train img_fold0 @ d1237c1 | L40S | 0.64 h | ~1.64 (list rates; dashboard figure to confirm) | img_fold0/20261231T035303Z_d1237c1 | ~12.22 |
| 2026-12-31 | train mm_fold0_detach @ 9d71de9 | L40S | 0.65 h | ~1.66 (list rates; dashboard figure to confirm) | mm_fold0_detach/20261231T181139Z_9d71de9 | ~13.88 |
| 2026-12-31 | train img_fold0_detach @ 9d71de9 | L40S | 0.64 h | ~1.64 (list rates; dashboard figure to confirm) | img_fold0_detach/20261231T181139Z_9d71de9 | ~15.52 |
| 2026-12-31 | train mm_fold1-3 and img_fold1-3, first attempt, cancelled by Modal after the launching Mac lost contact (ADR-0015) | 6 × L40S | ~0.27 h each | ~4.10 (from start and cancel times at list rates; dashboard figure to confirm) | no result | ~19.62 |
| 2027-01-01 | train mm_fold1 @ 6980f93 | L40S | 0.66 h | ~1.69 (list rates; dashboard figure to confirm) | mm_fold1/20270101T022605Z_6980f93 | ~21.31 |
| 2027-01-01 | train img_fold1 @ 6980f93 | L40S | 0.58 h | ~1.48 (list rates; dashboard figure to confirm) | img_fold1/20270101T022622Z_6980f93 | ~22.79 |
| 2027-01-01 | train mm_fold2 @ 6980f93 | L40S | 0.64 h | ~1.64 (list rates; dashboard figure to confirm) | mm_fold2/20270101T022622Z_6980f93 | ~24.43 |
| 2027-01-01 | train img_fold2 @ 6980f93 | L40S | 0.64 h | ~1.64 (list rates; dashboard figure to confirm) | img_fold2/20270101T022622Z_6980f93 | ~26.07 |
| 2027-01-01 | train mm_fold3 @ 6980f93 | L40S | 0.64 h | ~1.64 (list rates; dashboard figure to confirm) | mm_fold3/20270101T022622Z_6980f93 | ~27.71 |
| 2027-01-01 | train img_fold3 @ 6980f93 | L40S | 0.64 h | ~1.64 (list rates; dashboard figure to confirm) | img_fold3/20270101T022622Z_6980f93 | ~29.34 |
