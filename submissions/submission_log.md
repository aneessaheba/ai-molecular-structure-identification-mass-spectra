# Kaggle Submission Log (G.4 / G.6)

Submit regularly throughout the project. Save a screenshot of each notable result in `results/leaderboard_evidence/`.

| # | Date | Kaggle Team (_a/_b) | Member | Model / Experiment ID | Public LB Score | Private LB (if shown) | Notes | Screenshot |
|---|------|--------------------|--------|-----------------------|-----------------|-----------------------|-------|------------|
| 1 | 2026-11-15 | _a | Anees | Baseline (E002) | 0.135 | | Kaggle notebook `casmi26-library-search-baseline` v1, submission 58402677. Rank 4797 of 5345 at submission time. Local val was 0.879, so the validation set is far easier than the hidden test | |
| 1 | | | | Baseline (E002) | | | | |
| 2 | 2026-11-28 | GROUP_PROGRAMMING_01_a | YashShevkar30 | Model 1: analog enumeration + confidence gate τ=0.7 (E711) | 0.130 (below baseline 0.135) | | Kernel `yashshevkar30/casmi-yash-model1-analog-enum` v3, ref 59039219. Local normal 0.861, hide_true 0.207. Public score is lower than the local normal score, so the local validation set overstates the result | `results/leaderboard_evidence/yashshevkar30_model1.png` |
| 3 | 2026-11-28 | GROUP_PROGRAMMING_01_a | YashShevkar30 | Model 2: spectrum-to-SELFIES transformer, beam 25, 15 ppm filter (E702) | 0.153 (above baseline 0.135) | | Kernel `yashshevkar30/casmi-yash-model2-submit` v1, ref 59047225. Local hide_true MRR 0.034. Public score is +0.018 over the E002 baseline and above Model 1 (0.130) | `results/leaderboard_evidence/yashshevkar30_model2.png` |

## Summary (fill in for each Kaggle team; the report needs both)
| | GROUP_PROGRAMMING_01_a | GROUP_PROGRAMMING_01_b |
|---|---|---|
| Baseline score | 0.135 | |
| Best score (by course cutoff) | | |
| Improvement over baseline | | |
| Leaderboard rank / percentile | | |
