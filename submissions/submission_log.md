# Kaggle Submission Log (G.4 / G.6)

Submit regularly throughout the project. Save a screenshot of each notable result in `results/leaderboard_evidence/`.

| # | Date | Kaggle Team (_a/_b) | Member | Model / Experiment ID | Public LB Score | Private LB (if shown) | Notes | Screenshot |
|---|------|--------------------|--------|-----------------------|-----------------|-----------------------|-------|------------|
| 1 | 2026-11-15 | _a | Anees | Baseline (E002) | 0.135 | | Kaggle notebook `casmi26-library-search-baseline` v1, submission 58402677. Rank 4797 of 5345 at submission time. Local val was 0.879, so the validation set is far easier than the hidden test | |
| 1 | | | | Baseline (E002) | | | | |
| 2 | 2026-11-28 | GROUP_PROGRAMMING_01_a | YashShevkar30 | Model 1: analog enumeration + confidence gate τ=0.7 (E711) | 0.130 (below baseline 0.135) | | Kernel `yashshevkar30/casmi-yash-model1-analog-enum` v3, ref 59039219. Local normal 0.861, hide_true 0.207. Public score is lower than the local normal score, so the local validation set overstates the result | `results/leaderboard_evidence/yashshevkar30_model1.png` |
| 3 | 2026-11-28 | GROUP_PROGRAMMING_01_a | YashShevkar30 | Model 2: spectrum-to-SELFIES transformer, beam 25, 15 ppm filter (E702) | 0.153 (above baseline 0.135) | | Kernel `yashshevkar30/casmi-yash-model2-submit` v1, ref 59047225. Local hide_true MRR 0.034. Public score is +0.018 over the E002 baseline and above Model 1 (0.130) | `results/leaderboard_evidence/yashshevkar30_model2.png` |
| 2 | 2026-11-27 | _b | mrcyrilgoud | E103: E102 fingerprint MLP + library cosine, α 0.2 | 0.137 | | Kaggle ref 59022000; notebook `mrcyrilgoud/casmi-cyril-e103` v1 (CPU, internet off, 13 min). Public rank 5,522 of 6,150 on Nov 27. Local validation 0.8955; candidates come only from training structures, so Class 2/3 test molecules score 0 | [Submissions page](../results/leaderboard_evidence/cyril_team_b_submissions.png) |
| 3 | 2026-11-27 | _b | mrcyrilgoud | E102: fingerprint MLP + neutral losses + metadata (no library cosine) | 0.098 | | Kaggle ref 59037487, submitted 06:01 UTC Nov 28 (Nov 27 Pacific); notebook `mrcyrilgoud/casmi-cyril-e102` v1 (CPU, internet off, 12 min), same as the E103 notebook with only `EXPERIMENT` changed. Local validation 0.4710. Below E103 as expected for the fingerprint model alone; team best stays 0.137 | [Submissions page](../results/leaderboard_evidence/cyril_team_b_submissions.png) |
| 4 | 2026-11-27 | _b | mrcyrilgoud | E101: binned-spectrum fingerprint MLP (no library cosine) | 0.089 | | Kaggle ref 59038326, submitted 06:26 UTC Nov 28 (Nov 27 Pacific); notebook `mrcyrilgoud/casmi-cyril-e101` v1 (CPU, internet off, 12 min), same as the E103 notebook with only `EXPERIMENT` changed. Local validation 0.4188. Below E102 (0.098), matching the local order: neutral losses and metadata helped; team best stays 0.137 | [Submissions page](../results/leaderboard_evidence/cyril_team_b_submissions.png) |
| 5 | 2026-11-27 | _b | mrcyrilgoud | Baseline (E002): library search, greedy cosine | 0.135 | | Kaggle ref 59040129, submitted 07:05 UTC Nov 28 (Nov 27 Pacific); notebook `mrcyrilgoud/casmi-cyril-baseline` v1 (CPU, internet off, 10 min), the repo's `kaggle/library_search_baseline` notebook unchanged. Same score as team _a's baseline. E103 is +0.002 over it, inside leaderboard noise; both pick the same top-1 for all 400 test molecules | [Submissions page](../results/leaderboard_evidence/cyril_team_b_submissions.png) |
| 6 | 2026-11-28 | _b | mrcyrilgoud | E106: autoresearch pair fp-0153 + rank-0128 (fingerprint MLP with analogue search + LambdaRank re-ranker), COCONUT candidates | 0.291 | | Kaggle ref 59072423, submitted 22:44 UTC Nov 28; notebook `mrcyrilgoud/casmi-cyril-e106` v2 (CPU, internet off, 16 min; run as `casmi-cyril-ar`, renamed on Kaggle afterwards) with dataset `mrcyrilgoud/casmi-cyril-ar-model` v2. First submission that also ranks database candidates (COCONUT, 471,132 structures), so test molecules outside the training library can score. Public rank 4,559 of 6,233 on Nov 28. Local holdout (Kaggle matching rule, test-matched weights): Class 1 0.749 (E103: 0.872), Class 2 0.585 (E103: 0). +0.154 over E103; new team best | [Submissions page, E106 at top](../results/leaderboard_evidence/cyril_team_b_submissions_e106.png) |

## Summary (fill in for each Kaggle team; the report needs both)
| | GROUP_PROGRAMMING_01_a | GROUP_PROGRAMMING_01_b |
|---|---|---|
| Baseline score | 0.135 | |
| Best score (by course cutoff) | | |
| Improvement over baseline | | |
| Leaderboard rank / percentile | | |
| Baseline score | | 0.135 (E002 notebook, row 5) |
| Best score (by course cutoff) | | 0.291 (E106, row 6; as of 2026-11-28) |
| Improvement over baseline | | +0.156, well outside the ±0.02 public-LB noise; it comes from ranking database candidates for molecules outside the training library (E103, the best train-only entry, was +0.002) |
| Leaderboard rank / percentile | | 4,559 of 6,233 teams on 2026-11-28, ahead of 26.9% (was 5,544 of 6,173 with E103 on 2026-11-27) |
