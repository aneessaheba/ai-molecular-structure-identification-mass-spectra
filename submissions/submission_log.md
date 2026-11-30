# Kaggle Submission Log (G.4 / G.6)

Submit regularly throughout the project. Save a screenshot of each notable result in `results/leaderboard_evidence/`.

| # | Date | Kaggle Team (_a/_b) | Member | Model / Experiment ID | Public LB Score | Private LB (if shown) | Notes | Screenshot |
|---|------|--------------------|--------|-----------------------|-----------------|-----------------------|-------|------------|
| 1 | | | | Baseline (E002) | | | | |
| 7 | 2026-11-29 | _a | Srinidhi | Model 1: entropy similarity (E501) | 0.134 | | Kaggle ref 59146279, submitted 07:39 UTC Nov 30 (Nov 29 Pacific); notebook `yeeeettt/casmi26-e501-entropy-similarity` v1 (CPU, internet off, 12 min). Local validation 0.929. 0.001 under the baseline (0.135), which is inside leaderboard noise. Candidates come only from the library, so test molecules that are not in it score 0, and ranking the library candidates better gains nothing there | [Submissions page](../results/leaderboard_evidence/srinidhi_entropy_ranker.png) |
| 8 | 2026-11-29 | _a | Srinidhi | Model 2: LightGBM ranker, 15 features (E502) | 0.133 | | Kaggle ref 59146311, submitted 07:40 UTC Nov 30 (Nov 29 Pacific); notebook `yeeeettt/casmi26-e502-lightgbm-ranker` v1 (CPU, internet off, 12 min), weights from the private dataset `casmi-srinidhi-weights`. Local validation 0.911. Below Model 1, the same order as on local validation. Same limit as Model 1: it only ranks library candidates | [Submissions page](../results/leaderboard_evidence/srinidhi_entropy_ranker.png) |

## Summary (fill in for each Kaggle team; the report needs both)
| | GROUP_PROGRAMMING_01_a | GROUP_PROGRAMMING_01_b |
|---|---|---|
| Baseline score | | |
| Best score (by course cutoff) | | |
| Improvement over baseline | | |
| Leaderboard rank / percentile | | |
