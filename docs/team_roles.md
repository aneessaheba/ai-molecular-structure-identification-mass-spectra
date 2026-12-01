# Team Roles & Contributions

**Team:** Project Group 1 (8 members)

## Kaggle Teams
Kaggle caps teams at 5, so we compete as two Kaggle teams. Both are graded together as one group and submit one report and one presentation.
Team names must use this exact format. The team leader renames the team on Kaggle under the competition's **Team** tab. Merge deadline: **Dec 7, 2026**.

| Kaggle team name | Members |
|---|---|
| GROUP_PROGRAMMING_01_a | Anees (leader), Yash, Srinidhi, Nikhil |
| GROUP_PROGRAMMING_01_b | Cyril (leader), Praveen, Vrishin, Prakhar |

Model assignments and instructions: [members/README.md](../members/README.md).

Every member contributes to the technical work, builds **2–3 model architectures**, submits to the leaderboard, and presents.

## Roles
| # | Name | GitHub | Primary Role | Models / Architectures |
|---|------|--------|--------------|------------------------|
| 1 | Anees Saheba Guddi | @aneessaheba | Team leader: shared pipeline, EDA, baseline, Kaggle submissions, ensemble, report, presentation | Library search (mass-only, cosine); ensemble |
| 2 | Cyril Goud Bhooma Goud | @mrcyrilgoud | Modeling | Spectrum→fingerprint MLP (binned; + neutral losses/metadata) |
| 3 | Nikhil Kanaparthi | @Nikikanaparthi21 | Modeling | Peak-set Transformer → fingerprint (+ losses/metadata tokens) |
| 4 | Prakhar Kumar Singh | @prakharsinghpersonal | Modeling | Contrastive spectrum–molecule retrieval (InfoNCE; hard negatives) |
| 5 | Praveen Seera | @Praveen-sud | Modeling | Pretrained DreaMS embeddings (similarity search; → fingerprint head) |
| 6 | Srinidhi Gowda Jayaramegowda | @Mrnidhi | Modeling | Spectral entropy similarity; LightGBM LambdaRank re-ranker |
| 7 | Vrishin Dharmesh Kunnatham Parambath | @Viki2183 | Modeling | Analog-search scorer; COCONUT candidate expansion (Class 2) |
| 8 | Yash Shevkar | @YashShevkar30 | Modeling | Analog modification enumeration; spectrum→SMILES transformer (Class 3) |

Suggested roles (from brief): team coordinator, data/environment processing, baseline modeling, experimentation, evaluation & Kaggle submissions, documentation/report, presentation.

## Contribution Table (for final report)
| Name | Responsibilities | Work Completed |
|------|------------------|----------------|
| Anees Saheba Guddi | Team leader; shared pipeline; EDA; baseline; report and presentation | Repository, preprocessing and validation harness; data exploration notebook; baselines E001 and E002; tuning sweeps E003–E006; team guide and task files; Kaggle submissions for team _a; integration of all members' work; report |
| Cyril Goud Bhooma Goud | Leader of Kaggle team _b; fingerprint models | Fingerprint MLPs E101 and E102; cosine blend E103; database-candidate pipeline E106 (best score from our own models, 0.291); follow-ups E107 and E112; automated search harness; baseline reproducibility audit; eight submissions |
| Nikhil Kanaparthi | Peak-set transformer | Transformer fingerprint models E201 and E202; found and corrected the peak-cleaning mismatch between training and validation; two submissions |
| Prakhar Kumar Singh | Contrastive retrieval | Dual-encoder InfoNCE model E301; same-formula hard-negative variant E302; blend study E303; nine unit tests; two submissions |
| Praveen Seera | Pretrained spectrum embeddings | DreaMS similarity search E401; DreaMS fingerprint head E402; blend study E403. Kaggle submissions of E401 and E402 pending |
| Srinidhi Gowda Jayaramegowda | Similarity measures and learning to rank | Entropy similarity E501 with variants E510 and E511; LightGBM LambdaRank re-ranker E502; baseline error study; unit tests; two submissions |
| Vrishin Dharmesh Kunnatham Parambath | Analog search and candidate expansion | Analog search E601; COCONUT preprocessing and candidate expansion E602 (0.235); leak-safe hidden-structure evaluation; two submissions |
| Yash Shevkar | Structure generation | Analog modification enumeration E701, E710, E711; spectrum-to-SELFIES transformer E702 (0.153); two submissions |
