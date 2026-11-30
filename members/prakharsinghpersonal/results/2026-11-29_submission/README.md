# Official Kaggle results — November 29, 2026 (Pacific)

Both submissions succeeded for **GROUP_PROGRAMMING_01_b** under **prakharsinghsjsu**, after the user confirmed
Cyril allocated two slots. These are official public scores, separate from the shared local validation.

| Model | Saved version | Local MRR@25 (250 molecules) | Public score | Against public baseline 0.135 |
|---|---|---|---|---|
| [E301](https://www.kaggle.com/code/prakharsinghsjsu/casmi-prakhar-e301-offline-inference-verified?scriptVersionId=376035989) | 1 | 0.648278 | **0.130** | -0.005 |
| [E302](https://www.kaggle.com/code/prakharsinghsjsu/casmi-prakhar-e302-offline-inference-verified?scriptVersionId=376035921) | 2 | 0.610927 | **0.125** | -0.010 |

The successful submission reruns used the saved CPU/Internet-OFF notebooks and submission.csv.
The earlier example runs produced 400 validated rows each. The hidden-test row count is not exposed here.
No private score was shown. The team best remains Cyril E106 at 0.291; these models did not improve it.
E302 is also below E301 on the public score, matching their local ordering. The size of the local/public
gap confirms that the easy library-covered validation set is not a public-score estimate. Candidate-library
coverage and objective/feature choices remain possible causes, rather than isolated causal conclusions.
E303's frozen alpha=0 duplicates the same-run library baseline and was not submitted.

[Competition submissions](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/submissions) · [Review PR #16](https://github.com/aneessaheba/ai-molecular-structure-identification-mass-spectra/pull/16)

![Both official public scores](../../../../results/leaderboard_evidence/prakharsinghpersonal_E301_E302.jpg)

Per-model detail screenshots are in results/leaderboard_evidence/prakharsinghpersonal_E301.jpg and E302.jpg.
verification.json records the exact saved version IDs and screenshot hashes. The displayed notebook titles
are taken from the submitted versions; E302's Version 1 was an older E301 test, so E302 used Version 2.
Final-score selection is controlled by the team leader and was not changed. No team messages were sent.
