# Team B: Prakhar's remaining handoff

Account: **prakharsinghsjsu**. The user reports joining the competition/team.
Prakhar's assignment is E301/E302 contrastive spectrum–molecule retrieval. Vrishin's E601/E602
models and scores are separate contributions.

## Completed

- Full-data Kaggle T4 training and shared validation: E301 MRR@25 **0.648278**; E302 **0.610927**;
  rerun library **0.891360**. The hard-negative variant improved internal InfoNCE but worsened ranking.
- Frozen blend alpha=0 duplicates the library; no measured blend gain.
- Training outputs, both best weights, report, figure and executed training notebook saved and verified.
  Training **Version 2: Final metrics weights and handoff** contains the reusable weights/source/wheels ZIP.
- Both private offline inference **Save & Run All** tests succeeded on CPU with Internet OFF,
  producing **400 validated rows each**. Duplicate interactive draft sessions were stopped.

| Model | Completed notebook version | Runtime |
|---|---|---|
| E301 | [Version 1](https://www.kaggle.com/code/prakharsinghsjsu/casmi-prakhar-e301-offline-inference-verified?scriptVersionId=376035989) | 648.2 s |
| E302 | [Version 2](https://www.kaggle.com/code/prakharsinghsjsu/casmi-prakhar-e302-offline-inference-verified?scriptVersionId=376035921) | 669.5 s |

See [offline run evidence](results/2026-11-29_offline/README.md). Each saved Output tab contains submission.csv.
The titles were corrected after the uploaded E301/E302 files were placed under swapped notebook names.
Use these version-specific links to avoid choosing E302's old Version 1, which ran E301.

## Inputs and settings for either inference notebook

Attach **Enveda CASMI 2026 - Molecule ID From Mass Spectra** and **CASMI Prakhar Contrastive Training E301 E302,
Version 2 output**. Set **Accelerator None (CPU)** and **Internet OFF**. The notebook extracts the packaged
weights/source/wheels ZIP from the saved output. A separate private extracted-weights dataset is optional.
No GPU or retraining is needed for these inference tests. The notebook computes predictions from the
currently mounted test parquet rather than reusing a precomputed example CSV.

## Pending

The user explicitly requested **prepare and test only** until Cyril allocates Team B slots.
**No competition prediction was submitted**, and no public leaderboard score is available for these models.
After allocation, select the correct completed notebook version and submission.csv on Kaggle, then record the
actual score/screenshot. Five daily slots are shared by the team; old WhatsApp approvals for Vrishin do not
allocate Prakhar's slots. A 400-row example CSV does not establish hidden-test performance.

The contribution PR and final handoff remain pending. Do not rerun training merely to submit these weights.
Browser download attempts did not produce local inference CSV or executed-notebook copies; they remain saved
on Kaggle. Local inference notebooks are the upload source files.

## Message draft (not sent)

> Hi Cyril, my E301 and E302 contrastive models are trained and both private CPU/Internet-OFF saved inference
> runs succeeded, each generating 400 validated rows. Shared local MRR@25 is 0.648278 / 0.610927 versus the
> rerun library 0.891360; the blend selected alpha=0. The weights, report, figure and completed notebook
> versions are ready. Please allocate slots for the two required model submissions. I have not submitted
> predictions or used a team slot. My Kaggle username is prakharsinghsjsu.
