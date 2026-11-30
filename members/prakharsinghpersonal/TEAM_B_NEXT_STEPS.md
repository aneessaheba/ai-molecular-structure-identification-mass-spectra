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

## Kaggle submissions — November 29, 2026

The user confirmed that Cyril allocated two slots and explicitly requested both submissions.
Both succeeded for **GROUP_PROGRAMMING_01_b**: **E301 0.130 public**, **E302 0.125 public**.
Both are below the public library baseline 0.135. This supersedes the earlier prepare-and-test-only instruction.
See [official score evidence](results/2026-11-29_submission/README.md).

The contribution is pushed on `prakhar/contrastive-retrieval`; [PR #16](https://github.com/aneessaheba/ai-molecular-structure-identification-mass-spectra/pull/16)
is open for review. Anees reviews and merges; no team messages have been sent.

## Message draft (not sent)

> Hi Cyril, I submitted E301 and E302 using the two allocated Team B slots. Both succeeded, with public
> scores 0.130 and 0.125, below the team library baseline 0.135. Shared local MRR@25 was 0.648278 / 0.610927
> versus the same-run library 0.891360. The models, failure analysis, training evidence, official scores and
> screenshots are in PR #16 for Anees to review. E303 was not submitted because its blend selected alpha=0.
