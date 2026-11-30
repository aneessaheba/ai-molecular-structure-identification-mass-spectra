# E106: autoresearch pair fp-0153 + rank-0128 (COCONUT candidates)

Kaggle team _b, public leaderboard **0.291** (ref 59072423, submitted 2026-11-28 22:44 UTC). Row 6 of `submissions/submission_log.md`; screenshot in `results/leaderboard_evidence/cyril_team_b_submissions_e106.png`.

## What is in this folder

| File | What it is |
|---|---|
| `experiment_fp_fp-0153.py` | Track A model code (fingerprint MLP with analogue search) at commit `859a154d16`, local branch `cyril/ar-fp` |
| `experiment_rank_rank-0128.py` | Track B model code (LambdaRank re-ranker) at commit `646ed6ade2`, local branch `cyril/ar-rank` |
| `ar_selection.json` | The pair: run ids, commits, DEV scores, candidate-table hash |
| `checksums.json` | SHA-256 of every file in the Kaggle dataset, including the weights |
| `casmi-cyril-e106.ipynb`, `kernel-metadata.json` | The notebook that produced the submission, pulled from Kaggle (version 2), with its Docker image digest |

Both code files are byte-identical to the copies packaged in the Kaggle dataset (`experiment_fp.py` and `experiment_rank_rank-0128.py` in `checksums.json`). The notebook's cell sources match the copy built locally before the upload; Kaggle serialises it differently, so the file bytes differ.

## What is not in git

The weights and the candidate table are too large for git and are ignored by `members/*/weights/`. They were pulled from Kaggle dataset `mrcyrilgoud/casmi-cyril-ar-model` (version 2, CC0) into `members/mrcyrilgoud/weights/E106/`:

| File | Size (bytes) |
|---|---|
| `model.pt` (Track A network and analogue-search bank) | 335,445,993 |
| `rank_state_rank-0128.pkl` (fitted LambdaRank state) | 31,907,289 |
| `structures.parquet` (COCONUT candidates, 471,132 structures) | 21,574,886 |

Verify a copy with SHA-256 against `checksums.json`. `model.pt` and the `.pkl` are pickles: hash them, do not load files from an untrusted source.

The notebook rebuilds its reference library at run time from the competition's `train.parquet`, so no competition data is stored here.

## Naming

The notebook ran as `mrcyrilgoud/casmi-cyril-ar` and was renamed `mrcyrilgoud/casmi-cyril-e106` on Kaggle afterwards. The dataset keeps the name `casmi-cyril-ar-model`.
