# E107: E102 + tuned library cosine, α 0.91, COCONUT candidates

Kaggle team _b, public leaderboard **0.178** (ref 59128102, submitted 2026-11-29 23:59 UTC, 15:59 Pacific). Row 16 of `submissions/submission_log.md`; screenshot in `results/leaderboard_evidence/cyril_team_b_submissions_e107.png`.

## What it is

Each candidate scores 0.91 × E102 Tanimoto + 0.09 × tuned cosine. The tuned cosine is Anees's E006 library search as E104 computed it: top-32 peaks on both sides, every reference spectrum of the candidate, library frequency prior removed. Candidates are the training-library structures within 15 ppm, plus COCONUT structures within 15 ppm of the query's median neutral mass. COCONUT copies of library structures are dropped, and COCONUT-only candidates have no spectra (cosine 0). α 0.91 is the repeated 5-fold cross-validated pick for 0.36 × Class 1 + 0.64 × `hide_true`, both with COCONUT; see the E107 section of the [member README](../../README.md#e107-e103-re-run-on-the-tuned-library-search-with-hide_true).

## What is in this folder

| File | What it is |
|---|---|
| `e107_sweep.py` | The experiment: sweeps α in the three conditions through the shared `evaluate()`, picks α by repeated 5-fold cross-validation, and checks its scores against E104 |
| `curve.csv`, `summary.txt`, `summary.json`, `alpha_sweep.png` | MRR@25 for each of the 37 α values in the three conditions |
| `selection.csv` | The cross-validated α for each objective, with paired bootstrap differences from the tuned cosine, E102 and E103 |
| `per_molecule.csv` | The true structure's rank for every molecule, α and condition, plus E103 as submitted (28,500 rows) |
| `lb_proxy/` | Leaderboard-proxy scores for three E107 settings (α 0.6, α 0.6 + COCONUT, α 0.91 + COCONUT): per-molecule ranks under Kaggle's matching rule (`.csv`), and Class 1, Class 2 and the five-point proxy with its intervals (`.json`) |
| `e107_scorer.py` | The submitted scorer, identical to the notebook's `scorer` cell |
| `e107_package.py` | Builds the Kaggle notebook and its metadata from `e107_scorer.py`, with the input hashes the notebook checks |
| `e107_holdout.py`, `package_check.txt` | Runs the notebook's scorer cell on the 250 holdout molecules and compares every rank with the sweep; its output |
| `casmi-cyril-e107.ipynb`, `kernel-metadata.json` | The notebook that produced the submission, pulled from Kaggle (version 1), with its Docker image digest |
| `casmi-cyril-e107.log` | The log of that Kaggle run |

The notebook holds the whole E107 scorer in its `scorer` cell. Its cell sources are identical to the copy built locally before the push; Kaggle serialises it differently, so the file bytes differ. The submission goes through the shared `make_submission`, whose `rank()` adds the COCONUT candidates.

The four scripts are unchanged copies of the ones that produced these files. `e107_scorer.py` needs only the team's `src/`. The other three import modules from a local working folder that is not in this repository (the leaderboard proxy, E104's helpers and saved scores, and each other), so here they record the run rather than re-run it.

## What is not in git

- `candidate_scores.csv` (5.8 MB): every candidate's E102 and cosine scores in the three conditions. Re-ranking it reproduces `per_molecule.csv`. It stays local because of its size.
- The notebook's `submission.csv`. On Kaggle the notebook sees only a 400-molecule stand-in test file; Kaggle re-runs it on the hidden test when scoring, so that file is not the scored submission.
- The unit tests for the sweep and the package, which import the same local modules.

## Inputs

E107 needed no new dataset. The notebook attaches four existing ones and stops if a file it uses differs from the local copy E107 was measured with:

| Dataset | File | SHA-256 |
|---|---|---|
| `mrcyrilgoud/casmi-cyril-weights` | `E102.pt` (same as `checkpoint_sha256` in `../E102/training.json`) | `0a71ab91df104e762290135962680b2a8e18e391ed816d2d6fdf7a3104adf054` |
| | `model_mlp.py` | `0e846e60dd6c909486960aa0486625f9864c76de98bb465fea93a91a51d6f991` |
| `mrcyrilgoud/casmi-cyril-ar-model` (E106's dataset) | `structures.parquet` (COCONUT, 471,132 structures) | `a34cdb93491c95c3f1dcff5f4bb3c2165cb89b522345e00237f1da86d063327b` |
| `mrcyrilgoud/casmiteamsrc` | `casmi_src/src/` (team source) | |
| `tngmai20042005/casmi26-offline-rdkit-2026033` | RDKit 2026.3.3 wheels | |

The notebook rebuilds its reference library at run time from the competition's `train.parquet`, so no competition data is stored here.

## Checks before submitting

- **Holdout:** the notebook's scorer cell, run on the 250 holdout molecules, gives exactly the sweep's rank for every molecule at α 0.91 in all three conditions: Class 1 0.8847, Class 1 + COCONUT 0.8779, `hide_true` + COCONUT 0.1700 (`package_check.txt`).
- **Local dry run:** on the Mac, against local copies of the four datasets and the 400-molecule `test.parquet`, the notebook built a valid submission.
- **Kaggle run (version 1):** 13 minutes on 4 CPUs (reference 642 s, scoring 75 s) with Python 3.13, RDKit 2026.03.3, pandas 2.3.3, numpy 2.1.3 and torch 2.11 CPU (`casmi-cyril-e107.log`). Its `submission.csv` for the 400 test molecules the notebook sees matches the local dry run: same top-1 for all 400, identical lists for 394.

## Result

| Pipeline | Class 1 | Class 2 | Leaderboard proxy | Public MRR@25 |
|---|---|---|---|---|
| E103 | 0.872 | 0 | 0.141 | 0.137 |
| **E107** | 0.871 | 0.180 | 0.193 | **0.178** |
| E106 | 0.749 | 0.585 | 0.291 | 0.291 |

Class 1 and Class 2 are the leaderboard proxy's scores on the 250 holdout molecules (Kaggle matching rule, test-matched weights). E107 is +0.041 over E103, about twice the ±0.02 public noise, and still 0.113 below E106, the team's best. The proxy column uses the five-point fit E107 was first scored with (0.162 × Class 1 + 0.290 × Class 2). The current seven-point fit, which adds Vrishin's two submissions (0.157 × Class 1 + 0.256 × Class 2), predicts 0.183. The public score is 0.005 below that and inside the 95% public range of 0.133–0.258. α was chosen on the same holdout molecules, so a proxy value slightly above the public score is expected.
