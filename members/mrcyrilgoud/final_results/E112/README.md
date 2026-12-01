# E112: fused fingerprint models with a PubChem documentation prior and candidate channel

Kaggle team _b, public leaderboard **0.282** (ref 59138645, submitted 2026-11-30 04:18 UTC, 20:18 Pacific on November 29). Row 17 of `submissions/submission_log.md`. It scored 0.009 below E106 (0.291), about one molecule of the 124 public ones, so the team's best stays E106.

## What it is

E112 is our own pipeline with three ideas from the public 0.5 Kaggle notebooks, re-implemented in our code. It uses only those notebooks' public *data* (PubChem documentation counts and a PubChem structure tier), none of their trained models.

| Piece | What it does |
|---|---|
| Base fusion | z(Track A + Track B) + z(Vrishin's E602 analog search), over the training library plus COCONUT (471,132 structures) within 15 ppm. Track A is `fp-e114-decoys`, Track B is `rank-0136` refitted on its DEV scores. The analog search is `members/Viki2183/model_analog_coconut.py`, byte-identical to the dataset's copy |
| Documentation prior | The top 60 re-ordered by z(fused) + 0.10 × pop, where pop = ln(1 + PubChem substances) + ln(1 + PubMed articles) from `dmitriigluzdov/casmi26-pubchem-popularity-prior` |
| PubChem channel | PubChem structures within 10 ppm that neither the training library nor COCONUT holds, scored by Track A's fingerprint model + 0.15 × pop. The best 5 take ranks 2, 4, 6, 8, 10 (1, 3, 5, 7, 9 when the first leads the second by 1.0). None enter when the best library cosine is at least 0.7 |
| Tautomer dedup | One slot per tautomer-canonical InChIKey14, the identity Kaggle scores |

**Track A network (E114).** `fp-e114-decoys` is fp-0158's network fine-tuned for 6 epochs at learning rate 3e-4 on a Colab T4. It adds a listwise loss (weight 0.05) against up to 4 PubChem structures within 3 ppm of each training structure: its 2 best-documented and 2 random ones. A control run without the decoys was trained the same way. On DEV, `dev3_in_db` rose from 0.6101 (fp-0158) to 0.6243 (decoys) and 0.6284 (control). Through E112 on the holdout, only the decoy network helped: +0.0070 [+0.0007, +0.0139] on the proxy, control −0.0001. Each is one seed (`e114/compare.txt`, `e114/dev_eval.txt`).

## What is in this folder

| File | What it is |
|---|---|
| `e112_scorer.py` | The E112 scorer: fusion, prior, channel and dedup. The notebook imports it from the dataset |
| `experiment_fp_fp-e114-decoys.py` | Track A model code (the dataset's `experiment_fp.py`): fp-0158's code at commit `db7db1c01d` (local branch `cyril/ar-fp`) plus the E114 fine-tuning switches |
| `experiment_rank_rank-0136.py` | Track B model code (LambdaRank re-ranker) at commit `055baa3160`, local branch `cyril/ar-rank` |
| `ar_selection.json` | The pair: run ids, commits, DEV scores, candidate-table hash |
| `checksums.json` | SHA-256 of every file in the Kaggle dataset, including the weights |
| `casmi-cyril-e112.ipynb`, `kernel-metadata.json` | The notebook that produced the submission, pulled from Kaggle (version 5), with its Docker image digest |
| `casmi-cyril-e112.log` | The log of that Kaggle run |
| `e112_package.py` | Builds the Kaggle dataset and notebook (refits rank-0136 on the network's DEV scores) |
| `e112_offline.py`, `offline.txt`, `variants.csv` | Each piece measured on the 250 holdout molecules from saved candidate scores, for the submitted network |
| `e112_holdout.py`, `holdout_class1.csv`, `holdout_class1.txt`, `holdout_class1_pd233.txt` | The packaged scorer, built as the notebook builds it, on the 250 holdout molecules (Class 1), with everything off and as submitted; the second text file is the same run under Kaggle's pandas 2.3.3 |
| `e112_expect.py`, `expected_lb.txt` | Expected public score before submitting |
| `e114/` | The network's fine-tune: decoy builder, Colab training driver, holdout scoring and comparison scripts, with their outputs (`decoys.json`, `train.log`, `dev_eval.txt`, `compare.txt`) |
| `lb_proxy/` | After the score: per-molecule holdout tables for E112 as submitted (`E112.csv`), without prior, channel and dedup (`E112_core.csv`) and with the truths' documentation redrawn as on the test (`E112_doc_stress.csv`); the two scripts that wrote them; and the leaderboard proxy's test-like check on all three (`test_like.txt`) |

`e112_scorer.py`, the two experiment files and `ar_selection.json` are byte-identical to the copies in the Kaggle dataset (see `checksums.json`). So is Vrishin's `model_analog_coconut.py` in his member folder. The six harness modules the dataset also holds (`candidates.py`, `combine.py`, `config.py`, `evaluate.py`, `kaggle_scorer.py`, `prepare.py`) are not copied here. They match the autoresearch repository at commit `77c2fbc`, which is not part of this repository.

The notebook's cell sources are identical to the copy `e112_package.py` builds; Kaggle serialises it differently, so the file bytes differ. The scripts are copies of the ones that produced these files, with one later relabel in them and in their outputs: the base row is called "base fusion". The paths the scripts read its saved scores from keep the local folder's original name. `e112_scorer.py` needs only the team's `src/`, the autoresearch harness modules and the dataset. The other scripts import modules from a local working folder that is not in this repository (the leaderboard proxy, E110's PubChem channel scripts and the saved holdout scores), and some hard-code that machine's repository path, so here they record the run rather than re-run it.

Three texts inside the uploaded files are out of date, and are left as uploaded:

- The docstring of `e112_scorer.py` names fp-0158 as Track A. The scorer loads whichever `experiment_fp.py` and `model.pt` the dataset holds, and the dataset holds `fp-e114-decoys` (`ar_selection.json`, `checksums.json`).
- `ar_selection.json` (`public_data`) and the dataset description list `ahmedberatozer/casmi26-pubchem-tier`. The submitted notebook does not attach it: the tier arrays come from the `casmi26-pubchem-tier/` folder of `dmitriigluzdov/casmi26-pubchem-popularity-prior`, and attaching both gave two `pc_mass.npy` files (run v1 failed on that).
- `ar_selection.json` names the fine-tune script as `personal_work/e114_finetune.py`; its copy here is `e114/e114_finetune.py`.

## What is not in git

The weights and the candidate table are too large for git and are ignored by `members/*/weights/`. They are in `members/mrcyrilgoud/weights/E112/`, copied from the local package uploaded as Kaggle dataset `mrcyrilgoud/casmi-cyril-e112-model` (version 1, private, CC0); their SHA-256 match `checksums.json`:

| File | Size (bytes) |
|---|---|
| `model.pt` (Track A network and analogue-search bank) | 335,446,185 |
| `rank_state_rank-0136.pkl` (fitted LambdaRank state) | 37,267,602 |
| `structures.parquet` (COCONUT candidates, 471,132 structures; the same file as E106's) | 21,574,886 |

`model.pt` and the `.pkl` are pickles: hash them, do not load files from an untrusted source.

Also kept out:

- E114's decoys (`decoys.npz`, 307 MB) and start network (`fp-0158_net.pt`, 81 MB).
- The holdout candidate-score tables (about 8 MB per network).
- The PubChem channel rows from E110.
- The notebook's `submission.csv`. On Kaggle the notebook sees only a 400-molecule stand-in test file, and Kaggle re-runs it on the hidden test when scoring, so that file is not the scored submission.

The notebook rebuilds its reference library at run time from the competition's `train.parquet`, so no competition data is stored here.

## Inputs

| Dataset | What the notebook uses |
|---|---|
| `mrcyrilgoud/casmi-cyril-e112-model` (version 1) | The 16 files in `checksums.json`; the notebook stops if any differs |
| `dmitriigluzdov/casmi26-pubchem-popularity-prior` (public) | `pool_popularity.csv` (documentation of 710,701 structures) and `casmi26-pubchem-tier/` (105,875,489 PubChem structures; the channel skips the 721,029 InChIKey14s of the training library and COCONUT) |
| `mrcyrilgoud/casmiteamsrc` | `casmi_src/src/` (team source) |
| `tngmai20042005/casmi26-offline-rdkit-2026033` | RDKit 2026.3.3 wheels |

Only the team dataset is hash-checked; the public datasets are used as attached.

## Checks before submitting

All holdout numbers are on the 250 holdout molecules, with Kaggle's matching rule and test-matched weights. The proxy is 0.157 × Class 1 + 0.256 × Class 2, the seven-point fit at the time. Intervals are 95% paired bootstrap intervals over molecules.

- **Each piece** (`offline.txt`). The base fusion (its first row) is 0.900 / 0.661, proxy 0.311. The pieces change it as follows:
  - Prior 0.10 alone: +0.034.
  - Channel alone: −0.010.
  - Dedup: 0.
  - All three, as submitted: 0.929 / 0.750, proxy **0.338**, +0.028 [+0.020, +0.036].

  The holdout truths are far better documented than test structures, so the prior's gain is optimistic:
  - With each truth's documentation set to its list's median, E112 falls to 0.287.
  - With the truths' documentation drawn from public-library compounds, the prior adds +0.015.
  - Drawn from random COCONUT natural products, it costs −0.013.
- **The packaged scorer** (`holdout_class1.txt`). Built from the package as the notebook builds it, with everything off and as submitted. Class 1 goes 0.9001 → 0.9296, and 27 molecules change rank. Under pandas 2.3.3, Kaggle's version, all 500 ranks are identical (`holdout_class1_pd233.txt`).
- **Local dry run.** Against a local mirror of the Kaggle inputs, on 20 test molecules, the notebook built a valid submission.
- **Expected public score** (`expected_lb.txt`). Paired with E106 on simulated public boards:
  - 0.34–0.39 if the truths are documented like public-library compounds and 0–20% of the test is reachable only through PubChem.
  - About 0.31 if they are documented like random natural products and the channel reaches nothing.

## Kaggle runs

Notebook `mrcyrilgoud/casmi-cyril-e112`:

- **v1** failed: attaching both PubChem datasets gave two `pc_mass.npy` files.
- **v3** failed on a notebook syntax error.
- **v4** was a check run that scored 20 molecules and padded the rest.
- **v5** scored all 400 molecules of the stand-in test file in its check run. It took 75 minutes on 4 CPUs: reference 580 s, scoring 3,871 s, 9.7 s per molecule. It ran Python 3.13, RDKit 2026.03.3, LightGBM 4.6.0, torch 2.11 CPU and pandas 2.3.3 (`casmi-cyril-e112.log`).

Version 5 was submitted; the competition's limit is 9 hours with internet off. A guard in the notebook makes any competition rerun score every molecule: it checks `KAGGLE_IS_COMPETITION_RERUN` and whether the test IDs differ from the stand-in file's.

After the score, the packaged scorer on the Mac was compared with v5's output on 40 stand-in test molecules. It chose the same top-1 for all 40 and identical 25-guess lists for 37 (mean Jaccard 0.998), and it built the same analog index (603,789 negative-mode and 1,766,534 positive-mode spectra). So the Kaggle run is the measured pipeline.

## Result

| Pipeline | Class 1 | Class 2 | Proxy | Public MRR@25 |
|---|---|---|---|---|
| E106 | 0.749 | 0.585 | 0.267 | **0.291** |
| E112 core (no prior, channel or dedup) | 0.900 | 0.661 | 0.311 | |
| E112 as submitted | 0.929 | 0.750 | 0.338 | 0.282 |

The proxy missed by +0.056, its largest error so far (earlier database submissions: E106 −0.024, E602 +0.029, E107 +0.005). Against E106 on the same simulated molecules, the observed −0.009 falls inside only the bleakest scenario: truths documented like random natural products, with no PubChem reach. So on the hidden test the documentation prior did not help, and the PubChem channel found little or nothing or was cancelled by its cost.

**Why the proxy missed.** All 250 holdout truths have public spectra. That makes them unlike the test's Class 2 truths, which are known only to structure databases, in two ways:

- **Documentation:** median pop is 12.9–13.2 for holdout truths, against 2.4 for COCONUT natural products without training spectra.
- **Closeness to the library:** the median similarity to the nearest library relative is 0.78 for holdout truths, with 74% at 0.7 or more. For test-like truths it is 0.49, with 16% at 0.7 or more and 26% below 0.4. (Similarity is Morgan Tanimoto, radius 2, 2,048 bits.)

Since this result, the leaderboard proxy has a test-like Class 2 check (`lb_proxy/test_like.txt`). It reweights Class 2 to the test-like closest relatives and refits the weights to 0.155 × Class 1 + 0.316 × Class 2, which cuts the error on the database submissions from 0.021 to 0.013. On that scale E106 is 0.278. For pipelines with a documentation prior, the check also scores a stress table in which each truth's documentation is drawn from the test-like population near its mass (20 draws):

| E112 table | Proxy | Test-like proxy |
|---|---|---|
| As submitted (`E112.csv`) | 0.338 | 0.362 |
| Truths' documentation redrawn (`E112_doc_stress.csv`) | 0.289 | 0.307 |
| Core: no prior, channel or dedup (`E112_core.csv`) | 0.311 | 0.326 |

With the documentation redrawn, E112 falls below its own core, so the prior and channel are net harmful under test-like conditions. That estimate is still 0.025 above the public score, against 0.056 before. The largest test-like group, truths with no close relative and no documentation, rests on only 10 holdout molecules, so that part is extrapolated. The check predicts the core above E106 (0.326 against 0.278). Only a submission of the core, which the notebook allows with `PRIOR_W = 0` and `CHANNEL = False`, would test that.
