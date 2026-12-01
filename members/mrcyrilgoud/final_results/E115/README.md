# E115: the public 0.512 notebook with an adduct switch and our scorer as a final stage

Kaggle team _b, public leaderboard **0.511** (ref 59185148, submitted 2026-12-01 02:10 UTC, 18:10 Pacific on November 30). Row 27 of `submissions/submission_log.md`. The public notebook it is built on scored 0.512. The 0.001 difference is inside one rank move (about 0.004 on the roughly 130 public molecules), so our two additions made no measurable difference and the score is the public pipeline's. E106 (0.291) is still the best entry built from our own models.

## Credits and licence

The pipeline is not ours. `casmi-cyril-e115.ipynb` is ishankarnick's public notebook [CASMI26 LB 0.512 | Parent-Spectrum Evidence](https://www.kaggle.com/code/ishankarnick/casmi26-lb-0-512-parent-spectrum-evidence) (version 1, pulled 2026-11-30, SHA-256 `3d2bac049f80…`), with our changes listed below. Its author credits, as the notebook gives them:

- junlaii for the pipeline, and alexchilton for the public copy and the 77-arm table
- koushikrudra for `kmax` 1 and the third scorer
- Kozykorpesh for NPX and NPF
- goodpjw2008 and omerfarukmerey for APRIOR and UNIQ, and goodpjw2008 for E180X
- taeyangg4 for the provenance-clean external library and FR 3-25
- Ahmed Berat Özer for the candidate pool the virtual tier is derived from
- Dmitrii Gluzdov for the fold-safe FPNet and the natural-product tables
- bgunshui and Saner Turhaner for the scorer and its training code
- popwenman for the v80 scorer
- ishankarnick for the virtual natural-product tier, the parent-spectrum evidence and their four datasets

The author releases the code under the Apache License 2.0; a copy is in `LICENSE-APACHE-2.0.txt`. Each attached dataset's page states its own licence.

Our changes to that notebook:

- Every Markdown cell is cut to its first heading. In this copy, the author's credits cell (the one headed "Mine: the virtual natural-product tier with parent-spectrum evidence", just before the tier cell) is restored to its full published text. In version 2, the one submitted, it was cut like the others; version 3 on Kaggle is this copy.
- A settings cell and a final cell are added, each under a heading that starts with "E115".
- One line of the training-anchor cell (Stage 6c, N-1c D-L1) changes from `tbl = test.copy()` to `tbl = e115_alias(test.copy())`.

All other code cells are exactly as published.

## What it is

| Piece | What it does |
|---|---|
| Public pipeline | junlaii's v35 retrieval and re-ranking stack with ishankarnick's virtual natural-product tier (47.7M one-step derivatives of the candidate pool, with parent-spectrum evidence). It builds and ranks every candidate list |
| Adduct switch | The training-anchor stage reads only [M+H]+ and [M-H]- spectra. With `E115_ADDUCT_ALIAS = True`, a molecule that has neither gets its [M+NH4]+ spectra presented as [M+H]+ and its formate ([M+CH2O2-H]-) spectra as [M-H]-, with the precursor shifted by the adduct mass difference. That is 16 of the 250 organiser examples and 4 of the 400 visible test molecules (6 spectra) |
| Final stage | `e115_stage.py` re-scores each finished list with the E112 core: z(Track A fp-e114-decoys + Track B rank-0136) + z(Vrishin's analog search), without E112's documentation prior, PubChem channel or dedup. It re-orders ranks 2 to 25 by −1.5 ln(rank) + 0.35 z(our score) and inserts our best candidate missing from the list at rank 3 when it leads our own next candidate by 1.0 z. Rank 1 is locked. A rank-1 challenge exists in the code but is off |

The final cell writes `e115_stage.py` to disk and runs it as a separate process on the finished `submission.csv`, with a 3,600 s budget. In a scoring rerun the stage is skipped once the session is 8.0 h old and stopped at 8.6 h, and any failure keeps the pipeline's answer file. In a commit run a failure raises. The stage checks every file of the model dataset against its `checksums.json` before loading it.

## What is in this folder

| File | What it is |
|---|---|
| `casmi-cyril-e115.ipynb`, `kernel-metadata.json` | The notebook that produced the submission (Kaggle version 2) with the author's credits cell restored, which is Kaggle version 3, and its 18 datasets, kernel source and Docker image digest |
| `casmi-cyril-e115.log` | The log of version 2's commit run on Kaggle |
| `kaggle_v2/` | Our audit files from that commit run: `e115_audit.json` and `e115_audit.csv` for the stage, `e115_adduct_audit.json` for the switch. The public pipeline's per-stage audits are not kept; the log prints each stage's status |
| `e115_stage.py` | The final stage and the adduct switch. Byte-identical to the copy embedded (base64) in the notebook's last cell |
| `e115_package.py` | Builds the notebook from the pulled public notebook (pinned by SHA-256): cuts the Markdown, adds the two cells, edits the anchor line. `--adduct` turns the switch on, `--control` writes the public code unchanged, `--scorer e106` swaps the scorer |
| `e115_scorer_check.py`, `scorer_check.txt`, `scorer_check_per_molecule.csv` | Both scorers on the public stack's cached lists for the 250 holdout molecules |
| `adduct_proxy/` | The adduct switch on the leaderboard proxy: the script, its summary, per-molecule ranks and the anchor stage's own evidence for each truth |
| `LICENSE-APACHE-2.0.txt` | The licence of the public notebook's code |

Apart from the restored credits cell, the notebook's cell sources are identical to Kaggle's version 2 and to the copy `e115_package.py` builds; Kaggle serialises it differently from the packager, so the file bytes differ. The scripts are copies of the ones that produced these files. They import each other and other modules (the leaderboard proxy, E111's route-A check and a wrapper around Vrishin's analog search) from a local working folder that is not in this repository, so here they record the run rather than re-run it. `e115_scorer_check.py` and `e115_adduct_proxy.py` also need the autoresearch harness at commit `77c2fbc`.

## What is not in git

- **Model files.** The stage reads `mrcyrilgoud/casmi-cyril-e112-model` (version 1), the same dataset E112 used. Its files and hashes are in [../E112/checksums.json](../E112/checksums.json), and the weights are in the git-ignored `members/mrcyrilgoud/weights/E112/`.
- **Public datasets.** The 16 public datasets and the `popwenman/casmi26-scorer-train-v80` kernel output that the public notebook attaches are used as attached and not hash-checked.
- **Answer files.** On Kaggle the notebook sees only a 400-molecule stand-in test file, whose spectra are copies of training spectra, and Kaggle re-runs it on the hidden test when scoring. So neither the commit runs' `submission.csv` nor the dry runs' answer files is the scored submission.
- **Inputs of the offline checks.** The public stack's cached holdout lists (the E111 inputs) and the two 3.4 GB library files `e115_adduct_proxy.py` writes.

The notebook rebuilds its reference library at run time from the competition's `train.parquet`, so no competition data is stored here.

## Checks before submitting

The holdout numbers are on the 250 holdout molecules, with Kaggle's matching rule and test-matched weights. The proxy is 0.157 × Class 1 + 0.256 × Class 2.

- **Which scorer** (`scorer_check.txt`). Ordering the stack's top 25 by our score alone, the E112 core reaches 0.933 / 0.674 (Class 1 / Class 2) and E106 0.809 / 0.592, so the E112 core is the default. The stage rules change the stack's own 0.979 / 0.991 by +0.001 / 0. The stack trained on these molecules and already has the truth at rank 1 in nearly all of them, so this set cannot show a gain (as in E111). E106's inserts were wrong in 6 of 6; the E112 core made none. Without a gate, a rank-1 challenge moved the truth up in 7 lists and down in 40 (E112 core), so it stays off.
- **Adduct switch** (`adduct_proxy/summary.txt`). The notebook's own anchor cell is replayed on the cached lists with the switch off and on, then our stage.

  | | Class 1 | Class 2 | Proxy |
  |---|---|---|---|
  | Stack | 0.9793 | 0.9912 | 0.4077 |
  | + anchor stage + our stage (switch off) | 0.9803 | 0.9912 | 0.4078 |
  | + anchor stage + our stage (switch on, as submitted) | 0.9803 | 0.9912 | 0.4078 |

  The switch changes nothing on this set: all 16 relabelled molecules already have the truth at rank 1, and rank 1 is locked. It does act: molecules with spectra go from 234 to 250, molecules with library anchors gain 11, and 9 more lists are re-ordered in Class 1 and 10 more in Class 2. For the 11 relabelled molecules that get anchor evidence, that evidence alone ranks the truth at MRR 0.61 / 0.39, against 0.82 / 0.72 for the other molecules.
- **Local dry run** (its files are not kept). The stage ran as the notebook runs it, on E112's own Kaggle answer file for the 400 visible molecules, because the stack's answer file is not available off Kaggle. This checks plumbing, speed and memory, not the score. With the E112 core: 400 scored, 198 lists re-ordered, no inserts, no failures, rank 1 never changed, 0.52 s per molecule, peak memory 5.5 GB. With E106: 389 re-ordered, 0.29 s per molecule.

The expected gain was zero to a few thousandths, measurable only on Kaggle.

## Kaggle runs

Notebook `mrcyrilgoud/casmi-cyril-e115`, private, GPU T4, internet off, on the public notebook's pinned Docker image. A commit run ranks 12 of the 400 visible molecules, and the stage scores the same 12.

- **Draft.** The first push, with the full Markdown and an earlier code style, was renamed `casmi-cyril-e115-draft`. Its commit run took 47 minutes and gave the same counts as v1.
- **v1.** Headings-only Markdown and a 2,400 s stage budget. The commit run took 46 minutes: 12 lists re-ordered, 2 inserts, rank 1 never changed, 4.43 s per molecule. At that speed the budget would have left about 1,700 s for scoring, roughly 370 molecules, so it was raised.
- **v2.** The only change is the 3,600 s budget (`kaggle_v2/`, `casmi-cyril-e115.log`). The commit run took 48 minutes with no traceback and every stage audit `applied`. The adduct switch relabelled 6 spectra of 4 molecules. Our stage built its reference in 522 s, scored 12 molecules at 4.77 s each with no failures, made 2 inserts and did not change rank 1. The answer file had 400 rows with the test's ids and 1 to 25 parseable, distinct SMILES each, and both the final and the pre-stage answer files were byte-equal to v1's. It ran Python 3.13.16, pandas 2.3.3, numpy 2.1.3, torch 2.11.0+cu130, LightGBM 4.6.0, RDKit 2026.03.3 and scikit-learn 1.6.1, the same versions as E112's run.

- **v3.** Version 2 with the author's credits cell restored, pushed on 2026-12-01 and not submitted. It is the notebook in this folder; its code cells and settings are the same as version 2's.

Version 2 was submitted. Its scoring run took about 7.6 h of Kaggle's 9 h limit; our stage is about 40 minutes of that.

On the 12 visible molecules, which are copies of training spectra and so say nothing about the hidden test, the stack's list lacked the truth in 8 and had it at ranks 18 to 25 in the other 4. The public E180X stage sinks enveda-180 compounds on purpose. Our stage inserted the truth at rank 3 in 2 lists (both of its inserts) and moved it up in the other 4, so MRR@25 went from 0.015 to 0.080. The stage therefore partly reverses E180X when our scorer strongly backs a library structure; on the hidden test that was judged to be worth less than 0.001.

## Result

| Pipeline | Class 1 | Class 2 | Proxy | Public MRR@25 |
|---|---|---|---|---|
| E106 | 0.749 | 0.585 | 0.267 | 0.291 |
| E112 | 0.929 | 0.750 | 0.338 | 0.282 |
| Public notebook (ishankarnick, v1) | 0.979 | 0.991 | 0.408 | 0.512 |
| **E115** | 0.980 | 0.991 | 0.408 | **0.511** |

The public stack trained on the 250 holdout molecules, so the proxy reads it about 0.10 under its board score and cannot forecast it. The proxy's ceiling with both classes perfect is 0.41, below the board score. On the board, E115 equals the public notebook within noise.
