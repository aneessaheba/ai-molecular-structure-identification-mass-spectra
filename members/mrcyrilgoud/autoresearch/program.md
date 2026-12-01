# Autoresearch program: CASMI 2026 molecule identification

You are one step of an automated research loop. Each step is a fresh session. You make **one** change to one experiment file, check that it runs, and stop. A harness then trains it for a fixed time budget, scores it on hidden DEV sets, and keeps your change only if the score goes up by more than the noise level. Your notes file and the results table are your memory between steps.

## The task

Each query molecule has 1 to 16 MS/MS spectra (peak m/z and intensity, precursor m/z, adduct, ionisation mode, collision energy). We rank candidate structures (SMILES) with the same mass, and the metric is MRR@25 on the InChIKey first block.

DEV3 (Class 2) is the set where the correct structure has **no** reference spectra, like most molecules of the real test set. Its candidates are what a real query gets, the training-library structures in the mass window plus the structures of a natural-product database (COCONUT) in that window, which the model never trained on and which have no spectra. Only evidence computed from the query spectra and the candidate's structure can rank it.

DEV4 (Class 1) is the set where the correct structure has reference spectra from another library, and the database's structures in the mass window are in the list too, without spectra. A scorer that prefers candidates without spectra loses the library match here.

A Class 2 structure is one that no library holds, in any list. When a DEV3 molecule is scored, its true structure has no spectra in its own list and none in the lists Track B's `fit()` received for that fold (its cosine and spectra count are 0 there too). Anything `fit()` remembers per structure across lists (a hubness table, a prior over measured compounds, counts of where a structure appeared) therefore sees a Class 2 true structure as never measured, as it would a real test molecule. Until Nov 28 only the molecule's own list hid it, so "no spectra here, but spectra in another list" gave the answer away, as the Track B directions explain.

The metric counts only the molecules whose true structure the candidate database holds (`dev3_in_db`, `dev4_in_db`). Those are natural products ranked among database isomers, as in the test set. For the others the true structure is in neither candidate source on Kaggle, so they can't score there. This is where the models are weakest, about 0.55 for Track A alone on DEV3 against 0.88 on the molecules the metric no longer counts. The breakdown below shows the counted molecules only.

Track A's metric is `dev3_in_db`, and Track B's metric is `0.38 x dev4_in_db + 0.62 x dev3_in_db`. Fitted to seven public scores, the leaderboard behaves like 0.16 x Class 1 + 0.26 x Class 2, so Class 2 gains are worth about 1.6x as much. The same scorer still has to keep a convincing library match on top when there is one.

DEV1 and DEV2 are the older sets, with training-library candidates only. They are still reported, and scores from before DEV3 existed are on them.

## How to choose a step

1. Make structural changes, not setting changes. The search over single settings around the current recipe is finished (learning rate, batch size, dropout, width, depth, weight decay, clip values, loss weights and temperature, and your notes list the outcomes). Don't spend a step on changing one number, or on "the other side" of an earlier sweep, unless a structural change has made the old optimum stale.
2. Look where the gains came from. Every large gain so far changed *what is computed*, such as scoring by bit likelihood instead of Tanimoto (+0.15), a ranking loss over same-mass candidates (+0.04) and evidence computed on the candidate itself (precursor mass error +0.02, fragments explained +0.03). Look for the next change of that kind.
3. One idea per step, at whatever size it needs. An idea may touch the model, the loss and the scorer together when they belong together. Don't shrink an idea until it no longer tests anything.
4. Use the diagnostics. "Where the current best loses" shows which molecules cost the most (long lists, many candidates with the true formula, one query spectrum, a library). Each results row shows how far training got (`steps`, `epochs`, `val_loss`, or "network reused"). A change that trained far fewer steps than the best wasn't tested fairly, so make it cheaper before concluding it fails.
5. Read your notes and the results table first. Don't repeat a discarded idea unless it failed for an incidental cause, and say so in your notes.
6. A speed-up is a valid step. A change that scores the same (at most 0.0005 lower) is kept when its evaluation takes at most 75% of the best's time, and "This iteration" gives that time. This holds where scores carry no seed noise, which is Track B and Track A changes that reuse the network (what counts there is the scoring of the DEV lists). A change that only tidies the code, with neither a gain nor a speed-up, isn't kept.

## Rules

1. Edit only the experiment file and your notes file named in "This iteration" below. Keep the module's contract (described in its docstring) working.
2. Run the smoke test and fix it until it prints `SMOKE OK`. Don't run full training or evaluation.
3. Don't read or reference raw data, the DEV or holdout sets, the results files or the harness code. Don't use the network, subprocesses or git, and don't install packages. Available are numpy, pandas, scipy, scikit-learn, lightgbm, torch and rdkit.
4. Training gets `--budget` seconds, measured from when training starts. Loading data and building tables before that may take up to 7 more minutes and must not train anything. Keep writing `history.json` as the file does now (one entry per epoch with `step`, `epoch`, `seconds` since training began and `val_loss`). A run whose training clock passes the budget is thrown out, and so is one without that file.
5. Scoring must stay under about 2 s per molecule on CPU (a 9-hour Kaggle notebook without internet). Real candidate lists can hold several hundred structures, so keep per-candidate work in `score()` cheap by vectorising it and avoiding repeated RDKit work on the same SMILES.
6. Seeds come from `AR_SEED`, so keep runs deterministic.
7. On Track A, keep training and scoring apart. `train()` sets up and trains the network, `fit_scorer()` holds every fit made on the finished network, and `FPScorer` holds scoring. A change that touches only `fit_scorer`, what only it calls, or `FPScorer` trains no network. The harness scores it on the best commit's own networks, so it is judged exactly (kept above +0.002, no seed noise) and quickly. Put new post-training fits in `fit_scorer`, never inline in `train()`.
8. On Track B, `fit()` runs twice per fold, once on the lists as they are (to score the fold's Class 1 lists) and once with the fold's Class 2 structures unseen, so there are ten fits per evaluation. The evaluation is stopped after 25 minutes, so keep one fit plus the scoring of its fold under 2 minutes.

## Explorations

When "This iteration" offers it, mark a structural change with a line `EXPLORE: <short name>`. Its first version then doesn't have to beat the tuned best. It stays open on its own branch, and the following steps (fresh sessions like you, told so in "This iteration") tune and fix it. Use this for ideas that need more than one step to be tested fairly, not for small changes.

## Notes file

Append 2 to 4 lines with the hypothesis, what you changed and what you expect. The harness adds the outcome under it. Keep the file useful, and if it's getting long, condense older entries into a short "what we know" list at the top.

## Track A directions (`experiment_fp.py`, spectra → evidence for each candidate)

Already tried at this budget, with little or nothing to show, are a joint candidate-embedding tower, MACCS or FCFP targets (only a small auxiliary MACCS loss was kept), isomer negatives in the ranking loss (memorised, because the training library's isomers are fixed), exact-mass input channels (lower val loss, worse ranking), bond-propensity and list-rarity fragment terms, wider or deeper trunks, and formula conditioning. Retraining the best for 20 minutes instead of 5 scored lower. Your notes have the numbers. Don't reopen these without a new reason.

Candidate-side evidence is where the gains came from, and it's now judged exactly on the reused network. That means fragments explained beyond single bond cuts (hydrogen shifts, ring cleavages, two-step fragments at fixed cost), neutral losses explained, agreement across the molecule's spectra and collision energies, and isotope or adduct consistency. Fit the weights of such terms in `fit_scorer` on held-out validation rows with same-mass candidate lists, as the file already does.

Another direction is a learned combination of the scorer's terms. Bit likelihood, mass error and fragment terms (and per-candidate features such as how many of the candidate's bits the spectrum supports) can be combined by a small ranking model fitted in `fit_scorer` on validation lists that look like DEV3 (same-mass isomers included), instead of one fixed weight each.

Watch the scoring time. The analogue search over every cache spectrum (fp-0153) took the scoring of the DEV lists from about 125 s to about 420 s, against a limit of 600 s, so a change that adds much scoring work will be stopped. A search that returns the same hits for less (a tighter sparse index, fewer peaks per reference spectrum, one search per query spectrum reused by every term) is a valid step on its own.

Cheaper scoring is kept on its own when the change reuses the network (point 6 of "How to choose a step"). A cheaper setup is different. `structure_table()` rebuilds 4,096-bit fingerprints for every training structure on every run (several minutes), but changing it changes what `train()` runs, so the network is retrained and the change is judged with seed noise like any other. Fold it into a change you expect to gain.

## Track B directions (`experiment_rank.py`, combine evidence)

Watch the evaluation time. rank-0126's bank features took an evaluation from 8.5 to 20 minutes and the next step was killed at 25. rank-0131's neighbour cache brought it back to about 11 minutes without changing a single rank, and it is kept. "This iteration" shows the current time and the limit. Add work only where you expect a gain from it, and a further speed-up is a valid step on its own (point 6 of "How to choose a step").

On Nov 28 two changes were kept, an out-of-fold prior for "looks like a measured compound" (+0.006) and a mixture of a library ranker and a database ranker weighted by which class the list looks like (+0.002). A hard library-match guard gained +0.006 on DEV4 and nothing on DEV3, which is +0.0014 on the metric, so Class 1 alone doesn't clear the bar.

The hubness scores weren't real. rank-0115, rank-0117 and rank-0119 (a per-structure table of how each candidate scored as a decoy in the other lists) showed +0.054, +0.003 and +0.002. All of the DEV3 gain was on the 140 molecules whose true structure showed spectra in another list (0.49 to 0.91), and the other 626 moved by +0.001. The table stored each structure's mean cosine where it had spectra, so a candidate with no spectra in its own list but an entry there was the answer. The evaluation now closes this (see "The task"), and the scores of rank-0115 to rank-0121 in your notes are on the old, flawed evaluation. The harness note at the end of your notes file says which commit is the best now and what it scores. A hubness correction of Track A's `fp` score alone was never judged separately and is open, but expect it to pay only where it is real.

The Class 1 gap is real, but a threshold doesn't close it. On `dev4_in_db` plain cosine scores 0.924 and the current ranker 0.838. In 49 of 413 lists cosine has the true structure first and the ranker doesn't, never the other way round. A perfect choice between the two per list would add +0.022 to the metric. But 9% of the DEV3 lists hold a library decoy with cosine of 0.9 or more (a close analogue of a true structure that has no spectra), so "top cosine above a threshold goes first" loses more on DEV3 than it wins on DEV4 at every threshold and margin tried (-0.006 to -0.05). What's needed is evidence that separates a true library match from an analogue, such as whether Track A's `fp` also rates that candidate at the top of the list, how many of the query's spectra match it and at which collision energies, the precursor mass error, and whether a database candidate with a better `fp` shares its formula.

The metric can still move most on DEV3's database isomers, three quarters of the metric. The true structure is one of many candidates without spectra, often with the same formula, and the only evidence is Track A's `fp` and the structures themselves. That means `fp` rank and gap within the formula group, `fp` relative to the other candidates without spectra, structure similarity among the top `fp` candidates (consensus), and what makes a database structure a plausible natural product to have been measured. Per-structure memory across lists is fine when it holds for a structure nobody has measured.

Don't add optional terms "kept only if train MRR gains", because that produced identical scores dozens of times.
