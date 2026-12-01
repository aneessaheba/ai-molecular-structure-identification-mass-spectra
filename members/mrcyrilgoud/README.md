# Cyril: spectrum → fingerprint MLPs

Both models completed final Colab training on November 25, 2026 (America/Los_Angeles), using 699,550 training spectra and 36,766 spectra for early stopping. Evaluation covers all 250 shared validation molecules. E102 improved standalone MRR@25 over E101 (0.471017 vs 0.418836); the best blend, E102 with alpha 0.2, reached **0.895501**, versus the measured library baseline of **0.891360**. On the Kaggle public leaderboard (team GROUP_PROGRAMMING_01_b, November 27) E103 scored **0.137**, the library baseline 0.135, E102 0.098 and E101 0.089; see [Kaggle results](#kaggle-results).

E107 (November 28) re-ran E103 on the tuned library search and swept α with `hide_true=True` and COCONUT candidates. The tuned cosine accounts for the whole Class 1 gain over E103, and no single α serves both conditions. Submitted at α 0.91 with COCONUT, it scored 0.178 on the public leaderboard (E103: 0.137, E106: 0.291); see [E107](#e107-e103-re-run-on-the-tuned-library-search-with-hide_true). E112 (November 29) fused a newer autoresearch pair with Vrishin's analog search and added three ideas from the public Kaggle notebooks: a PubChem documentation prior, a PubChem candidate channel and tautomer dedup. The leaderboard proxy predicted 0.338, but it scored 0.282, below E106; see [E112](#e112-fused-fingerprint-models-with-a-pubchem-documentation-prior-and-candidate-channel). E115 (November 30) ran ishankarnick's public 0.512 Kaggle notebook with two additions of ours: an adduct switch in its training-anchor stage and the E112 core as a final re-ranking stage below rank 1. It scored 0.511, equal to the public notebook within noise, so the score is the public pipeline's and E106 is still our best entry built from our own models; see [E115](#e115-the-public-0512-notebook-with-an-adduct-switch-and-our-scorer-as-a-final-stage).

Final metrics, histories, per-molecule ranks, environment details, and figures have been downloaded from [Drive's final output folder](https://drive.google.com/drive/folders/1BJxOEuvXe0cpuYjxb61mm64zl6jWhqOx) into [final_results/](final_results/). The [download manifest](final_results/download_manifest.json) records each source URL, modification time, byte count, and SHA256. Best checkpoints are stored locally under the git-ignored `weights/final/E101/best.pt` and `weights/final/E102/best.pt`; their hashes match the training and evaluation reports. Existing model notebooks retain their saved outputs and were not edited during this hand-off update.

## Reproducing final training

Run `01_fingerprint_mlp.ipynb`, then `02_losses_metadata_mlp.ipynb`, from the first cell in Cursor with a Colab GPU kernel. Use the same Colab environment for both, and restart the kernel after any source update. Project files and outputs stay on Drive. The source folder must include `baseline_audit.py` alongside `model_mlp.py` and `kaggle_data.py`.

Both notebooks default to `STAGE='final'`: all eligible spectra, at most three per structure, up to 30 epochs, batch 256, Adam lr 0.001, seed 0, and patience 3 on the separate 5% structure split. Final outputs go to `cyril/final`; smoke outputs remain in `cyril/smoke`. A partial final run resumes automatically when its `last.pt` exists. `CASMI_RESUME=false` explicitly requests a fresh run and will refuse to overwrite an existing checkpoint. The helper rejects sampled caches in final mode.

The baseline cell checks the training-file hash against the reference manifest, measures both baseline ranking paths, and saves source/version/reference identities and per-molecule ranks under `final/baseline_audit`. A later notebook run refuses changed candidate scores or baseline context. If that happens, restore the original environment or set a new `CASMI_OUTPUT` and rerun both models there. The baseline audit must finish before building the final feature cache or training.

Use a high-RAM runtime. Feature files alone use about 7.5 GB at 740,000 rows, and the shared training loader also holds the spectra in RAM. The first baseline audit hashes the complete training parquet and reference files; Drive reads can take several minutes. After E101 finishes, E102 reuses the same cache and split. Its last cells evaluate all four blends, package final weights, and export hand-off figures and measured results. Uploading to Kaggle and submitting remain separate actions.

## Baseline discrepancy

Saved Colab baseline: **0.891360 MRR@25**. A fresh macOS evaluation of the same Drive reference with identical shared source measured **0.878976**; the original frequency-bonus ranking measured **0.879643**. These are different from the historical E002 log value of 0.8789. The frequency bonus alone does not explain the Colab difference.

The shared reference loader groups spectra with an unstable sort, then scores only the first 50 reference spectra per candidate. Changing only the within-structure order to a stable sort produced **0.901361** locally. A synthetic test also demonstrates that moving a matching spectrum across that cutoff changes the score. This establishes sensitivity to reference order; the exact NumPy/platform contribution to Colab's value has not been isolated. Colab used NumPy 2.4.6 / pandas 2.2.3 / PyArrow 23.0.1; the local probe used 2.4.2 / 3.0.5 / 25.0.1.

Shared source is unchanged. All final model comparisons use their own measured shared baseline in the same verified context. The stable-sort number is a diagnostic, not a replacement baseline or an improvement attributed to the MLP. Reproduction code is [baseline_audit.py](baseline_audit.py), including the optional `--order-sensitivity` probe. A shared-code fix should be coordinated with Anees before the whole team changes its evaluation protocol.

The full local training-parquet SHA256 matched the saved reference manifest. The final Colab audit is saved in [final_results/baseline_audit/audit.json](final_results/baseline_audit/audit.json). It measured 0.891360 for both ranking paths; the E103 recheck preserved the baseline context and wrote byte-identical files, so only this copy is kept. Final GPU training and evaluation have completed.

## Run in Cursor with a Colab kernel

The configured project root is `My Drive/Data266/EnvedaGroupProject`:

```text
EnvedaGroupProject/
├── repo/
│   ├── src/                         # complete shared Python source
│   ├── members/mrcyrilgoud/         # model, download helper, tests, README
│   └── data/raw/
│       ├── train.parquet           # required for training and validation
│       ├── test.parquet            # downloadable example test (not hidden test)
│       └── sample_submission.csv
└── cyril/                          # generated files, created automatically
```

1. Open the local `members/mrcyrilgoud/01_fingerprint_mlp.ipynb` in Cursor and select your Colab GPU kernel. Notebook files stay in the local repository; the Drive copies have been removed. Drive still holds the remote Python source, competition data, caches, checkpoints, and results.
2. No manual competition-file upload is needed. On the first run the notebook uses the official `kagglehub` API client to download all three files directly to `repo/data/raw/`. Use the first `ENV_VALUES` cell to inject runtime environment variables. The token entry is commented out by default so cached-data runs also work through the Colab CLI. If a download is needed, enable `"KAGGLE_API_TOKEN": None` to request a hidden prompt, or use an existing environment value. String values are injected directly. Add other environment names and values to that dictionary as needed. Your account must already have joined/accepted the competition rules; the notebook does not accept terms automatically. Never enter literal tokens into the saved notebook. The previously saved token has been removed from the local notebooks; its owner still needs to rotate it.
3. Run from the environment cell with the default `STAGE='final'`. Mount Drive when prompted by the Colab extension. Code runs directly from Drive; there is no local repository copy or training-file symlink. The configuration cell contains the exact project paths. Optional overrides from `ENV_VALUES` are `CASMI_DRIVE_MOUNT`, `CASMI_PROJECT`, `CASMI_OUTPUT`, `CASMI_STAGE`, and `CASMI_RESUME`.
4. Open the local `02_losses_metadata_mlp.ipynb` in Cursor and run it with the same stage. It reuses the cached rows, fingerprints, and structure split and evaluates the blend.
5. For a new smoke/debug check, override `CASMI_STAGE` explicitly. Stages use 2,000, 200,000, and all eligible spectra, capped at three per structure; epochs are 2, 3, and up to 30 respectively. Use a new output root when revisiting old runs made without a baseline audit.
6. Interrupted final runs resume automatically. After changing Python source, restart the runtime and rerun from the first cell. An already early-stopped run remains stopped.

Raw data and code stay in `repo`; reference files, feature caches, checkpoints, reports, upload staging, temporary files, and package caches stay under `cyril`. `/content/drive` is only the Google Drive mount point. Colab's interpreter and installed runtime libraries are managed by Colab; project data is not copied to local `/content` storage.

Downloads are staged and validated before being placed at the canonical paths. Existing valid files are reused without authentication; interrupted or invalid files are downloaded again. API/network failures stop setup with a rerun instruction. See [official Kaggle API client documentation](https://github.com/Kaggle/kagglehub#download-competition).

The first reference build uses the full training parquet, even for smoke mode. Cache building holds the shared loader's DataFrame in memory; use a high-RAM runtime if needed. Both dense feature variants occupy roughly 7.5 GB for 740,000 spectra, in addition to targets, raw data, and reference files. Direct Drive I/O can be slower than local Colab disk.

## Models

| Experiment | Input | Architecture | Status |
|---|---|---|---|
| E101 | 1,000 spectrum bins | 1000 → 1024 → 1024 → 2048 | Final trained and validated |
| E102 | Spectrum + 500 neutral-loss bins + 12 metadata values | 1512 → 1024 → 1024 → 2048 | Final trained and validated |
| E103 | Better standalone MLP + library cosine | Weighted score blend | Final sweep and baseline recheck complete |
| E106 | Query spectra; candidates from the training library plus COCONUT (471,132 structures) | Track A fp-0153: fingerprint MLP with analogue search over all cached spectra; Track B rank-0128: LambdaRank re-ranker | Submitted to Kaggle (public 0.291); see [E106](#e106-autoresearch-pair-with-database-candidates) |
| E107 | E102 + tuned library cosine (all spectra, top-32 peaks); candidates optionally extended with COCONUT | E103's linear blend; α swept 0–1 with `hide_true` off and on; α by repeated 5-fold CV | Submitted to Kaggle at α 0.91 + COCONUT (public 0.178); see [E107](#e107-e103-re-run-on-the-tuned-library-search-with-hide_true) |
| E112 | Query spectra; candidates from the training library plus COCONUT, and PubChem structures outside both | z(Track A fp-e114-decoys + Track B rank-0136) + z(Vrishin's E602 analog search); PubChem documentation prior on the top 60 (weight 0.10); PubChem candidate channel; tautomer dedup | Submitted to Kaggle (public 0.282); see [E112](#e112-fused-fingerprint-models-with-a-pubchem-documentation-prior-and-candidate-channel) |
| E115 | Query spectra; the public stack's candidate pools and its 47.7M virtual natural-product tier | ishankarnick's public 0.512 notebook (junlaii's v35 stack + virtual tier) with its code unchanged, plus an adduct switch in its training-anchor stage and a final stage: the E112 core re-orders ranks 2–25 and may insert one candidate at rank 3, rank 1 locked | Submitted to Kaggle (public 0.511; the public notebook 0.512); see [E115](#e115-the-public-0512-notebook-with-an-adduct-switch-and-our-scorer-as-a-final-stage) |

Both networks use ReLU and dropout 0.3 after each hidden layer. Training uses Adam, learning rate 0.001, batch size 256, BCEWithLogitsLoss, and seed 0. The 5% early-stopping split is by InChIKey14, with patience 3. Every structure in the shared `enveda-np-examples` validation set is excluded from both training splits, including its appearances in other libraries. Model 2 changes only the input features.

Targets are 2,048-bit radius-2 Morgan fingerprints, cached once per unique SMILES as uint8. Features use the shared loader's already cleaned intensities. Neutral losses are restricted to `[0, 500)` before binning. Missing collision energy follows the shared metadata helper's zero encoding.

At inference, sigmoid probabilities are averaged across the molecule's spectra before Tanimoto comparison with each candidate's fingerprint. E103 selects the better standalone model (ties favor E101), then searches alpha 0.1, 0.2, 0.3, and 0.5 (ties favor smaller alpha). The curve includes baseline and standalone endpoints. Blend selection uses the same shared validation set and is not an independent test estimate.

## Results and hand-off

The MRR and top-k columns are final Colab validation measurements, retrieved directly from Drive. All rows share the same reference, candidate protocol, and 250 validation molecules. The historical 0.877–0.8789 figures are not substituted for the measured baseline. The Kaggle column is the public-leaderboard MRR@25 of team _b's submissions; see [Kaggle results](#kaggle-results).

| Model | MRR@25 | Top-1 | Top-10 | Top-25 | Kaggle (public) |
|---|---|---|---|---|---|
| Library cosine | 0.891360 | 0.836 | 0.976 | 0.992 | 0.135 |
| E101 | 0.418836 | 0.260 | 0.756 | 0.884 | 0.089 |
| E102 | 0.471017 | 0.296 | 0.812 | 0.908 | 0.098 |
| E103 (E102, alpha 0.2) | **0.895501** | **0.844** | **0.980** | **0.996** | **0.137** |

**E101 — spectrum MLP.** The 1,000-bin input feeds a 1000 → 1024 → 1024 → 2048 network. Training used all 736,316 eligible cached spectra across 267,026 structures, with 699,550 training and 36,766 early-stopping spectra. It stopped after 28 epochs, selecting epoch 25 (validation BCE 0.066980); recorded training time was 931 seconds on a Tesla T4. See [training report](final_results/E101/training.json) and [validation metrics](final_results/E101/evaluation/metrics.json).

**E102 — spectrum, neutral losses, and metadata.** The 1,512-feature input feeds a 1512 → 1024 → 1024 → 2048 network. It used the same rows, structure split, optimizer, and training settings as E101. It completed the 30-epoch limit and selected epoch 30 (validation BCE 0.064042); recorded training time was 17,837 seconds on a Tesla T4. MRR improved by 0.052181 over E101, although it remained below library cosine. See [training report](final_results/E102/training.json) and [validation metrics](final_results/E102/evaluation/metrics.json).

Both runs used Adam lr 0.001, batch 256, seed 0, BCEWithLogitsLoss, dropout 0.3, and patience 3. The recorded environment was Python 3.13.16, PyTorch 2.14.1+cu130, NumPy 2.4.6, pandas 2.2.3, RDKit 2026.09.2, and PyArrow 23.0.1; see [environment.json](final_results/environment.json).

**E103 — blend.** E102 was selected as the better standalone model. The blend uses `alpha * fp_score + (1 - alpha) * cosine`; alpha 0.2 improved MRR by **0.004141** over the measured baseline. The separate E103 notebook repeated the sweep and verified the saved baseline context. Alpha selection and reporting use the same validation set, so this gain is not an independent test estimate. See [selection](final_results/E103/selection.json), [curve CSV](final_results/E103/blend_curve.csv), and [selected-blend metrics](final_results/E103/0.2/metrics.json).

| Fingerprint weight alpha | MRR@25 |
|---|---|
| 0 (library baseline) | 0.891360 |
| 0.1 | 0.893519 |
| **0.2** | **0.895501** |
| 0.3 | 0.893105 |
| 0.5 | 0.888956 |
| 1 (E102 alone) | 0.471017 |

![E101 training and early-stopping loss](final_results/figures/E101_training.png)

![E102 training and early-stopping loss](final_results/figures/E102_training.png)

![Final blend weight versus validation MRR](final_results/E103/blend_curve.png)

Each stage saves `baseline/metrics.json`; each experiment saves `best.pt`, resumable `last.pt`, `training.json`, `history.json`, a training curve, and `evaluation/{metrics.json,per_molecule.csv}`. The training report records actual data counts, epochs, hardware, runtime, versions, configuration, and checkpoint hash. Cache manifests record source/code hashes, row identities, and split identifiers. Checkpoint inference requires the exact model and shared feature/loader source used in training. Blend selection validates both checkpoints, their split/cache identities, and the shared evaluation protocol before comparing scores. Packaging also requires the evaluations and both checkpoints to match the saved blend selection. Reevaluate after resuming training; artifacts from the earlier implementation lack these identity fields and must be regenerated.

The second notebook exported a hand-off report with draft experiment-log rows, figures, and the Kaggle upload package. The report is not kept here: the reviewed, dated rows are in [the shared experiment log](../../experiments/experiment_log.md) and its results are in this README. The local results folder includes both models' histories, training reports, evaluation metrics and per-molecule ranks; baseline metrics and audit; and all four blend evaluations. Raw data, dense feature caches, reference arrays, and resumable `last.pt` checkpoints remain on Drive. The two inference checkpoints were downloaded separately into the ignored weights folder.

**What did not work:** the fully trained standalone MLPs remained well below library cosine: E101 scored 0.418836 and E102 scored 0.471017, versus 0.891360. Richer features helped relative to E101, but did not close that gap. Validation compounds also occur in the reference library through other acquisitions, which favors direct spectral matching; compressing spectra into fingerprint probabilities may also lose discriminative information. These are plausible explanations, not causes isolated by an ablation. The useful outcome is complementary evidence: a small E102 contribution improved validation MRR, while alpha 0.5 reduced it to 0.888956.

These models only rerank supplied candidates and cannot recover absent structures. No `hide_true` claim is appropriate without candidate expansion.

### Kaggle results

All four runs were submitted by team GROUP_PROGRAMMING_01_b on November 27, 2026 (America/Los_Angeles), from private Kaggle notebooks run on CPU with internet off. Scores are public-leaderboard MRR@25; the private score is not shown yet. Each submission is logged in [the submission log](../../submissions/submission_log.md).

| Submission | Kaggle notebook (v1) | Public MRR@25 | Local MRR@25 |
|---|---|---|---|
| E103 (E102 + cosine, α 0.2) | `mrcyrilgoud/casmi-cyril-e103` | **0.137** | 0.8955 |
| Library baseline (E002) | `mrcyrilgoud/casmi-cyril-baseline` | 0.135 | 0.8914 |
| E102 alone | `mrcyrilgoud/casmi-cyril-e102` | 0.098 | 0.4710 |
| E101 alone | `mrcyrilgoud/casmi-cyril-e101` | 0.089 | 0.4188 |

The leaderboard ranks the four in the same order as local validation, but the scores are far lower: about 6.5 times below their local values for the library methods and 4.8 times below for the MLPs. Local validation contains only Class 1 molecules, while on Kaggle the candidates come only from training structures, so a test molecule whose structure is not in the training set scores 0 under every one of these pipelines. Team _a's identical baseline also scored 0.135. E103's +0.002 over the baseline is inside the leaderboard noise (about ±0.02 with roughly 124 public molecules): E103 and the baseline choose the same top-1 structure for all 400 test molecules and differ only lower in the list. E102 beats E101 by 0.009, the same direction as locally, but also within noise. On November 27 the team's best score, 0.137, ranked 5,544 of 6,173 teams.

![Team _b's four Kaggle submissions and their public scores](../../results/leaderboard_evidence/cyril_team_b_submissions.png)

### E106: autoresearch pair with database candidates

The four runs above only rank training-library structures. On November 28 the team submitted the autoresearch pair fp-0153 (fingerprint MLP with analogue search over all cached spectra) and rank-0128 (LambdaRank re-ranker) as E106. It also ranks candidates from COCONUT (471,132 structures), so test molecules whose structure is outside the training library can score. Public MRR@25 is **0.291** (Kaggle ref 59072423, notebook `mrcyrilgoud/casmi-cyril-e106` v2, dataset `mrcyrilgoud/casmi-cyril-ar-model` v2): +0.154 over E103 and +0.156 over the baseline, well outside the ±0.02 noise.

| Pipeline | Class 1 | Class 2 | Public MRR@25 |
|---|---|---|---|
| E103 | 0.872 | 0 | 0.137 |
| E106 | 0.749 | 0.585 | **0.291** |

Class 1 and Class 2 are the leaderboard proxy's scores on the 250 holdout molecules, with Kaggle's matching rule and test-matched weights, so they are not comparable with the validation MRR in the table above. Class 2 hides the true structure's library entry, so only the database can supply it. The proxy fits public ≈ 0.162 × Class 1 + 0.290 × Class 2 to the five known public scores and reproduces them within 0.010, but the Class 2 weight rests on this one database submission. The model code at both commits, the selection, the weight checksums and the Kaggle notebook are in [final_results/E106/](final_results/E106/).

![Team _b's five Kaggle submissions, with E106 at the top](../../results/leaderboard_evidence/cyril_team_b_submissions_e106.png)

### E107: E103 re-run on the tuned library search, with `hide_true`

E107 keeps E103's formula, α × E102 + (1 − α) × cosine, but replaces the shared 50-spectra cosine with the tuned library search (Anees's E006: every reference spectrum, top-32 peaks), computed as in E104. It sweeps α from 0 to 1 (steps of 0.05 up to 0.75, then 0.01) through the shared `evaluate()` in three conditions:

- **Class 1:** the normal validation (`hide_true=False`), library candidates only. This is the straight E103 re-run.
- **Class 1 + COCONUT:** the same, with COCONUT structures added as candidates.
- **`hide_true` + COCONUT:** `hide_true=True` with COCONUT structures added.

`hide_true=True` removes the true structure from the library candidates. E102 and E103 propose no candidates of their own, so without a database every α scores 0. E107 adds the COCONUT table E106 uses (471,132 structures, same ±15 ppm window). The truth then comes back without spectra (cosine 0), as a test molecule known only to a structure database would; 249 of the 250 truths are in COCONUT. COCONUT copies of library structures are dropped, so in Class 1 COCONUT only adds candidates without spectra.

α is chosen by E104's repeated 5-fold cross-validation (20 repeats, seed 0). Intervals are 95% paired bootstrap intervals over molecules. E107 ran on the Mac CPU on November 28 in 30 seconds. The tuned cosine alone reproduced E104's Colab value exactly (0.928568), and E102 alone gave 0.471061 (Colab 0.471017).

| α | Class 1 | Class 1 + COCONUT | `hide_true` + COCONUT |
|---|---|---|---|
| 0 (tuned cosine alone) | 0.9286 | 0.9286 | 0.0402 |
| 0.2 | 0.9265 | 0.9259 | 0.0980 |
| 0.6 | 0.9303 | 0.9297 | 0.1151 |
| 0.8 | 0.9165 | 0.9154 | 0.1378 |
| 0.9 | 0.8888 | 0.8832 | 0.1666 |
| 0.95 | 0.7744 | 0.7535 | 0.1928 |
| 1 (E102 alone) | 0.4711 | 0.2731 | 0.2704 |
| E103 as submitted (α 0.2, 50-spectra cosine; measured on the Mac) | 0.8793 | 0.8783 | 0.0968 |

| α selected on | Cross-validated α (share of folds) | Class 1 | Class 1 + COCONUT | `hide_true` + COCONUT | Objective vs tuned cosine alone |
|---|---|---|---|---|---|
| Class 1 (E103's rule) | 0.6 (50%) | 0.9242 | 0.9236 | 0.1098 | −0.0043 [−0.0133, +0.0026] |
| 0.36 × Class 1 + COCONUT + 0.64 × `hide_true` + COCONUT | 0.91 (35%) | 0.8850 | 0.8798 | 0.1612 | +0.0599 [+0.0408, +0.0796] |
| `hide_true` + COCONUT only | 1 (100%) | 0.4711 | 0.2731 | 0.2704 | +0.2302 [+0.1920, +0.2701] |

The 0.36 / 0.64 weighting is the leaderboard proxy's Class 1 share (0.162 against 0.290), the mix autoresearch uses.

- **Class 1:** the re-run gains +0.045 [+0.023, +0.068] over E103 as submitted, all from the cosine. On the Mac, the order-dependent 50-spectra cosine gives E103 0.8793 rather than Colab's 0.8955. Choosing α on Class 1 by cross-validation scores −0.0043 against the tuned cosine alone: E102 adds nothing to it, as E104 found.
- **`hide_true` + COCONUT:** MRR rises with α, from 0.040 for the cosine alone to 0.270 for E102 alone. The truth has cosine 0 and E102's Tanimoto scores span a narrow range, so the truth only passes library candidates that have a spectral match when α is close to 1. Most of the climb comes above α 0.9, where Class 1 collapses.
- **Weighted selection:** the 36 / 64 weighting lands near α 0.91, but in only 35% of folds; the in-sample objective is flat at about 0.424 from α 0.87 to 0.92. No single linear α serves both conditions.
- **E105's gate is still the better way to use E102.** On E107's candidate scores, the gate at E105's t = 0.6 reaches 0.8641 on Class 1 + COCONUT and 0.2334 under `hide_true` + COCONUT. That is a weighted 0.460, against the blend's best in-sample 0.425. t was chosen earlier on the same 250 molecules (on E104's Class 2 split), so this is a comparison, not a held-out result.

The full curve, the cross-validated selections and every molecule's rank are in [curve.csv](final_results/E107/curve.csv), [selection.csv](final_results/E107/selection.csv) and [per_molecule.csv](final_results/E107/per_molecule.csv).

![E107: MRR@25 against the fingerprint weight α in the three conditions](final_results/E107/alpha_sweep.png)

**Leaderboard proxy.** The proxy fitted after E106 is public ≈ 0.162 × Class 1 + 0.290 × Class 2. Its Class 2 also hides library tautomers of the truth, and both classes are scored with Kaggle's matching rule and test-matched weights. On that proxy the E107 picks land between E103 and E105's gate, well below E106:

| Pipeline | Class 1 | Class 2 | Proxy | Paired difference from E103 |
|---|---|---|---|---|
| E103 as submitted (public 0.137) | 0.872 | 0 | 0.141 | |
| E107, α 0.6, library only | 0.925 | 0 | 0.150 | +0.009 [+0.004, +0.013] |
| E107, α 0.6 + COCONUT | 0.925 | 0.118 | 0.184 | +0.043 [+0.035, +0.051] |
| E107, α 0.91 + COCONUT | 0.871 | 0.180 | 0.193 | +0.052 [+0.040, +0.064] |
| E105 gate, t 0.6 + COCONUT | 0.860 | 0.243 | 0.210 | +0.069 [+0.056, +0.082] |
| E106 (public 0.291) | 0.749 | 0.585 | 0.291 | |

α and t were chosen on these same 250 molecules, so the E107 and E105 rows are optimistic. A single public score also varies widely with about 124 public molecules: the proxy's 95% public range for E107 at α 0.91 with COCONUT is 0.133–0.258.

**Kaggle submission.** E107 at α 0.91 with COCONUT candidates scored **0.178** on the public leaderboard (Kaggle ref 59128102, November 29; private notebook `mrcyrilgoud/casmi-cyril-e107` v1, CPU, internet off, 13 minutes). That is +0.041 over E103, about twice the ±0.02 public noise, and well below E106's 0.291. The table above uses the five-point proxy fit, which predicted 0.193. The proxy was refitted with Vrishin's two submissions on November 28 (public ≈ 0.157 × Class 1 + 0.256 × Class 2), and that fit predicts 0.183, 0.005 above the public score. The notebook needed no new dataset. It attaches `casmiteamsrc`, `casmi-cyril-weights` (E102 and `model_mlp.py`, as E103 used them), `casmi-cyril-ar-model` (for E106's COCONUT table) and the offline RDKit wheels, and it stops if E102, `model_mlp.py` or the COCONUT table differ from the files E107 was measured with. Before the push, its scorer code reproduced every per-molecule rank of the sweep on the 250 holdout molecules in all three conditions, and a local dry run on the 400-molecule test file built a valid submission. On Kaggle it gave the same top-1 as the dry run for all 400 test molecules it sees. The sweep and packaging scripts, the sweep results, the proxy scores, the notebook and its run log are in [final_results/E107/](final_results/E107/).

![Team _b's Kaggle submissions page with E107 (public 0.178)](../../results/leaderboard_evidence/cyril_team_b_submissions_e107.png)

### E112: fused fingerprint models with a PubChem documentation prior and candidate channel

E112 starts from a fusion of two rankers over the training library plus COCONUT: z(Track A + Track B) + z(Vrishin's E602 analog search). It then adds three ideas from the public 0.5 Kaggle notebooks, re-implemented in our code. Only those notebooks' public data is used (PubChem documentation counts and a PubChem structure tier), none of their trained models.

- **Documentation prior.** The top 60 are re-ordered by z(fused) + 0.10 × pop, where pop = ln(1 + PubChem substances) + ln(1 + PubMed articles).
- **PubChem candidate channel.** Up to 5 PubChem structures outside the training library and COCONUT are interleaved at ranks 2–10. They are scored by Track A's fingerprint model + 0.15 × pop, and they enter only when the best library cosine is below 0.7.
- **Tautomer dedup.** One slot per tautomer-canonical InChIKey14.

Track A is fp-0158's network fine-tuned against PubChem same-mass decoys on a Colab T4 (E114, one seed: +0.007 [+0.001, +0.014] on the proxy over fp-0158, while a control fine-tune without decoys gained nothing). Track B is rank-0136, refitted on that network's DEV scores.

On the 250 holdout molecules (Kaggle matching rule, test-matched weights, proxy 0.157 × Class 1 + 0.256 × Class 2):

| Pipeline | Class 1 | Class 2 | Proxy | Public MRR@25 |
|---|---|---|---|---|
| E106 | 0.749 | 0.585 | 0.267 | **0.291** |
| E112 core (no prior, channel or dedup) | 0.900 | 0.661 | 0.311 | |
| E112, documentation prior only | 0.935 | 0.772 | 0.345 | |
| E112, PubChem channel only | 0.891 | 0.629 | 0.301 | |
| **E112 as submitted** | 0.929 | 0.750 | 0.338 | **0.282** |

The packaged scorer, run on the Mac as the notebook builds it, gives Class 1 0.900 with everything off and 0.930 as submitted. The offline measurement gave 0.900 and 0.929, and all 500 ranks are identical under pandas 3.1.1 and Kaggle's 2.3.3. The Kaggle notebook ran in 75 minutes on 4 CPUs with internet off (limit 9 hours). On 40 test molecules its output matched the Mac's: the same top-1 for all 40 and identical lists for 37.

**Kaggle submission.** E112 scored **0.282** on the public leaderboard (Kaggle ref 59138645, November 29 Pacific; private notebook `mrcyrilgoud/casmi-cyril-e112` v5, dataset `mrcyrilgoud/casmi-cyril-e112-model` v1). That is 0.009 below E106, about one of the 124 public molecules, and 0.056 below the proxy, its largest miss so far. Before submitting, the expected range paired with E106 was 0.34–0.39, with about 0.31 if the test's truths were poorly documented and the channel reached nothing. Only that bleakest case is consistent with the score.

**Why the proxy missed.** Every holdout truth has public spectra, which makes the holdout unlike the test's database-only (Class 2) truths in two ways:

- **Documentation:** median pop is about 13 for holdout truths, against 2.4 for COCONUT natural products without training spectra.
- **Closeness to the library:** the median Tanimoto similarity to the closest library relative is 0.78 for holdout truths, against 0.49 for test-like structures.

The prior's holdout gain therefore rests mostly on well-documented truths. A test-like check, added to the leaderboard proxy afterwards, reweights Class 2 to test-like closest relatives and redraws each truth's documentation from the test-like population. Under that check E112 drops to 0.307, below its own core (0.326), so the prior and channel are net harmful under test-like conditions. The check still ranks E112 above E106 (0.278), so it remains 0.025 too high. The core alone was not submitted.

The code that ran on Kaggle, its selection and checksums, the notebook and its log, the packaging and holdout checks, the E114 fine-tune and the post-score tables are in [final_results/E112/](final_results/E112/).

### E115: the public 0.512 notebook with an adduct switch and our scorer as a final stage

E115 differs from E106 and E112 in that the pipeline is not ours. It is ishankarnick's public Kaggle notebook (public 0.512): junlaii's v35 retrieval and re-ranking stack with a virtual natural-product tier of 47.7M one-step derivatives, built from the work of many public authors (credited in the record). Its code cells are unchanged except for one line, and we added two things:

- **Adduct switch.** The notebook's training-anchor stage reads only [M+H]+ and [M-H]- spectra. A molecule with neither gets its [M+NH4]+ spectra presented as [M+H]+ and its formate spectra as [M-H]-, with the precursor shifted. That is 16 of the 250 organiser examples and 4 of the 400 visible test molecules.
- **Final stage.** The E112 core (E112 without its documentation prior, PubChem channel and dedup) re-scores each finished list. It re-orders ranks 2 to 25 by −1.5 ln(rank) + 0.35 z(our score) and inserts our best missing candidate at rank 3 when it leads our own list by 1.0 z. Rank 1 is locked.

The public stack reaches test molecules outside our candidate pool, which capped E106 and E112, and an independently trained scorer might still add a useful vote below rank 1.

The offline checks could not show a gain. The stack trained on our 250 holdout molecules and has the truth at rank 1 in nearly all of them, so the leaderboard proxy reads it at 0.4077 (the proxy's ceiling is 0.41) and E115 at 0.4078. On the same lists, ordering the stack's candidates by our score alone gave the E112 core 0.933 / 0.674 (Class 1 / Class 2) against E106's 0.809 / 0.592, so the stage uses the E112 core. The adduct switch changed nothing there, because all 16 relabelled molecules already had the truth at rank 1.

**Kaggle submission.** E115 scored **0.511** on the public leaderboard (Kaggle ref 59185148, November 30 Pacific; private notebook `mrcyrilgoud/casmi-cyril-e115` v2, GPU T4, internet off, with our dataset `mrcyrilgoud/casmi-cyril-e112-model` v1 next to the public notebook's datasets). The public notebook scored 0.512. The difference is inside one rank move (about 0.004), so our additions made no measurable difference and the score is the public pipeline's. Team _b's best public score went from 0.291 to 0.511, and E106 is still our best entry built from our own models. The scoring run took about 7.6 h of Kaggle's 9 h limit.

The notebook with its Kaggle log and audits, the stage and packaging code, the offline checks, and the upstream credits and licence are in [final_results/E115/](final_results/E115/).

## Offline Kaggle submission

The second training notebook packages `model_mlp.py`, E101/E102 checkpoints, training metadata, blend selection, and checksums into Drive's `kaggle_upload/casmi-cyril-weights`. Upload the folder as a private dataset; no upload or submission happens automatically.

Import `03_kaggle_submission.ipynb`. Attach competition data, `casmi-team-src` from the same shared-code revision as training, your weights dataset, and compatible offline RDKit wheels if needed. Set Internet OFF. Select `EXPERIMENT='E101'`, `'E102'`, or `'E103'` in its configuration cell. If file discovery is ambiguous, set explicit input paths. The notebook verifies packaged checksums, loads CPU weights, builds the reference, writes `/kaggle/working/submission.csv`, and checks IDs and guesses. It never trains or downloads dependencies from the network. Run a fresh saved Kaggle version before submitting and recording its actual score.

The submitted runs attached the datasets `mrcyrilgoud/casmiteamsrc` (shared code, `casmi_src/src/`), `mrcyrilgoud/casmi-cyril-weights` (the packaged folder above) and `tngmai20042005/casmi26-offline-rdkit-2026033` (RDKit 2026.3.3 wheels; Kaggle's image runs Python 3.13, so cp312-only wheel sets fail). The E101 and E102 notebooks are copies of the E103 one with only `EXPERIMENT` changed. The baseline notebook is the repo's unchanged [`kaggle/library_search_baseline`](../../kaggle/library_search_baseline/notebook.ipynb) and needs only the competition data. Each run took 10–13 minutes, mostly building the reference from `train.parquet`. The E101–E103 notebooks check their 400-row `submission.csv` (molecule IDs, 1–25 guesses, RDKit-parsable SMILES); the baseline notebook does not, so its output was checked after download for IDs and guess counts.

## Local verification

The hand-off update verified every downloaded file against its byte count and recorded SHA256 value, checked both checkpoint hashes against training/evaluation/selection metadata, and recomputed MRR and top-k accuracy from all seven 250-molecule ranking tables. Training histories agree with the reported epoch counts and best epochs, model source hashes match the training reports, and all three copied figures were visually inspected. All existing notebook files remain byte-for-byte unchanged. These checks inspect saved artifacts; they do not rerun training or Kaggle inference.

From the repository root with the project requirements installed:

```bash
MPLBACKEND=Agg python -m unittest discover -s members/mrcyrilgoud -p 'test_*.py' -v
```

Tests use synthetic spectra and real RDKit fingerprints. They cover feature/loss boundaries, leakage exclusion, cache corruption, decreasing training loss, exact epoch-resume parity, best-checkpoint reload, both scorer variants, candidate ordering, probability aggregation, invalid SMILES, empty candidates, shared evaluation, blend selection ties, artifact packaging, figures, and submission generation. Regression coverage also exercises Drive-only setup and environment-value injection, source-change restart checks, stale metrics/packaging, split/protocol mismatches, and recorded hand-off hyperparameters. Final-setup checks cover real-parquet baseline auditing, the first-50 ordering sensitivity, baseline-context changes, final-stage defaults, and rejection of sampled final caches. On November 26, with RDKit installed (Python 3.9.6, RDKit 2025.09.2, PyTorch 2.8.0, NumPy 2.0.2), all 26 tests passed. Notebooks 01 and 02 keep their saved outputs as final-run evidence; the final-stage notebook test allows them but fails if any saved output contains a Kaggle token. These software checks are separate from the completed Colab training/validation and do not establish a successful offline Kaggle run.
