# Nikhil — E201/E202 Transformer Fingerprint Models

**Implementation status (2026-11-30):** both architectures, end-to-end train/validation scripts, Kaggle inference notebook, and smoke tests prepared. **Training on the actual competition data and Kaggle submissions are still pending.** The metrics below must be populated only from completed runs.

| Experiment | Model | Input / key change | Local MRR@25 | Top-1 | Top-10 | Kaggle public LB |
|---|---|---|---|---|---|---|
| E201 | Peak-set Transformer | 64 precise m/z peaks, Fourier features, intensity | Not run | — | — | Not submitted |
| E202 | Peak-set Transformer + metadata | E201 plus neutral loss Fourier features, adduct and collision energy tokens | Not run | — | — | Not submitted |
| E006 | Tuned team cosine baseline | Same-mass candidates ranked by spectral-library cosine | 0.9289 (team reported) | 0.892 | 0.984 | 0.135 (team reported) |

## Model 1 — E201

I implemented a spectrum encoder that treats up to 64 fragment peaks as tokens. For each peak, 64 log-spaced wavelengths (0.01–1000 Da) produce 128 sine/cosine features from exact m/z, and a learned projection adds intensity information. A 4-layer Transformer (`d_model=256`, 8 heads, FFN=1024, dropout 0.1) attends to the peaks. I use the precursor token representation to predict 2,048 Morgan fingerprint probabilities with a sigmoid/BCE objective. At inference, I average fingerprint probabilities across a molecule's spectra and rank same-mass candidate SMILES by continuous Tanimoto similarity. My training script uses AdamW (lr 3e-4, weight decay 0.01), warm-up, structure-disjoint early stopping, and clipped gradients.

## Model 2 — E202

My second architecture keeps the same Transformer and fingerprint prediction task, but adds a Fourier encoding of the neutral loss (`precursor_mz - fragment_mz`) for each peak. It prepends a learned categorical adduct token (10 known adducts + unknown) and a projected collision-energy token, allowing the network to condition fragmentation on acquisition settings. The fingerprint head reads the original precursor token, now position 2, after these metadata tokens. Using the same training split and candidate-ranking protocol makes E201/E202 directly comparable.

## Training and validation

From the root of the team repository, follow [`QUICKSTART.md`](QUICKSTART.md). Train E201/E202 using `train_transformer.py`, check `outputs/E201_results.json` and `outputs/E202_results.json`, and copy real MRR/top-k values into this table. Store actual training curves (`outputs/E201_loss_curve.png` and `outputs/E202_loss_curve.png`) in the eventual handoff. Large `.pt` checkpoints must stay outside Git.

**Validation caution:** The team's 250 held-out Enveda molecules are structure-excluded from model training, but most are easier, library-covered structures. The public Kaggle set contains harder novel compounds; a local MRR improvement is not a demonstrated Kaggle improvement. Since these Transformer scorers only *rerank existing library candidates*, they cannot solve samples whose true structures are absent from the candidate list. `hide_true=True` MRR would be zero by design, so it is not a meaningful discriminator for these two models.

## Failed approach / discussion (complete after real experiments)

No failed-approach claim is made yet. After the real E201/E202 experiments, record any underperformance relative to E006 with the measured values, and discuss whether training-spectrum domain mismatch, high-dimensional fingerprint BCE, and missing candidate expansion explain it. An observed failure is still a useful comparison against Cyril's binned-spectrum MLP (E101/E102).

## Submission evidence / PR handoff

- E201 Kaggle notebook version, public score, screenshot: **pending**
- E202 Kaggle notebook version, public score, screenshot: **pending**
- Add experiment log rows E201/E202 **after** the runs and record training settings, checkpoint size, local validation and actual Kaggle score.
- Add screenshots under `results/leaderboard_evidence/` and PR against `main` for Anees's review.
