# Nikhil — E201/E202 Transformer Fingerprint Models

**Status (2026-11-30):** implementation, reduced-budget GPU training, corrected validation and both Kaggle submissions complete.

## Results

| Experiment | Model | Local MRR@25 | Top-1 | Top-10 | Top-25 | Kaggle public LB |
|---|---|---:|---:|---:|---:|---|
| E201 | Peak-set Transformer | 0.301448 | 0.144 | 0.672 | 0.832 | 0.063 |
| E202 | Transformer + neutral losses and metadata | 0.315193 | 0.164 | 0.672 | 0.804 | 0.073 |
| E006 | Tuned library cosine (team reported) | 0.9289 | 0.892 | 0.984 | — | 0.135 |

## Model 1 — E201

I evaluated a peak-set Transformer that encodes exact m/z values using 64 log-spaced Fourier wavelengths (0.01–1000 Da) and projects the resulting 128 features to 256 dimensions. A learned intensity projection is added to the peak embeddings. The input contains 64 token positions, including the precursor token and padding. Four Transformer encoder layers (8 heads, feed-forward width 1024, dropout 0.1, GELU) process the masked peak sequence. The precursor representation feeds a 2048-bit Morgan fingerprint prediction head trained with BCEWithLogitsLoss. At inference I average sigmoid probabilities across each molecule's spectra and rank mass-matched candidate structures by continuous Tanimoto similarity. E201 achieved corrected MRR@25 0.301448 and top-1 0.144.

## Model 2 — E202

I retained E201's encoder and added a separate Fourier projection of neutral losses (precursor m/z minus fragment m/z), a learned adduct token (10 known categories plus unknown), and a projected collision-energy token (scaled by 100; missing values set to zero). The fingerprint head reads the precursor token after the two metadata tokens. E202 achieved corrected MRR@25 0.315193 and top-1 0.164, improving MRR by 0.013745 absolute over E201. Top-10 was unchanged and top-25 decreased by 0.028. The changes were tested jointly, so their individual contributions are not isolated.

## Training and validation

Both runs used a requested sample of 75,000 spectra, capped at three per structure; 73,429 spectra remained in the two splits (69,780 training and 3,649 structure-disjoint early-stopping spectra). The shared loader excludes the 250 Enveda validation structures from training. I used a Kaggle CUDA GPU, seed 42, five epochs, batch size 128, AdamW (learning rate 3e-4, weight decay 0.01), linear warm-up capped at 1,000 steps (10% of total steps for these runs), gradient clipping at 1.0 and early-stopping patience 3. Both runs completed all five epochs; the best holdout BCE was 0.072543 and 0.072224, respectively. Local ranking was measured on 250 shared validation molecules. The exact GPU model and elapsed training time were not captured in the exported metrics. This is a reduced-budget run, not the originally planned full-data 15-epoch experiment.

Reproduce from the repository root, after following [QUICKSTART.md](QUICKSTART.md):

```bash
python -m members.Nikikanaparthi21.train_transformer --variant 1 --sample 75000 --epochs 5 --batch-size 128
python -m members.Nikikanaparthi21.train_transformer --variant 2 --sample 75000 --epochs 5 --batch-size 128
```

## What did not work and why

Both standalone fingerprint scorers performed below the team-reported tuned cosine baseline (0.9289). Although E202 improved MRR and top-1, it did not improve every top-k metric. Plausible explanations include the limited training budget, sparse fingerprint targets and the mismatch between fingerprint BCE and ranking MRR, as well as the advantage of direct spectral matching for library-covered validation molecules. These are hypotheses, not isolated causal findings. Cyril's reported MLP results used substantially more training data and epochs, so a comparison is descriptive rather than a controlled architecture comparison. The models only rerank existing candidates; when the true structure is absent they cannot recover it, so hide_true evaluation is not reported. The public scores (0.063 and 0.073) are below the reported 0.135 baseline; E202 nevertheless ranks above E201 on both local and public evaluation. Future work could test larger training budgets, controlled feature ablations, a baseline blend or broader candidate retrieval.

## Figures and reproducibility evidence

![E201 training and holdout loss](results/E201_loss_curve.png)

![E202 training and holdout loss](results/E202_loss_curve.png)

Raw metrics: [E201](results/E201_results.json), [E202](results/E202_results.json). Model source: [model_transformer.py](model_transformer.py). Checkpoints are not committed.

## Corrected preprocessing and reproducibility

The training loader uses top-64 peak cleaning; the original local validation used top-32 queries. Following team feedback, I reused the same checkpoints and patched `src.evaluation.validate.prepare_queries` with `functools.partial(..., top_n=64)` and cleared the validation cache before evaluation. The reference library remains top-32. The shared 64-position peak tensor reserves one position for the precursor, so at most 63 fragment peaks are retained. No retraining was done. Original MRRs were 0.295745 / 0.311189; corrected MRRs are 0.301448 / 0.315193. The original JSON files are retained as historical training outputs; use [corrected metrics](results/top64_validation_results.json) for final reporting. Exact historical training src commit is unavailable; inference used a private snapshot of shared main code with the top-64 patch. The baseline is team-reported, not a matched rerun under this query setting.

## Kaggle evidence

Both submissions succeeded under GROUP_PROGRAMMING_01_a, November 30, 2026 (Pacific), Version 2: E201 **0.063**, E202 **0.073**. The notebooks use the private weights, shared-code JSON and offline RDKit wheels inputs plus competition data; Internet OFF is required. The exported notebooks show the patch and successful CSV generation. Numeric submission references were not supplied. Optional E203 was not run.

- [E201 submission notebook](E201_kaggle_submission.ipynb)
- [E202 submission notebook](E202_kaggle_submission.ipynb)
- [Leaderboard screenshot](../../results/leaderboard_evidence/nikhil_E201_E202_scores.png)
