# Prakhar: Contrastive Spectrum–Molecule Retrieval (CLIP-style)

**Kaggle team:** GROUP_PROGRAMMING_01_b · **Experiment IDs:** E300–E399
Read [members/README.md](../README.md) first (setup, validation, Kaggle, logging).

## The idea
Train **two encoders**, one for spectra and one for molecules, so that a spectrum and its true molecule land **close together** in the same 256-dim space, and wrong molecules land far away (like CLIP does for images and captions).
Score each candidate = cosine similarity between the spectrum embedding and the candidate's embedding.
This learns the ranking task directly, unlike fingerprint prediction, which learns a proxy.

```
spectrum ─► bin_spectrum ─► spectrum encoder (MLP) ─┐
                                                    ├─► cosine ─► score
candidate ─► morgan_fp ─► molecule encoder (MLP) ───┘
```

---

## Model 1: Two MLP encoders + InfoNCE (due Thu Nov 19)

**Data**
```python
from src.data.dataset import load_training, split_by_structure
from src.features.featurize import bin_spectrum, metadata_vector, morgan_fps
df = load_training(max_per_structure=3)          # sample=200_000 while debugging
tr, va = split_by_structure(df, val_frac=0.05)
```

**Network** (PyTorch)
- Spectrum encoder: input = `bin_spectrum` (1000) ⊕ `metadata_vector` (12) → `Linear 1012→1024 → ReLU → Dropout 0.2 → Linear 1024→256`, then L2-normalise.
- Molecule encoder: input = `morgan_fp` (2048) → `Linear 2048→1024 → ReLU → Linear 1024→256`, then L2-normalise.
- **Loss: InfoNCE** with in-batch negatives: `logits = S @ M.T / τ`, cross-entropy with targets = diagonal, applied both ways (spectra→molecules and molecules→spectra). τ learnable, init 0.07.
- **Important:** a batch must not contain the same structure twice (it would count as a "negative"). Sample one spectrum per structure per batch.
- AdamW lr 1e-3, batch 512 (bigger = more negatives = better), ~20 epochs, early stopping on `va` loss.

**Scorer:** embed each spectrum, **average** the embeddings (re-normalise), embed each candidate's fingerprint, return the cosine similarities. Validate → E301.

## Model 2: Hard negatives (due Sun Nov 22)
Random negatives are too easy. The real task is telling **isomers** apart (same formula).
For each training structure, add 1–3 **same-formula** structures as extra negatives:
```python
structs = pd.read_parquet("data/processed/structures.parquet")   # inchikey14, smiles, formula, mass
isomers = structs.groupby("formula").smiles.apply(list)           # formula → list of SMILES
```
Add their embeddings as extra columns in the logits matrix. Log E302: does it beat Model 1?

## Model 3 (optional, Tue Nov 24)
- **Blend** with the baseline: `a * clip_score + (1 - a) * candidates.cosine`, sweep a; and/or
- ablation: embedding size 128 vs 256 vs 512, or fixed vs learnable τ.

---

## What to expect
- Alone it may be below the 0.929 baseline on validation (all validation molecules are in the library). The hard-negative model and the blend are where you can gain.
- Watch for **collapse** (all embeddings identical, loss stuck at log(batch)). If so, lower lr and check the L2-normalisation.

## Kaggle notes
Upload both encoders' weights as `casmi-prakhar-weights`. Needs RDKit for fingerprints; tell Anees if `import rdkit` fails on Kaggle.

## Checklist
- [ ] Send Anees your GitHub username; accept invites; setup done, baseline 0.929 (Nov 15)
- [x] Model 1 trained, validated, logged (E301), submitted to Kaggle: **0.130 public**, completed Nov 29 (original target Nov 19).
- [x] Model 2 trained, validated, logged (E302), submitted to Kaggle: **0.125 public**, completed Nov 29 (original target Nov 22).
- [x] (Optional) E303 blend evaluated: alpha=0; no improvement, not submitted.
- [x] Hand-off README, figure, training/offline/leaderboard screenshots and [PR #16](https://github.com/aneessaheba/ai-molecular-structure-identification-mass-spectra/pull/16) ready (completed Nov 29; original target Nov 25).

## Recorded completion — November 29, 2026

- [x] GitHub username confirmed and member folder aligned with merged team PR #7.
- [x] Kaggle account prakharsinghsjsu verified on GROUP_PROGRAMMING_01_b.
- [x] Full-data GPU training with structure-disjoint validation and saved checkpoints completed.
- [x] Shared local validation measured: library 0.891360; E301 0.648278; E302 0.610927.
- [x] E303 evaluated on tuning/confirmation split: alpha=0, no improvement.
- [x] Both CPU/Internet-OFF saved inference tests passed, 400 validated example rows each.
- [x] Two allocated competition slots confirmed by the user; E301/E302 submitted and succeeded.
- [x] Official public scores, screenshots, experiment rows and submission rows recorded.
- [x] Contribution pushed and PR #16 opened.
- [ ] Anees reviews and merges the contribution.

The original setup checkbox includes sending a group message, which was not performed automatically.
The measured 0.891360 baseline uses the historical shared-source snapshot; main's tuned 0.929 configuration
is different. [Measured training](results/2026-11-28_kaggle/README.md),
[offline verification](results/2026-11-29_offline/README.md),
[official submission evidence](results/2026-11-29_submission/README.md).
