# Hand-off: Prakhar (@prakharsinghpersonal)

Measured results generated from this run. Kaggle training/submission evidence is separate.

| Experiment | Model | Local MRR@25 | Top-1 | Top-10 | Kaggle |
|---|---|---|---|---|---|
| E002 rerun | Library cosine | 0.891360 | 0.8360 | 0.9760 | Pending |
| E301 | Dual MLP, symmetric InfoNCE | 0.648278 | 0.4760 | 0.9600 | Pending |
| E302 | Same-formula hard negatives | 0.610927 | 0.4320 | 0.9360 | Pending |
| E303 | Blend selected on tuning half (full score exploratory) | 0.891360 | 0.8360 | 0.9760 | Pending |

## E301

Input: 1,000 intensity bins and 12 metadata values; molecule: 2,048 Morgan bits. MLP encoders produce L2-normalized embeddings; query spectra are averaged and re-normalized.
Model configuration: `{"dropout": 0.2, "embedding_dim": 256, "fingerprint_dim": 2048, "hidden_dim": 1024, "spectrum_dim": 1012, "temperature": 0.07}`.
Training configuration: `{"amp": true, "batch_size": 512, "epochs": 20, "hard_negatives": 0, "learning_rate": 0.001, "patience": 4, "seed": 42, "weight_decay": 0.01}`.
Data: 736,369 spectra, 253,679 training structures, 13,351 early-stopping structures. All 250 external-validation structure identities are excluded before splitting.
Ran 12 epochs, selected epoch 8; training time 1.8 minutes. Hardware/environment: `{"cuda": "13.0", "device": "Tesla T4", "packages": {"numpy": "2.1.3", "pandas": "2.3.3", "pyarrow": "23.0.1", "rdkit": "2026.3.3", "torch": "2.11.0+cu130"}}`.

## E302

Input: 1,000 intensity bins and 12 metadata values; molecule: 2,048 Morgan bits. MLP encoders produce L2-normalized embeddings; query spectra are averaged and re-normalized.
Model configuration: `{"dropout": 0.2, "embedding_dim": 256, "fingerprint_dim": 2048, "hidden_dim": 1024, "spectrum_dim": 1012, "temperature": 0.07}`.
Training configuration: `{"amp": true, "batch_size": 512, "epochs": 20, "hard_negatives": 3, "learning_rate": 0.001, "patience": 4, "seed": 42, "weight_decay": 0.01}`.
Data: 736,369 spectra, 253,679 training structures, 13,351 early-stopping structures. All 250 external-validation structure identities are excluded before splitting.
Ran 11 epochs, selected epoch 7; training time 3.0 minutes. Hardware/environment: `{"cuda": "13.0", "device": "Tesla T4", "packages": {"numpy": "2.1.3", "pandas": "2.3.3", "pyarrow": "23.0.1", "rdkit": "2026.3.3", "torch": "2.11.0+cu130"}}`.

Extra negatives are distinct training structures with the same formula; positives anywhere in the batch are excluded. Extra molecule columns enter spectrum→molecule InfoNCE; the reverse loss uses paired molecules only. Validation loss uses the same fixed random-negative batches for both variants.
Total extra negative columns across training: 7,097,392.

## E303: frozen blend

Selected E301 with alpha=0; score = alpha × CLIP cosine + (1−alpha) × library cosine. Model/alpha were selected on the deterministic tuning half only.
Separate confirmation: n=125, blend MRR=0.856987, library MRR=0.856987. Full-set E303 includes tuning molecules and is exploratory.

## Ineffective approaches and interpretation

- E301: MRR=0.648278, below/equal to library=0.891360. A plausible explanation is that 1 Da bins discard fine fragment-mass detail and retrieval must generalize to held-out structures, whereas the library has direct reference spectra. This explanation is a hypothesis, not a measured causal result.
- E302: MRR=0.610927, below/equal to library=0.891360. A plausible explanation is that 1 Da bins discard fine fragment-mass detail and retrieval must generalize to held-out structures, whereas the library has direct reference spectra. This explanation is a hypothesis, not a measured causal result.

## Figure

![Training curves and measured validation MRR](figure.png)

## Scope and remaining evidence

This scorer reranks structures already in the reference library and does not propose unseen structures. It therefore does not solve novelty Classes 2/3 by itself. Local evaluation follows the team validator (stored InChIKey14), rather than reimplementing Kaggle tautomer canonicalization.
Kaggle scores, leaderboard screenshots, team membership, and PR submission remain unverified. Import the offline submission notebook, attach the exported private dataset and competition, and run with internet off. Submit each model in its own available daily slot. Add real scores/screenshots to the shared submission log after the competition run.

## Additional measured interpretation

E302 reduced internal held-out InfoNCE loss from E301's 1.687898 to 1.599418, but its shared
MRR@25 fell from 0.648278 to 0.610927 (−0.037351). This is direct evidence that the random-batch
early-stopping objective did not predict improvement on this mass-matched candidate ranking task.
The cause of the decline is not established; an internal mass-matched ranking validation protocol
and controlled negative-sampling ablations would be useful next experiments.

Both standalone models are below the measured library baseline (0.891360). E303 selected alpha=0
on its tuning half and therefore reproduces the library baseline; it is not a new improved model.
The separate confirmation MRR is 0.856987 for both E303 and the baseline (125 molecules).
These are local validation results produced on Kaggle, not public leaderboard scores.

The complete private training outputs were saved as Version 2, the archives were downloaded and
passed CRC checks, both checkpoints loaded with weights_only=True, and their implementation hashes
match the local source. The idle GPU session was stopped. Competition submission and a GitHub PR
remain pending; no WhatsApp/email messages were sent.

## Later completion — November 29, 2026

The earlier pending notes describe the training handoff checkpoint. Both offline tests and hidden-test
submissions subsequently succeeded. Public scores are E301 **0.130**, E302 **0.125**; Team B membership
was verified, and [PR #16](https://github.com/aneessaheba/ai-molecular-structure-identification-mass-spectra/pull/16) is open.
See [official results and screenshots](../2026-11-29_submission/README.md). No team messages were sent.
