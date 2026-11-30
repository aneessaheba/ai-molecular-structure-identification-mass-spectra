# Praveen Seera — DreaMS Experiments

## Contribution Overview

My assigned part of the project focused on evaluating pretrained **DreaMS mass-spectrum representations** for molecular structure identification.

I implemented and evaluated three experiments:

- **E401:** Pretrained DreaMS embedding similarity search
- **E402:** DreaMS embedding to Morgan fingerprint prediction
- **E403:** Score-level blending of DreaMS similarity and the library cosine baseline

All experiments were evaluated using the team's shared validation protocol containing **250 held-out molecules from `enveda-np-examples`**. Candidate structures were retrieved using a ±15 ppm precursor-mass window and evaluated using **MRR@25**.

---

## Environment

The experiments were run locally using:

- Python 3.11
- PyTorch 2.2.1 + CUDA 12.1
- NVIDIA GeForce RTX 2060 (6 GB VRAM)
- Pretrained DreaMS model
- RDKit
- NumPy / Pandas

A separate Python environment was used for DreaMS to avoid dependency conflicts with the main project environment.

Before implementing the experiments, I verified the pretrained model using 10 real CASMI spectra. DreaMS successfully generated an embedding matrix of:

`(10, 1024)`

All generated embedding values were finite.

---

# E401 — DreaMS Embedding Similarity Search

## Goal

The goal of E401 was to test whether pretrained DreaMS representations could improve candidate ranking compared with direct peak-level spectral cosine similarity.

Instead of directly comparing MS/MS peaks, each query and reference spectrum was passed through the pretrained DreaMS model to generate a **1024-dimensional embedding**.

For each candidate structure, I compared the query embeddings against the embeddings of its available reference spectra using cosine similarity.

For every query spectrum, the maximum similarity against the candidate's reference spectra was selected. These values were averaged to obtain the candidate score.

## Optimization

The first implementation embedded reference spectra one at a time. Although correct, this was very slow: evaluating only 10 molecules required approximately 4,909 seconds.

I therefore implemented batched DreaMS inference and persistent reference-embedding caching.

The final evaluation cached **77,459 reference-spectrum embeddings**, allowing candidate scoring to be performed primarily using vector operations instead of repeated neural-network inference.

## Results

| Metric | E401 |
|---|---:|
| MRR@25 | **0.8635** |
| Top-1 | 0.788 |
| Top-10 | **0.988** |
| Top-25 | 0.996 |
| Validation molecules | 250 |

The current library-cosine validation run achieved MRR@25 = **0.8970**, so DreaMS did not outperform the classical baseline in overall ranking quality.

However, DreaMS achieved **Top-10 = 0.988**, compared with 0.980 for the library-cosine baseline. This suggested that DreaMS was capturing useful complementary spectral information even when the correct structure was not ranked first.

---

# E402 — DreaMS to Molecular Fingerprint Prediction

## Goal

E402 tested whether DreaMS embeddings could be converted directly into molecular fingerprints.

This approach is useful conceptually because candidate molecules can be scored using their molecular fingerprints without requiring reference MS/MS spectra for every candidate.

## Training Dataset

I created a reproducible training subset containing:

- **20,000 spectra**
- **17,699 unique molecular structures**
- DreaMS embedding dimension: **1024**
- Morgan fingerprint dimension: **2048**
- Morgan radius: 2

The shared validation library (`enveda-np-examples`) was excluded from this training data to prevent validation leakage.

Generating the 20,000 frozen DreaMS embeddings required approximately **1,027 seconds** on the RTX 2060.

## Architecture

The fingerprint prediction head used:

`1024 -> 1024 -> 2048`

with:

- ReLU activation
- Dropout = 0.20
- AdamW optimizer
- BCEWithLogitsLoss
- 25 training epochs

The pretrained DreaMS model remained frozen.

## Training Behavior

The best validation loss was:

**0.07410 at epoch 5**

After epoch 5, training loss continued decreasing while validation loss increased. This indicated overfitting, so the epoch-5 checkpoint was retained as the best model.

## Results

| Metric | E402 |
|---|---:|
| MRR@25 | **0.4981** |
| Top-1 | 0.332 |
| Top-10 | 0.844 |
| Top-25 | 0.916 |

The fingerprint approach was considerably weaker than direct spectral retrieval.

A likely limitation is that predicting a sparse 2048-bit structural fingerprint from only 20,000 spectra is a difficult learning problem. Although bit-level validation accuracy was high, this metric was influenced by the large number of zero fingerprint bits and did not translate into strong molecular ranking performance.

This experiment was still useful because it demonstrated the difficulty of recovering detailed molecular structure information from a relatively small supervised subset of pretrained spectral embeddings.

---

# E403 — DreaMS + Library Cosine Blend

## Goal

E401 achieved lower overall MRR than the library-cosine baseline but slightly stronger Top-10 retrieval.

I therefore tested whether the two models contained complementary ranking information.

The candidate scores from both methods were min-max normalized within each candidate set and combined as:

`blend = (1 - alpha) * library_cosine + alpha * DreaMS`

I evaluated alpha values from 0.0 to 1.0 in increments of 0.1.

## Best Blend

The best result occurred at:

- DreaMS weight (`alpha`) = **0.7**
- Library cosine weight = **0.3**

## Results

| Metric | E403 |
|---|---:|
| MRR@25 | **0.8848** |
| Top-1 | 0.824 |
| Top-10 | **0.988** |
| Top-25 | 0.996 |

Blending improved DreaMS from:

**0.8635 → 0.8848 MRR@25**

This confirmed that the classical peak-level similarity and pretrained DreaMS representations provide complementary ranking signals.

However, the blend still did not outperform the current standalone library-cosine result of **0.8970 MRR@25**.

---

# Overall Comparison

| Method | MRR@25 | Top-1 | Top-10 | Top-25 |
|---|---:|---:|---:|---:|
| Mass-only | 0.8237 | 0.732 | 0.960 | 0.992 |
| Library cosine | **0.8970** | **0.844** | 0.980 | 0.996 |
| E401 — DreaMS similarity | 0.8635 | 0.788 | **0.988** | **0.996** |
| E402 — Fingerprint head | 0.4981 | 0.332 | 0.844 | 0.916 |
| E403 — 70% DreaMS + 30% cosine | 0.8848 | 0.824 | **0.988** | **0.996** |

---

# Main Takeaways

The pretrained DreaMS model produced meaningful spectrum representations and performed well for direct similarity-based retrieval.

The classical library-cosine model remained the strongest standalone method for MRR@25 and Top-1 accuracy on the shared validation set.

DreaMS achieved slightly stronger Top-10 retrieval, showing that its learned representations capture information that differs from direct peak matching.

The E403 blend improved substantially over standalone DreaMS, confirming that the two scoring approaches contain complementary information.

The fingerprint prediction experiment was considerably weaker. The training curve showed overfitting after five epochs, and a larger and more diverse supervised training set would likely be necessary for stronger fingerprint reconstruction.

Overall, my experiments showed that pretrained spectral representations are useful for molecular candidate retrieval, but on this validation set the best use of DreaMS was as a complementary ranking signal rather than as a complete replacement for classical library matching.

---

# Files

### E401

- `dreams_e401.py`
- `run_e401.py`
- `e401_full_results.csv`

### E402

- `build_e402_dataset.py`
- `train_e402.py`
- `dreams_e402.py`
- `run_e402.py`
- `e402_training_history.csv`
- `e402_full_results.csv`

### E403

- `run_e403.py`
- `e403_alpha_sweep.csv`
- `e403_best_results.csv`

The full experiment records are also documented in:

`experiments/experiment_log.md`