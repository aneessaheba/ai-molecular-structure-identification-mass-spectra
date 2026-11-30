# Experiment Log (G.3)

Log **every** experiment, including failed ones. One row per run.

| ID | Date | Member | Model / Change | Why (hypothesis) | Local Val Score | Kaggle Score | Result / Takeaway | Code / Notebook |
|----|------|--------|----------------|------------------|-----------------|--------------|-------------------|-----------------|
| E001 | 2026-11-14 | aneessaheba | Baseline A: precursor-mass match (15 ppm) over training structures, ranked by library frequency | Simplest valid ranking; sets the floor | 0.8235 (val: enveda-np-examples held out, 250 mol) | | Top-1 73%, top-25 99%. Validation molecules are common compounds, so this val set is easy (Class 1 only) | `src/models/library_search.py --no-cosine` |
| E002 | 2026-11-14 | aneessaheba | Baseline B: E001 + greedy cosine (sqrt intensity, top-64 peaks, 1% floor, 0.01 Da) vs candidate reference spectra | Spectral similarity should separate isomers that share a mass | 0.8789 | | +0.055 MRR over E001; top-1 73% → 82%. First Kaggle submission | `src/models/library_search.py`, `kaggle/library_search_baseline/` |
| E401 | 2026-11-30 | Praveen-sud | Pretrained DreaMS embedding similarity search; 1024-D spectrum embeddings ranked candidates using cosine similarity against reference-spectrum embeddings | Test whether a large pretrained MS/MS representation provides stronger structural similarity than direct peak-level cosine | 0.8635 MRR@25 (250 mol); Top-1 0.788, Top-10 0.988, Top-25 0.996 | | DreaMS gave strong retrieval and slightly higher Top-10 than library cosine, but lower MRR and Top-1. 77,459 reference embeddings were cached for efficient evaluation. | `members/Praveen-sud/dreams_e401.py`, `members/Praveen-sud/run_e401.py` |
| E402 | 2026-11-30 | Praveen-sud | Frozen DreaMS embeddings -> MLP fingerprint head (1024 -> 1024 -> 2048) trained on 20,000 spectra to predict Morgan fingerprints | Test whether pretrained spectral representations can predict molecular fingerprints and rank candidates without requiring candidate reference spectra | 0.4981 MRR@25 (250 mol); Top-1 0.332, Top-10 0.844, Top-25 0.916 | | Considerably weaker than spectral retrieval. Best validation loss was 0.07410 at epoch 5; later epochs overfit. The 20k-spectrum training subset was likely insufficient for accurate 2048-bit fingerprint recovery. | `members/Praveen-sud/build_e402_dataset.py`, `members/Praveen-sud/train_e402.py`, `members/Praveen-sud/dreams_e402.py` |
| E403 | 2026-11-30 | Praveen-sud | Score-level blend of normalized library cosine and E401 DreaMS similarity; alpha swept from 0.0 to 1.0 | Test whether DreaMS provides complementary ranking information that improves the stronger classical spectral baseline | 0.8848 MRR@25 at alpha=0.7 DreaMS / 0.3 library cosine; Top-1 0.824, Top-10 0.988, Top-25 0.996 | | Blending improved E401 from 0.8635 to 0.8848, confirming complementary information, but did not surpass standalone library cosine (0.8970 in current validation run). | `members/Praveen-sud/run_e403.py` |
## Failed / Ineffective Approaches

### E402 — DreaMS-to-fingerprint prediction

I trained a 1024 -> 1024 -> 2048 MLP on frozen DreaMS embeddings from 20,000 reference spectra (17,699 unique structures) to predict Morgan fingerprints. The best validation BCE loss was 0.07410 at epoch 5, after which validation loss increased while training loss continued decreasing, indicating overfitting. On the shared 250-molecule validation set, the model reached MRR@25 = 0.4981, substantially below both direct DreaMS similarity and library cosine. This showed that the limited training subset was not sufficient to accurately recover detailed molecular fingerprints from spectral embeddings, although the approach remains useful because it does not require candidate reference spectra.


## Failed / Ineffective Approaches
_For each: what was tried, what happened, why we think it failed, and what we learned._
