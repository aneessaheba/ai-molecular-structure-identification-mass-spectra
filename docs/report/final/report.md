::: {custom-style="Title"}
Molecular Structure Identification from Tandem Mass Spectra: Library Search, Fingerprint Prediction and Database Re-ranking for Enveda CASMI 2026
:::

::: {custom-style="Author"}
**DATA 266, Fall 2026 --- Project Group 1**
:::

::: {custom-style="Author"}
Anees Saheba Guddi, Cyril Goud Bhooma Goud, Nikhil Kanaparthi, Prakhar Kumar Singh, Praveen Seera, Srinidhi Gowda Jayaramegowda, Vrishin Dharmesh Kunnatham Parambath, Yash Shevkar
:::

::: {custom-style="Author"}
Kaggle teams: `GROUP_PROGRAMMING_01_a` (Anees, Yash, Srinidhi, Nikhil) and `GROUP_PROGRAMMING_01_b` (Cyril, Praveen, Vrishin, Prakhar)
:::

::: {custom-style="Abstract"}
***Abstract---***The Enveda CASMI 2026 competition asks for up to 25 ranked candidate structures for each unknown natural-product-like molecule, given its tandem mass spectra, and scores them by mean reciprocal rank (MRR@25). We built a shared pipeline in which every model is a scorer over precursor-mass candidates, and eight members compared more than twenty models from three families: spectral library search (greedy cosine, entropy similarity, analog search, a LightGBM re-ranker, pretrained DreaMS embeddings), learned structure prediction (fingerprint MLPs, peak-set transformers, contrastive retrieval, a fingerprint network with a LambdaRank re-ranker over database candidates) and structure generation (analog enumeration, a spectrum-to-SELFIES transformer). The library baseline scored 0.879 on our 250-molecule validation set but only 0.135 on the public leaderboard. The reason is that the validation set contains only molecules with reference spectra, while most test molecules have none, and a pipeline whose candidates come only from the training set scores zero on them. Improvements to library matching that were worth +0.05 locally moved the leaderboard by at most 0.009. The change that mattered was ranking candidates from a structure database: adding COCONUT (471,132 structures) and a spectra-free ranker raised team \_b from 0.135 to 0.291 (+0.156), and the same step raised a simple analog search from 0.144 to 0.235. The best score from models we built ourselves is 0.291 for team \_b and 0.153 for team \_a. As a third model, team \_a ran a public community pipeline and added a re-ranking stage built from our analog search; it scored 0.512, the same as the pipeline unchanged, so our stage ran correctly but did not add to a pipeline that was already saturated. Team \_b repeated the test on the same public notebook with a different scorer and reached the same result (0.511). We also report a two-class leaderboard proxy fitted to our own public scores. It predicted two later submissions within 0.01 and missed two by about 0.05; the larger miss was a database-popularity prior that looked strong on our validation molecules and did not carry over to the hidden test.
:::

::: {custom-style="Index Terms"}
***Index Terms---**tandem mass spectrometry, molecular structure identification, spectral library search, molecular fingerprints, learning to rank, natural products.*
:::

# [I. Introduction]{.smallcaps}

Liquid chromatography with tandem mass spectrometry (LC-MS/MS) is the main tool for finding out which small molecules are in a biological sample. The instrument isolates an ion, breaks it apart, and records the masses and intensities of the fragments. Turning that fragment spectrum back into a chemical structure is the unsolved part. Reference libraries cover only a small share of known chemistry, and natural products, the molecules Enveda cares about, are especially poorly covered.

The Enveda CASMI 2026 Kaggle competition \[1\] continues the Critical Assessment of Small Molecule Identification series \[2\] as a code competition. For each unknown molecule we receive one or more MS/MS spectra and must return up to 25 candidate structures as SMILES, best first. Each hidden test molecule belongs to one of three novelty classes: its structure has public reference spectra (Class 1), its structure is in PubChem or COCONUT but has no public spectra (Class 2), or it is not in PubChem at all (Class 3). The class mix is not disclosed.

Our objective was to build a reproducible pipeline, establish a library-search baseline for both Kaggle teams, and have each member develop and submit two to three architectures on top of it. This report makes three contributions:

1.  A controlled comparison of more than twenty scoring approaches on one validation protocol (Section VI), with their public leaderboard scores where submitted (Section VIII).

2.  An explanation, with evidence, of why local validation overstated every library model by a factor of about 6.5, and a two-class leaderboard proxy that corrects for it (Section VII).

3.  The finding that candidate reach, not match quality, decided our score: the one step that moved the leaderboard beyond its noise was ranking structures the training set does not contain (Sections VIII and IX).

# [II. Related Work]{.smallcaps}

**Spectral library search.** The standard way to identify a spectrum is to compare it with reference spectra of known compounds using a dot-product (cosine) score on intensity-weighted peaks \[3\]. GNPS made this available at community scale and added molecular networking, which links unknowns to known analogs through spectral similarity \[4\]. Li et al. showed that spectral entropy similarity is more robust than the dot product for small-molecule identification \[5\]. matchms provides open implementations of cleaning and similarity functions \[6\]. Learned similarities such as Spec2Vec \[7\] and MS2DeepScore \[8\] train an embedding so that spectral similarity tracks structural similarity. Library search can only return compounds that have reference spectra, which is the limit our baseline ran into.

**Fingerprint prediction and database search.** CSI:FingerID \[9\] and SIRIUS 4 \[10\] predict a molecular fingerprint from the spectrum and its fragmentation tree, then rank candidates from a structure database by how well their fingerprints fit. MIST \[11\] replaces the kernel methods with a transformer over chemical-formula-annotated peaks. This family can identify compounds that have no reference spectrum, as long as the structure is in a database, which is exactly the Class 2 case. Our fingerprint MLPs and the E106 system follow this design with much simpler inputs (binned spectra, no formula annotation).

**Forward simulation.** MetFrag \[16\] and CFM-ID \[17\] score a candidate by predicting its fragments and comparing them with the measured spectrum; ICEBERG \[18\] does this with a neural fragmentation model. The strongest public notebooks in this competition use such simulators to re-order candidates of the same formula. We did not, for compute reasons (Section X).

**De novo generation.** MSNovelist \[14\] generates SMILES from a predicted fingerprint and formula; MassSpecGym \[12\] benchmarks de novo generation and retrieval and reports that de novo accuracy remains close to zero for exact structure recovery. SELFIES \[15\] is a string representation in which every sequence decodes to a valid molecule. One of our models is a spectrum-to-SELFIES transformer aimed at Class 3.

**Pretrained spectrum encoders.** DreaMS \[13\] is a transformer pretrained on millions of unannotated spectra whose embeddings transfer to similarity search and property prediction. One member used it for similarity search and as the input to a fingerprint head (Section VI-I).

**Set transformers and contrastive retrieval.** The transformer \[29\] processes a spectrum as an unordered set of peaks, which avoids binning the m/z axis. Contrastive training with the InfoNCE loss \[23\], popularised for paired data by CLIP \[30\], learns two encoders so that a spectrum and its molecule are close in a shared space. Two members built models of these kinds (Sections VI-G and VI-H).

**Candidate databases and ranking.** COCONUT \[19\] collects open natural-product structures; PubChem \[26\] and PubChemLite \[24\] are the general-purpose sources. Morgan (extended-connectivity) fingerprints \[20\] are the usual structural representation. For ranking candidate lists we use LambdaRank \[22\] as implemented in LightGBM \[21\]. High-dimensional retrieval suffers from hubness, where a few items are near neighbours of many queries \[25\]; one of the E106 re-ranker\'s feature groups corrects for it.

# [III. Competition Understanding and Problem Formulation (G.1)]{.smallcaps}

**Task.** Predict the 2D structure of each unknown molecule. The unit of prediction is the molecule (`molecule_id`), not the spectrum: a molecule has 1 to 16 spectra taken with different adducts or collision energies, and the evidence has to be combined.

::: {custom-style="Figure"}
![](./figures/image1.png){width="6.30in"}
:::

::: {custom-style="Figure Caption"}
**Fig. 1.** The task on one validation molecule. The three best candidates by library cosine are isomers of the same formula; the correct one is ranked second, which scores 1/2.
:::

**Input.** `test.parquet` holds about 1,500 spectra for about 400 molecules, all from a Bruker timsTOF. Each row has the peak arrays (`ms2_mzs`, `ms2_normalized_intensities`, base peak = 1.0), `base_peak_intensity`, adduct (one of ten), `ionization_mode`, `precursor_mz` and `collision_energy_ev`. The file that can be downloaded is a placeholder built from training rows; Kaggle swaps in the hidden test when a notebook is re-run for scoring.

**Training data.** `train.parquet` has 2,539,608 labelled spectra of 275,810 unique structures from 11 libraries, with `normalized_smiles`, inchikey14, `molecular_formula`, `ingest_lib` and `precursor_error_ppm` in addition to the test columns.

**Output.** `submission.csv` with one row per `molecule_id` and up to 25 SMILES joined by ;, best guess first. A file is rejected if a column or an ID is missing, an ID is duplicated, a value is null, or a row has more than 25 guesses.

**Metric.** MRR@25: the mean over molecules of 1/rank of the first correct guess, 0 if it is not in the top 25. A guess is correct if the first block of its InChIKey matches the answer after RDKit \[27\] tautomer canonicalisation (RDKit 2026.03.3). Stereochemistry and tautomer form do not count, so two guesses that differ only in those waste a slot.

**Rules and constraints.**

| **Constraint** | **Value** | **Consequence for us** |
|-----------------|-------------------------|-------------------------------|
| Code competition | Submission must come from a Kaggle notebook | Every model had to be packaged as an offline notebook plus datasets |
| Internet | Off during the scored run | Weights, shared code, RDKit wheels and candidate databases attached as Kaggle datasets |
| Runtime | 9 hours, CPU or GPU | Not binding: our runs took 10 to 75 minutes on CPU |
| Submissions | 5 per day per team | Shared by four people; forced a choice of what to probe |
| External data | Allowed if free and public, pretrained models included | COCONUT and PubChem tables are legal; NIST-derived data is excluded by the host |
| Team size | 5 on Kaggle | Our group of 8 competes as two Kaggle teams, graded together |
| Deadlines | Entry and merge Dec 7; final submission Dec 14 (23:59 UTC) | The report is due Dec 1, so results stop at Nov 30 |

**Formulation.** We treat the task as candidate ranking. For each molecule: (1) estimate the neutral mass from the precursor m/z and adduct; (2) retrieve candidate structures within a mass window; (3) score each candidate against the molecule\'s spectra; (4) return the top 25 after removing duplicates. Every model in the project implements step 3 through one interface, `Scorer.score(spectra, candidates)`, and may add candidates of its own through `extra_candidates(spectra)`. This is what made the models comparable: the candidate lists, the validation molecules and the metric code are the same for all of them.

::: {custom-style="Figure"}
![](./figures/image2.png){width="6.30in"}
:::

::: {custom-style="Figure Caption"}
**Fig. 2.** The shared pipeline. Each member replaced only the scorer; a model may also add candidates of its own.
:::

**Resources.** Kaggle notebooks (free GPU quota of about 30 h per week per user), Google Colab (Tesla T4), and laptops. The shared code lives in `src/`; `scripts/package_src_for_kaggle.sh` uploads it as the Kaggle dataset casmi-team-src.

# [IV. Data Exploration and Processing (G.2)]{.smallcaps}

The exploration is in `notebooks/eda/01_data_exploration.ipynb` (figures `results/figures/eda_01` to `eda_09`). Table I lists each finding next to the design decision it led to.

::: {custom-style="Table Title"}
**TABLE I. EDA findings and the decisions they informed**
:::

| **Finding** | **Evidence** | **Decision** |
|-------------------------|-----------------------|------------------------|
| One library, `enveda-180`, is 45% of the spectra (1,153,785) but is drug-like synthetic chemistry. The only data from the test\'s instrument and chemistry is `enveda-np-examples`: 1,184 spectra, 250 molecules. | Fig. 3 | Hold out `enveda-np-examples` as the validation set. Cap spectra per structure (3) when training so `enveda-180` does not dominate. |
| All 250 validation structures also occur in another library. | Overlap cell | The validation set measures Class 1 only. Local scores will overestimate the leaderboard. This turned out to be the most important sentence in the notebook (Section VII). |
| 10.2% of structures occur in more than one library. | Overlap cell | Every split is by structure (inchikey14), never by spectrum. |
| 14.3% of training spectra have an adduct outside the ten test adducts. Positive mode dominates. | `eda_02_adducts.png` | Keep both modes in the reference, compare same-mode spectra only, drop non-test adducts for learned models. |
| Mass alone leaves a median of 15 candidate structures within ±15 ppm (mean 36.5, max 359); 38% of validation molecules have more than 25. The median molecule has 6 same-formula isomers. | Fig. 4 | Mass retrieval cannot be the answer; candidates must be re-ranked by spectral evidence. Isomers are the hard cases. |
| 94.6% of training spectra are within 15 ppm of their formula mass; the timsTOF libraries are 100% within 15 ppm. Several public libraries have long tails (gnps 95th percentile 1,747 ppm). | Fig. 5 | A ±15 ppm candidate window is safe for test spectra. Drop training spectra with error above 20 ppm before fitting learned models. |
| timsTOF spectra are peak-rich (median 142 peaks in `enveda-np-examples` against 42 in train overall), and most peaks are noise: in the public sample file 92.6% of peaks are below 1% of the base peak. | `eda_06_num_peaks.png`, `eda_07_intensity.png` | Clean every spectrum: 1% intensity floor, drop peaks above precursor + 2 Da, keep the 64 most intense, square-root intensities, L2-normalise. |
| 13.3% of training spectra have no usable collision energy. | `eda_08_collision_energy.png` | Collision energy is an optional input, zero-encoded when missing. |
| Molecules have several spectra (median 3 in the public sample file). | `eda_09_spectra_per_molecule.png` | Aggregate per molecule: for each candidate, average the best match over the molecule\'s spectra. |

::: {custom-style="Figure"}
![](./figures/image3.png){width="6.30in"}
:::

::: {custom-style="Figure Caption"}
**Fig. 3.** Spectra and unique structures per training library, on log axes. `enveda-np-examples`, the validation set, is highlighted.
:::

::: {custom-style="Figure"}
![](./figures/image4.png){width="6.30in"}
:::

::: {custom-style="Figure Caption"}
**Fig. 4.** Number of training structures within ±15 ppm of each validation molecule\'s mass. The dashed line marks the 25 guesses allowed.
:::

::: {custom-style="Figure"}
![](./figures/image5.png){width="6.30in"}
:::

::: {custom-style="Figure Caption"}
**Fig. 5.** Absolute precursor mass error by library, for errors under 100 ppm. The dashed line is the 15 ppm candidate window.
:::

The \"public sample file\" in two rows is the downloadable `test.parquet`. It is a copy of 1,213 `enveda-180` training rows (every row matches a training row on precursor m/z, adduct and peak count), so it shows what the instrument produces but says nothing about the hidden test\'s chemistry or class mix.

**Reference library.** `src/data/build_reference.py` cleans every training spectrum, keeps those with at least 3 peaks, and writes one table of spectra and one of structures sorted by formula mass: 2,370,323 spectra and 274,506 structures. A rebuild takes under a minute on a laptop and about 10 minutes on a Kaggle CPU.

**Validation protocol.** `src/evaluation/validate.py` uses the 250 `enveda-np-examples` molecules as queries and every other library as the reference. `evaluate(model)` returns MRR@25 and top-1/10/25 accuracy. `evaluate(model, hide_true=True)` removes the true structure from the library candidates, so only a model that proposes its own candidates can score; the library baseline scores exactly 0 there. The training loader `load_training()` removes every spectrum of every validation structure, including its copies in other libraries.

# [V. Baseline (G.1, G.2)]{.smallcaps}

**E001, mass only.** Candidates within 15 ppm, ranked by how many reference spectra each has. MRR@25 0.8235, top-1 73%.

**E002, library cosine.** Each candidate is scored by the mean, over the molecule\'s spectra, of the best greedy cosine (0.01 Da tolerance) against the candidate\'s same-mode reference spectra. MRR@25 **0.8789**, top-1 82%, top-25 99%.

**Kaggle.** The E002 notebook (`kaggle/library_search_baseline/`, self-contained, CPU, internet off, about 10 minutes) scored **0.135** on the public leaderboard for both teams: team \_a on 2026-11-15 (ref 58402677), team \_b on 2026-11-27 (ref 59040129).

**A note on the baseline number.** The baseline is quoted as 0.877, 0.8789 and 0.8914 in different places. We traced all three to the same code and data:

- 0.8789 and 0.877 are two ranking paths. The standalone script adds a small frequency prior to the score; the shared `evaluate()` uses it only to break ties.

- 0.8914 is the same code on Colab. The baseline compares only the first 50 reference spectra of each candidate, and which 50 depends on an unstable sort, so the result changes with the pandas/NumPy build. A stable sort gives 0.901 on the same data.

- Comparing all reference spectra removes the dependence entirely (0.9245 on every machine and both paths).

Each member\'s results below are compared with the baseline measured in the same environment. The lesson is in Section X.

# [VI. Models and Experiments (G.3)]{.smallcaps}

Table II lists every model with a result in the repository, in the order of Sections VI-A to VI-J. \"Local\" is MRR@25 on the 250 validation molecules with library candidates. The `hide_true` column is only meaningful for models that add candidates.

::: {custom-style="Table Title"}
**TABLE II. Models, local validation and public leaderboard**
:::

| **ID** | **Member (team)** | **Model** | **Local MRR@25** | **`hide_true`** | **Public LB** |
|-------|-----------|------------------------|---------|-----------|------------|
| E001 | Anees (\_a) | Mass match + library frequency | 0.8235 | 0 | --- |
| E002 | Anees (\_a) | Library search, greedy cosine (baseline) | 0.8789 | 0 | **0.135** |
| E006 | Anees (\_a) | Tuned library search: all reference spectra, top-32 peaks | 0.9289 | 0 | 0.135 |
| E501 | Srinidhi (\_a) | Weighted spectral entropy similarity | 0.9294 | --- | 0.134 |
| E502 | Srinidhi (\_a) | LightGBM LambdaRank on 15 features | 0.9107 | --- | 0.133 |
| E711 | Yash (\_a) | Analog + modification enumeration, gate τ 0.7 | 0.8611 | 0.2068 | 0.130 |
| E702 | Yash (\_a) | Spectrum → SELFIES transformer (7.5 M parameters) | not run | 0.0341 | **0.153** |
| E101 | Cyril (\_b) | Fingerprint MLP, 1,000 spectrum bins | 0.4188 | --- | 0.089 |
| E102 | Cyril (\_b) | Fingerprint MLP + neutral losses + metadata | 0.4710 | --- | 0.098 |
| E103 | Cyril (\_b) | E102 blended with library cosine, α 0.2 | 0.8955 | --- | 0.137 |
| E601 | Vrishin (\_b) | Sparse analog search, Tanimoto-weighted | 0.9339 | --- | 0.144 |
| E602 | Vrishin (\_b) | E601 + COCONUT candidates | 0.9114 | 0.508 | 0.235 |
| E107 | Cyril (\_b) | E102 + tuned cosine, α 0.91, + COCONUT | 0.8798 | 0.1612 | 0.178 |
| E106 | Cyril (\_b) | Fingerprint network with analogue search + LambdaRank re-ranker, + COCONUT | see VII | see VII | **0.291** |
| E112 | Cyril (\_b) | E106\'s successor fused with E602 + documentation prior + PubChem channel | see IX | see IX | 0.282 |
| E115 | Cyril (\_b) | Public community pipeline + adduct switch + E112 core scorer as a final re-ranking stage | see VI-J | see VI-J | 0.511 |
| E301 | Prakhar (\_b) | Dual-encoder contrastive retrieval, InfoNCE | 0.6483 | --- | 0.130 |
| E302 | Prakhar (\_b) | E301 + same-formula hard negatives | 0.6109 | --- | 0.125 |
| E201 | Nikhil (\_a) | Peak-set transformer → fingerprint | 0.3014 | --- | 0.063 |
| E202 | Nikhil (\_a) | E201 + neutral-loss encoding and metadata tokens | 0.3152 | --- | 0.073 |
| E401 | Praveen (\_b) | Pretrained DreaMS embedding similarity | 0.8635 | --- | 0.000 (see VI-I) |
| E402 | Praveen (\_b) | DreaMS embedding → fingerprint head | 0.4981 | --- | 0.085 |
| E403 | Praveen (\_b) | DreaMS similarity blended with library cosine | 0.8848 | --- | 0.101 |
| E007 | Anees (\_a) | Public community pipeline + team analog-consensus tail re-rank | see VI-J | see VI-J | 0.512 |

## A. Tuned library search (Anees, E003--E006)

A one-factor-at-a-time sweep of the baseline\'s settings on the validation set (`experiments/sweeps/library_search_sweep.csv` on `origin/anees/library-search-tuning`).

| **Change from E002** | **MRR@25** | **Δ** |
|-----------------------------------------------|-------------|-------------|
| E002 (50 reference spectra per candidate, top-64 peaks, 0.01 Da, mean over spectra) | 0.8789 |  |
| Tolerance 0.002 Da | 0.8674 | −0.012 |
| Max instead of mean over the molecule\'s spectra | 0.8495 | −0.029 |
| Cross-mode matching | 0.8852 | +0.006 |
| 10 reference spectra per candidate | 0.7832 | −0.096 |
| 200 reference spectra | 0.9145 | +0.036 |
| All reference spectra | 0.9245 | +0.046 |
| Top-32 peaks | 0.8841 | +0.005 |
| **All reference spectra + top-32 peaks (E006)** | **0.9289** | **+0.050** |

The largest gain by far comes from removing the cap of 50 reference spectra. Srinidhi reached the same change independently from an error study: 91% of the baseline\'s 46 misses were isomers of the true structure, and the true structure often scored low despite having more than 100 reference spectra, because the cap was applied before the ionisation-mode filter. E006 became the shared default on Nov 29 and was submitted the same day: public 0.135, identical to E002. A tuning effort worth +0.050 on the validation set moved the leaderboard by nothing, which is the clearest single piece of evidence for Section VII-A.

::: {custom-style="Figure"}
![](./figures/image6.png){width="5.78in"}
:::

::: {custom-style="Figure Caption"}
**Fig. 6.** Library-search sweep: validation MRR@25 of each setting against the E002 baseline (0.879).
:::

## B. Spectral entropy similarity and a learned re-ranker (Srinidhi, E500--E511, E502)

**E501.** Replaces cosine with weighted spectral entropy similarity \[5\], implemented in plain NumPy (peaks merged within 0.05 Da, 1% floor, matching within 0.02 Da) and checked against the reference implementation on 1,200 random pairs. It compares against every same-mode reference spectrum. MRR@25 0.9294, top-1 0.892. Against the cosine with the same all-spectra rule (0.9245) the gain is +0.005, and on the tuned pipeline 0.9341 against 0.9286. One molecule moving from second to first changes MRR by 0.002, so entropy is at least as good as cosine but not clearly better on 250 molecules.

**E510, E511 (ineffective).** Tolerance, aggregation and blend variants gave at most +0.002. A bonus for reference spectra with the same adduct made things slightly worse (0.9248 to 0.9276): the scorer already takes the best match over all references, so the bonus mostly lifted weak matches of wrong candidates that happened to share the adduct.

**E502.** A LightGBM LambdaRank model (300 trees, learning rate 0.05) on 15 features per candidate: cosine, entropy score, matched peaks, reference-spectra count, list size, rank by cosine, element counts, ring-plus-double-bond count and number of same-formula candidates. Trained leave-one-library-out on msdial, massbank and mona (7,134 molecules, 260,519 candidate rows, 2.7% positives). MRR@25 **0.9107**, below the entropy score that is one of its own inputs (0.9294). The feature importance explains it: 85% of the gain sits on \"rank by cosine\", which was computed from the weaker 50-spectra cosine, so the model mostly reproduced the weaker ranking. Formula features carried under 3% because isomers share a formula. A tree model scores each row on its own, so list-relative features (rank, gap to the best) matter more than absolute scores; the fix (rank and gap features for the entropy score) was planned but not done. On Kaggle, E501 scored 0.134 and E502 0.133, against 0.135 for the baseline: the same order as local validation, compressed into the leaderboard's noise.

::: {custom-style="Figure"}
![](./figures/image7.png){width="6.30in"}
:::

::: {custom-style="Figure Caption"}
**Fig. 7.** Share of the LightGBM re-ranker\'s gain by feature. Rank by cosine carries 85%.
:::

## C. Analog enumeration and a spectrum-to-SELFIES transformer (Yash, E701--E711, E702)

**E701/E711, analog + modification enumeration.** No training. For each of seven mass-shifting edits (±O, ±CH2, ±H2, ±hexose) it finds library molecules exactly one edit away in mass, keeps the three with the best spectral cosine, applies the edit at every possible site with RDKit reaction templates, and adds the products that land within 15 ppm of the query mass as new candidates. The true structure is generated for 50.8% of validation molecules under `hide_true`, giving MRR@25 **0.2381** where the library baseline scores 0. The cost is on normal molecules: products push correct library hits down (0.8789 → 0.8506). A flat down-weight (E710) only trades one for the other. A confidence gate (E711: down-weight products when the best library cosine is at least τ) is the better trade: at τ 0.7, 0.8611 normal and 0.2068 hidden. Public score **0.130**, 0.005 below the baseline.

**E702, spectrum → SELFIES transformer.** A 4-layer encoder over peak tokens (Fourier features of m/z and neutral loss, plus a metadata token) and a 4-layer decoder that writes SELFIES; d = 256, 8 heads, 7.5 M parameters. Trained for 15 epochs on a Kaggle T4 (99 minutes) on 479,523 spectra of 264,133 structures, AdamW at 5e-4 with warm-up and cosine decay. At inference, beam search with 25 beams per spectrum; generated molecules within 15 ppm of the query mass are added as candidates. Under `hide_true` it recovers the true structure for 5.6% of molecules (MRR@25 0.0341). Every decoded string is a valid molecule, but only 6.9% of them have the right mass: nothing constrains the decoder to the precursor mass, and the validation loss was still falling at epoch 15. Public score **0.153**, team \_a\'s best. The local result does not explain why it beats the baseline by 0.018; that difference is inside the public leaderboard\'s noise (Section VII-A).

::: {custom-style="Figure"}
![](./figures/image8.png){width="6.30in"}
:::

::: {custom-style="Figure Caption"}
**Fig. 8.** Analog enumeration and the SELFIES transformer. A: MRR@25 on normal validation (light) and with the true structure hidden (dark). B: transformer training curves. C: share of validation molecules for which the transformer produced any beam of the right mass, the right formula, and the true structure.
:::

## D. Spectrum-to-fingerprint MLPs (Cyril, E101--E105, E107)

**E101, E102.** An MLP predicts a 2,048-bit Morgan fingerprint from the spectrum; candidates are ranked by Tanimoto similarity between the predicted bit probabilities (averaged over the molecule\'s spectra) and their fingerprints. E101 uses 1,000 spectrum bins (1000 → 1024 → 1024 → 2048); E102 adds 500 neutral-loss bins and 12 metadata values (1512 inputs). Both: ReLU, dropout 0.3, BCE loss, Adam at 1e-3, batch 256, early stopping on a 5% structure-disjoint split. Trained on 699,550 spectra of 267,026 structures on a Colab T4.

| **Model** | **MRR@25** | **Top-1** | **Top-10** | **Top-25** | **Public LB** |
|-----------------------|----------|---------|----------|----------|-----------|
| Library cosine (same environment) | 0.8914 | 0.836 | 0.976 | 0.992 | 0.135 |
| E101 | 0.4188 | 0.260 | 0.756 | 0.884 | 0.089 |
| E102 | 0.4710 | 0.296 | 0.812 | 0.908 | 0.098 |
| E103 (E102 + cosine, α 0.2) | 0.8955 | 0.844 | 0.980 | 0.996 | 0.137 |

Neutral losses and metadata help (+0.052 locally, +0.009 on Kaggle, same direction), but the standalone networks are far below library search on molecules whose spectra are in the library.

**E103, blend.** α × fingerprint score + (1 − α) × cosine, α chosen from {0.1, 0.2, 0.3, 0.5} on the validation set. Best α 0.2: +0.0041 over the baseline. On Kaggle, 0.137 against 0.135; the two submissions pick the same top-1 structure for all 400 test molecules.

**E104, the blend rechecked.** Three things were changed to test whether the gain was real: α selected by repeated 5-fold cross-validation over molecules (20 repeats) with paired bootstrap intervals; the cosine recomputed against all reference spectra; and a second split added. The *Class 2 split* keeps each validation molecule\'s true structure in its candidate list but hides that structure\'s reference spectra, which imitates a molecule known to a database but absent from spectral libraries.

| **Model** | **Class 1 (normal)** | **Class 2 split** |
|--------------------------------------|-------------------|----------------|
| Library cosine, 50 spectra | 0.8914 | 0.1291 |
| All-spectra cosine, top-32 peaks | **0.9286** | 0.1291 |
| E102 alone | 0.4710 | **0.4690** |
| E103 blend, cross-validated | 0.8912 | 0.1643 |
| E104 blend on the all-spectra cosine, cross-validated | 0.9236 | 0.1684 |
| E105 cosine gate, t 0.275 | 0.9300 | 0.2913 |
| E105 cosine gate, t 0.6 | 0.8817 | 0.4135 |

E103\'s gain disappears under cross-validation (−0.0002, 95% interval \[−0.0064, +0.0069\]); 92% of it came from the 31 molecules whose baseline rank depends on the reference order. Against the all-spectra cosine no linear, z-score or rank blend helps (−0.0049 \[−0.0134, +0.0017\]).

**E105, cosine gate.** The Class 2 column shows why blending is the wrong tool. A true structure without reference spectra gets cosine 0, and any weight on the cosine buries it. The gate treats missing spectra as missing instead of dissimilar: candidates whose cosine is at least t are ranked first by cosine, and everything else by the fingerprint model. At t 0.275 it costs nothing on the normal split and raises the Class 2 split from 0.17 to 0.29; at a 50/50 weighting it beats the best blend by +0.061 \[+0.039, +0.083\].

**E107.** E103\'s formula on the tuned cosine with COCONUT candidates added, α cross-validated for a 0.36/0.64 Class 1/Class 2 mix (α 0.91). Public **0.178**, +0.041 over E103.

::: {custom-style="Figure"}
![](./figures/image9.png){width="6.23in"}
:::

::: {custom-style="Figure Caption"}
**Fig. 9.** Class 1 against Class 2 MRR@25 for every blend weight and gate threshold (in-sample). The candidate gate reaches points that no blend does.
:::

## E. Analog search with COCONUT candidates (Vrishin, E601, E602)

**E601.** Each reference spectrum is binned (1,000 bins of 1 m/z), L2-normalised and stored in a sparse matrix per ionisation mode. For each query spectrum the 20 most similar reference spectra are retrieved *at any precursor mass*, and a candidate\'s score is the similarity-weighted mean Tanimoto between its Morgan fingerprint and the retrieved structures\'. No training. MRR@25 **0.9339**, top-1 0.904, the best local Class 1 score in the project. Public 0.144.

**E602.** Adds every COCONUT structure (479,694 after deduplication) within ±15 ppm as a candidate and ranks library and database candidates together with the same score. Normal validation 0.9114 (the extra candidates cost 0.022); public **0.235**, +0.091 over E601 from the candidate source alone.

The first `hide_true` figure reported for E602 was 0.891. That figure was not a Class 2 estimate: `hide_true` removes the true structure from the candidate list, but the analog index still contained that molecule\'s own spectra from other libraries, which were then retrieved as "analogs" with Tanimoto 1.0 to the structure COCONUT re-supplies. Vrishin corrected the evaluation to drop every reference spectrum of the query\'s structure before retrieval, with an assertion that the true structure is never selected as an analog. The corrected score is **0.508** (top-1 0.380, top-10 0.764, top-25 0.864). Cyril\'s independent re-run for the leaderboard proxy, which also hides library tautomers of the truth and uses test-matched weights, gives 0.479.

## F. Fingerprint network with analogue search and a LambdaRank re-ranker over database candidates (Cyril, E106)

E106 is the team\'s best submission. It has three parts: a wider candidate list, a fingerprint network that scores each candidate from the spectrum (Track A), and a learned re-ranker that produces the final order (Track B).

::: {custom-style="Figure"}
![](./figures/image10.png){width="6.30in"}
:::

::: {custom-style="Figure Caption"}
**Fig. 10.** The E106 scorer. Track A turns the spectra into one evidence score per candidate; Track B ranks the list from that score, the library cosine and features of the list itself.
:::

**Candidates.** Library structures within ±15 ppm of the neutral mass, plus every COCONUT structure in the same window. The COCONUT table was built from the November 2026 lite CSV (CC0): 738,793 rows reduced to 471,132 structures after removing stereochemistry, stripping salts and keeping one row per InChIKey14. It contains 99.6% of our validation structures. Database candidates enter the list with no spectra and cosine 0.

**Track A, evidence score (run fp-0153).**

- *Input:* the 1,512 features of E102 (1,000 fragment bins, 500 neutral-loss bins, 12 metadata values).

- *Network:* Linear(1512 → 2048), two pre-norm residual blocks (LayerNorm, Linear, GELU, dropout 0.3), LayerNorm, Linear(2048 → 4,263). The outputs are 4,096 Morgan bits and 167 MACCS keys; the MACCS keys are an auxiliary training target only. About 20.2 M parameters.

- *Loss:* BCE on the Morgan bits + 0.04 × BCE on MACCS + 0.025 × a listwise cross-entropy that ranks the true structure against 64 training structures of nearly the same mass, scored exactly as at inference.

- *Training:* 716,504 spectra of 259,825 structures (at most 3 per structure; every validation and development structure removed), Adam with a one-cycle schedule peaking at 2e-3, batch 256, 5 epochs in 283 s on a Colab T4.

- *Scoring a candidate:* the sum of four terms, z-scored within the list.

> 1\. A log-likelihood ratio over the candidate\'s fingerprint bits: predicted probability against the bit\'s base rate, with the logits averaged over the molecule\'s spectra, a robustness floor (ε = 0.3) and shrinkage of rare bits (κ = 64). This replaced Tanimoto similarity and was the largest single gain in the track (+0.147 on the development metric of the time).
>
> 2\. The log-density of the candidate\'s precursor mass error.
>
> 3\. A fragment term in the style of MetFrag \[16\]: the share of spectrum intensity explained by single-bond and ring-pair cuts of the candidate.
>
> 4\. An analogue-search term: for each query spectrum, the 32 most similar training spectra (fragment and neutral-loss cosine, any mass) vote for candidates that are structurally similar to their molecules (cosine × Tanimoto). The search bank is 722,164 spectra.

- The weights of terms 3 and 4 and the constants ε and κ are fitted after training on 300 held-out training rows.

**Track B, final ranking (run rank-0128).** A LightGBM LambdaRank model (150 trees, 15 leaves, learning rate 0.05) over 47 features per candidate. Almost all are relative to the candidate list: the Track A score with its rank, gap to the best and z-score; the same for cosine; the candidate\'s standing among candidates *without* spectra and among candidates of the same formula; Tanimoto similarity to the list\'s best spectral matches and to the nearest library structures; a \"measured-compound prior\" (a logistic regression that predicts from structure alone whether a molecule is the kind that appears in spectral libraries); and list-level context such as the best cosine in the list and the share of candidates that have spectra. It is trained on 2,401 development lists (below) with the true structure labelled 1. Track B\'s output is the final score; there is no separate blend weight.

**Development sets.** The 250 validation molecules were kept untouched as a holdout. For development, about 2,000 molecules were drawn from the training libraries and removed from all training data: 994 scored as Class 1 (their own library removed from the reference) and 1,407 scored as Class 2 with COCONUT candidates added and only the true structure\'s spectra hidden. From Nov 28 the selection metric counted only the lists whose true structure COCONUT holds (766 of the Class 2 lists and 413 of the Class 1 lists), because the rest score 0 on Kaggle whatever the ranker does.

**How the two tracks were developed.** Both were tuned by an automated experiment loop modelled on Karpathy\'s \"autoresearch\" \[28\]. A coding agent (Claude Code, headless) proposes one change to one experiment file. A fixed harness, which the agent cannot edit, trains the change for a 300-second budget, scores it on the development sets, and keeps it as a git commit only if it beats the current best by more than the measured seed noise (at least +0.002, two seeds for Track A). Otherwise the change is reverted. The agent never sees the development labels or the holdout. Between Nov 26 and Nov 28 the loop ran 243 agent steps and kept 34 (19 of 128 in Track A, 15 of 115 in Track B). The harness also checks on every run that scoring stays under 2 s of CPU per molecule and the packaged model under 500 MB, so that anything kept can run inside a Kaggle notebook.

::: {custom-style="Table Title"}
**TABLE III. Main kept changes in the loop** (each Δ is against the best at the time; the development metric changed twice, so only the deltas are comparable)
:::

| **Track** | **Change** | **Δ on the development metric** |
|----------|-----------------------------------------|----------------------|
| A | Prior-corrected bit log-likelihood instead of Tanimoto | +0.147 |
| A | Listwise ranking loss against 32, then 64 mass-neighbour negatives | +0.044, +0.018 |
| A | Fragment-explained term | +0.028 |
| A | Precursor mass-error density | +0.020 |
| A | Residual trunk, width 2,048, one-cycle schedule, 4,096-bit targets | +0.012 to +0.014 each |
| A | Analogue search, then neutral-loss cosine, then the full spectrum bank | +0.014, +0.005, +0.010 |
| B | Gate the fingerprint/cosine blend on the list\'s best cosine | +0.099 |
| B | Penalty on candidates that have spectra but match badly | +0.037 |
| B | LambdaRank on list-relative features in place of the rule | +0.034 |
| B | Nearest-library-structure features | +0.013 |
| B | Measured-compound prior | +0.006 |

**The loop caught its own leak.** Three kept Track B changes (hubness features, +0.054) exploited a flaw in the evaluation: a development molecule\'s spectra were hidden in its own list but visible in other lists, so a table built across lists could recognise it. A human check on the holdout showed Class 2 falling by 0.06 while the development score rose. The evaluation was fixed, the three changes were removed, and the submitted re-ranker does not contain them.

**Result.** On the holdout proxy E106 scores 0.749 as Class 1 and 0.585 as Class 2 (E103: 0.872 and 0). Public leaderboard **0.291** (ref 59072423, 2026-11-28; CPU notebook, internet off, 16 minutes, of which about 10 rebuild the reference library).

## G. Contrastive spectrum--molecule retrieval (Prakhar, E300--E303)

**E301, dual encoders with InfoNCE.** Two encoders are trained so that a spectrum and its molecule land close together in a shared 256-dimensional space \[23\], \[30\]. The spectrum encoder takes 1,000 spectrum bins and 12 metadata values (1012 → 1024 → 256, ReLU, dropout 0.2); the molecule encoder takes a 2,048-bit Morgan fingerprint (2048 → 1024 → 256). Both outputs are L2-normalised and the temperature is learned. Training uses a symmetric InfoNCE loss on 736,369 spectra of 267,030 structures, AdamW at 1e-3, batch 512, with one spectrum per structure in each epoch so that repeated molecules do not act as false negatives. Candidates are ranked by the cosine between the averaged spectrum embedding and each candidate\'s embedding. MRR@25 0.6483, top-1 0.476, top-10 0.960. Public 0.130.

**E302, same-formula hard negatives.** The same model trained from scratch with up to three structures of the same molecular formula added as extra negatives for each spectrum, on the hypothesis that this teaches the model to separate isomers. The contrastive validation loss improved (1.688 → 1.599) and the ranking metric got worse: MRR@25 0.6109, top-1 0.432. Public 0.125.

**E303, blend.** α × contrastive score + (1 − α) × library cosine, with α chosen on one half of the validation molecules and checked on the other half. The tuning selected α = 0, so the blend is the library cosine (0.8914 in that run) and was not submitted.

Both encoders sit between the fingerprint MLPs and library search on Class 1. Like E101 and E102 they rank only training-library candidates, so they score about the same as the baseline on Kaggle.

| **Model** | **MRR@25** | **Top-1** | **Top-10** | **Contrastive val. loss** | **Public LB** |
|-----------------------------|---------|---------|---------|---------------|---------|
| Library cosine (same run) | 0.8914 | 0.836 | 0.976 | --- | 0.135 |
| E301, InfoNCE | 0.6483 | 0.476 | 0.960 | 1.688 | 0.130 |
| E302, + same-formula hard negatives | 0.6109 | 0.432 | 0.936 | 1.599 | 0.125 |
| E303, blend (selected α = 0) | 0.8914 | 0.836 | 0.976 | --- | not submitted |

## H. Peak-set transformer → fingerprint (Nikhil, E201, E202)

**E201.** A spectrum is treated as a set of up to 63 peaks plus a precursor token, with no binning. Each peak\'s exact m/z is encoded with 64 log-spaced Fourier wavelengths (0.01 to 1,000 Da) and projected to 256 dimensions, and a learned intensity projection is added. Four transformer encoder layers \[29\] (8 heads, feed-forward width 1,024, dropout 0.1, GELU) process the masked peak sequence, and the precursor token feeds a 2,048-bit Morgan fingerprint head trained with BCE. Candidates are ranked as in E101. MRR@25 0.3014, top-1 0.144, top-25 0.832. Public 0.063.

**E202.** Adds a Fourier encoding of each peak\'s neutral loss, a learned adduct token and a collision-energy token. MRR@25 0.3152, top-1 0.164. Public 0.073.

Both were trained on a reduced budget: 69,780 spectra (at most three per structure) for five epochs on a Kaggle GPU, AdamW at 3e-4, batch 128. That is about a tenth of the data the MLPs in VI-D saw, so the comparison with E101 and E102 says more about the budget than the architecture. Neutral losses and metadata helped by 0.014 locally and 0.010 on Kaggle, the same direction as E101 to E102.

**A preprocessing mismatch.** Nikhil found that the shared training loader kept the 64 most intense peaks per spectrum while validation and submission kept 32, a leftover from the tuning in VI-A. Cleaning the queries with 64 peaks at inference, with the same checkpoints, raised E201 from 0.2957 to 0.3014 and E202 from 0.3112 to 0.3152. Both submissions use the corrected setting.

| **Model** | **MRR@25, 32-peak queries** | **MRR@25, 64-peak queries (as trained)** | **Top-1** | **Top-25** | **Public LB** |
|--------------------------|--------------|--------------|--------|--------|--------|
| E201, peak-set transformer | 0.2957 | 0.3014 | 0.144 | 0.832 | 0.063 |
| E202, + neutral losses and metadata | 0.3112 | 0.3152 | 0.164 | 0.804 | 0.073 |
| E101, MLP (for comparison, ten times the data) | --- | 0.4188 | 0.260 | 0.884 | 0.089 |

## I. Pretrained DreaMS embeddings (Praveen, E401--E403)

**E401, embedding similarity.** Each spectrum is embedded into 1,024 dimensions with the pretrained DreaMS model \[13\], with no training on our side. A candidate\'s score is the cosine between the query embedding and the embeddings of its reference spectra (77,459 reference embeddings for the validation candidates). MRR@25 0.8635, top-1 0.788, top-10 0.988.

**E402, fingerprint head.** An MLP (1024 → 1024 → 2048) is trained on frozen DreaMS embeddings of 20,000 training spectra (17,699 structures) to predict Morgan fingerprints, so that candidates without reference spectra can be ranked. The best validation loss came at epoch 5 and later epochs overfit. MRR@25 0.4981, top-1 0.332.

**E403, blend.** The E401 similarity blended with the library cosine over a sweep of weights. The best setting, 70% DreaMS and 30% cosine, reaches 0.8848: above DreaMS alone and below the cosine baseline measured in the same run (0.8970).

DreaMS has the best top-10 accuracy among the Class 1 scorers (0.988), so the right structure is nearly always close to the top, but it separates the first candidate from its isomers less well than direct peak matching. **Kaggle.** All three models were submitted from offline notebooks on Dec 1. E402 scored **0.085** (ref 59200433), in line with the other fingerprint predictors confined to the training library (E101 0.089, E102 0.098). E401 scored **0.000** (ref 59198552). A model with 0.864 local MRR cannot rank every public molecule outside the top 25 by chance, and E402 uses the same embeddings and scores above zero, so we read the 0.000 as a fault in the E401 submission notebook (most likely in how it writes or keys the candidate lists on the hidden test) and not as a measurement of DreaMS similarity. We did not have time to diagnose it before this report, so E401 has no valid public score. E403, the blend, scored **0.101**: above the fingerprint head and below the library-cosine baseline (0.135) that makes up 30% of it, so on the hidden test the DreaMS similarity lowers the cosine ranking where locally it nearly matched it (Fig. 26). An earlier submission from the same account (row 20 of Table V) was a copy of the library-cosine baseline (0.135), not a DreaMS model.

| **Model** | **Training** | **MRR@25** | **Top-1** | **Top-10** | **Top-25** |
|---------------------------|------------------|---------|---------|---------|---------|
| Library cosine (same run) | none | 0.8970 | --- | --- | --- |
| E401, DreaMS similarity | none (pretrained) | 0.8635 | 0.788 | 0.988 | 0.996 |
| E402, DreaMS → fingerprint head | 20,000 spectra | 0.4981 | 0.332 | 0.844 | 0.916 |
| E403, 70% DreaMS + 30% cosine | weight sweep | 0.8848 | 0.824 | 0.988 | 0.996 |

## J. A public community pipeline with a team re-ranking stage (Anees, E007--E009; Cyril, E115)

By Nov 29 the other class teams in this competition had reached about 0.51 by running public community notebooks. The instructor confirmed that building on a public pipeline is acceptable provided the team adds something of its own. Team \_a\'s third model does that, and we keep it apart from the models above because most of it is not our work.

**The base.** The public notebook \"CASMI26 LB 0.512 \| Parent-Spectrum Evidence\" \[31\] chains the work of many competitors: a multi-channel candidate engine over the training spectra, external spectral libraries and COCONUT, PubChem and other structure pools; two pretrained neural scorers; a physical fragmentation re-scorer; within-test molecular networking; and several priors (adduct pattern, natural-product likeness, documentation). We ran it unchanged as a reference: **0.512** (ref 59145300).

**Our stage (E007).** We appended one stage that runs after the pipeline\'s last step. For each test molecule it builds Vrishin\'s analog search (VI-E) over the training spectra, using the tuned peak cleaning of VI-A: the 20 most similar same-mode training spectra at any precursor mass, drawn from a bank of at most four spectra per structure and mode (1.2 million spectra, built in under two minutes). Every candidate already on the pipeline\'s list is scored by its similarity-weighted Tanimoto to the analog structures, and that order is fused with the pipeline\'s order by reciprocal rank,

score = 1/(k + pipeline rank) + w/(k + our rank), with k = 5 and w = 0.5,

on ranks 3 to 25 only. Ranks 1 and 2 are locked, following what E103 and E711 taught us about disturbing confident leaders. The stage fails closed: on any error, or if the session is short of time, the pipeline\'s file is left untouched. The code is `kaggle/team_layer/team_layer.py`.

**Local check.** With our tuned library search standing in for the pipeline\'s lists, the stage leaves Class 1 unchanged (0.929) and raises the Class 2 split from 0.129 to 0.147.

**Result.** E007 scored **0.512** (ref 59170093), the same as the pipeline unchanged. The run log confirms that the stage executed and re-ordered the tail of every list it scored, so the tie is a measurement and not a silent fallback. Re-ordering ranks 3 to 25 does not move this score: a correct answer rising from rank 6 to rank 4 is worth 0.0002 on the public board, and the pipeline\'s points come almost entirely from ranks 1 and 2.

**Variants (E008, E009).** Two variants let the stage reach the ranks that carry the score. E008 unlocks rank 2 (re-ranking ranks 2 to 25). E009 unlocks rank 1 with w = 0.3, which changes the leader only when our score ranks the runner-up first and the current leader eighth or worse; on the local Class 1 check this was the only setting that raised top-1 accuracy (0.892 to 0.896). E008 scored **0.506** (ref 59193608) and E009 scored **0.500** (ref 59193759), against 0.512 for the pipeline unchanged. Both differences (0.006 and 0.012) are inside the ±0.02 noise of the public board, so neither is a measured loss, but the direction is consistent: the further up the list our stage was allowed to reach, the lower the score. The local Class 2 gains (0.129 to 0.157 and 0.143) did not transfer, because they were measured on top of our own library search and not on top of the pipeline, whose first two ranks are already better than our analog score. E007 remains the team \_a Model 3 submission.

What this model shows is limited and we state it plainly: the 0.512 belongs to the community pipeline, and our contribution on top of it is a stage that runs correctly, is safe, and has no measurable effect in its first form.

| **Run** | **Ranks our stage may move** | **w** | **Local Class 1** | **Local Class 2 split** | **Public LB** |
|--------------------------------|---------------|------|-----------|-----------|-----------|
| Community pipeline, unchanged | none | --- | --- | --- | 0.512 |
| E007 | 3--25 | 0.5 | 0.929 (no change) | 0.129 → 0.147 | 0.512 |
| E008 | 2--25 | 0.5 | 0.929 (no change) | 0.129 → 0.157 | 0.506 |
| E009 | 1--25, leader changes only on strong disagreement | 0.3 | 0.929 → 0.931 | 0.129 → 0.143 | 0.500 |

**The same experiment on team \_b (Cyril, E115).** Cyril ran the same kind of test independently, on the same public notebook \[31\] and with a different scorer. Its code cells are unchanged and two things are added. An adduct switch lets molecules with neither an \[M+H\]+ nor an \[M-H\]- spectrum reach the notebook\'s training-anchor stage through their \[M+NH4\]+ or formate spectra (16 of the 250 organiser examples, 4 of the 400 visible test molecules). A final stage re-scores each finished list with the core of E112 (Track A and Track B fused with Vrishin\'s analog search), re-orders ranks 2 to 25 and may insert one missing candidate at rank 3; rank 1 is locked. An offline check on the stack\'s cached lists for the 250 holdout molecules predicted no measurable change (proxy 0.4077 to 0.4078, 95% interval -0.0002 to +0.0006). E115 scored **0.511** (ref 59185148), 0.001 below the public notebook, where one rank move is worth about 0.004. So two different team scorers, added independently to the same public notebook, reached the same result: the score is the public pipeline\'s and our additions change nothing measurable. The scoring run used about 7.6 h of Kaggle\'s 9 h limit, of which our stage is about 40 min. The notebook\'s authors and its Apache 2.0 licence are credited in `members/mrcyrilgoud/final_results/E115/`.

The local columns use our tuned library search as a stand-in for the pipeline\'s lists, so they show the direction of the effect and not its size.

# [VII. Evaluation Method]{.smallcaps}

## A. Why local validation was not enough

The leaderboard ranked our first four team \_b submissions in the same order as local validation, but about 6.5 times lower for the library methods (0.8914 → 0.135) and 4.8 times lower for the MLPs. Three facts explain it:

1.  The validation molecules all have reference spectra in other libraries (Class 1). The test set is mostly Class 2 and 3.

2.  Until E106, every pipeline drew candidates only from training structures, so any test molecule outside the training set scored exactly 0 regardless of the model.

3.  The public leaderboard is computed on about 124 of the 400 test molecules, so one molecule moving from rank 2 to rank 1 changes the score by 0.004. We use ±0.02 as the noise on the difference between two similar submissions. The uncertainty on a single submission\'s absolute score is wider: the proxy\'s simulation gives a 95% range of about ±0.06 for a pipeline that ranks database candidates.

Together these mean that a +0.05 gain in Class 1 matching, the size of the whole tuning effort in VI-A, is worth about one public molecule.

## B. Three local test conditions

| **Condition** | **What is hidden** | **What it measures** |
|----------------|-----------------------------|----------------------------|
| Normal (evaluate) | Nothing | Class 1: library matching |
| Class 2 split (E104) | The true structure\'s reference spectra; the structure stays a candidate | Spectra-free ranking, best case (the truth is the only candidate without spectra) |
| `hide_true` + database | The true structure\'s library entry; it returns only through a structure database, among database decoys | Class 2 as it happens on Kaggle |

## C. Leaderboard proxy

To choose what to submit with five submissions a day, Cyril built a proxy (its outputs are in `members/mrcyrilgoud/final_results/E107/lb_proxy` and E112/`lb_proxy`) that scores any pipeline on the 250 validation molecules twice, as Class 1 and as Class 2 (`hide_true` with database candidates, library tautomers of the truth also hidden), using Kaggle\'s tautomer matching rule and per-molecule weights that match the test set\'s adduct and mass distribution. The public score is then modelled as

*public ≈ w1 × Class 1 + w2 × Class 2*

with the two weights fitted by least squares to the known public scores. The seven-point fit gives w1 = 0.157, w2 = 0.256.

::: {custom-style="Table Title"}
**TABLE IV. Proxy calibration and later predictions**
:::

| **Pipeline** | **Class 1** | **Class 2** | **Predicted** | **Public** | **Error** |
|---------------------|----------|----------|-------------|----------|----------|
| Library cosine (E002) | 0.869 | 0 | 0.136 | 0.135 | +0.001 |
| E103 | 0.872 | 0 | 0.137 | 0.137 | 0.000 |
| E102 | 0.570 | 0 | 0.090 | 0.098 | −0.008 |
| E101 | 0.489 | 0 | 0.077 | 0.089 | −0.012 |
| E601 | 0.926 | 0 | 0.145 | 0.144 | +0.001 |
| E602 + COCONUT | 0.898 | 0.479 | 0.264 | 0.235 | +0.029 |
| E106 | 0.749 | 0.585 | 0.267 | 0.291 | −0.024 |
| *E107 (predicted before submission)* | 0.871 | 0.180 | 0.183 | 0.178 | +0.005 |
| *E112 (predicted before submission)* | --- | --- | 0.338 | 0.282 | +0.056 |

The first seven rows are the fit. E601 and E602 were first predicted from a five-point fit (0.150 and 0.284) before they joined it. The fit\'s reading of the test set is that roughly 16% of the public score is available from library matching and a further 26% from ranking COCONUT structures; the remaining share is out of reach for any ranker restricted to training plus COCONUT structures, which caps such a pipeline near 0.41. This is a reading of two fitted coefficients, not a measured class mix.

::: {custom-style="Figure"}
![](./figures/image11.png){width="4.67in"}
:::

::: {custom-style="Figure Caption"}
**Fig. 11.** Proxy prediction against the public score. Circles were used to fit the two weights; diamonds were predicted before they were submitted.
:::

# [VIII. Results and Kaggle Performance (G.4, G.6)]{.smallcaps}

## A. Submission history

::: {custom-style="Table Title"}
**TABLE V. All Kaggle submissions by both teams (public leaderboard, MRR@25)**
:::

| **\#** | **Date (Pacific)** | **Team** | **Member** | **Model** | **Public** | **Team best so far** | **Kaggle ref** | **Evidence** |
|-----|----------|------|--------|---------------|-------|--------|---------|--------|
| 1 | 2026-11-15 | \_a | Anees | E002 baseline | 0.135 | 0.135 | 58402677 | Fig. 24 |
| 2 | 2026-11-27 | \_b | Cyril | E103 MLP + cosine blend | 0.137 | 0.137 | 59022000 | Fig. 15 |
| 3 | 2026-11-27 | \_b | Cyril | E102 MLP + losses + metadata | 0.098 | 0.137 | 59037487 | same |
| 4 | 2026-11-27 | \_b | Cyril | E101 MLP | 0.089 | 0.137 | 59038326 | same |
| 5 | 2026-11-27 | \_a | Yash | E711 analog enumeration | 0.130 | 0.135 | 59039219 | Fig. 18 |
| 6 | 2026-11-27 | \_b | Cyril | E002 baseline | 0.135 | 0.137 | 59040129 | Fig. 15 |
| 7 | 2026-11-28 | \_a | Yash | E702 SELFIES transformer | 0.153 | **0.153** | 59047225 | Fig. 19 |
| 8 | 2026-11-28 | \_b | Cyril | E106 fingerprint network + LambdaRank + COCONUT | 0.291 | **0.291** | 59072423 | Fig. 16 |
| 9 | 2026-11-28 | \_b | Vrishin | E601 analog search | 0.144 | 0.291 | 59080416 | Fig. 20 |
| 10 | 2026-11-28 | \_b | Vrishin | E602 analog search + COCONUT | 0.235 | 0.291 | 59080593 | Fig. 20 |
| 11 | 2026-11-29 | \_b | Cyril | E107 MLP + tuned cosine + COCONUT | 0.178 | 0.291 | 59128102 | Fig. 17 |
| 12 | 2026-11-29 | \_b | Cyril | E112 fusion + documentation prior + PubChem channel | 0.282 | 0.291 | 59138645 | Fig. 20 |
| 13 | 2026-11-29 | \_b | Prakhar | E301 contrastive retrieval | 0.130 | 0.291 | --- | Fig. 21 |
| 14 | 2026-11-29 | \_b | Prakhar | E302 hard negatives | 0.125 | 0.291 | --- | Fig. 21 |
| 15 | 2026-11-29 | \_a | Anees | E006 tuned library search | 0.135 | 0.153 | 59143404 | Fig. 24 |
| 16 | 2026-11-29 | \_a | Anees | Public community pipeline, unchanged (reference run for E007) | 0.512 | 0.512 | 59145300 | Fig. 24 |
| 17 | 2026-11-29 | \_a | Srinidhi | E501 entropy similarity | 0.134 | 0.512 | 59146279 | Fig. 22 |
| 18 | 2026-11-29 | \_a | Srinidhi | E502 LambdaRank re-ranker | 0.133 | 0.512 | 59146311 | Fig. 22 |
| 19 | 2026-11-30 | \_a | Anees | E007 community pipeline + team tail re-rank | 0.512 | 0.512 | 59170093 | Fig. 24 |
| 20 | 2026-11-30 | solo, then \_b | Praveen | Library-cosine baseline notebook | 0.135 | 0.291 | 59171814 | --- |
| 25 | 2026-12-01 | \_b | Praveen | E401 DreaMS embedding similarity | 0.000 | 0.511 | 59198552 | Fig. 25 |
| 26 | 2026-12-01 | \_b | Praveen | E402 DreaMS → fingerprint head | 0.085 | 0.511 | 59200433 | Fig. 25 |
| 27 | 2026-11-30 | \_b | Cyril | E115 community pipeline + adduct switch + team re-ranking stage | 0.511 | 0.511 | 59185148 | Fig. 25 |
| 28 | 2026-12-01 | \_b | Praveen | E403 DreaMS similarity + library cosine blend | 0.101 | 0.511 | not recorded | Fig. 26 |
| 21 | 2026-11-30 | \_a | Nikhil | E202 transformer + losses + metadata | 0.073 | 0.512 | 59188482 | Fig. 23 |
| 22 | 2026-11-30 | \_a | Nikhil | E201 peak-set transformer | 0.063 | 0.512 | 59190989 | Fig. 23 |
| 23 | 2026-11-30 | \_a | Anees | E008 team re-rank on ranks 2--25 | 0.506 | | 59193608 | |
| 24 | 2026-11-30 | \_a | Anees | E009 team re-rank with selective leader change | 0.500 | | 59193759 | |

Rows are in Kaggle reference order where the reference is known; dates are Pacific time. Row 20 was made from a solo team before its owner merged into team \_b, so Kaggle counts it for team \_b. Submissions are concentrated in two periods, the baseline on Nov 15 and everything else between Nov 27 and Nov 30. We did not submit regularly through the project, and Section X says what that cost.

::: {custom-style="Figure"}
![](./figures/fig12_score_over_time.png){width="6.30in"}
:::

::: {custom-style="Figure Caption"}
**Fig. 12.** Public leaderboard score of every scored submission in submission order, one panel per Kaggle team. The line is the team\'s best so far. Team \_a\'s step to 0.512 and team \_b\'s step to 0.511 (E115) are the community pipelines of Section VI-J; E401\'s 0.000 is a faulty submission. E403 (0.101) was scored after the team \_b screenshot of Fig. 25 was taken.
:::

## B. Best results and standing

::: {custom-style="Table Title"}
**TABLE VI. Summary for both Kaggle teams (leaderboard snapshot 2026-12-01 19:00 UTC, 6,449 teams, top score 0.573, median 0.456)**
:::

|  | **`GROUP_PROGRAMMING_01_a`** | **`GROUP_PROGRAMMING_01_b`** |
|------------------|---------------------------|---------------------------|
| Members | Anees, Yash, Srinidhi, Nikhil | Cyril, Praveen, Vrishin, Prakhar |
| Baseline (E002) | 0.135 | 0.135 |
| Best score from our own models | 0.153 (E702, Yash) | **0.291** (E106, Cyril) |
| Best score overall | **0.512** (E007, community pipeline + team stage, Anees) | 0.511 (E115, community pipeline + team stage, Cyril) |
| Improvement over baseline, own models | +0.018 (inside the ±0.02 noise) | **+0.156** (2.2 times the baseline) |
| Improvement over baseline, overall | +0.377, of which the community pipeline accounts for all | +0.376, of which +0.156 is from our own models and the rest from the community pipeline |
| Submissions | 12 | 16 scored, 1 failed run |
| Public rank | 553 of 6,449 (ahead of 91.4%) | 817 of 6,449 (ahead of 87.3%) |

The private leaderboard is not visible before the competition ends. Other course-named teams in the same competition on that snapshot: `GROUP_PROGRAMMING_12_a` 0.509, `GROUP_PROGRAMMING_12_b` 0.509, `Group_Programming_10_b` 0.508 and `GROUP_PROGRAMMING_10_A` 0.506. All six course teams now sit in the cluster of well over a thousand teams between 0.50 and 0.52 that the public community notebooks produce, the same base as our E007 and E115. Rank inside that cluster is decided by ties and submission time, which is why team \_a moved from rank 241 to 553 in thirteen hours at an unchanged score. With E106 alone (0.291) team \_b stood at rank 4,706 of 6,403 earlier the same day.

## C. What produced the improvement

The gain over the baseline comes from one change, ranking candidates from a structure database, and three comparisons support that:

| **Comparison** | **Without database candidates** | **With COCONUT candidates** | **Δ public** |
|---------------------------|------------------|-----------------|-----------|
| Analog search (same scorer, only the candidate source changes) | E601 0.144 | E602 0.235 | **+0.091** |
| Fingerprint MLP + cosine (also changes the cosine and α) | E103 0.137 | E107 0.178 | +0.041 |
| Best train-only entry against the system built for database candidates | E103 0.137 | E106 0.291 | **+0.154** |

In contrast, every model that stayed inside the training library is within the leaderboard\'s noise of the baseline or below it: E103 +0.002, E601 +0.009, E006 0.000, E501 −0.001, E502 −0.002, E301 −0.005, E302 −0.010, E711 −0.005. The four fingerprint-only networks (E101, E102, E201, E202) are well below it.

::: {custom-style="Figure"}
![](./figures/fig13_local_vs_public.png){width="6.20in"}
:::

::: {custom-style="Figure Caption"}
**Fig. 13.** Local validation (Class 1) and public leaderboard MRR@25 for every model built by the team that has both numbers, sorted by public score. E401 is left out because its only submission returned 0.000 from a faulty notebook (Section VI-I). For E106 and E112 the local value is Class 1 on the same 250 molecules from their own evaluation runs (0.745 and 0.930).
:::

E106 beats E602 by 0.056 even though E602 is better at Class 1 (0.898 against 0.749 on the proxy). The difference is Class 2 ranking (0.585 against 0.479): once database candidates are in the list, the model has to rank structures that have no spectra, and a network that predicts structure from the spectrum does that better than similarity to library neighbours.

## D. A worked example

Fig. 14 follows one validation molecule, cyclic AMP, scored as Class 2. Its library entry is hidden, so the structure returns only from COCONUT. Of the 40 candidates within ±15 ppm, 34 are library structures and 6 come from COCONUT. Library cosine ranks an isomer with reference spectra first (2′,3′-cyclic AMP, cosine 0.768) and leaves the true structure tied in last place with the other database candidates at cosine 0, outside the top 25. E106 ranks it first, in this condition and with the library entry visible.

::: {custom-style="Figure"}
![](./figures/image14.png){width="6.30in"}
:::

::: {custom-style="Figure Caption"}
**Fig. 14.** One molecule scored as Class 2. The cosine ranking comes from the E107 sweep\'s `hide_true` + COCONUT lists (tuned cosine); the E106 rank comes from the leaderboard proxy\'s Class 2 run on the same molecule.
:::

# [IX. Failed and Ineffective Approaches]{.smallcaps}

**1. Standalone fingerprint prediction (E101, E102).** MRR@25 0.42 and 0.47 against 0.89 for library search on the same molecules, and 0.089 and 0.098 on Kaggle against 0.135. When a molecule\'s own spectra are in the library, matching them directly beats compressing the spectrum to 2,048 bit probabilities and comparing fingerprints. The lesson came later: the same E102 model is the best thing we have on the Class 2 split (0.469 against 0.129 for cosine). It was the wrong tool for the validation set and the right one for most of the test set, and we could not see that until the validation was changed.

**2. Blending a fingerprint model into library search (E103, E104).** The validation gain (+0.0041) was selected on the same 250 molecules it was reported on. Under cross-validation it is zero; on Kaggle it is +0.002 with identical top-1 predictions. Two lessons: a gain smaller than the selection noise needs cross-validation before it is believed, and a linear blend cannot work when one of the scores is structurally zero for the molecules that matter.

**3. LightGBM re-ranker below its own input feature (E502).** 0.9107 against 0.9294 for the entropy score alone, because the dominant feature was a rank computed from the weaker cosine. Lesson: for learning to rank with tree models, features must be relative to the candidate list, and a re-ranker inherits the quality of whichever ranking feature it trusts most.

**4. Spectrum-to-SELFIES generation (E702).** Valid molecules 100% of the time, the right mass 6.9% of the time, the right structure for 5.6% of molecules. Lesson: validity is not the constraint that matters; without conditioning the decoder on the formula or mass, almost all of the beam is wasted.

**5. Analog enumeration on Kaggle (E711).** `hide_true` 0.207 locally, 0.130 on Kaggle (below the baseline). Along with E602, which scored 0.029 below its proxy, this suggests that methods which depend on the unknown being one small step from a library molecule under-deliver on the hidden test: the test molecules are further from the training structures than our validation molecules are. This is an inference from two submissions.

**6. A database-popularity prior that did not transfer (E112).** E112 took E106\'s successor (a newer network fine-tuned against PubChem same-mass decoys, fused by z-score with Vrishin\'s analog search) and added two ideas re-implemented from public notebooks: a documentation prior (re-order the top 60 by score + 0.10 × a count of PubChem substance records and PubMed articles) and a PubChem candidate channel (105.9 M structures, up to five proposals interleaved when the best library match is weak). On the validation molecules the proxy rose from 0.267 to 0.338. On Kaggle it scored **0.282**, 0.009 below E106. Our validation molecules are well-studied compounds (median documentation score 13.2); a stress test that redrew each true structure\'s documentation from random COCONUT natural products had already turned the prior\'s effect negative (−0.017), and that pessimistic case is the only one consistent with the result. Lesson: a prior on \"how well known is this molecule\" is fitted to the population it is tuned on, and a validation set drawn from public libraries is exactly the wrong population for it.

**7. Hard negatives that improved the loss and hurt the ranking (E302).** Adding same-formula negatives lowered the contrastive validation loss from 1.688 to 1.599 and lowered MRR@25 from 0.648 to 0.611; Kaggle agreed (0.130 → 0.125). The validation loss is computed against random batches, while the task ranks candidates of the same mass, so the loss was not measuring the thing we cared about. Lesson: select a retrieval model on a mass-matched ranking metric, not on its training objective. The E106 loop found the same effect independently (same-mass isomers as hard negatives, below).

**8. Transformers on a tenth of the data (E201, E202).** The lowest scores in the project: 0.30 and 0.32 locally, 0.063 and 0.073 on Kaggle. With 69,780 training spectra and five epochs they never had the data the MLPs had, so this is a statement about the budget. It also carried a silent train/inference mismatch (64 peaks in training, 32 at inference) that cost about 0.005 before it was found. Lesson: a shared loader and a shared evaluator must take their preprocessing from one place.

**9. A small supervised head on a strong pretrained embedding (E402).** DreaMS similarity needs no training and reaches 0.864; a fingerprint head trained on 20,000 spectra reaches 0.498 and overfits after five epochs. Lesson: the pretrained embedding is the asset, and a head trained on little data throws its advantage away.

**10. Re-ranking a saturated pipeline (E007--E009).** Our analog-consensus stage re-ordered ranks 3 to 25 of every list and the public score did not change (0.512 before and after). Letting it reach rank 2 (E008, 0.506) and rank 1 (E009, 0.500) did not help either, and Cyril\'s independent attempt with a stronger scorer on the same public notebook (E115, 0.511 against 0.512) ended the same way. Lesson: before building a re-ranker, work out which ranks carry the metric. Under MRR@25 on about 124 public molecules, nothing below rank 2 is visible in the third decimal.

**11. Smaller negative results.**

- Same-adduct bonus for entropy similarity (E511): slightly worse.

- Max instead of mean over a molecule\'s spectra (E003): −0.029; one spurious high match wins.

- Wider candidate pool without refitting (E109, not submitted): adding LIPID MAPS, ChEBI and PubChemLite to COCONUT (+93% structures) cost −0.019 on the proxy from extra decoys alone.

- A learned re-ranker over E112\'s top 60 (E113, not submitted): +0.042 out of fold, but 73% of the gain came from the documentation features; without them it added nothing.

- Inside the E106 experiment loop, 165 of 243 proposed changes were discarded. The instructive ones:

  - An exact-mass (mass-defect) input channel improved the validation loss (0.0408 → 0.0401) and lowered the ranking metric by 0.011 to 0.026: the network used mass accuracy as a shortcut that held only for the training libraries.

  - Same-mass isomers as hard negatives made ranking worse (−0.003 to −0.009), more so as their share grew: each training molecule has a small fixed set of library isomers, and the network memorised them.

  - Training four times longer (20 minutes instead of 5) scored lower (0.6875 against about 0.696).

  - Conditioning the network on the molecular formula: −0.230.

  - Scoring MACCS keys at inference: −0.007 to −0.067; as an auxiliary training target only, +0.003.

  - Single-setting sweeps (width, dropout, optimiser, batch size, learning rate): every one lost, by 0.002 to 0.072.

# [X. Discussion (G.5)]{.smallcaps}

## A. Challenges

- **Validation that does not match the test.** The only data from the test\'s instrument and chemistry is 250 molecules, all Class 1. Everything in this report follows from that. The EDA notebook stated it on day one; it took a leaderboard score of 0.135 for the consequence to register.

- **Reach.** The largest unknown is what fraction of test molecules any candidate pool contains. It cannot be measured locally (99.6% of our validation structures are in COCONUT) and each probe costs a submission.

- **Reproducibility across environments.** The baseline\'s score changed between a Mac and Colab because of an unstable sort. Separately, the E106 re-ranker gave different scores when *fitted* under pandas 2.2 and pandas 3.1, and silently dropped a feature group when scikit-learn was missing. Kaggle\'s image runs Python 3.13, so RDKit had to be attached as an offline wheel for that exact version.

- **Leaderboard noise.** With about 124 public molecules, differences under 0.02 are not evidence. Most of our model-to-model differences are smaller than that.

## B. Trade-offs

- **Class 1 against Class 2.** No single setting was best for both. Raising the fingerprint weight helps molecules without spectra and hurts those with them (E107: no α serves both). E106 is worse than simple analog search on Class 1 (0.749 against 0.926) and wins overall because Class 2 carries more weight.

- **More candidates against more decoys.** Adding COCONUT cost E601 0.022 locally and gained 0.091 on Kaggle. Adding a further 440,000 structures cost 0.019 on the proxy with an unknown gain; we did not spend a submission on it.

- **Rules against learned combinations.** Hand-set fusion (z-score sum, a gate threshold) was more robust than models fitted on 250 molecules (E103\'s α, E113\'s re-ranker).

## C. Compute and resource constraints

| **Resource** | **Use** | **Limit that mattered** |
|---------------|-----------------------------|----------------------------|
| Colab T4 | E101 (16 min), E102 (5 h), E104, E108 (46 min), E114 fine-tune | Paid compute units; about 7 units left on the last day |
| Kaggle T4 | E702 training (99 min) | Session length: 2 spectra per structure and 15 epochs, still under-trained |
| Kaggle CPU notebooks | Every scored run: 10--16 min for library pipelines, 75 min for E112 (9.5 s per molecule over a 105.9 M-structure table) | 5 submissions per team per day |
| Laptops (CPU) | Library search, sweeps, the proxy, re-ranker fits | A full-PubChem candidate table needs 9.5 GB on disk |

In the models we built ourselves we did not use fragmentation simulators (ICEBERG, CFM-ID), which the top public notebooks rely on, because of GPU time and the size of their assets. A pretrained encoder (DreaMS) was used only in E401 to E403, and packaging it for an offline Kaggle run was still unfinished at the time of writing. The community pipeline of Section VI-J brings both, already packaged as public datasets.

## D. Lessons learned

1.  **Build the validation set for the test you will get.** A Class 2 split on day one would have redirected the first two weeks from library matching (worth 0.002 on Kaggle) to database ranking (worth 0.156).

2.  **Submit early and regularly.** One baseline submission on Nov 15 and nothing until Nov 27 meant twelve days of optimising a number that did not transfer. The 0.135 already told us the validation set was unrepresentative.

3.  **Calibrate local scores against the leaderboard.** A two-coefficient fit turned each submission into information about the hidden class mix and let us decline submissions that could only show noise.

4.  **Check where a gain comes from before trusting it.** Cross-validation removed E103\'s gain; feature importance explained E502\'s loss; a documentation stress test predicted E112\'s failure, and we under-weighted it.

5.  **Pin environments and make failures loud.** Two of our discrepancies were a library version and a swallowed exception.

## E. Limitations

- All local numbers come from the same 250 molecules, which were also used to choose thresholds and weights for several models.

- The proxy\'s Class 2 weight rests on three database submissions and missed the fourth.

- Only public scores are available; the private leaderboard may order our submissions differently.

- Three architectures (peak-set transformer, contrastive retrieval, DreaMS) arrived in the last two days. The transformers and the DreaMS head were trained on reduced budgets, so the transformer-against-MLP comparison the project planned is not a controlled one.

- Team \_a\'s 0.512 and team \_b\'s 0.511 are the score of a public community pipeline. Our own stages on top of it have shown no measurable effect, so those numbers say little about our models.

# [XI. Future Work]{.smallcaps}

Each item is tied to a measurement in this report.

1.  **Switch the documentation prior and the PubChem channel off one at a time** (two submissions with E112\'s notebook flags). E112\'s 0.282 cannot say which of the two cost the score.

2.  **Measure reach directly.** Submit E106 with the wider candidate table (E109, already packaged). A score above 0.32 means more databases help; below 0.27 means dilution dominates.

3.  **Fix E106\'s Class 1.** It loses to analog search on 84 of 250 validation molecules. Fusing the two raised Class 1 from 0.75 to 0.89 on the proxy at no Class 2 cost (E108, +0.038, not submitted).

4.  **Condition the SELFIES decoder on the precursor mass or formula** and train it longer. 93% of its beams are currently discarded by the mass filter.

5.  **Give the LightGBM re-ranker list-relative features on the entropy score** (E503, planned).

6.  **Take peak cleaning from one place** (the 64-against-32 mismatch of Section VI-H) and make the reference order deterministic, so every member\'s baseline is the same number.

7.  **Same-formula re-ordering with a fragmentation simulator** \[18\]. In our near-misses on Class 2 (truth at rank 2 to 5), 97% lose to an isomer of the same formula, which is the case simulators are built for.

8.  **Remove two train/inference mismatches in the E106 re-ranker.** Read from the code, effect not yet measured: on Kaggle, database candidates arrive without a formula or mass, so the formula-group features are empty for them, while the development lists the re-ranker was trained on carry both; and the Kaggle cosine uses the first 50 reference spectra where development used all.

9.  **Train the transformers and the DreaMS head on the full data**, and submit the DreaMS models. Their current numbers measure a reduced budget, not the architectures.

# [XII. Team and Contributions]{.smallcaps}

::: {custom-style="Table Title"}
**TABLE VII. Kaggle teams**
:::

| **Kaggle team** | **Members** | **Baseline** | **Best** |
|---------------------------|-----------------------|-------------|----------|
| `GROUP_PROGRAMMING_01_a` | Anees (leader), Yash, Srinidhi, Nikhil | 0.135 | 0.153 from our own models; 0.512 with the community pipeline |
| `GROUP_PROGRAMMING_01_b` | Cyril (leader), Praveen, Vrishin, Prakhar | 0.135 | 0.291 from our own models; 0.511 with the community pipeline |

::: {custom-style="Table Title"}
**TABLE VIII. Contribution table**
:::

| **Member** | **Responsibilities** | **Work completed (evidence in repo)** |
|------------------|--------------------------|----------------------------|
| Anees Saheba Guddi | Team leader; shared pipeline, EDA, baseline, team \_a submissions, report and slides | Shared code in `src/` (cleaning, reference build, library search, metric, validation, features, scorer interface); EDA notebook and nine figures; E001/E002 baselines and the team \_a baseline submission (0.135); library-search tuning E003--E006 (0.879 → 0.929); competition summary, member guides and task briefs; review and integration of every member\'s work into main; E006 submission; community pipeline with team re-ranking stage E007--E009; report; Kaggle notebook template |
| Cyril Goud Bhooma Goud | Team \_b leader; modeling, evaluation and team \_b submissions | Fingerprint MLPs E101, E102 and blend E103; cross-validated re-analysis, Class 2 split and cosine gate (E104, E105); baseline discrepancy audit; E106 (team best, 0.291) and E107; leaderboard proxy; post-E106 experiments E108--E114 including E112; the automated experiment loop; seven of team \_b\'s twelve submissions; 26 unit tests; E115, a public community pipeline with an adduct switch and the E112 core as a final stage (0.511) |
| Nikhil Kanaparthi | Modeling: peak-set transformer → fingerprint | Peak-set transformer E201 and neutral-loss/metadata variant E202, trained and submitted (0.063 and 0.073 public); found and corrected the 64-against-32 peak mismatch between the training loader and validation; tests |
| Prakhar Kumar Singh | Modeling: contrastive spectrum--molecule retrieval | Dual-encoder InfoNCE model E301 and same-formula hard-negative variant E302, trained and submitted (0.130 and 0.125 public); blend study E303 with a tuning/confirmation split; nine unit tests |
| Praveen Seera | Modeling: pretrained DreaMS embeddings | DreaMS similarity search E401 (0.864 local); DreaMS fingerprint head E402 (0.498); blend study E403 (0.885). Kaggle: E403 0.101; E402 0.085; E401 0.000 (faulty submission, see VI-I) |
| Srinidhi Gowda Jayaramegowda | Modeling: spectral entropy similarity, LightGBM re-ranker | Baseline error study (91% of misses are isomers); entropy similarity E500--E511 (0.929); LambdaRank re-ranker E502 (0.911) with feature-importance analysis; 66 unit tests; both models submitted (0.134 and 0.133 public) |
| Vrishin Dharmesh Kunnatham Parambath | Modeling: analog search, COCONUT candidate expansion | Sparse analog search E601 (0.934 local, 0.144 public); COCONUT candidate table and E602 (0.235 public); leak-safe hidden-structure evaluation (0.508); the scorer is one half of the E108/E112 fusion and the basis of the E007 stage |
| Yash Shevkar | Modeling: analog enumeration, spectrum → SELFIES transformer | Analog + modification enumeration E701/E710/E711 (0.130 public); SELFIES transformer E702 trained and submitted (0.153 public, team \_a best); failure analysis figure |

# [Appendix A. Reproducibility]{.smallcaps}

| **Item** | **Where** |
|--------------------------|----------------------------------------------|
| Shared pipeline | `src/`, `scripts/`, `kaggle/` on main |
| Setup and validation commands | `members/README.md` |
| Cyril\'s models, results and provenance | `members/mrcyrilgoud/` (`README.md`, `final_results`/ with checksums, 26 tests) |
| E106 code, selection and notebook | `members/mrcyrilgoud/final_results/E106/` |
| Yash\'s models | `members/YashShevkar30/` |
| Srinidhi\'s models | `members/Mrnidhi/` |
| Vrishin\'s models | `members/Viki2183/` |
| Nikhil\'s models | `members/Nikikanaparthi21/` |
| Prakhar\'s models | `members/prakharsinghpersonal/` |
| Praveen\'s models | `members/Praveen-sud/` |
| Automated experiment loop | `members/mrcyrilgoud/autoresearch/` (harness, run ledgers, tests) |
| Team re-ranking stage (E007--E009) | `kaggle/team_layer/team_layer.py` |
| Tuning sweep | `experiments/sweeps/library_search_sweep.csv`, `scripts/sweep_library_search.py` |
| Experiment log | `experiments/experiment_log.md` (all members, one table) |
| Submission log and screenshots | `submissions/submission_log.md`, `results/leaderboard_evidence/` |

# [Appendix B. Figure sources]{.smallcaps}

| **Fig.** | **Content** | **Source** |
|------|---------------------------------------------|--------------------------------------------------|
| 1, 14 | The task on one validation molecule; worked example (cyclic AMP as Class 2) | Cyril, from the validation data and the E106 and E107 evaluation runs |
| 2, 10 | The shared pipeline; the E106 scorer | Cyril, diagrams |
| 3--5 | EDA: libraries, isomer ambiguity, precursor error | Anees, `notebooks/eda/01_data_exploration.ipynb` (`results/figures/`) |
| 6 | Library-search sweep | Anees, `scripts/sweep_library_search.py` |
| 7 | Re-ranker feature importance | Srinidhi, `members/Mrnidhi/` |
| 8 | Analog enumeration and SELFIES transformer | Yash, `members/YashShevkar30/` |
| 9 | Blend against gate frontier | Cyril, E105 analysis |
| 11 | Proxy prediction against public score | Cyril, from Table IV |
| 12, 13 | Public score over time; local validation against public score | `docs/report/final/make_figures.py`, from Tables II and V |
| 15--26 | Kaggle submission screenshots | Each member, `results/leaderboard_evidence/` |

# [Appendix C. Kaggle evidence]{.smallcaps}

Screenshots of the Kaggle submissions pages for both teams.

::: {custom-style="Figure"}
![](./figures/image15.png){width="6.30in"}
:::

::: {custom-style="Figure Caption"}
**Fig. 15.** Team \_b, 2026-11-27: E103 (0.137), the baseline (0.135), E102 (0.098) and E101 (0.089).
:::

::: {custom-style="Figure"}
![](./figures/image16.png){width="6.30in"}
:::

::: {custom-style="Figure Caption"}
**Fig. 16.** Team \_b, 2026-11-28: E106 (0.291) at the top.
:::

::: {custom-style="Figure"}
![](./figures/image17.png){width="6.30in"}
:::

::: {custom-style="Figure Caption"}
**Fig. 17.** Team \_b, 2026-11-29: E107 (0.178).
:::

::: {custom-style="Figure"}
![](./figures/image18.png){width="6.30in"}
:::

::: {custom-style="Figure Caption"}
**Fig. 18.** Team \_a: analog enumeration, E711 (0.130).
:::

::: {custom-style="Figure"}
![](./figures/image19.png){width="6.30in"}
:::

::: {custom-style="Figure Caption"}
**Fig. 19.** Team \_a: spectrum-to-SELFIES transformer, E702 (0.153).
:::

::: {custom-style="Figure"}
![](./figures/evidence_viki.png){width="6.30in"}
:::

::: {custom-style="Figure Caption"}
**Fig. 20.** Team \_b: E112 (0.282), E107 (0.178), E602 (0.235) and E601 (0.144).
:::

::: {custom-style="Figure"}
![](./figures/evidence_prakhar.jpg){width="6.30in"}
:::

::: {custom-style="Figure Caption"}
**Fig. 21.** Team \_b: contrastive retrieval E301 (0.130) and E302 (0.125).
:::

::: {custom-style="Figure"}
![](./figures/evidence_srinidhi.png){width="6.30in"}
:::

::: {custom-style="Figure Caption"}
**Fig. 22.** Team \_a: entropy similarity E501 (0.134) and the LambdaRank re-ranker E502 (0.133).
:::

::: {custom-style="Figure"}
![](./figures/evidence_nikhil.png){width="6.30in"}
:::

::: {custom-style="Figure Caption"}
**Fig. 23.** Team \_a: peak-set transformers E201 (0.063) and E202 (0.073).
:::

::: {custom-style="Figure"}
![](./figures/evidence_team_a.png){width="6.30in"}
:::

::: {custom-style="Figure Caption"}
**Fig. 24.** Team \_a, all twelve submissions with their public scores (screenshot of the Kaggle submissions page, 2026-12-01): the baseline E002 (0.135), E711 (0.130), E702 (0.153), E006 (0.135), the community pipeline unchanged (0.512), E501 (0.134), E502 (0.133), E007 (0.512), E202 (0.073), E201 (0.063), E008 (0.506) and E009 (0.500).
:::

::: {custom-style="Figure"}
![](./figures/evidence_team_b.png){width="6.30in"}
:::

::: {custom-style="Figure Caption"}
**Fig. 25.** Team \_b, all submissions with their public scores (two screenshots of the Kaggle submissions page joined, 2026-12-01): E103 (0.137), E102 (0.098), E101 (0.089), the baseline (0.135), E106 (0.291), E601 (0.144), E602 (0.235), E107 (0.178), E112 (0.282), E301 (0.130), E302 (0.125), the baseline copy (0.135), E115 (0.511), one E401 run that failed, E401 (0.000) and E402 (0.085).
:::

::: {custom-style="Figure"}
![](./figures/evidence_praveen.png){width="6.30in"}
:::

::: {custom-style="Figure Caption"}
**Fig. 26.** Team \_b: the DreaMS models E403 (0.101), E402 (0.085) and E401 (0.000, faulty submission).
:::

# [References]{.smallcaps}

::: {custom-style="Reference"}
\[1\] Enveda, \"Enveda CASMI 2026 -- Molecule ID From Mass Spectra,\" Kaggle competition, 2026. https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra
:::

::: {custom-style="Reference"}
\[2\] E. L. Schymanski *et al.*, \"Critical Assessment of Small Molecule Identification 2016: automated methods,\" *J. Cheminform.*, vol. 9, art. 22, 2017.
:::

::: {custom-style="Reference"}
\[3\] S. E. Stein and D. R. Scott, \"Optimization and testing of mass spectral library search algorithms for compound identification,\" *J. Am. Soc. Mass Spectrom.*, vol. 5, no. 9, pp. 859--866, 1994.
:::

::: {custom-style="Reference"}
\[4\] M. Wang *et al.*, \"Sharing and community curation of mass spectrometry data with Global Natural Products Social Molecular Networking,\" *Nat. Biotechnol.*, vol. 34, pp. 828--837, 2016.
:::

::: {custom-style="Reference"}
\[5\] Y. Li *et al.*, \"Spectral entropy outperforms MS/MS dot product similarity for small-molecule compound identification,\" *Nat. Methods*, vol. 18, pp. 1524--1531, 2021.
:::

::: {custom-style="Reference"}
\[6\] F. Huber *et al.*, \"matchms -- processing and similarity evaluation of mass spectrometry data,\" *J. Open Source Softw.*, vol. 5, no. 52, art. 2411, 2020.
:::

::: {custom-style="Reference"}
\[7\] F. Huber *et al.*, \"Spec2Vec: Improved mass spectral similarity scoring through learning of structural relationships,\" *PLoS Comput. Biol.*, vol. 17, no. 2, e1008724, 2021.
:::

::: {custom-style="Reference"}
\[8\] F. Huber, S. van der Burg, J. J. J. van der Hooft, and L. Ridder, \"MS2DeepScore: a novel deep learning similarity measure to compare tandem mass spectra,\" *J. Cheminform.*, vol. 13, art. 84, 2021.
:::

::: {custom-style="Reference"}
\[9\] K. Dührkop, H. Shen, M. Meusel, J. Rousu, and S. Böcker, \"Searching molecular structure databases with tandem mass spectra using CSI:FingerID,\" *Proc. Natl. Acad. Sci. USA*, vol. 112, no. 41, pp. 12580--12585, 2015.
:::

::: {custom-style="Reference"}
\[10\] K. Dührkop *et al.*, \"SIRIUS 4: a rapid tool for turning tandem mass spectra into metabolite structure information,\" *Nat. Methods*, vol. 16, pp. 299--302, 2019.
:::

::: {custom-style="Reference"}
\[11\] S. Goldman *et al.*, \"Annotating metabolite mass spectra with domain-inspired chemical formula transformers,\" *Nat. Mach. Intell.*, vol. 5, pp. 965--979, 2023.
:::

::: {custom-style="Reference"}
\[12\] R. Bushuiev *et al.*, \"MassSpecGym: A benchmark for the discovery and identification of molecules,\" in *Advances in Neural Information Processing Systems (Datasets and Benchmarks Track)*, 2024.
:::

::: {custom-style="Reference"}
\[13\] R. Bushuiev *et al.*, \"Self-supervised learning of molecular representations from millions of tandem mass spectra using DreaMS,\" *Nat. Biotechnol.*, 2025.
:::

::: {custom-style="Reference"}
\[14\] M. A. Stravs, K. Dührkop, S. Böcker, and N. Zamboni, \"MSNovelist: de novo structure generation from mass spectra,\" *Nat. Methods*, vol. 19, pp. 865--870, 2022.
:::

::: {custom-style="Reference"}
\[15\] M. Krenn, F. Häse, A. Nigam, P. Friederich, and A. Aspuru-Guzik, \"Self-referencing embedded strings (SELFIES): A 100% robust molecular string representation,\" *Mach. Learn.: Sci. Technol.*, vol. 1, no. 4, 045024, 2020.
:::

::: {custom-style="Reference"}
\[16\] C. Ruttkies, E. L. Schymanski, S. Wolf, J. Hollender, and S. Neumann, \"MetFrag relaunched: incorporating strategies beyond in silico fragmentation,\" *J. Cheminform.*, vol. 8, art. 3, 2016.
:::

::: {custom-style="Reference"}
\[17\] F. Allen, R. Greiner, and D. Wishart, \"Competitive fragmentation modeling of ESI-MS/MS spectra for putative metabolite identification,\" *Metabolomics*, vol. 11, pp. 98--110, 2015.
:::

::: {custom-style="Reference"}
\[18\] S. Goldman, J. Li, and C. W. Coley, \"Generating molecular fragmentation graphs with autoregressive neural networks,\" *Anal. Chem.*, vol. 96, 2024.
:::

::: {custom-style="Reference"}
\[19\] M. Sorokina, P. Merseburger, K. Rajan, M. A. Yirik, and C. Steinbeck, \"COCONUT online: Collection of Open Natural Products database,\" *J. Cheminform.*, vol. 13, art. 2, 2021.
:::

::: {custom-style="Reference"}
\[20\] D. Rogers and M. Hahn, \"Extended-connectivity fingerprints,\" *J. Chem. Inf. Model.*, vol. 50, no. 5, pp. 742--754, 2010.
:::

::: {custom-style="Reference"}
\[21\] G. Ke *et al.*, \"LightGBM: A highly efficient gradient boosting decision tree,\" in *Advances in Neural Information Processing Systems*, 2017.
:::

::: {custom-style="Reference"}
\[22\] C. J. C. Burges, \"From RankNet to LambdaRank to LambdaMART: An overview,\" Microsoft Research, Tech. Rep. MSR-TR-2010-82, 2010.
:::

::: {custom-style="Reference"}
\[23\] A. van den Oord, Y. Li, and O. Vinyals, \"Representation learning with contrastive predictive coding,\" arXiv:1807.03748, 2018.
:::

::: {custom-style="Reference"}
\[24\] E. L. Schymanski *et al.*, \"Empowering large chemical knowledge bases for exposomics: PubChemLite meets MetFrag,\" *J. Cheminform.*, vol. 13, art. 19, 2021.
:::

::: {custom-style="Reference"}
\[25\] M. Radovanović, A. Nanopoulos, and M. Ivanović, \"Hubs in space: Popular nearest neighbors in high-dimensional data,\" *J. Mach. Learn. Res.*, vol. 11, pp. 2487--2531, 2010.
:::

::: {custom-style="Reference"}
\[26\] S. Kim *et al.*, \"PubChem 2023 update,\" *Nucleic Acids Res.*, vol. 51, no. D1, pp. D1373--D1380, 2023.
:::

::: {custom-style="Reference"}
\[27\] RDKit: Open-source cheminformatics. https://www.rdkit.org
:::

::: {custom-style="Reference"}
\[28\] A. Karpathy, \"autoresearch,\" GitHub repository, Mar. 2026. \[Online\]. Available: https://github.com/karpathy/autoresearch (accessed Nov. 25, 2026).
:::

::: {custom-style="Reference"}
\[29\] A. Vaswani *et al.*, "Attention is all you need," in *Adv. Neural Inf. Process. Syst.*, 2017.
:::

::: {custom-style="Reference"}
:::

::: {custom-style="Reference"}
\[30\] A. Radford *et al.*, "Learning transferable visual models from natural language supervision," in *Proc. Int. Conf. Mach. Learn.*, 2021.
:::

::: {custom-style="Reference"}
\[31\] I. Karnick, "CASMI26 LB 0.512 \| Parent-Spectrum Evidence," Kaggle notebook, 2026. https://www.kaggle.com/code/ishankarnick/casmi26-lb-0-512-parent-spectrum-evidence. It builds on public notebooks and datasets by other competitors, credited inside the notebook.
:::
