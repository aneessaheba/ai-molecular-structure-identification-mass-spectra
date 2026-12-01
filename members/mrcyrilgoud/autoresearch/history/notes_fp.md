# Track fp notes

What we know so far (condensed fp-0005..fp-0067; current best fp-0036, dev2 0.7767; seeds 1/2 of it gave 0.7698/0.7624, so its true mean is ~0.770):
- Scoring: prior-corrected bit log-likelihood `F @ (logit p - logit prior)` beats Tanimoto by a lot (fp-0006, +0.147). Prior = per-structure
  bit rate; a spectrum-weighted prior lost (fp-0033, -0.004).
- Pooling spectra: mean of clamped (+-8) logits beats mean of probabilities (fp-0008, +0.014). The ±8 clip is a sharp optimum: 6 (-0.034), 10 (-0.012),
  16 (-0.019); clipping inside the listwise CE too lost (fp-0049, -0.020).
- Calibration tweaks lose: global Platt scaling (fp-0009, -0.006); sqrt per-bit pos_weight BCE (fp-0010, -0.009); learned per-bit ranking gain (fp-0059, -0.012).
- Trunk: pre-norm residual LN/GELU blocks (fp-0012, +0.012); width 1024 -> 2048 (fp-0014, +0.014). 3 blocks neutral (fp-0030); width 3072 lost (fp-0063, -0.024).
- Optimiser: time-driven one-cycle, 5% warmup, cosine to 2% (fp-0015, +0.013). Peak 2e-3 is a sharp optimum (3e-3 -0.013, 1.5e-3 -0.007). Batch 128 (-0.014)
  and 512 (-0.010) lose. fp16 autocast lost twice (fp-0016, fp-0062). Grad-norm clip 1.0 (-0.015), Adam beta2 0.99 (-0.002) lose. Output-bias = logit(prior)
  init was +0.004 (fp-0048, noise).
- Regularisers are settled at dropout 0.3: 0.15 (-0.011), 0.4 (-0.021), EMA 0.999 (-0.016), AdamW wd 0.01 (-0.010), input dropout 0.1 (-0.006).
- Listwise CE vs mass-neighbour negatives, scored exactly like score(), is the biggest training win (fp-0017, +0.044). K=64 (fp-0019, +0.018) beats
  32 and 128 (-0.010). Weight 0.1 vs 0.025 is neutral. Temperature 1 is a sharp optimum (T=4 -0.072, T=0.5 -0.032). Tanimoto-hard negatives (-0.017),

... (older notes trimmed by the harness) ...
- Diagnosis: the naive-Bayes sum treats every cut as independent, but each aliphatic ring adds up to 28 heavily correlated pair cuts, so in DEV3's polycyclic NP isomers
  ring patterns swamp the few acyclic labile bonds (glycosides, esters) that carry the chemistry. fp-0105's per-cut mean rescaled the whole term but kept that imbalance.
- Change: fragment_cuts also returns an event index per cut (each acyclic bond = 1 event; each ring <= 8 = 1 event, key ring size + ring heteroatoms | largest piece bucket);
  r, q and the LLR are per event, hit = any of its cuts hits. Fits, grids, score() otherwise unchanged. Smoke: 139 keys (was 204), w_cut 0.58.
- Expect: dev3 > 0.6927 with the gain in the "database holds it: yes" group; if not, the cut LLR adds nothing over the explained-intensity term.
- [fp-0108] x_discard: [bond-propensity-fragments 5/5] Bond-propensity LLR counts one hit/miss event per ring, not per ring-pair cut → dev3 0.6906 (Δ -0.0032 vs threshold 0.0044, P(better) 0.25; steps=14100 epochs=6 val_loss=0.0408)
- exploration 'bond-propensity-fragments' (5 steps, branch ar-x/fp-0104-bond-propensity-fragments) dropped (out of steps): 0.6853 vs best 0.6875 on the 1200s budget

### fp-0110: MACCS keys (167) appended to the 4096 Morgan bits as extra targets, in BCE, listwise CE and the score() LLR (EXPLORE: multi-fp targets)
- Hypothesis: DEV3's true structures are novel COCONUT NPs; many of their folded Morgan bits are rare/unseen in training, so the net can't predict them and the LLR is
  weakest exactly there. MACCS keys are collision-free, common substructure/count patterns (rings, OH>1, glycoside-like O patterns) that the net sees often, so their
  predictions should transfer to unseen scaffolds. Retries the MACCS target idea, which never scored before (load-time timeouts, an incidental cause; setup now has 7 min).
- Change: structure_table appends MACCS keys (same RDKit mol loop); Net outputs 4096+167; prior, BCE, listwise CE, frag-weight fit and score() all use the concatenated
  vector (score() computes MACCS per SMILES, lru-cached). CFG maccs=167 is saved in the checkpoint. Smoke: table build 110 s locally (watch load time on Colab).
- Expect: same step count (~+4% output width), dev3 gain in the "database holds it: yes" group; follow-ups: separate MACCS weight, functional-group/atom-pair keys.
- [fp-0110] x_open: [multi-fp-targets 1/5] Add 167 MACCS keys as extra fingerprint targets in BCE, listwise CE and score() LLR → dev3 0.6869 (Δ -0.0069 vs threshold 0.0044, P(better) 0.08; steps=12400 epochs=5 val_loss=0.0539)

### fp-0111: multi-fp step 2: weight of the MACCS block of the LLR fit on val jointly with the fragment weight (EXPLORE: multi-fp targets)
- Diagnosis of fp-0110 (-0.0069): the 167 MACCS keys entered score() at weight 1 next to ~50 Morgan on-bits, but a candidate has dozens of MACCS keys on, so their (correlated,
  coarse) LLR is a large share of the score and can swamp the Morgan bits that tell isomers apart. Nothing checked how far MACCS predictions transfer to novel structures.
- Change: fit_frag_weight scores the Morgan and MACCS LLR blocks separately; (maccs_w, frag_w) = joint argmin of the same val CE over MACCS_GRID {0,.25,.5,.75,1,1.5} x FRAG_GRID
  (maccs_w=1 gives fp-0110; 0 = MACCS as auxiliary BCE/listwise target only). frag.json/history log maccs_w; score() uses it and skips MACCS work at 0. Training unchanged. Smoke: maccs_w 0.25.
- Expect: maccs_w < 1 and dev3 ≥ 0.6869, ideally near the best. If maccs_w ≈ 0 and it still trails the best, MACCS as targets don't help the trunk either (abandon at step 3).
- [fp-0111] x_discard: [multi-fp-targets 2/5] Fit the MACCS block's LLR weight jointly with the fragment weight on val lists → dev3 0.6816 (Δ -0.0121 vs threshold 0.0044, P(better) 0.01; steps=12400 epochs=5 val_loss=0.0539)

### fp-0112: multi-fp step 3: MACCS head on the stop-gradient trunk (BCE only); trunk trained exactly as the Morgan-only best (EXPLORE: multi-fp targets)
- Diagnosis: lowering the MACCS weight in score() (fp-0111) lost *more*, so the MACCS LLR isn't what hurts; the training side is. MACCS BCE (~0.37 nats/key vs ~0.04/bit) was ~25% of
  the BCE and its keys (element/O-count patterns) make the listwise CE's mass neighbours easy, so both diluted the gradient that shapes Morgan LLRs for isomer ranking.
- Change: Net = trunk -> Morgan head, plus MACCS MLP head (2048->512->167) on h.detach(); listwise CE and its same-fp mask use Morgan bits only; BCE = Morgan mean + MACCS mean.
  score() and the frag fit still add the MACCS LLR at weight 1. history val_loss is Morgan-only again (comparable with 0.0408); val_maccs logged. Smoke passes.
- Expect: val_loss ≈ 0.0408, steps ≈ best, dev3 > 0.6869; if near the best (0.6938), a calibrated MACCS LLR adds ~nothing and step 4 should try a different key set.
- [fp-0112] x_discard: [multi-fp-targets 3/5] MACCS head on stop-gradient trunk (BCE only); listwise CE on Morgan bits only → dev3 0.6271 (Δ -0.0666 vs threshold 0.0044, P(better) 0.00; steps=13200 epochs=5 val_loss=0.0408)

### fp-0113: multi-fp step 4 (from fp-0110): MACCS as auxiliary BCE target only; ranking loss, frag fit and score() on Morgan bits only (EXPLORE: multi-fp targets)
- Diagnosis: fp-0112's Morgan-trained trunk lost 0.067 once a MACCS LLR that the ranking loss never shaped was added at weight 1. So a MACCS LLR is only usable when the listwise CE
  trains it, and fp-0110/0111 show that trunk then leans on MACCS for ranking (dropping its weight in score() lost more), which transfers worse to COCONUT isomers.
- Change: fp-0110 file, but listwise CE + its same-fp mask, val_loss, frag fit and score() use the 4096 Morgan bits only; loss = Morgan BCE + 0.04·MACCS BCE (fp-0110's 167/4263 share)
  + RANK_W·CE. MACCS outputs are training-only (no MACCS work in score()). Tests the multi-task effect alone. Smoke OK (table build 112 s).
- Expect: val_loss ≈ 0.0408, dev3 > 0.6869 and near or above the best; if it trails the best, MACCS targets add nothing to the trunk and the exploration should close.
- [fp-0113] keep: [multi-fp-targets 4/5] MACCS as aux BCE target only (0.04); ranking loss, frag fit, score() on Morgan bits → dev3 0.6977 | 2 seeds: 0.6977, 0.6962 (Δ +0.0032 vs threshold 0.0031, P(better) 0.80; steps=12600 epochs=5 val_loss=0.0408)
- exploration 'multi-fp-targets' became the best commit at step 4

### fp-0115: isomer negatives in the listwise CE: 32 nearest-by-mass + 32 same-mass isomers (±5 ppm, random cyclic block of the window) (EXPLORE: isomer-negatives)
- Hypothesis: the 64 rank-neighbour negatives span ~±1 Da, so most have another formula, which the mass term already kills at inference; DEV3's hard decoys are same-formula isomers (595/1407 have >30). Spending half the ranking loss on isomers trains the LLR on that exact contrast.
- Change: per sorted position, isomer window [lo, lo+n) within ISO_PPM (load-time searchsorted); per row, take RANK_ISO=32 from a random cyclic block, masking wrap repeats, self and ones already in the ±16 mass window. K, cost, BCE, score() unchanged. Smoke: 97% of train rows have ≥1 isomer, mean 23 used.
- Expect: same steps, dev3 gain in the "database holds it: yes" / many-same-formula groups. Follow-ups: split ratio (16/48), RANK_W re-tune now negatives are harder.
- [fp-0115] x_open: [isomer-negatives 1/5] Listwise CE negatives: 32 mass neighbours + 32 same-mass isomers (±5 ppm) → dev3 0.6924 (Δ -0.0046 vs threshold 0.0044, P(better) 0.16; steps=12700 epochs=5 val_loss=0.0408)

### fp-0116: isomer-negatives step 2: isomers added on top of the full 64 mass neighbours (K = 64 + 32), not in place of half of them (EXPLORE: isomer-negatives)
- Diagnosis of fp-0115 (-0.0046 vs best at equal steps): it removed 32 of the best's 64 broad mass neighbours, which carry the composition contrast (N/S/halogen bits) the mass term doesn't fully settle at public-library ppm; hard-only negatives lost before too (Tanimoto-hard -0.017). So the isomer effect was confounded with losing the broad negatives.
- Change: negatives = the best's 64 nearest by mass + up to 32 same-mass isomers (±5 ppm, random cyclic block, skipping those already in ±32). The "identical fp can't lose" mask now compares precomputed fp ids instead of 4096-bit rows (same mask, offsets the 1.5x gather). BCE, RANK_W, score() unchanged. Smoke OK.
- Expect: steps ≈ 12.5k (watch: if they drop >8%, the gather cost is the confound), dev3 ≥ the best (0.6969) with the gain in the "database holds it: yes" / >30-same-formula groups.
- [fp-0116] x_discard: [isomer-negatives 2/5] Isomer negatives added on top of the full 64 mass neighbours (K=64+32); fp-id mask → dev3 0.6937 (Δ -0.0032 vs threshold 0.0044, P(better) 0.24; steps=12100 epochs=5 val_loss=0.0408)

### fp-0117: isomer-negatives step 3: isomers get their own listwise CE term (RANK_ISO_W 0.025) beside the best's unchanged 64-mass-neighbour CE (EXPLORE: isomer-negatives)
- Diagnosis: in fp-0115/0116 isomers shared one softmax with the mass neighbours; being near-identical in fp they take most of the partition mass, so the CE gradient
  (Σ p_k (F_k − T)) came almost only from isomers and the broad composition contrast that won fp-0017/0019 was starved (more neighbours, 0116 > 0115, points the same way).
- Change: loss = BCE + aux MACCS + RANK_W·CE(true vs 64 nearest by mass, exactly the best's) + RANK_ISO_W·CE(true vs up to 32 isomers ±5 ppm, random cyclic block; only self/wraps masked).
  Identical-fp mask via precomputed Morgan fp ids. At RANK_ISO_W = 0 this is the best commit. Smoke OK (iso_any 0.97, mean 23).
- Expect: steps ≈ 12.1k (as 0116), dev3 > 0.6924 and near/above 0.6969, gain in "database holds it: yes". If it still trails, try RANK_ISO_W 0.01 or abandon.
- [fp-0117] x_discard: [isomer-negatives 3/5] Isomer negatives as a separate listwise CE term beside the best's 64-neighbour CE → dev3 0.6884 (Δ -0.0085 vs threshold 0.0044, P(better) 0.03; steps=12000 epochs=5 val_loss=0.0410)

### fp-0118: isomer-negatives step 4: abandoned, no change made
- Three versions lost to the best, and the more ranking gradient went to isomers, the worse the score: on top of the 64 neighbours (0116) -0.0032, in place of half of them (0115) -0.0046, own CE term (0117) -0.0085 (val_loss 0.0410).
  Each training molecule has a fixed set of ~23 training-library isomers, so the isomer CE teaches the net to tell known library molecules apart (memorisation) instead of contrasts that carry over to COCONUT NP isomers. Same pattern as the frag-term and bond-propensity fits.
- The training side already sees isomer lists through the frag-weight fit (FRAG_ISO). Isomer-hard training needs isomers the net hasn't memorised (e.g. a held-out structure pool), which the train cache can't supply.
- [fp-0118] x_abandon: [isomer-negatives 4/5] Abandon isomer-negatives: no code change; dev3 falls as isomer loss share grows (isomer negatives from the training library are memorised; dev3 falls as their loss share grows (-0.003 to -0.0085))
- exploration 'isomer-negatives' (3 steps, branch ar-x/fp-0115-isomer-negatives) dropped (abandoned) at 0.6924 vs best 0.6969

### fp-0119: exact-mass input channel: per-bin mass-defect residuals next to X's 1-Da intensity bins (EXPLORE: mass-defect-input)
- Hypothesis: X.npy bins peaks and neutral losses at 1 Da and stores the precursor as m/z/1000 in float16 (±0.25 Da), so the net never sees the exact masses that tell fragment compositions apart (C7H5O+ 105.034 vs C8H9+ 105.070; hexose loss 162.053 vs others). CSI:FingerID/MIST get much of their power from exact masses. Better bit prediction should help most on DEV3's isomer lists.
- Change: md_features adds 1501 inputs, built at load time from peaks_mz/peaks_int (bincount, ~10 s): for each of the 1000 peak and 500 neutral-loss bins, the intensity-weighted residual of the exact mass from the line 0.00048·m (wrapped to ±0.5, ×10), plus the precursor's residual. score() builds the same from the top-64 peaks (smoke asserts train = score). Net input 1512 -> 3013. Loss, fits, scorer otherwise unchanged.
- Expect: ~10% fewer steps (first layer 2x wider) and +2 GB device memory; dev3 gain across groups if the net uses the defects. Follow-ups: bigger scale/clip, sqrt-intensity bins, dropping the NL block if step cost matters.
- [fp-0119] x_open: [mass-defect-input 1/5] Add exact-mass input channel: per-bin mass-defect residuals for peaks, losses, precursor → dev3 0.6763 (Δ -0.0206 vs threshold 0.0044, P(better) 0.00; steps=11500 epochs=5 val_loss=0.0401)

### fp-0120: mass-defect step 2: fragment peaks only; no precursor, precursor-ion or neutral-loss residuals (EXPLORE: mass-defect-input)
- Diagnosis of fp-0119 (-0.0206 at 9% fewer steps, yet val_loss improved 0.0408 -> 0.0401): the precursor residual (and peak + NL residuals together) give the net the exact precursor mass, i.e. the formula. That lowers BCE but works as a lookup key to the training structures of that exact mass, and DEV3 lists hold exactly those as decoys around a novel true structure. Inside a same-formula list the formula carries no information anyway.
- Change: md_features keeps only the 1000 peak-bin residuals, from peaks below precursor − 0.5 (as the frag term). The precursor and 500 NL dims are gone. Input 3013 -> 2512 (fewer lost steps). Smoke asserts train = score.
- Expect: steps ≈ 12k and dev3 ≥ the best (0.6969) if the residuals of the fragments carry composition signal; if it is still well below, exact masses only help BCE on library-like structures (abandon).
- [fp-0120] x_discard: [mass-defect-input 2/5] Mass-defect channel on fragment peaks only; drop precursor and neutral-loss residuals → dev3 0.6711 (Δ -0.0259 vs threshold 0.0044, P(better) 0.00; steps=11800 epochs=5 val_loss=0.0403)

### fp-0121: mass-defect step 3 (from fp-0119's full channel): channel dropout 0.5 on the exact-mass block; inference averages logits with and without it (EXPLORE: mass-defect-input)
- Diagnosis: both versions lower val_loss (0.0401/0.0403 vs 0.0408) yet lose 0.02–0.026 on DEV3, and dropping the precursor/NL residuals lost more, so fp-0120's formula-lookup story was wrong.
  More likely the net leans on exact-mass residuals as a shortcut tuned to the training libraries' mass accuracy, which doesn't carry over to DEV3's spectra, and nothing stops it overriding the 1-Da bins.
- Change: in training each row's whole 1501-dim MD block is zeroed with p=0.5 (BCE + listwise CE see both views); val_loss, frag fit and score() use md_logits = mean of the logits with and without the block (one 2x-batch forward).
- Expect: steps ≈ fp-0119 (11.5k); dev3 well above 0.6763, near the best if the no-MD view carries the ranking and the MD view adds composition signal. If still far below, exact masses don't transfer (abandon).
- [fp-0121] x_keep: [mass-defect-input 3/5] Mass-defect channel dropout 0.5 in training; inference averages logits with/without it → dev3 0.6855 (Δ -0.0114 vs threshold 0.0044, P(better) 0.01; steps=11500 epochs=5 val_loss=0.0408)
- exploration 'mass-defect-input' dropped: the best commit or its inputs changed under it

### fp-0125: spectrum pooling weighted by fragment share; frag fit on multi-spectrum val molecules (fit-only: scored on the best's networks)
- Hypothesis: DEV3 molecules with >3 spectra are the weakest group (0.49 vs 0.58 for one). Low-CE spectra that are mostly precursor carry little structure evidence; the net then predicts
  bits typical of training structures at that mass, and the plain logit mean lets that favour library decoys, while the fit tuned frag_w on single-spectrum rows only.
- Change: weight_i = (sqrt-int share of sub-precursor peaks)^pow, normalised, pools both the clamped logits and the frag term; (frag_w, pow) = joint argmin of the val CE over FRAG_GRID x
  {0,.5,1,2,4}, on val rows grouped by true structure (≤16 spectra each, = DEV queries). pow=0 = old pooling. frag.json frag_w = [w, pow]. train() untouched. Smoke OK (singletons there).
- Expect: pow ≥ 1 and +0.003–0.01 dev3_in_db, mostly in the >3-spectra group; ~neutral if the fit picks pow 0 (then only frag_w moves).
- [fp-0125] discard: Pool spectra by fragment-peak share (fitted power); frag fit on multi-spectrum val molecules | network reused → dev3_in_db 0.5440 | 2 seeds: 0.5440, 0.5394 (Δ +0.0017 vs threshold 0.0020, P(better) 0.88; network reused (scorer-only change))

### fp-0127: rare-bit evidence shrinkage in the LLR: each bit's (z − logit prior) × n/(n+κ), n = training structures with the bit; κ fit jointly with frag_w (fit-only)
- Hypothesis: the prior is clamped at 1e-3 (logit −6.9) while the net's logit for bits it never saw sits at the −8 clip, so every rare or unseen bit a candidate carries costs ~−1.1. DEV3's
  true structures are novel COCONUT NPs with such bits and library decoys have none, so the LLR penalises novelty, not spectral evidence. Val rows' true structures are also unseen, so the fit can see it.
- Change: score() uses F @ (g ⊙ (z − lp)), g = p/(p + κ/N); (κ, frag_w) = joint argmin of the same val CE over RARE_KAPPA {0..64} x FRAG_GRID (κ=0 = old, wins ties). frag.json frag_w = [w, κ/N]. train() untouched. Smoke OK.
- Expect: κ ≈ 2–16 and +0.003–0.01 dev3_in_db, mostly in the >30-same-formula / >100-candidate groups; neutral if the fit keeps κ = 0.
- [fp-0127] crash: Shrink rare-bit LLR evidence by n/(n+κ); κ fit jointly with frag weight on val | network reused (train failed (rc=1): ["TypeError: Cannot convert a MPS Tensor to float64 dtype as the MPS framework )

### fp-0128: retry fp-0127 (crashed on an incidental cause: a float64 tensor on MPS): rare-bit LLR shrinkage n/(n+κ), κ fit jointly with frag_w (fit-only)
- Same hypothesis: unseen/rare bits cost ~−1.1 each (net logit at the −8 clip vs prior clamped at logit −6.9), so the LLR penalises novel COCONUT structures rather than reading spectral evidence.
- Change: fit_scorer counts n per bit over training-row structures only (float32 on device, val true structures stay unseen like DEV3's); fit_frag_weight scores all κ in RARE_KAPPA {0..64} at once
  ((cands, κ) matrix) and takes the joint (κ, frag_w) argmin of the vectorised val CE (κ=0 = old, wins ties). frag.json frag_w = [w, κ/N]; score() gain = p/(p+κ/N) from the stored prior. train() untouched. Smoke OK.
- Expect: κ ≈ 2–16 and +0.003–0.01 dev3_in_db, mostly in the >30-same-formula / >100-candidate groups; neutral if κ = 0.
- [fp-0128] keep: Retry fp-0127 (fixed MPS float64): shrink rare-bit LLR by n/(n+κ), κ fit with frag_w on val | network reused → dev3_in_db 0.5427 | 2 seeds: 0.5427, 0.5438 (Δ +0.0033 vs threshold 0.0020, P(better) 0.99; network reused (scorer-only change))

### fp-0130: robust bit likelihood: p_eff = (1−ε)·p + ε·prior in the LLR, ε fit jointly with κ and frag_w (fit-only)
- Hypothesis: the LLR lets one confidently-wrong bit cost up to ~−7 (common bit, net logit at −8), and a novel COCONUT true structure carries several bits the net (trained on library structures) says are absent, while seen library decoys don't. A mixture "net wrong w.p. ε, then the bit follows the prior" caps each bit's negative evidence near log ε and barely changes positive evidence. κ (fp-0128) shrinks rare bits both ways; this bounds the downside for all bits.
- Change: fit_frag_weight scores every (ε, κ) at once ((cands, ε·κ) matrix) and takes the joint (ε, κ, frag_w) argmin of the same val CE over ROBUST_EPS {0,.003,.01,.03,.1,.3} x RARE_KAPPA x FRAG_GRID (ε=0 = old, exact). frag.json frag_w = [w, κ/N, ε]; score() mixes the pooled p with the stored prior. train() untouched. Smoke OK.
- Expect: ε ≈ 0.01–0.1 and +0.002–0.008 dev3_in_db, mostly in the >30-same-formula / >100-candidate groups; neutral if the fit keeps ε = 0.
- [fp-0130] keep: Robust bit likelihood p_eff=(1-ε)p+ε·prior in LLR; ε fit jointly with κ, frag_w on val | network reused → dev3_in_db 0.5490 | 2 seeds: 0.5490, 0.5501 (Δ +0.0063 vs threshold 0.0020, P(better) 0.98; network reused (scorer-only change))

### fp-0132: depth-2 fragments: a second fragment term over pieces left by one acyclic-bond cut plus any other depth-1 cut, weight w2 fit jointly (fit-only)
- Hypothesis: DEV3's weakest group (>30 same-formula isomers, 0.36) is told apart only by the LLR and fragments, and depth-1 cuts miss most internal fragments (MetFrag gains from depth 2). Pieces between two cuts depend on how substructures connect, which separates isomers.
- Change: fragment_masses returns (depth-1, depth<=2) masses; depth 2 = the 4 side intersections of each bridge × each split cut (all connected when one cut is a bridge; one matmul, ~0.3 ms/SMILES, ~3.6x masses). score adds w2·(fraction explained by depth<=2); (ε, κ, w, w2) = joint argmin of the same val CE, FRAG2_GRID {0, .5..128} (w2=0 = old, exact); CE accumulated inside the row loop so the deadline covers it. frag.json frag_w = [w, κ/N, ε, w2]. train() untouched.
- Expect: w2 > 0 and +0.002–0.008 dev3_in_db, mostly in the >30-same-formula group; neutral (Δ=0) if the fit keeps w2 = 0 because chance matches dominate.
- [fp-0132] discard: Depth-2 fragment term (bridge cut × any cut pieces), weight w2 fit jointly on val | network reused → dev3_in_db 0.5492 (Δ +0.0002 vs threshold 0.0020, P(better) 0.56; network reused (scorer-only change))

### fp-0133: chance-corrected fragment term: explained − λ · (fraction explained when the peaks are shifted by ±7, ±9 Da), λ fit jointly (fit-only)
- Hypothesis: "fraction explained" rewards candidates whose ion lists are dense (many ring-pair cuts: polycyclic aliphatic NPs), and part of what they explain is chance. That bias also likely sank depth-2 (fp-0132: more masses = more chance hits). Integer shifts keep the mass-defect band and match no H/CH2/N/O/C difference within tolerance, so the shifted spectrum measures each candidate's chance rate on this very spectrum.
- Change: frag_explained returns [explained, mean over 4 shifted copies] (one searchsorted, 5x the peaks); term = explained − λ·chance; (ε, κ, λ, w) = joint argmin of the same val CE, CHANCE_GRID {0,.5,1,1.5,2,3} (λ=0 = old, exact). frag.json frag_w = [w, κ/N, ε, λ]. train() untouched. Smoke OK (5 rows: λ at the grid edge, meaningless).
- Expect: λ ≈ 0.5–2 and +0.002–0.006 dev3_in_db, mostly in the >30-same-formula / >100-candidate groups; if it helps, depth-2 is worth retrying with the correction.
- [fp-0133] discard: Chance-corrected frag term: explained − λ·explained on ±7/±9 Da shifted peaks; λ fit on val | network reused → dev3_in_db 0.5494 (Δ +0.0004 vs threshold 0.0020, P(better) 0.59; network reused (scorer-only change))

### fp-0134: per-bit Platt calibration z' = a_b z + c_b fit on val rows with unseen structures; share t fit jointly with ε, κ, frag_w (fit-only)
- Hypothesis: κ (+0.0033) and ε (+0.0063) both won by correcting how far the LLR trusts the net on structures it never saw; both are global. CSI:FingerID-style per-bit reliability does it per bit: bits whose predictions don't carry over to unseen structures (a_b < 1) or are systematically over/under-predicted (c_b) get fixed from data like DEV3's. Unlike fp-0059's learned gain (trained on training-library ranking) this is fit by BCE on structure-disjoint val rows.
- Change: fit_bit_calibration: 4096 two-parameter logistic regressions (10 Newton steps, L2 pull 20 to a=1,c=0) on ≤20k val rows sharing no structure with the 300 fit rows. Fit grid adds CAL_T {0,.5,1} (z + t((a-1)z + c)); t=0 = old, wins ties. frag_w = [w, κ/N, ε] + a, c (8192 floats) when t>0; score() calibrates the pooled logit before the ε mix. All fit work now shares the fit_s deadline. train() untouched.
- Expect: t ≥ 0.5 and +0.002–0.008 dev3_in_db; Δ=0 exactly if the fit keeps t=0. If it wins, follow-up: per-bit ε or calibrate per collision-energy bucket.
- [fp-0134] discard: Per-bit Platt calibration a·z+c fit on unseen val structures; share t fit with ε,κ,w | network reused → dev3_in_db 0.5490 (Δ +0.0000 vs threshold 0.0020, P(better) 0.00; network reused (scorer-only change))

### fp-0135: learned linear combination of the scorer's terms, fit on the val lists after the grid (fit-only)
- Hypothesis: score() adds LLR, mass term (fixed weight 1) and w·frag; κ/ε showed the LLR's scale vs the other terms is off on unseen structures, and per-candidate traits (on-bit count, share of its bits the spectrum supports, positive-only LLR, fragment-list size = chance-match density) may carry a bias between library decoys and novel true structures that fixed weights can't correct.
- Change: fit_combo = listwise-CE linear model over 7 combo_features (LLR, mass, frag, LLR+, supported share, log #bits, log #frags) on the same val lists, L-BFGS with L2 toward the grid's weights [1,1,w,0..]; the pull is chosen by 2-fold CV and the grid scorer is kept unless the held-out CE improves by >1e-3 (then Δ=0 exactly). frag.json gets "combo"; score() uses it when set. train() untouched. Smoke OK.
- Expect: +0.002–0.006 dev3_in_db if a weight moves (mass weight or log #bits most likely); Δ=0 if CV keeps the grid.
- [fp-0135] discard: Learned linear combination of LLR/mass/frag + per-candidate features, CV-guarded fit on val → dev3_in_db 0.5423 (Δ -0.0073 vs threshold 0.0098, P(better) 0.17; steps=12700 epochs=5 val_loss=0.0408)

### fp-0136: O-heteroaromatic ring cleavages as a second fragment term, weight w2 fit jointly with ε, κ, frag_w (fit-only)
- Hypothesis: fragment_masses never opens aromatic rings, but RDKit marks pyrones/furans aromatic (flavones, isoflavones, chromones, coumarins, xanthones, benzofurans), and their retro-Diels-Alder (1,3A/B ions) and CO losses are the textbook CID fragments that tell positional isomers apart (A- vs B-ring substitution), i.e. DEV3's >30-same-formula NP lists.
- Change: fragment_masses returns (old depth-1 masses, those plus both sides of every bond-pair cut in an aromatic ring holding a ring O, skipping bonds in an all-carbon aromatic ring; None if nothing new). d = extra explained fraction; (ε, κ, w, w2) = joint argmin of the same val CE, FRAG2_GRID {0, .5..300} (w2=0 = old, exact; rows where d is constant skip the w2 axis). CE now summed inside the row loop. frag_w = [w, κ/N, ε, w2]. train() untouched. Smoke OK (5 rows: w2=0).
- Expect: w2 > 0 and +0.002–0.006 dev3_in_db, mostly in flavonoid/coumarin-heavy same-formula lists; Δ≈0 if the fit keeps w2 = 0 (then extend to N-heteroaromatic rings or drop).
- [fp-0136] discard: O-heteroaromatic ring cleavages (RDA/CO loss) as 2nd frag term; w2 fit with ε,κ,w | network reused → dev3_in_db 0.5504 | 2 seeds: 0.5504, 0.5501 (Δ +0.0007 vs threshold 0.0020, P(better) 0.90; network reused (scorer-only change))

### fp-0138: DEV3-like fit lists: half the mass neighbours and the isomers drawn from structures the net never trained on (fit-only)
- Hypothesis: in the val fit lists the true structure is (nearly) the only one the net never saw, so ε, κ and frag_w are fit where "novel" alone identifies the answer. In DEV3 most decoys are unseen COCONUT structures too, so the fit should see novel decoys as well (the fit/eval mismatch blamed for fp-0093/0104).
- Change: fit list = true + 8 nearest by mass (all structures) + 8 nearest by mass among unseen structures (not in any training row) + up to 16 isomers within ±5 ppm, unseen ones first. Grid, CE and score() unchanged; history logs frag_unseen (decoys' unseen share). train() untouched. Smoke OK (smoke share 1.0 only because limit=2000 leaves almost everything unseen).
- Expect: a different (ε, κ, w), likely more frag_w; +0.002–0.006 dev3_in_db. If it loses, novelty is a real DEV3 signal and the old lists were the better proxy.
- [fp-0138] discard: Fit lists for ε/κ/frag_w use never-trained decoys (unseen neighbours, isomers first) | network reused → dev3_in_db 0.5490 (Δ +0.0000 vs threshold 0.0020, P(better) 0.00; network reused (scorer-only change))

### fp-0139: per-query MC-dropout uncertainty: each bit's LLR × 1/(1 + λ·var_MC(logit)), λ fit jointly with ε, κ, frag_w (fit-only)
- Hypothesis: κ (+0.0033) and ε (+0.0063) won by distrusting the net globally on unseen structures; the net's own epistemic uncertainty says *which* bits to distrust for *this* spectrum. Bits whose clamped logit swings across dropout masks (novel inputs, unlike the training library) should count less for every candidate, so the ranking leans on the bits the net is sure of.
- Change: mc_logit_var runs 16 dropout passes (Blocks' p=0.3, masks from a seeded CPU generator: deterministic, global RNG untouched), per-bit variance of clamped logits, mean over spectra. Grid adds MC_LAMBDA {0,.1,.3,1,3,10,30} (λ=0 = old, exact, wins ties); frag_w = [w, κ/N, ε, λ]; score() runs the MC passes only when λ>0 (~16× forward rows, cheap on CPU). train() untouched. Smoke OK (3-s net: λ at grid edge, meaningless).
- Expect: λ ≈ 0.3–3 and +0.002–0.006 dev3_in_db, mostly in the >30-same-formula / >100-candidate groups; Δ=0 exactly if the fit keeps λ=0.
- [fp-0139] discard: Per-query MC-dropout bit uncertainty: LLR×1/(1+λ·var), λ fit with ε,κ,frag_w | network reused → dev3_in_db 0.5554 | 2 seeds: 0.5554, 0.5450 (Δ +0.0007 vs threshold 0.0020, P(better) 0.59; network reused (scorer-only change))

### fp-0141: analogue support: candidate's LLR-softmax-weighted Tanimoto to the query's top-64 training structures by plain LLR, (T, w) fit after ε/κ (fit-only)
- Hypothesis: the LLR scores bits independently, so it can't reward a candidate whose bits *jointly* look like a known molecule the spectrum fits (scaffold/class consistency); the trained joint-embedding tower tried that and memorised. A non-parametric version needs no training: retrieve the 64 seen training structures with the highest plain LLR for the query and score each candidate by its softmax(LLR/T)-weighted Tanimoto to them, leaving out any reference with the candidate's own fp (so library decoys get no self-support; val true structures, like DEV3's, are never references).
- Change: fit_frag_weight computes the retrieval per val row (inside the deadline); after the unchanged (ε, κ, w) grid, (T, knn_w, w) = argmin of the same CE at that ε, κ over KNN_T {.5,2,8,32} x KNN_W {0,.25..64} (knn_w=0 = old scorer, exact). When knn_w>0 the packed reference fps ride in model.pt as mass_logdens={logdens, knn_ref} (train() untouched); score() does a sparse LLR over the refs (~ms). frag_w = [w, κ/N, ε, knn_w, T]. Smoke OK (also forced knn_w=1 once: save/load/score path works).
- Expect: knn_w > 0 and +0.002–0.008 dev3_in_db, mostly in the >30-same-formula group; Δ=0 exactly if the fit keeps knn_w=0.
- [fp-0141] discard: Analogue support: Tanimoto to the query's top-LLR training structures, (T, w) fit on val | network reused → dev3_in_db 0.5479 (Δ -0.0011 vs threshold 0.0020, P(better) 0.29; network reused (scorer-only change))

### fp-0142: learned evidence weights: LLR split into 4 bit groups (evidence for/against × rare/common prior) + mass + frag, linear weights fit by listwise CE on the val lists (fit-only)
- Hypothesis: κ (+0.0033) and ε (+0.0063) won by re-weighting the LLR's rare-bit and negative evidence on unseen structures, each through one grid knob; separate continuous weights for those groups (and the never-fit mass weight) may go further. Retries fp-0135's learned-combination direction, which retrained by accident (seed noise: -0.0073 vs threshold 0.0098), so it was never judged exactly.
- Change: after the unchanged (ε, κ, w) grid, fit_combo fits 6 weights (4 LLR groups, mass, frag) with L2 pull to the grid's [1,1,1,1,1,w]; pull by 2-fold CV, grid kept unless held-out CE beats the grid's in-sample CE by 1e-3/row. frag_w = [w, κ/N, ε, 4 group weights, mass w, rare thr] when used. train() untouched. Smoke OK.
- Expect: +0.002–0.006 dev3_in_db if weights move (negative-common or mass weight most likely); Δ=0 exactly if CV keeps the grid.
- [fp-0142] discard: Learned weights for LLR bit groups (sign×rarity), mass and frag; CV-guarded val fit | network reused → dev3_in_db 0.5508 | 2 seeds: 0.5508, 0.5513 (Δ +0.0015 vs threshold 0.0020, P(better) 0.65; network reused (scorer-only change))

### fp-0144: even-electron rule in the fragment term: γ share of it counts only even-electron ion types; γ fit jointly with ε, κ, frag_w (fit-only)
- Hypothesis: frag_explained accepts every H shift k (-1..2) for every piece, but ESI CID ions are mostly even-electron, and which k gives one depends on the piece: odd radical count (sum of cut bond orders: acyclic single cuts) needs even k (acylium A+, [AOH+H]+), even count (ring-pair cuts, C=O cuts) needs odd k. Counting only those halves the chance matches per candidate and ties each match to the specific cut, which differs between isomers.
- Change: fragment_masses returns rows (mass, radical parity); frag_explained returns [any ion (= old value exactly), even-electron ions only]. Term = (1-γ)·any + γ·even; (ε, κ, γ, w) = joint argmin of the same val CE, EVEN_GRID {0,.25,.5,.75,1} (γ=0 = old, exact, wins ties). frag_w = [w, κ/N, ε, γ]. Timing check: fragment_masses ~0.4 ms/mol, so the fit isn't deadline-bound at 300 rows. train() untouched. Smoke OK (γ=0 there gives the old w, κ, ε).
- Expect: γ ≈ 0.5–1 and +0.002–0.005 dev3_in_db, mostly in the >30-same-formula group; Δ=0 exactly if the fit keeps γ=0 (odd-electron ions like •CH3 losses from methoxy NPs matter as much).
- [fp-0144] discard: Even-electron rule: γ share of frag term counts only parity-allowed ion types; γ fit on val | network reused → dev3_in_db 0.5540 | 2 seeds: 0.5540, 0.5489 (Δ +0.0019 vs threshold 0.0020, P(better) 0.83; network reused (scorer-only change))

### fp-0146: mass-conditional prior in the LLR: logit q + β·(logit q(bit | list mass) − logit q), β fit jointly with ε, κ, frag_w (fit-only)
- Hypothesis: the net reads the precursor mass, so its p is p(bit | spectrum incl. mass); the likelihood ratio for the peaks is p / p(bit | mass), not p / global rate. With the global prior every bit typical of that mass (glycoside, terpenoid bits at 450 Da) counts as spectral evidence for any candidate carrying it, favouring mass-typical (training-library-like) decoys over DEV3's novel true structures.
- Change: fit_scorer builds a table of Morgan bit counts over training-row structures sorted by mass (chunks of 64); q(bit | M) = 512 nearest structures to the list's median candidate mass, pulled to q by 32 pseudo-counts. Grid adds MP_BETA {0,.25,.5,.75,1} (β=0 = old, exact); frag_w = [w, κ/N, ε, β]; table rides in model.pt's mass_logdens dict. train() untouched. Smoke OK (5 rows: β=1, meaningless).
- Expect: β ≈ 0.5–1 and +0.003–0.01 dev3_in_db, mostly in the >100-candidate / >30-same-formula groups; Δ=0 exactly if the fit keeps β=0.
- [fp-0146] discard: Mass-conditional bit prior in LLR: q(bit|list mass) share β fit with ε,κ,frag_w on val | network reused → dev3_in_db 0.5490 (Δ +0.0000 vs threshold 0.0020, P(better) 0.00; network reused (scorer-only change))

### fp-0147: hubness correction (CSLS-style): score − β · (mean of the candidate's top-k LLRs over a bank of 2048 unseen val spectra), (β, k, frag_w) fit after ε/κ (fit-only)
- Hypothesis: long DEV3 lists (>100 candidates 0.39) are won by "hub" candidates whose bits fit almost any spectrum of that class (generic, common-substructure structures). The per-bit prior and κ/ε are per bit, so they can't see that a candidate as a whole scores high for many queries; CSLS removes that per-candidate bias in retrieval.
- Change: after the unchanged (ε, κ, w) grid, bank = one val spectrum per structure not held by a used fit row (≤2048); its (ε, κ)-transformed LLR vectors (float16) and fps ride in model.pt's mass_logdens dict. H_c = top-k mean of F_c·V_bank, leaving out bank structures with c's own fp (so it never acts as a "has reference spectra" flag). (β, k, w) = argmin of the same val CE over HUB_BETA {0..1} × HUB_K {4,16,64} × FRAG_GRID; β=0 = old scorer exactly (verified: same CE, wins ties). frag_w = [w, κ/N, ε, β, k]. train() untouched. Smoke OK.
- Expect: β ≈ 0.2–0.5 and +0.002–0.006 dev3_in_db, mostly in the >100-candidate / >30-same-formula groups; Δ=0 exactly if the fit keeps β=0. Score cost: two (n×4096)·(4096×2048) matmuls, ~0.1–0.3 s for 500 candidates.
- [fp-0147] discard: Hubness correction: score − β·top-k mean LLR over val-spectrum bank; β,k fit on val | network reused → dev3_in_db 0.5404 (Δ -0.0086 vs threshold 0.0020, P(better) 0.11; network reused (scorer-only change))

### fp-0148: analogue search: candidate's cosine-weighted Tanimoto to the structures of the query's best-matching training spectra (fragment-peak cosine), (T, knn_w, frag_w) fit at the chosen ε, κ (fit-only)
- Hypothesis: every term so far reads the spectrum through the net (LLR) or through bond cuts (frag). Spectral analogue search (MS2Query/molecular-networking style) is independent evidence: training spectra that match the query closely come from structures sharing its scaffold or glycoside pattern, which should tell DEV3's same-formula COCONUT isomers apart. Unlike fp-0141 (refs picked by the net's LLR, -0.0011), the refs here come from the measured spectra.
- Change: fit_scorer builds a SpecBank of ≤200k training-row spectra (top 16 fragment peaks, 0.01-Da bins, sqrt-int unit norm, ion mode); per query spectrum, top-32 hits by cosine (query spread ±1 bin, cos > 0.05); support = softmax(cos/T)-weighted cos×Tanimoto to the hits, leaving out hits with the candidate's own fp. Main (ε, κ, w) grid and its rows untouched; then (T, knn_w, w) over KNN_T × KNN_W × FRAG_GRID on the rows the search reaches in ≤8 s extra, kept only if CE drops (knn_w=0 = old, exact). Bank rides in model.pt's mass_logdens dict when used (~40 MB). Smoke OK.
- Expect: knn_w > 0 and +0.003–0.008 dev3_in_db, mostly in the >30-same-formula group; Δ=0 exactly if the fit keeps knn_w=0. Watch bank_s/knn_rows in history (train mode may run a few seconds over the fit share).
- [fp-0148] keep: Analogue search: Tanimoto to structures of top-cosine training spectra; T,w fit on val → dev3_in_db 0.5618 | 2 seeds: 0.5618, 0.5642 (Δ +0.0135 vs threshold 0.0080, P(better) 1.00; steps=12500 epochs=5 val_loss=0.0408)

### fp-0150: neutral-loss cosine in the analogue search (cheap modified cosine): cos = (1−α)·fragment cosine + α·loss cosine, α fit with T, knn_w, frag_w (fit-only)
- Hypothesis: fp-0148's analogue search (+0.0135) matches fragment peaks only, so a reference that differs from the query by a substituent loses every fragment that holds it. Its neutral losses (precursor − m/z) of those fragments still match: fragments + losses together is the modified-cosine idea MS2Query/molecular networking use to find analogues, i.e. the scaffold relatives that tell DEV3's isomers apart.
- Change: top_peaks also returns loss bins of the same top-16 peaks; SpecBank keeps a second sparse matrix over them; search(sp, alphas) mixes both cosines per α before top-K. The knn grid adds KNN_ALPHA {0,.2,.35,.5} (α=0 = fp-0148 exactly, wins ties); frag_w = [w, κ/N, ε, knn_w, T, α]; loss bins ride in model.pt (knn_nl). train() untouched. Smoke OK.
- Expect: α ≈ 0.2–0.35 and +0.002–0.006 dev3_in_db, mostly in the >30-same-formula group; Δ=0 exactly if the fit keeps α=0. Watch knn_rows: 2 matvecs + 4 top-K per row in the same 8 s.
- [fp-0150] keep: Analogue search adds neutral-loss cosine: (1−α)·frag + α·loss cos; α fit with T, knn_w | network reused → dev3_in_db 0.5664 | 2 seeds: 0.5664, 0.5697 (Δ +0.0051 vs threshold 0.0020, P(better) 0.99; network reused (scorer-only change))

### fp-0152: analogue bits in the LLR: p = (1−β)·p_net + β·(leave-own-out hit-weighted bit rate of the analogue structures), β fit with α, T, knn_w, frag_w (fit-only)
- Hypothesis: fp-0148/0150's analogue term is a Tanimoto, so every shared bit counts the same; through the LLR a bit shared with the query's spectral analogues counts by its rarity (logit prior), and the analogues correct exactly the bits the net gets wrong on novel scaffolds. CSI:FingerID-style fp evidence + MS2Query-style analogue evidence, combined per bit instead of as two summed scores.
- Change: knn_bits (torch) gives per candidate the softmax(cos/T)-weighted bit rate of the hits' structures without hits of its own fp (library decoys get no self-support), pulled to the prior by KNN_DELTA 0.1; knn_mix_llr mixes it into the ε-robust p before the κ-gained LLR. Second-stage grid adds KNN_BETA {0,.1,.2,.35,.5,.7} (β=0 column = the old LLR exactly); frag_w = [w, κ/N, ε, knn_w, T, α, β]; bank saved when knn_w>0 or β>0. Score pools num/den over spectra with hits. train() untouched. Smoke OK (5 rows: β at edge, meaningless).
- Expect: β ≈ 0.2–0.5 and +0.003–0.01 dev3_in_db, mostly in the >30-same-formula group; Δ=0 exactly if the fit keeps β=0. Watch knn_rows (extra torch work per row in the same 8 s).
- [fp-0152] discard: Analogue bits in LLR: p=(1−β)p_net+β·hit bit rate (leave-own-out); β fit with α,T,w | network reused → dev3_in_db 0.5664 (Δ +0.0000 vs threshold 0.0020, P(better) 0.00; network reused (scorer-only change))

### fp-0153: analogue search over every cache spectrum: no 200k-row cap; fit on the training rows, saved bank adds the val rows (fit-only)
- Hypothesis: the analogue term (fp-0148/0150, +0.019 together) searched a random third of the ~660k training spectra, so for many DEV3 queries the closest scaffold relative (or its matching collision energy) wasn't in the bank. Val rows are structure-disjoint, so adding them at scoring time brings reference structures the fit never could use.
- Change: build_bank over all loaded rows; the (T, knn_w, α, w) fit searches its training-row subset (val true structures still never hits), model.pt stores the full bank (int32 bins kept as int32 at load). SpecBank._cos is now a sparse 1×bins @ bins×n product and top-K runs over the touched rows only, so search cost no longer grows with the bank. Main grid and train() untouched. Smoke OK (knn_w>0, full-bank save/load path exercised).
- Expect: +0.003–0.01 dev3_in_db from closer analogues; Δ≈0 if 200k spectra already covered the useful neighbours. Watch bank_s, knn_rows and model.pt size (~110 MB bank).
- [fp-0153] keep: Analogue search over all cache spectra (no 200k cap; val rows in saved bank), sparse search | network reused → dev3_in_db 0.5775 | 2 seeds: 0.5775, 0.5790 (Δ +0.0102 vs threshold 0.0020, P(better) 1.00; network reused (scorer-only change))

### fp-0155: candidate-side best-analogue support over a wide hit pool (top 256 spectra): smooth max of cos × Tanimoto per candidate, (T2, knn2_w) fit with knn_w, frag_w at the chosen α, T (fit-only)
- Hypothesis: the analogue term (+0.029 over fp-0148..0153) weights hits by cosine alone, so every candidate is compared with the same few best-matching spectra (top 32). A same-formula DEV3 isomer whose own close relative has a moderately matching spectrum (rank 50–200 by cosine) gets nothing. Letting each candidate pick its best analogue (softmax over hits of cos·Tanimoto) among a wider pool asks "does a reference resembling *this* candidate also look like the query", the structure→spectrum direction.
- Change: SpecBank.search takes k and returns hits best first (the first 32 = the old hits, so the old term is unchanged); knn_best_support over KNN_M=256 hits, own fp left out. Third fit stage after the unchanged α/T/knn_w one: KNN_T2 {.01,.03,.1} × KNN2_W {0,.5..128} × KNN_W × FRAG_GRID, kept only if CE drops (knn2_w=0 = old, exact). frag_w = [w, κ/N, ε, knn_w, T, α, knn2_w, T2]. Hit structures gathered once per row. train() untouched. Smoke OK.
- Expect: knn2_w > 0 and +0.003–0.008 dev3_in_db, mostly in the >30-same-formula / >100-candidate groups; Δ=0 exactly if the fit keeps knn2_w=0. Watch knn_rows (wider search in the same 8 s).
- [fp-0155] keep: Per-candidate best-analogue term: smooth max of cos×Tanimoto over top-256 hits, fit on val | network reused → dev3_in_db 0.5918 | 2 seeds: 0.5918, 0.5946 (Δ +0.0149 vs threshold 0.0020, P(better) 1.00; network reused (scorer-only change))

### fp-0157: best-analogue pool of distinct structures: the KNN_M=256 best structures (each at its best-matching spectrum) instead of the 256 best spectra; pool choice fit with T2, knn2_w (fit-only)
- Hypothesis: the two biggest recent gains came from reference coverage (full bank +0.010, wider candidate-side pool +0.015). Library structures have many spectra (CEs, adducts), so the top 256 spectra hold far fewer distinct structures; deduplicating by structure widens the structural pool at the same cost, giving more DEV3 isomers a close relative.
- Change: SpecBank.search(k_struct) also returns the top distinct structures (from the 8·k best rows); third fit stage adds a KNN_POOL axis {spectra (= old, wins ties), structures}; frag_w gains kp at [8]. Tanimoto now computed once per row / per molecule over the union of hit structures (fit and score; same values, less work for multi-spectrum molecules). train() untouched. Smoke OK.
- Expect: pool = structures and +0.003–0.01 dev3_in_db, mostly in the >30-same-formula / >100-candidate groups; ≈ old (pool = spectra) otherwise, possibly a bit faster.
- [fp-0157] discard: Best-analogue pool of 256 distinct structures (vs spectra), pool fit on val | network reused | network reused → dev3_in_db 0.5918 (Δ -0.0000 vs threshold 0.0020, P(better) 0.00; network reused (scorer-only change))

### fp-0158: consensus-spectrum analogue search: best-analogue term over per-structure merged reference spectra, queried with the molecule's merged spectra; (T3, knn3_w) fit with knn2_w, frag_w (fit-only)
- Hypothesis: every analogue hit so far is one reference spectrum vs one query spectrum, so a reference compound counts only if one of its spectra happens to share the query's collision energy/instrument; DEV3's >3-spectra molecules are the weakest group (0.55). Summing each structure's spectra (all CEs, adducts) into one consensus spectrum, and the molecule's spectra into one query, compares compounds instead of single acquisitions, the MS2Query/GNPS "merged library" idea.
- Change: merged_bank (per structure × ion mode: sum of unit top-16 vectors, top KNN_MPEAKS=32 fragment and loss bins, unit norm; SpecBank gets separate loss values) and merged_queries (same for the query's spectra per ion mode). SpecBank.search_vec factored out of search (same results). Fourth fit stage after the unchanged three: KNN_T3 × KNN3_W × KNN2_W × FRAG_GRID at the chosen ε, κ, knn_w, T, α, T2, kept only if CE drops (knn3_w=0 = old, exact); fit query = the row's own spectrum vs consensus spectra of training structures. frag_w gains [knn3_w, T3]; FPScorer rebuilds the full consensus bank from the saved bank (nothing new saved). train() untouched. Smoke OK.
- Expect: knn3_w > 0 and +0.003–0.01 dev3_in_db, mostly in the >3-spectra and >30-same-formula groups; Δ=0 exactly if the fit keeps knn3_w=0. Scoring adds one small search per molecule (~+5–10% eval time).
- [fp-0158] keep: Best-analogue term over per-structure consensus spectra vs merged query; T3,w fit on val | network reused → dev3_in_db 0.6101 | 2 seeds: 0.6101, 0.6000 (Δ +0.0119 vs threshold 0.0020, P(better) 1.00; network reused (scorer-only change))
