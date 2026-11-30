# Repository audit and Prakhar completion status

Reviewed 2026-11-28 (America/Los_Angeles), shared-source revision
`4ecc5ffb5f5ad0ed9c93cd7375ffed9dde933938`. Working branch: `prakhar/contrastive-retrieval`.

## Assignment and initial state

`members/README.md` assigns Prakhar to Kaggle team `_b` and experiment IDs E300–E399.
The original `members/prakhar/TASK.md` specifies a CLIP-style dual encoder, a same-formula hard-negative variant,
and an optional blend. At inspection, this member folder contained only TASK.md and an empty README template.
The shared experiment log contained E001/E002 and no Prakhar runs. No raw competition data, weights,
Prakhar leaderboard evidence, or Prakhar results were present in this checkout.
The connected GitHub profile identifies Prakhar as `prakharsinghpersonal`. The implementation uses `members/prakharsinghpersonal/`, matching the username-rename PR #7, which has now merged.

The repository separates training from scoring: shared code retrieves candidates within 15 ppm neutral mass,
the member scorer returns one score per candidate, and shared code ranks/writes submissions. The candidate
library supplies structures with reference spectra; this assignment is retrieval/reranking, not de novo generation.

## Findings addressed in member code

1. **Missing model and training pipeline.** Implemented both assigned variants with the requested architecture,
   symmetric loss, learnable bounded temperature, structure sampling, held-out early stopping and best checkpoints.
2. **False negatives from repeated structures.** Each epoch draws one spectrum per structure; batch identities
   are asserted unique. Extra negative columns exclude every positive identity in the current batch and are deduplicated.
3. **Leakage through negatives.** Shared `load_training(exclude_val=True)` removes every external validation
   identity across libraries. The early-stopping split is by identity. Formula-negative pools contain only training IDs,
   rather than blindly using every row of `data/processed/structures.parquet`.
4. **Colab memory and runtime recovery.** Float16 spectrum/uint8 fingerprint arrays are memory-mapped, with
   one fingerprint per structure. A member-local reference builder spools peaks to disk. Epoch checkpoints retain
   optimizer/scaler/random states and validate data, settings and implementation before resuming.
5. **Missing code on Colab or stale team source on Kaggle.** The training notebook embeds its source snapshot.
   The private export includes the exact inference source with both checkpoints. The offline notebook imports that
   source instead of assuming the team dataset already contains Prakhar's new model.
6. **Optimistic blend selection.** Model/alpha choice uses a deterministic tuning half; the remaining half reports
   frozen-choice confirmation. The full shared-validation blend is explicitly labeled exploratory.
7. **Incomplete evidence and hand-off.** A successful real run generates metrics, per-molecule ranks, training
   curves/results chart, actual configuration/timing/hardware, failed-model discussion when supported, and log rows.
   Kaggle score fields remain pending until actual submissions exist.

## Shared-source observations (left unchanged)

- The member guide quotes baseline 0.877, the main experiment log quotes E002=0.8789, and the validation module
  docstring expects approximately 0.879. These are historical references; rerun and report the observed baseline.
- The shared validator measures retrieval with stored InChIKey14 values. Kaggle uses tautomer-canonicalized
  keys; local scores are the team's common proxy and may differ from the official leaderboard.
- Shared `load_validation` caches by `(ref_dir, ppm)` and does not include `train_path` in that key. This workflow
  uses a single fixed training path and reference directory per run. If comparing different raw datasets in one
  Python session, restart the runtime or clear the shared cache first.
- The shared full reference builder retains individual peak arrays before concatenation. The member-local
  streaming equivalent reduces this peak-memory cost without changing shared cleaning/reference semantics.
- No external structure expansion is implemented. A correct answer absent from the candidate library remains
  unreachable for both standalone encoders and the blend.

## Initial preparation status (superseded by the completed run below)

Ready locally: model implementations, feature pipeline, both trainers, checkpoint recovery, scoring,
evaluation/blend protocol, figure/report generation, CPU tests, portable Colab notebook and offline Kaggle notebook.
The tests use synthetic data and do not establish competition accuracy or GPU speed.

Pending real execution: download/authorize competition data, train on a Colab GPU, run shared validation,
inspect measured outcomes, upload the exported private weights dataset, submit each model on Kaggle, and capture
leaderboard scores/screenshots. Then merge the generated hand-off and measured log rows into a reviewed PR.
The preparation does not claim any of those actions occurred. No remote files were changed and no messages sent.

The task file's Nov 25 internal hand-off has passed. The repository's root README allows final results collection
through Nov 28 and mentions approximately Nov 29 for report inclusion. The report deadline listed in the repository
is Dec 1, 2026 at 3 PM. These are repository instructions, not independently verified current course deadlines.

## Follow-up: Team B screenshots and open PRs

The seven supplied chat screenshots show Cyril creating Team B, inviting exact Kaggle usernames, allocating
five shared daily submission slots, and asking for final submissions soon. They also show Vrishin's E601/E602
work being blocked by internet-dependent notebook setup. Those are Vrishin's experiments, not Prakhar's scores.
A precomputed CSV cannot substitute for a rerunnable offline notebook in this competition's code submission flow.
The screenshot's “Sunday/Monday” and “before 4 PM” messages have no visible absolute dates, so this audit does
not assume those times are a current reservation for Prakhar.

The GitHub PR list was also inspected. Relevant open PRs, not yet part of the cloned main branch:

- [#7: Prakhar username folder](https://github.com/aneessaheba/ai-molecular-structure-identification-mass-spectra/pull/7).
  This implementation follows that planned member-folder name, without changing the shared guides.
- [#6: shared Kaggle source path](https://github.com/aneessaheba/ai-molecular-structure-identification-mass-spectra/pull/6).
  The old template assumes `casmi_src/`, whereas the existing team dataset exposes `src/` directly.
  Prakhar's private export deliberately creates its own documented `casmi_src/` layout and discovers that exact source.
- [#8: library tuning](https://github.com/aneessaheba/ai-molecular-structure-identification-mass-spectra/pull/8).
  Proposed all-reference/top-32 changes are not silently mixed into this baseline snapshot.
- [#14: Cyril's E101–E103](https://github.com/aneessaheba/ai-molecular-structure-identification-mass-spectra/pull/14).
  Cyril reports E103 local MRR 0.8955 but public score 0.137, reinforcing that local scores do not predict public
  performance directly. These are teammate-reported results, not independently reproduced here.
- [#12: Vrishin analog/COCONUT](https://github.com/aneessaheba/ai-molecular-structure-identification-mass-spectra/pull/12).
  The screenshot numbers belong to that work; Prakhar's model does not require COCONUT downloads.

The Colab export now includes predownloaded RDKit and dependency wheels for Linux x86_64 Python 3.11, 3.12,
and 3.13. Kaggle checks/imports matching packages and installs from attached wheels with `--no-index` if needed.
The generated dataset includes both best weights, the source, runtime metadata and frozen blend configuration.
A fresh-process test executes the actual Kaggle notebook from that exported source with socket connections blocked.
At that initial preparation stage, all observed test metrics were synthetic. No slot has been consumed by this work; the completed real-data run is recorded below.

## Completed real-data Kaggle run

The connected account `prakharsinghsjsu` executed the full training/evaluation pipeline on Tesla T4.
All nine correctness tests also passed inside Kaggle. E301 selected epoch 8 of 12; E302 selected epoch 7 of 11.
Shared MRR@25: E301 0.6482778222, E302 0.6109269171, rerun library 0.8913602176.
The frozen blend selected alpha=0 and matched the library. Independent confirmation for that frozen
selection was 0.8569871018 on 125 molecules, also equal to its baseline.

The source notebook was renamed, final outputs saved privately as Version 2, and the executed notebook,
report archive and weights/source/offline-wheel archive downloaded. Archive CRCs and checkpoint source
hashes passed. The idle GPU session was stopped. See results/2026-11-28_kaggle/ for measured evidence.

The main modeling lesson is that improved internal contrastive loss did not improve mass-matched ranking.
This run supplies the required failed-approach evidence. It does not establish any public leaderboard score.
Candidate expansion remains absent. The following November 29 update supersedes the earlier preparation-stage pending status.

## November 29 submission and repository update

The contribution was rebased onto the merged team work and pushed to `prakhar/contrastive-retrieval`
([PR #16](https://github.com/aneessaheba/ai-molecular-structure-identification-mass-spectra/pull/16)).
Current shared defaults use top-32/all-reference scoring. Portable notebooks retain revision
4ecc5ffb5f5ad0ed9c93cd7375ffed9dde933938 to reproduce the measured run without changing shared `src/`.
Both private CPU/Internet-OFF tests passed with 400 validated rows. Team B membership was verified,
and the user confirmed two allocated slots. Both competition submissions succeeded: E301 **0.130 public**, E302 **0.125 public**. Official scores and
screenshots are under results/2026-11-29_submission/ and the shared leaderboard evidence folder.
Both are below the 0.135 public baseline; leader review/merge remains pending. These updates supersede
the preparation-stage pending notes above.
