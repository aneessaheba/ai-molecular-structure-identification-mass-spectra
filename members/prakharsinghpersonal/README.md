# Prakhar: contrastive spectrum–molecule retrieval

GitHub: **prakharsinghpersonal** · Kaggle team: **GROUP_PROGRAMMING_01_b** · experiments **E301–E303**.
The member folder matches the merged username rename in [team PR #7](https://github.com/aneessaheba/ai-molecular-structure-identification-mass-spectra/pull/7). [Contribution PR #16](https://github.com/aneessaheba/ai-molecular-structure-identification-mass-spectra/pull/16) contains the implementation and handoff.

## Run on Colab

1. Upload **[01_colab_contrastive.ipynb](01_colab_contrastive.ipynb)** to Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU** and run the cells in order.
3. Leave `USE_DRIVE=True` for persistent checkpoints. Accept the competition rules on Kaggle,
   then supply a Kaggle API token through Colab Secrets / hidden input, or upload legacy `kaggle.json`.
   Already-downloaded data also works through `DATA_SOURCE="existing"`.
4. Defaults train on all eligible spectra (maximum three per structure), for up to 20 epochs per model.
   Set `SAMPLE=200_000` and use a distinct `RUN_NAME` for a shorter preliminary experiment.
5. Get the hand-off ZIP, private Kaggle dataset ZIP, and offline submission notebook from the output folder on Drive.

The notebook embeds the implementation and the exact shared source snapshot. It needs no unpublished Git branch,
repository authentication, or additional local files. It runs CPU correctness checks before loading real data.
Resume by reopening the same notebook with the same settings and Drive folder. Cache identity includes a data SHA-256;
checkpoint signatures include settings and implementation hashes. Changing settings requires a new run name.

## Kaggle GPU training option

Use **[03_kaggle_training.ipynb](03_kaggle_training.ipynb)** to train directly on Kaggle's GPU quota.
Import the notebook, keep it private, attach the competition data, choose a GPU, and enable internet for
dependency preparation. The default `STAGE="final"` trains both models on all eligible data; `"smoke"`
is a preliminary 20,000-spectrum/two-epoch check. No Colab or Google Drive account is needed.
Saved checkpoints/results live under `/kaggle/working/casmi_prakhar_outputs/`; final downloads are in
`/kaggle/working/exports/`. Use Save Version → Save & Run All to retain outputs after a session ends.
For a later resume, attach those prior outputs and set `RESUME_INPUT_DIR` to the matching `run/` directory.
Training does not submit predictions. The separate inference notebook still requires internet OFF.

See [KAGGLE_RUN_GUIDE.md](KAGGLE_RUN_GUIDE.md) for import, monitoring and quota details.

## Implemented models

**E301 — dual MLP + symmetric InfoNCE.** Concatenate 1,000 spectrum bins and 12 metadata values.
The spectrum encoder is 1012→1024→256 with ReLU and dropout 0.2. The molecule encoder is
2048 Morgan bits→1024→256 with ReLU. Both outputs are L2-normalized. Temperature is learnable,
initialized at 0.07 and bounded between 0.01 and 1. AdamW uses learning rate 0.001, weight decay 0.01,
batch size 512, up to 20 epochs, and patience 4 on fixed structure-held-out validation loss.
Each epoch samples one spectrum per unique structure, preventing repeated molecules from becoming false negatives.

**E302 — same-formula hard negatives.** Same architecture, seed, and optimization setup, trained from scratch.
Add up to three distinct same-formula training structures per anchor as extra molecule columns. Exclude
all batch positives, all early-stopping identities, and all external-validation identities. Deduplicate the extra
columns. The spectrum→molecule loss sees all columns; the reverse loss uses paired molecule columns only.
The hard-negative pool uses the eligible training structure table, rather than the complete reference table,
so held-out identities cannot enter through the negative pool. Formula groups with no other training structure
contribute no extra negative. Actual negative counts are logged for each epoch.

**E303 — library blend.** Average query-spectrum embeddings and re-normalize, then score candidate fingerprints
by embedding cosine. Blend as `alpha * clip_cosine + (1-alpha) * library_cosine`.
Choose the encoder and alpha on a deterministic half of the external validation molecules; check the frozen
choice on the other half. Full shared-validation E303 is explicitly exploratory because it includes tuning data.
Both standalone models are also evaluated on the full shared set to match the team protocol.

All model scoring implements the team's `Scorer` API. No shared `src/` files are modified.
The member-local reference builder spools peak arrays to disk and reproduces the shared reference format;
its parity test compares both parquet tables and both peak arrays against the original builder.

## Measured results — full Kaggle run, November 28, 2026

Both models completed real-data training on **Tesla T4** in the private
[Kaggle notebook](https://www.kaggle.com/code/prakharsinghsjsu/casmi-prakhar-contrastive-training-e301-e302).
The completed outputs were preserved as **Version 2**, downloaded and checked. The GPU session was stopped.

The measured run and portable training notebooks freeze shared source revision
`4ecc5ffb5f5ad0ed9c93cd7375ffed9dde933938` (top-64 peaks, original reference cap).
Current main uses tuned top-32/all-reference defaults. Its approximately 0.929 baseline is a different
configuration from this run's 0.891360 rerun. The existing saved inference versions use their packaged
source and weights; rebasing this contribution does not alter them. The notebook generator keeps the
historical shared snapshot while leaving current team `src/` unchanged.

Training data: **736,369 spectra / 267,030 structures**, at most three spectra per structure;
253,679 training and 13,351 early-stopping structures. All 250 shared-validation identities were excluded
across every training library. Seed 42; AdamW lr 0.001, batch 512, patience 4.

| Experiment | Model | Shared MRR@25 | Top-1 | Top-10 | Kaggle public |
|---|---|---|---|---|---|
| E300 (baseline rerun) | Library cosine | **0.891360** | 0.836 | 0.976 | Not submitted in this run |
| E301 | Dual MLP / symmetric InfoNCE | **0.648278** | 0.476 | 0.960 | **0.130 public**, Nov 29 |
| E302 | Same-formula hard negatives | **0.610927** | 0.432 | 0.936 | **0.125 public**, Nov 29 |
| E303 | Frozen blend, alpha=0 | **0.891360** | 0.836 | 0.976 | Duplicates library baseline |

E301 ran 12 epochs (106.3 s), selecting **epoch 8**, internal validation loss **1.687898**.
E302 ran 11 epochs (182.9 s), selecting **epoch 7**, internal validation loss **1.599418**.
The reference contains 48,294,265 peaks and took 477 seconds to build.
The data file SHA-256 is `9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98`.

The blend's separate confirmation result is **0.856987 on 125 molecules**, equal to the baseline.
Full-set E303 includes tuning examples and is exploratory. Its tuning procedure selected alpha=0,
so there is no measured blend gain. These scores are shared-validation results produced on Kaggle,
not official leaderboard scores. The historical 0.877/0.8789 baseline was not substituted for this rerun.

[Measured hand-off and configuration](results/2026-11-28_kaggle/README.md) ·
[Metrics](results/2026-11-28_kaggle/metrics.json) ·
[Executed notebook](results/2026-11-28_kaggle/kaggle_training_executed.ipynb) ·
[Verification and checkpoint hashes](results/2026-11-28_kaggle/run_verification.json).

![Measured training curves and shared validation](results/2026-11-28_kaggle/figure.png)

## What did not work

Both standalone encoders underperformed the direct-reference library baseline. The hard-negative variant
reduced the internal held-out InfoNCE loss but **decreased shared MRR by 0.037351 versus E301**.
Thus random-batch contrastive validation was not an adequate predictor of improvement on the mass-matched
ranking task in this run. Hard negatives did not deliver the hypothesized ranking improvement.

Possible causes include the loss/ranking mismatch, coarse one-Dalton bins and limited spectrum evidence
relative to direct reference matching. These are hypotheses, not established causal explanations.
An internal mass-matched ranking metric and controlled negative-pool ablation would test them.
The models do not expand the candidate library, so structures absent from that library remain unreachable.
E303's alpha=0 is a measured ineffective blend, not a third improved architecture.

## Export and Kaggle

- `casmi-prakhar-kaggle-dataset.zip`: E301/E302 best weights, frozen blend selection, inference source.
  This ZIP is already available in the saved training notebook's Version 2 outputs. Attach that notebook
  output directly; an extracted private weights dataset is an alternative.
- **[02_kaggle_submission.ipynb](02_kaggle_submission.ipynb)**: attach the competition and saved training output;
  keep internet **OFF**. Set `MODEL_CHOICE` to E301, E302, or E303. CPU inference is supported.
- Separate upload sources: [E301](E301_Offline_Inference.ipynb) and [E302](E302_Offline_Inference.ipynb).
- `casmi-prakhar-handoff.zip`: measured README, figure, per-molecule results, tuning/confirmation split,
  checkpoint metadata, training histories, source, and proposed experiment-log rows.

Team membership was verified as **GROUP_PROGRAMMING_01_b**, and the user confirmed two allocated slots.
Record actual Kaggle scores and screenshots in the shared submission log/evidence folder.
No team messages were sent. Both hidden-test submissions succeeded, and their official public scores and screenshots are recorded below.
The internal Nov 25 hand-off date in the task has passed; confirm the team can still incorporate the results.

## Local commands

Use Python 3.10–3.12 and install the repository requirements, plus `pytest` for checks.
Run commands from the repository root:

```bash
python -m pytest members/prakharsinghpersonal/test_contrastive.py -q
python -m members.prakharsinghpersonal.train_contrastive --sample 200000 --epochs 20
python -m members.prakharsinghpersonal.evaluate_contrastive --run-dir members/prakharsinghpersonal/weights/run
```

The evaluation command needs the reference library in `data/processed/` and training data at `data/raw/train.parquet`.
Use `--sample 0` for all eligible training spectra and a new `--cache-dir` / `--out` when changing training settings.
Weights, caches, raw data and exports remain under ignored locations. Commit only member code/notebooks and
measured experiment rows. Regenerate notebooks after source edits with `python -m members.prakharsinghpersonal.build_notebooks`.

See [REPO_ANALYSIS.md](REPO_ANALYSIS.md) for the repository audit and remaining user actions.

## Offline inference verification — November 29, 2026

Both private CPU/Internet-OFF Save & Run All tests succeeded and generated 400 validated rows each.
See [completed versions and evidence](results/2026-11-29_offline/README.md).
Both versions were submitted for Team B after the user confirmed two allocated slots.
Both hidden-test submissions succeeded: E301 **0.130 public**, E302 **0.125 public**.
See [official result details](results/2026-11-29_submission/README.md). The contribution is in [PR #16](https://github.com/aneessaheba/ai-molecular-structure-identification-mass-spectra/pull/16).

## Official Kaggle submission results

Both models were submitted using the two confirmed Team B slots and succeeded on the hidden-test reruns.
E301 scored **0.130**, and E302 scored **0.125**, against the team's library baseline **0.135**.
Thus neither improved the public baseline; E302 also remained below E301. These are reportable failed
approaches, with implementation, measured histories and full evidence. Team best stays Cyril E106 at **0.291**.
No private score was shown. E303 was evaluated locally and not submitted because alpha=0 duplicates the library.

[Per-model versions, official scores and provenance](results/2026-11-29_submission/README.md).

![Official E301 and E302 public scores](../../results/leaderboard_evidence/prakharsinghpersonal_E301_E302.jpg)
