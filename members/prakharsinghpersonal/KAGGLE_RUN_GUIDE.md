# Train and monitor on Kaggle

The connected browser showed the signed-in account `prakharsinghsjsu` with **30 GPU hours available** on
November 28, 2026. The separate daily/monthly dollar quota was explicitly labeled for Kaggle Benchmarks;
the training notebook uses GPU quota instead. Check the live account quota before launching later runs.

## Import the training notebook

1. On Kaggle, create a notebook and import **03_kaggle_training.ipynb**. Keep it **private**.
2. Add the **enveda-CASMI26-molecule-id-mass-spectra** competition as an input. Its `train.parquet` and
   `test.parquet` are read directly from `/kaggle/input`; no API token or separate download is required.
3. Choose an available GPU in the notebook's accelerator settings. The trainer uses GPU 0; a two-GPU
   runtime does not automatically distribute this model across both cards.
4. Keep **Internet ON for this training notebook** so initial package installation and offline-wheel
   preparation can finish. Final competition inference runs separately with **Internet OFF**.
5. Default settings use `STAGE="final"`: all eligible spectra, at most three spectra per structure,
   up to 20 epochs per model, batch 512, seed 42. Set `STAGE="smoke"` for a preliminary 20,000-spectrum,
   two-epoch check. Do not report smoke results as final.
6. Use **Save Version → Save & Run All** to execute and save outputs. A training run does not consume
   a team competition submission slot. GPU runtime is consumed while the session is active.

## Check progress

The log prints GPU/VRAM, source restoration, data/split counts, each epoch's train/validation loss,
temperature, hard-negative count and elapsed time. It then prints measured ranking metrics and export paths.
The connected Chrome tab can be used to inspect the notebook, revise source and check the saved run here
in the active chat. An ongoing run uses the source/configuration it started with; later edits apply to a later
run. This is not a persistent background monitoring service after the chat stops.

## Retrieve outputs and resume

Saved notebook outputs include:

- `casmi_prakhar_outputs/<run_name>/run/E301/` and `E302/`: best/last checkpoints and training history.
- `casmi_prakhar_outputs/<run_name>/run/results/`: measured metrics, figures, report, per-molecule ranks,
  tuning/confirmation split and proposed experiment log rows.
- `exports/`: private dataset ZIP, hand-off ZIP and separate E301/E302/E303 inference notebooks.

Large feature/reference caches live under `/kaggle/temp` and need not be saved. To resume after a reset,
attach your prior saved notebook outputs and set `RESUME_INPUT_DIR` to that saved `run/` folder. Data and
configuration hashes must match; use a new run name when changing the experiment settings.

Final inference: import the intended model's inference notebook, attach the competition and the
saved training notebook's Version 2 output, and Save & Run All with **Accelerator None (CPU)** and
**Internet OFF**. The inference notebook restores the weights/source/wheels ZIP from that output.
A separate private dataset containing the extracted ZIP is an alternative. Coordinate the actual
leaderboard submission slot with Cyril; saving and testing a notebook does not submit predictions.

Official references: [Kaggle notebooks](https://www.kaggle.com/docs/notebooks),
[GPU usage](https://www.kaggle.com/page/GPU-tips-and-tricks),
[Kaggle CLI notebook operations](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md).

## Completed run and safe reuse

The full run has now completed in the linked private Kaggle notebook. Saved Version 2 is named
**Final metrics weights and handoff**. The GPU session was stopped after the report, executed notebook
and both checkpoints were downloaded and verified. Training need not be repeated to use these weights.

Measured shared MRR@25: E301 **0.648278**, E302 **0.610927**, rerun library **0.891360**. The blend
selected alpha=0, so E303 duplicates the library. Official public scores are **E301 0.130** and **E302 0.125** (Nov 29); both submissions succeeded.
See results/2026-11-28_kaggle/ for metrics and the executed notebook.

For an already-finished interactive run, the verified way to preserve its output files without retraining is:
**Save Version → Quick Save → Advanced Settings → Save Output → Save output for this version when creating a Quick Save**.
This saves files from `/kaggle/working`; download the executed draft notebook separately to retain its rendered
cell outputs, because the Quick Save source viewer can show cleared cell outputs. Both were done for this run.

Official versions and screenshots: [submission evidence](results/2026-11-29_submission/README.md).
