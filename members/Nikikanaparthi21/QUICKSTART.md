# Nikhil · E201 / E202 execution checklist

This folder implements the tasks from `TASK.md`, but **no real-data training or Kaggle submission is claimed until the cells actually run**.

## 1. Get inputs

- Accept the GitHub invitation and join **GROUP_PROGRAMMING_01_a** on Kaggle (leader Anees).
- Install the repository `requirements.txt` in a Python 3.10–3.12 environment with PyTorch/GPU.
- Download the **Enveda CASMI 2026** Kaggle competition ZIP to `data/raw` and extract `train.parquet` and `test.parquet`.
- From the repository root, run `python -m src.data.build_reference`. Check the baseline with `python -m src.evaluation.validate`. The tuned local validation baseline is approximately 0.929 (subject to shared code changes).

## 2. Train and validate

A shorter real-data run to obtain first reproducible outputs:

```bash
python -m members.Nikikanaparthi21.train_transformer --variant 1 --sample 75000 --epochs 5 --batch-size 128
python -m members.Nikikanaparthi21.train_transformer --variant 2 --sample 75000 --epochs 5 --batch-size 128
```

For the assignment's full intended setup, **remove `--sample`**, set `--epochs 15 --batch-size 256` and use a GPU with enough memory. The script excludes validation molecules from training and additionally uses a structure-disjoint 5% early-stop split. It creates `outputs/E201_model.pt`, `E202_model.pt`, two result JSONs and two training-loss PNGs. Check `local_validation` in each JSON before reporting metrics. Do not use the early-stopping loss as MRR.

Run a quick smoke test (from repo root) with:

```bash
python -m pytest -q members/Nikikanaparthi21/test_transformer.py
```

**Never commit `.pt` weights or the 3 GB dataset.** For the PR, copy the verified JSON result values and PNG curves to your folder; the experiment log and handoff must use real numbers only.

## 3. Kaggle submissions

1. Create private Kaggle dataset `casmi-nikhil-weights` containing the two `.pt` files and `model_transformer.py` (keep filename stable).
2. Import `02_kaggle_submission.ipynb` into Kaggle as a notebook. Attach the competition data, the team's `casmi-team-src` dataset (must contain the current `src` directory), and `casmi-nikhil-weights`.
3. Run and submit E201, then E202 as separate versions, with **internet OFF**. Coordinate the shared 5/day quota with Anees before each submission; change `EXPERIMENT` in the Kaggle notebook.
4. Add real scores, notebook version/reference IDs and screenshots to `submissions/submission_log.md` and `results/leaderboard_evidence/`. Add experiment rows to `experiments/experiment_log.md`.
5. Complete this folder's `README.md` with the real training settings, measured scores and one curve; open a PR into `main`.

### Interpretation

E201 uses precise Fourier m/z and peak intensities; E202 adds neutral-loss Fourier features and adduct/collision-energy tokens. The candidate set is still mass-matched to the *training library*, so neither model can recover molecules absent from that candidate set. A lower standalone public score is still a valid negative finding to document; never substitute a local score for a public leaderboard score.
