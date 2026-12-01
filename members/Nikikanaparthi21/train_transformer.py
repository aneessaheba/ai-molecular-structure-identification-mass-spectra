"""Train E201/E202 on the team's curated spectra (requires real Kaggle data).

From repository root:
  python -m members.Nikikanaparthi21.train_transformer --variant 1 --sample 75000 --epochs 5
  python -m members.Nikikanaparthi21.train_transformer --variant 2 --sample 75000 --epochs 5

For the full planned run, omit --sample and use --epochs 15 --batch-size 256.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.features.featurize import morgan_fp
from members.Nikikanaparthi21.model_transformer import PeakSetTransformer, TransformerFingerprintScorer, spectrum_arrays


class SpectrumDataset(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)
        # Avoid materializing a 700k×2048 float matrix: keep 256 packed bytes/unique SMILES.
        uniques = list(dict.fromkeys(self.df.smiles.tolist()))
        self.smiles_to_index = {s: i for i, s in enumerate(uniques)}
        self.indices = np.array([self.smiles_to_index[s] for s in self.df.smiles], np.int32)
        self.packed_fingerprints = np.stack(
            [np.packbits(morgan_fp(s), bitorder="little") for s in uniques]
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        spec = {k: row[k] for k in ("mz", "intensity", "precursor_mz", "adduct", "collision_energy")}
        x, mask, adduct, ce = spectrum_arrays(spec)
        target = np.unpackbits(self.packed_fingerprints[self.indices[i]], bitorder="little").astype(np.float32)
        return (torch.from_numpy(x), torch.from_numpy(mask), torch.tensor(adduct, dtype=torch.long),
                torch.tensor(ce, dtype=torch.float32), torch.from_numpy(target))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, optimizer, scheduler, device, train):
    model.train(train)
    criterion = nn.BCEWithLogitsLoss()
    sum_loss, seen = 0.0, 0
    for x, mask, adduct, ce, target in loader:
        x, mask = x.to(device), mask.to(device)
        adduct, ce, target = adduct.to(device), ce.to(device), target.to(device)
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            logits = model(x, mask, adduct, ce)
            loss = criterion(logits, target)
            if train:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
        sum_loss += loss.item() * len(x)
        seen += len(x)
    return float(sum_loss / max(1, seen))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", type=int, choices=(1, 2), required=True)
    parser.add_argument("--train-path", default="data/raw/train.parquet")
    parser.add_argument("--ref-dir", default="data/processed")
    parser.add_argument("--sample", type=int, default=None, help="Use e.g. 75000 for a quick run")
    parser.add_argument("--max-per-structure", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--limit", type=int, default=250)
    parser.add_argument("--out", default="members/Nikikanaparthi21/outputs")
    args = parser.parse_args(argv)
    from src.data.dataset import load_training, split_by_structure
    from src.evaluation.validate import evaluate

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Training on", device, flush=True)
    df = load_training(train_path=args.train_path, max_per_structure=args.max_per_structure,
                       sample=args.sample, seed=args.seed)
    train_df, val_df = split_by_structure(df, val_frac=0.05, seed=args.seed)
    if not len(train_df) or not len(val_df):
        raise RuntimeError("Training/validation split was empty; increase --sample")
    assert not (set(train_df.inchikey14) & set(val_df.inchikey14)), "Structure leakage"
    print(f"Spectra: training={len(train_df):,} early_stopping={len(val_df):,}", flush=True)
    train_ds, val_ds = SpectrumDataset(train_df), SpectrumDataset(val_df)
    kwargs = dict(batch_size=args.batch_size, num_workers=0, pin_memory=(device.type == "cuda"))
    train_loader = DataLoader(train_ds, shuffle=True, **kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **kwargs)
    model = PeakSetTransformer(variant=args.variant).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    total_steps = max(1, len(train_loader) * args.epochs)
    warmup_steps = min(1000, max(1, total_steps // 10))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, (step + 1) / warmup_steps))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    exp = f"E20{args.variant}"
    weights = out / f"{exp}_model.pt"
    history, best_loss, bad_epochs = [], float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, optimizer, scheduler, device, train=True)
        val_loss = run_epoch(model, val_loader, optimizer, scheduler, device, train=False)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"{exp} epoch {epoch}: train={train_loss:.5f} val={val_loss:.5f}", flush=True)
        if val_loss < best_loss - 1e-5:
            best_loss, bad_epochs = val_loss, 0
            torch.save({"variant": args.variant, "state_dict": model.state_dict(),
                        "epoch": epoch, "seed": args.seed}, weights)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print("Early stopping", flush=True)
                break
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([h["epoch"] for h in history], [h["train_loss"] for h in history], label="Training BCE")
    ax.plot([h["epoch"] for h in history], [h["val_loss"] for h in history], label="Structure-holdout BCE")
    ax.set(xlabel="Epoch", ylabel="BCEWithLogitsLoss", title=f"{exp} Transformer training")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"{exp}_loss_curve.png", dpi=160)
    plt.close(fig)
    summary = {"experiment": exp, "variant": args.variant,
               "train_spectra": len(train_df), "early_stop_spectra": len(val_df),
               "epochs_completed": len(history), "best_val_loss": best_loss,
               "seed": args.seed, "batch_size": args.batch_size, "lr": args.lr,
               "history": history, "local_validation": None, "kaggle_score": None}
    if not args.skip_eval:
        if not (Path(args.ref_dir) / "structures.parquet").exists():
            print("Reference data missing. Build data/processed first; local MRR is NOT measured.")
        else:
            scorer = TransformerFingerprintScorer(str(weights), device=str(device))
            result = evaluate(scorer, ref_dir=args.ref_dir, limit=args.limit)
            summary["local_validation"] = {
                k: float(result[k]) for k in ("mrr", "top1", "top10", "top25")}
    with (out / f"{exp}_results.json").open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved checkpoint {weights}, results and curve under {out}", flush=True)
    return summary


if __name__ == "__main__":
    main()
