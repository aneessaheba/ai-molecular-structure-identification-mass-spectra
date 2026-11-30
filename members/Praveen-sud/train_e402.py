"""
E402 - Train fingerprint prediction head.

Input:
    frozen DreaMS embeddings (1024-D)

Target:
    Morgan fingerprints (2048-bit)

Architecture:
    1024 -> 1024 -> 2048
"""

from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


# =========================================================
# CONFIG
# =========================================================

SEED = 42
BATCH_SIZE = 128
EPOCHS = 25
LEARNING_RATE = 1e-3
VAL_FRACTION = 0.20

DATA_DIR = Path("members/Praveen-sud/e402_data")

EMBED_PATH = DATA_DIR / "train_embeddings.npy"
FP_PATH = DATA_DIR / "train_fingerprints.npy"

MODEL_PATH = Path(
    "members/Praveen-sud/e402_fingerprint_head.pt"
)

HISTORY_PATH = Path(
    "members/Praveen-sud/e402_training_history.csv"
)


# =========================================================
# REPRODUCIBILITY
# =========================================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 70)
print("E402 - TRAIN DreaMS FINGERPRINT HEAD")
print("=" * 70)

print("Device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# =========================================================
# LOAD DATA
# =========================================================

X = np.load(EMBED_PATH).astype(np.float32)
Y = np.load(FP_PATH).astype(np.float32)

print("\nEmbeddings :", X.shape)
print("Targets    :", Y.shape)

assert X.shape[0] == Y.shape[0]
assert X.shape[1] == 1024
assert Y.shape[1] == 2048


# =========================================================
# TRAIN / VALIDATION SPLIT
# =========================================================

n = len(X)

indices = np.arange(n)

rng = np.random.default_rng(SEED)
rng.shuffle(indices)

n_val = int(n * VAL_FRACTION)

val_idx = indices[:n_val]
train_idx = indices[n_val:]


X_train = torch.from_numpy(X[train_idx])
Y_train = torch.from_numpy(Y[train_idx])

X_val = torch.from_numpy(X[val_idx])
Y_val = torch.from_numpy(Y[val_idx])


train_loader = DataLoader(
    TensorDataset(X_train, Y_train),
    batch_size=BATCH_SIZE,
    shuffle=True,
)

val_loader = DataLoader(
    TensorDataset(X_val, Y_val),
    batch_size=BATCH_SIZE,
    shuffle=False,
)


print("Training examples  :", len(train_idx))
print("Validation examples:", len(val_idx))


# =========================================================
# MODEL
# =========================================================

class FingerprintHead(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(1024, 2048),
        )

    def forward(self, x):
        return self.network(x)


model = FingerprintHead().to(device)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-4,
)


# =========================================================
# TRAINING
# =========================================================

best_val_loss = float("inf")
history = []

for epoch in range(1, EPOCHS + 1):

    # ---------------- TRAIN ----------------

    model.train()

    train_loss = 0.0

    for xb, yb in train_loader:

        xb = xb.to(device)
        yb = yb.to(device)

        optimizer.zero_grad()

        logits = model(xb)

        loss = criterion(
            logits,
            yb,
        )

        loss.backward()

        optimizer.step()

        train_loss += (
            loss.item() * xb.size(0)
        )

    train_loss /= len(train_loader.dataset)


    # ---------------- VALIDATION ----------------

    model.eval()

    val_loss = 0.0

    correct_bits = 0
    total_bits = 0

    with torch.inference_mode():

        for xb, yb in val_loader:

            xb = xb.to(device)
            yb = yb.to(device)

            logits = model(xb)

            loss = criterion(
                logits,
                yb,
            )

            val_loss += (
                loss.item() * xb.size(0)
            )

            predictions = (
                torch.sigmoid(logits) >= 0.5
            )

            correct_bits += (
                predictions == yb.bool()
            ).sum().item()

            total_bits += yb.numel()


    val_loss /= len(val_loader.dataset)

    bit_accuracy = (
        correct_bits / total_bits
    )


    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"train_loss={train_loss:.5f} | "
        f"val_loss={val_loss:.5f} | "
        f"bit_acc={bit_accuracy:.4f}"
    )


    history.append(
        {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "bit_accuracy": bit_accuracy,
        }
    )


    # ---------------- BEST MODEL ----------------

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            {
                "model_state_dict":
                    model.state_dict(),

                "input_dim": 1024,
                "hidden_dim": 1024,
                "output_dim": 2048,

                "seed": SEED,

                "best_val_loss":
                    best_val_loss,
            },
            MODEL_PATH,
        )

        print(
            "  -> saved new best model"
        )


# =========================================================
# SAVE HISTORY
# =========================================================

import pandas as pd

pd.DataFrame(
    history
).to_csv(
    HISTORY_PATH,
    index=False,
)


print("\n" + "=" * 70)
print("E402 TRAINING COMPLETE")
print("=" * 70)

print(
    "Best validation loss:",
    f"{best_val_loss:.5f}",
)

print(
    "Model saved:",
    MODEL_PATH,
)

print(
    "History saved:",
    HISTORY_PATH,
)

print("=" * 70)