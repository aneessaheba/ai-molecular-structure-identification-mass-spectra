"""
E402 dataset builder
--------------------
Build training pairs:

    MS/MS spectrum
        -> frozen pretrained DreaMS
        -> 1024-D embedding

    molecular SMILES
        -> Morgan fingerprint
        -> 2048-bit target

The shared validation library `enveda-np-examples` is excluded
to avoid validation leakage.
"""

from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from dreams.api import dreams_embeddings
from dreams.utils.data import MSData

from src.models.library_search import ReferenceLibrary


# =========================================================
# CONFIGURATION
# =========================================================

N_TRAIN = 20_000
SEED = 42
BATCH_SIZE = 16

OUT_DIR = Path("members/Praveen-sud/e402_data")
OUT_DIR.mkdir(parents=True, exist_ok=True)

EMBED_PATH = OUT_DIR / "train_embeddings.npy"
FP_PATH = OUT_DIR / "train_fingerprints.npy"
META_PATH = OUT_DIR / "train_metadata.csv"
H5_PATH = OUT_DIR / "train_spectra.hdf5"


print("=" * 70)
print("E402 - BUILD DreaMS -> MORGAN TRAINING DATASET")
print("=" * 70)

print("Training spectra target :", f"{N_TRAIN:,}")
print("Random seed             :", SEED)
print("DreaMS batch size       :", BATCH_SIZE)
print("CUDA available          :", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU                     :", torch.cuda.get_device_name(0))


# =========================================================
# 1. LOAD REFERENCE LIBRARY
# =========================================================

print("\n[1/6] Loading reference library...")

lib = ReferenceLibrary(
    "data/processed",
    exclude_libs=["enveda-np-examples"],
)

# IMPORTANT:
# After ReferenceLibrary initialization, lib.meta has positional
# indices matching lib.peaks(j). Preserve this index BEFORE sampling.
meta = lib.meta.copy()

meta["_ref_idx"] = np.arange(
    len(meta),
    dtype=np.int64,
)

print(
    "Reference spectra after validation exclusion:",
    f"{len(meta):,}",
)


# =========================================================
# 2. ATTACH MOLECULAR STRUCTURES
# =========================================================

print("\n[2/6] Attaching molecular structures...")

structures = lib.structs.reset_index().rename(
    columns={"index": "struct_idx"}
)

structure_info = structures[
    [
        "struct_idx",
        "smiles",
        "inchikey14",
    ]
].copy()

# lib.meta already contains inchikey14, so only merge the
# structure columns that we actually need.
structure_info = structure_info.rename(
    columns={
        "inchikey14": "structure_inchikey14"
    }
)

meta = meta.merge(
    structure_info,
    on="struct_idx",
    how="left",
)

meta = meta[
    meta["smiles"].notna()
].copy()

print(
    "Spectra with molecular structures:",
    f"{len(meta):,}",
)


# =========================================================
# 3. REPRODUCIBLE RANDOM SAMPLE
# =========================================================

print("\n[3/6] Selecting reproducible training subset...")

if len(meta) > N_TRAIN:
    sample = meta.sample(
        n=N_TRAIN,
        random_state=SEED,
    )
else:
    sample = meta.copy()

sample = sample.reset_index(drop=True)

print("Selected spectra          :", f"{len(sample):,}")
print(
    "Unique molecular structures:",
    f"{sample['struct_idx'].nunique():,}",
)


# =========================================================
# 4. GENERATE MORGAN FINGERPRINT TARGETS
# =========================================================

print("\n[4/6] Generating Morgan fingerprints...")

fp_generator = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=2048,
)

valid_indices = []
fingerprints = []

for i, row in sample.iterrows():

    mol = Chem.MolFromSmiles(
        row["smiles"]
    )

    if mol is None:
        continue

    fp = fp_generator.GetFingerprintAsNumPy(
        mol
    )

    fingerprints.append(
        np.asarray(
            fp,
            dtype=np.float32,
        )
    )

    valid_indices.append(i)


sample = (
    sample
    .iloc[valid_indices]
    .reset_index(drop=True)
)

fingerprints = np.stack(
    fingerprints
).astype(np.float32)


print(
    "Valid spectra after SMILES parsing:",
    f"{len(sample):,}",
)

print(
    "Fingerprint matrix shape:",
    fingerprints.shape,
)

assert len(sample) == len(fingerprints)

assert fingerprints.shape[1] == 2048


# =========================================================
# 5. BUILD DreaMS INPUT
# =========================================================

print("\n[5/6] Preparing spectra for DreaMS...")

dreams_spectra = []
precursor_mzs = []

for _, row in sample.iterrows():

    ref_idx = int(
        row["_ref_idx"]
    )

    mz, intensity = lib.peaks(
        ref_idx
    )

    mz = np.asarray(
        mz,
        dtype=np.float32,
    )

    intensity = np.asarray(
        intensity,
        dtype=np.float32,
    )

    if len(mz) != len(intensity):
        raise RuntimeError(
            f"Spectrum {ref_idx}: "
            "m/z and intensity lengths differ."
        )

    dreams_spectra.append(
        np.vstack(
            [
                mz,
                intensity,
            ]
        )
    )

    precursor_mzs.append(
        float(
            row.precursor_mz
        )
    )


dreams_df = pd.DataFrame(
    {
        "spectrum": dreams_spectra,
        "precursor_mz": precursor_mzs,
    }
)

print(
    "Prepared DreaMS spectra:",
    f"{len(dreams_df):,}",
)

print(
    "Example spectrum shape:",
    dreams_df.iloc[0]["spectrum"].shape,
)


# =========================================================
# 6. GENERATE DreaMS EMBEDDINGS
# =========================================================

print("\n[6/6] Computing frozen DreaMS embeddings...")

if H5_PATH.exists():
    H5_PATH.unlink()

t0 = time.time()

msdata = MSData.from_pandas(
    dreams_df,
    hdf5_pth=str(H5_PATH),
    spec_col="spectrum",
    prec_mz_col="precursor_mz",
)

embeddings = dreams_embeddings(
    msdata,
    model_pth="DreaMS_embedding",
    batch_size=BATCH_SIZE,
    progress_bar=True,
)

elapsed = time.time() - t0

embeddings = np.asarray(
    embeddings,
    dtype=np.float32,
)


# =========================================================
# VALIDATION
# =========================================================

print("\nValidating generated dataset...")

assert embeddings.ndim == 2

assert embeddings.shape[0] == len(sample)

assert embeddings.shape[1] == 1024

assert fingerprints.shape[0] == embeddings.shape[0]

assert fingerprints.shape[1] == 2048

assert np.isfinite(embeddings).all()

assert np.isfinite(fingerprints).all()


# =========================================================
# SAVE
# =========================================================

np.save(
    EMBED_PATH,
    embeddings,
)

np.save(
    FP_PATH,
    fingerprints,
)

metadata_columns = [
    "_ref_idx",
    "struct_idx",
    "inchikey14",
    "smiles",
    "ingest_lib",
    "ionization_mode",
    "adduct",
    "precursor_mz",
]

sample[
    metadata_columns
].to_csv(
    META_PATH,
    index=False,
)


print("\n" + "=" * 70)
print("E402 TRAINING DATASET COMPLETE")
print("=" * 70)

print(
    "DreaMS embeddings :",
    embeddings.shape,
)

print(
    "Morgan targets    :",
    fingerprints.shape,
)

print(
    "Unique structures :",
    sample["struct_idx"].nunique(),
)

print(
    "Embedding runtime :",
    f"{elapsed:.1f} seconds",
)

print("\nSaved:")
print(" ", EMBED_PATH)
print(" ", FP_PATH)
print(" ", META_PATH)

print("=" * 70)