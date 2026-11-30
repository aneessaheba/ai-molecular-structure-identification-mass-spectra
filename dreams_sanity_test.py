import numpy as np
import pandas as pd
import torch

from dreams.api import dreams_embeddings
from dreams.utils.data import MSData


# ---------------------------------------------------------
# 1. Environment
# ---------------------------------------------------------
print("=" * 60)
print("DreaMS SANITY TEST - CASMI 2026")
print("=" * 60)

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# ---------------------------------------------------------
# 2. Load 10 real CASMI spectra
# ---------------------------------------------------------
TEST_PATH = "data/raw/test.parquet"

print("\nLoading:", TEST_PATH)

df = pd.read_parquet(TEST_PATH).head(10).copy()

print("Rows selected:", len(df))
print("Molecule IDs:", df["molecule_id"].tolist())


# ---------------------------------------------------------
# 3. Convert CASMI peak arrays to DreaMS spectrum format
#
# DreaMS expects each spectrum as:
#
#     [[mz_1, mz_2, ...],
#      [int_1, int_2, ...]]
#
# i.e. shape (2, number_of_peaks)
# ---------------------------------------------------------
spectra = []

for mzs, intensities in zip(
    df["ms2_mzs"],
    df["ms2_normalized_intensities"]
):
    mzs = np.asarray(mzs, dtype=np.float32)
    intensities = np.asarray(intensities, dtype=np.float32)

    assert len(mzs) == len(intensities)

    spectrum = np.vstack([mzs, intensities])

    spectra.append(spectrum)


dreams_df = pd.DataFrame({
    "spectrum": spectra,
    "precursor_mz": df["precursor_mz"].astype(float).values,
})


print("\nConverted spectra:", len(dreams_df))
print("First spectrum shape:", dreams_df.iloc[0]["spectrum"].shape)
print(
    "First precursor m/z:",
    dreams_df.iloc[0]["precursor_mz"]
)


# ---------------------------------------------------------
# 4. Convert DataFrame -> DreaMS MSData
# ---------------------------------------------------------
print("\nCreating DreaMS MSData...")

msdata = MSData.from_pandas(
    dreams_df,
    hdf5_pth="members/Praveen-sud/dreams_sanity_input.hdf5",
    spec_col="spectrum",
    prec_mz_col="precursor_mz",
)
print("MSData created successfully.")


# ---------------------------------------------------------
# 5. Generate pretrained DreaMS embeddings
# ---------------------------------------------------------
print("\nLoading pretrained DreaMS and computing embeddings...")

embeddings = dreams_embeddings(
    msdata,
    model_pth="DreaMS_embedding",
    batch_size=2,
    progress_bar=True,
)


# ---------------------------------------------------------
# 6. Verify output
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("RESULT")
print("=" * 60)

print("Embedding type:", type(embeddings))
print("Embedding shape:", embeddings.shape)
print("Embedding dtype:", embeddings.dtype)
print("Finite values:", np.isfinite(embeddings).all())

print(
    "First embedding preview:",
    embeddings[0][:10]
)


# Required DreaMS embedding dimensionality
assert embeddings.shape[0] == 10, (
    f"Expected 10 spectra, got {embeddings.shape[0]}"
)

assert embeddings.shape[1] == 1024, (
    f"Expected 1024-dimensional embeddings, "
    f"got {embeddings.shape[1]}"
)

assert np.isfinite(embeddings).all(), (
    "Embeddings contain NaN or infinite values."
)


# ---------------------------------------------------------
# 7. Save sanity-test embeddings
# ---------------------------------------------------------
np.save(
    "members/Praveen-sud/dreams_sanity_embeddings.npy",
    embeddings,
)


print("\nPASS: DreaMS embedding sanity test successful.")
print("Expected shape : (10, 1024)")
print("Actual shape   :", embeddings.shape)
print(
    "Saved         : "
    "members/Praveen-sud/dreams_sanity_embeddings.npy"
)

print("=" * 60)