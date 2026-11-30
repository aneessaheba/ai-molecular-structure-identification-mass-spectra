"""
E401 - Batched DreaMS embedding similarity search.

Optimized version:
1. Query spectra are embedded together per molecule.
2. All missing reference spectra for all candidates of a molecule are
   collected and embedded in ONE DreaMS call.
3. Reference embeddings are cached in memory.
4. Persistent .npz caches are written to disk.

Scoring rule is unchanged from the original E401:
candidate score = mean over query spectra of the maximum DreaMS cosine
similarity against reference spectra of the same ionization mode.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dreams.api import dreams_embeddings
from dreams.utils.data import MSData

from src.models.library_search import ReferenceLibrary


class DreamsScorer:
    name = "dreams-e401-batched"

    def __init__(
        self,
        ref_dir="data/processed",
        exclude_libs=("enveda-np-examples",),
        batch_size=16,
        max_ref_per_struct=50,
        cache_dir="members/Praveen-sud/cache_e401_batched",
    ):
        self.lib = ReferenceLibrary(
            ref_dir,
            exclude_libs=exclude_libs,
        )

        self.batch_size = batch_size
        self.max_ref_per_struct = max_ref_per_struct

        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.ref_cache_file = self.cache_dir / "reference_embeddings.npz"

        self.ref_cache = {}
        self.call_counter = 0

        print("DreaMS E401 batched scorer initialized.")
        print("CUDA available:", torch.cuda.is_available())

        if torch.cuda.is_available():
            print("GPU:", torch.cuda.get_device_name(0))

        self._load_reference_cache()

    def extra_candidates(self, spectra):
        return []

    @staticmethod
    def _normalize(x):
        x = np.asarray(x, dtype=np.float32)

        norm = np.linalg.norm(
            x,
            axis=1,
            keepdims=True,
        )

        norm = np.maximum(norm, 1e-12)

        return x / norm

    def _load_reference_cache(self):
        if not self.ref_cache_file.exists():
            print("No persistent reference cache found.")
            return

        print(
            "Loading persistent reference embeddings:",
            self.ref_cache_file,
        )

        data = np.load(
            self.ref_cache_file,
            allow_pickle=False,
        )

        indices = data["indices"]
        embeddings = data["embeddings"]

        for idx, emb in zip(indices, embeddings):
            self.ref_cache[int(idx)] = emb.astype(
                np.float32,
                copy=False,
            )

        print(
            f"Loaded {len(self.ref_cache):,} cached "
            "reference embeddings."
        )

    def _save_reference_cache(self):
        if not self.ref_cache:
            return

        indices = np.array(
            sorted(self.ref_cache),
            dtype=np.int64,
        )

        embeddings = np.stack(
            [
                self.ref_cache[int(i)]
                for i in indices
            ]
        ).astype(np.float32)

        np.savez_compressed(
            self.ref_cache_file,
            indices=indices,
            embeddings=embeddings,
        )

        print(
            f"Saved {len(indices):,} reference embeddings "
            f"to {self.ref_cache_file}"
        )

    def _embed_dataframe(self, df, tag):
        """
        Run one batched DreaMS inference call.
        """

        if len(df) == 0:
            return np.empty(
                (0, 1024),
                dtype=np.float32,
            )

        h5_path = self.cache_dir / f"{tag}.hdf5"

        if h5_path.exists():
            h5_path.unlink()

        msdata = MSData.from_pandas(
            df,
            hdf5_pth=str(h5_path),
            spec_col="spectrum",
            prec_mz_col="precursor_mz",
        )

        embeddings = dreams_embeddings(
            msdata,
            model_pth="DreaMS_embedding",
            batch_size=self.batch_size,
            progress_bar=True,
        )

        embeddings = self._normalize(embeddings)

        # HDF5 is only an intermediate representation.
        try:
            del msdata
            if h5_path.exists():
                h5_path.unlink()
        except Exception:
            pass

        return embeddings

    def _embed_query_spectra(self, spectra):
        dreams_specs = []

        for s in spectra:
            mz = np.asarray(
                s["mz"],
                dtype=np.float32,
            )

            intensity = np.asarray(
                s["intensity"],
                dtype=np.float32,
            )

            dreams_specs.append(
                np.vstack([mz, intensity])
            )

        df = pd.DataFrame(
            {
                "spectrum": dreams_specs,
                "precursor_mz": [
                    float(s["precursor_mz"])
                    for s in spectra
                ],
            }
        )

        tag = f"query_batch_{self.call_counter:05d}"
        self.call_counter += 1

        return self._embed_dataframe(
            df,
            tag,
        )

    def _collect_reference_indices(self, spectra, cands):
        """
        Collect all reference spectra required for this molecule.
        """

        required = set()

        query_modes = {
            s["ionization_mode"]
            for s in spectra
        }

        for row in cands.itertuples(index=False):
            struct_idx = int(row.struct_idx)

            if struct_idx < 0:
                continue

            refs = list(
                self.lib.spectra_of(struct_idx)
            )[: self.max_ref_per_struct]

            for j in refs:
                if self.lib.mode[j] in query_modes:
                    required.add(int(j))

        return sorted(required)

    def _embed_missing_references(self, reference_indices):
        """
        Embed every missing reference spectrum in ONE batched call.
        """

        missing = [
            j
            for j in reference_indices
            if j not in self.ref_cache
        ]

        if not missing:
            return

        print(
            f"Embedding {len(missing):,} new reference spectra "
            f"in batches of {self.batch_size}..."
        )

        spectra = []
        precursor_mzs = []

        for j in missing:
            mz, intensity = self.lib.peaks(j)

            spectra.append(
                np.vstack(
                    [
                        np.asarray(mz, dtype=np.float32),
                        np.asarray(
                            intensity,
                            dtype=np.float32,
                        ),
                    ]
                )
            )

            precursor_mzs.append(
                float(
                    self.lib.meta.iloc[j].precursor_mz
                )
            )

        df = pd.DataFrame(
            {
                "spectrum": spectra,
                "precursor_mz": precursor_mzs,
            }
        )

        tag = f"ref_batch_{self.call_counter:05d}"
        self.call_counter += 1

        embeddings = self._embed_dataframe(
            df,
            tag,
        )

        for j, emb in zip(
            missing,
            embeddings,
        ):
            self.ref_cache[int(j)] = emb

        self._save_reference_cache()

    def score(self, spectra, cands):
        if len(cands) == 0:
            return np.array(
                [],
                dtype=np.float32,
            )

        # -----------------------------------------------
        # Query embeddings
        # -----------------------------------------------
        query_embeddings = self._embed_query_spectra(
            spectra
        )

        # -----------------------------------------------
        # Reference embeddings
        # -----------------------------------------------
        required_refs = self._collect_reference_indices(
            spectra,
            cands,
        )

        self._embed_missing_references(
            required_refs
        )

        # -----------------------------------------------
        # Candidate scoring
        # -----------------------------------------------
        scores = np.zeros(
            len(cands),
            dtype=np.float32,
        )

        for candidate_pos, row in enumerate(
            cands.itertuples(index=False)
        ):
            struct_idx = int(row.struct_idx)

            if struct_idx < 0:
                continue

            refs = list(
                self.lib.spectra_of(struct_idx)
            )[: self.max_ref_per_struct]

            per_query_scores = []

            for q_idx, q in enumerate(spectra):
                valid_refs = [
                    int(j)
                    for j in refs
                    if (
                        self.lib.mode[j]
                        == q["ionization_mode"]
                        and int(j) in self.ref_cache
                    )
                ]

                if not valid_refs:
                    per_query_scores.append(0.0)
                    continue

                ref_matrix = np.stack(
                    [
                        self.ref_cache[j]
                        for j in valid_refs
                    ]
                )

                similarities = (
                    ref_matrix
                    @ query_embeddings[q_idx]
                )

                best = float(
                    np.max(similarities)
                )

                per_query_scores.append(best)

            if per_query_scores:
                scores[candidate_pos] = float(
                    np.mean(per_query_scores)
                )

        return scores