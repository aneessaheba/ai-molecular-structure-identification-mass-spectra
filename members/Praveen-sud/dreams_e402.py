"""
E402 - DreaMS -> Morgan fingerprint candidate scorer.

Query spectrum:
    DreaMS 1024-D embedding
        ->
    trained fingerprint head
        ->
    predicted 2048-dimensional fingerprint probabilities
        ->
    similarity against candidate Morgan fingerprints
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from dreams.api import dreams_embeddings
from dreams.utils.data import MSData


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


class DreamsFingerprintScorer:

    name = "dreams-e402-fingerprint"

    def __init__(
        self,
        model_path="members/Praveen-sud/e402_fingerprint_head.pt",
        batch_size=16,
        temp_dir="members/Praveen-sud/e402_eval_cache",
    ):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print("E402 fingerprint scorer initialized.")
        print("Device:", self.device)

        if torch.cuda.is_available():
            print("GPU:", torch.cuda.get_device_name(0))

        checkpoint = torch.load(
            model_path,
            map_location=self.device,
        )

        self.model = FingerprintHead().to(self.device)

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

        print(
            "Loaded best fingerprint head."
        )

        print(
            "Training best validation loss:",
            checkpoint.get("best_val_loss"),
        )

        self.batch_size = batch_size

        self.temp_dir = Path(temp_dir)
        self.temp_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.call_counter = 0

        self.fp_generator = (
            rdFingerprintGenerator.GetMorganGenerator(
                radius=2,
                fpSize=2048,
            )
        )

        # Candidate fingerprint cache:
        # SMILES -> numpy fingerprint
        self.fp_cache = {}

    def extra_candidates(self, spectra):
        return []

    def _embed_queries(self, spectra):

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
                np.vstack(
                    [mz, intensity]
                )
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

        h5_path = (
            self.temp_dir
            / f"query_{self.call_counter:05d}.hdf5"
        )

        self.call_counter += 1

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
            progress_bar=False,
        )

        try:
            del msdata
            if h5_path.exists():
                h5_path.unlink()
        except Exception:
            pass

        return np.asarray(
            embeddings,
            dtype=np.float32,
        )

    def _predict_query_fingerprint(self, spectra):

        embeddings = self._embed_queries(
            spectra
        )

        x = torch.from_numpy(
            embeddings
        ).to(self.device)

        with torch.inference_mode():

            logits = self.model(x)

            probabilities = torch.sigmoid(
                logits
            )

        probabilities = (
            probabilities
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        # Multiple spectra can represent the same molecule.
        # Aggregate their fingerprint probabilities.
        return probabilities.mean(axis=0)

    def _candidate_fp(self, smiles):

        if smiles in self.fp_cache:
            return self.fp_cache[smiles]

        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            fp = np.zeros(
                2048,
                dtype=np.float32,
            )
        else:
            fp = (
                self.fp_generator
                .GetFingerprintAsNumPy(mol)
                .astype(np.float32)
            )

        self.fp_cache[smiles] = fp

        return fp

    @staticmethod
    def _soft_tanimoto(pred, target):
        """
        Continuous Tanimoto similarity between predicted fingerprint
        probabilities and a binary candidate fingerprint.
        """

        numerator = np.sum(
            pred * target
        )

        denominator = (
            np.sum(pred * pred)
            + np.sum(target * target)
            - numerator
        )

        if denominator <= 1e-12:
            return 0.0

        return float(
            numerator / denominator
        )

    def score(self, spectra, cands):

        if len(cands) == 0:
            return np.array(
                [],
                dtype=np.float32,
            )

        predicted_fp = (
            self._predict_query_fingerprint(
                spectra
            )
        )

        scores = np.zeros(
            len(cands),
            dtype=np.float32,
        )

        for i, row in enumerate(
            cands.itertuples(index=False)
        ):

            candidate_fp = self._candidate_fp(
                row.smiles
            )

            scores[i] = self._soft_tanimoto(
                predicted_fp,
                candidate_fp,
            )

        return scores