"""E201/E202: peak-set Transformer that predicts 2048-bit molecular fingerprints.

Drop this file into members/Nikikanaparthi21 in the team repository.
The shared `src` package supplies spectrum cleaning, fingerprints, and the Scorer API.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from src.features.featurize import ADDUCTS, morgan_fps, peak_tensor, tanimoto
from src.models.base import Scorer


class PeakSetTransformer(nn.Module):
    """Fourier m/z encoding, four self-attention layers and fingerprint BCE head.

    variant=1: m/z + intensity (E201)
    variant=2: m/z + intensity + neutral loss + adduct/CE metadata tokens (E202)
    """

    def __init__(self, variant: int = 1, d_model: int = 256, n_bits: int = 2048):
        super().__init__()
        if variant not in (1, 2):
            raise ValueError("variant must be 1 or 2")
        self.variant = variant
        self.d_model = d_model
        self.n_bits = n_bits
        self.register_buffer("wavelengths", torch.logspace(-2, 3, 64), persistent=False)
        self.mz_projection = nn.Linear(128, d_model)
        self.intensity_projection = nn.Linear(1, d_model)
        if variant == 2:
            self.loss_projection = nn.Linear(128, d_model)
            self.adduct_embedding = nn.Embedding(len(ADDUCTS) + 1, d_model)
            self.ce_projection = nn.Linear(1, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=1024,
            dropout=0.1, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=4)
        self.head = nn.Linear(d_model, n_bits)

    def fourier(self, values: torch.Tensor) -> torch.Tensor:
        # Shape: (...,) -> (...,128); periods include fine m/z differences.
        phase = 2.0 * torch.pi * values.unsqueeze(-1) / self.wavelengths
        return torch.cat([torch.sin(phase), torch.cos(phase)], dim=-1)

    def forward(
        self,
        peaks: torch.Tensor,
        valid: torch.Tensor,
        adduct_ids: torch.Tensor | None = None,
        ce: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """peaks: B×64×3, valid: B×64; return B×2048 logits."""
        if peaks.ndim != 3 or peaks.shape[-1] != 3 or valid.shape != peaks.shape[:2]:
            raise ValueError("expected peaks B×P×3 and valid B×P")
        h = self.mz_projection(self.fourier(peaks[..., 0]))
        h = h + self.intensity_projection(peaks[..., 1:2])
        valid = valid.bool()
        precursor_index = 0
        if self.variant == 2:
            if adduct_ids is None or ce is None:
                raise ValueError("variant 2 requires adduct_ids and collision energy")
            h = h + self.loss_projection(self.fourier(peaks[..., 2]))
            # Place metadata before the peak sequence, keeping all 64 peak masks intact.
            adduct_token = self.adduct_embedding(adduct_ids).unsqueeze(1)
            ce_token = self.ce_projection(ce.reshape(-1, 1)).unsqueeze(1)
            h = torch.cat((adduct_token, ce_token, h), dim=1)
            meta_valid = torch.ones((valid.shape[0], 2), dtype=torch.bool, device=valid.device)
            valid = torch.cat((meta_valid, valid), dim=1)
            precursor_index = 2
        encoded = self.encoder(h, src_key_padding_mask=~valid)
        return self.head(encoded[:, precursor_index, :])


def spectrum_arrays(spectrum: dict):
    """Make standardized model inputs from one *cleaned* query/training spectrum."""
    precursor = float(spectrum["precursor_mz"])
    x, mask = peak_tensor(spectrum["mz"], spectrum["intensity"], precursor, max_peaks=64)
    adduct = spectrum.get("adduct")
    adduct_id = ADDUCTS.index(adduct) if adduct in ADDUCTS else len(ADDUCTS)
    energy = spectrum.get("collision_energy", np.nan)
    try:
        energy = float(energy)
    except (ValueError, TypeError):
        energy = 0.0
    if not np.isfinite(energy):
        energy = 0.0
    return x, mask, adduct_id, np.float32(energy / 100.0)


class TransformerFingerprintScorer(Scorer):
    """Drop-in shared-pipeline scorer; no retraining occurs during inference."""

    def __init__(self, weights_path: str, device: str | None = None, blend_alpha: float = 1.0):
        if not 0.0 <= blend_alpha <= 1.0:
            raise ValueError("blend_alpha must be between 0 and 1")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
        variant = int(checkpoint["variant"])
        self.model = PeakSetTransformer(variant=variant)
        self.model.load_state_dict(checkpoint["state_dict"], strict=True)
        self.model.to(self.device).eval()
        self.name = f"E20{variant}-transformer"
        self.blend_alpha = float(blend_alpha)

    @torch.inference_mode()
    def score(self, spectra, candidates):
        if len(candidates) == 0:
            return np.zeros(0, dtype=np.float32)
        if not spectra:
            return candidates.cosine.to_numpy(dtype=np.float32)
        inputs = [spectrum_arrays(s) for s in spectra]
        peaks = torch.from_numpy(np.stack([a[0] for a in inputs])).to(self.device)
        mask = torch.from_numpy(np.stack([a[1] for a in inputs])).to(self.device)
        adduct = torch.tensor([a[2] for a in inputs], dtype=torch.long, device=self.device)
        ce = torch.tensor([a[3] for a in inputs], dtype=torch.float32, device=self.device)
        probabilities = torch.sigmoid(self.model(peaks, mask, adduct, ce)).mean(0).cpu().numpy()
        fingerprints = morgan_fps(candidates.smiles.tolist())
        scores = tanimoto(probabilities, fingerprints).astype(np.float32)
        if self.blend_alpha < 1.0:
            baseline = candidates.cosine.to_numpy(dtype=np.float32)
            scores = self.blend_alpha * scores + (1.0 - self.blend_alpha) * baseline
        return scores
