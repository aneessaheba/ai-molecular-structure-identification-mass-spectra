"""CLIP-style retrieval; imports only shared features and the team's Scorer API."""
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.features.featurize import bin_spectrum, metadata_vector, morgan_fps
from src.models.base import Scorer


@dataclass
class ModelConfig:
    spectrum_dim: int = 1012
    fingerprint_dim: int = 2048
    hidden_dim: int = 1024
    embedding_dim: int = 256
    dropout: float = 0.2
    temperature: float = 0.07


def spectrum_features(spectrum):
    x = np.concatenate([
        bin_spectrum(spectrum['mz'], spectrum['intensity']),
        metadata_vector(spectrum.get('adduct'), spectrum.get('collision_energy'),
                        spectrum['precursor_mz']),
    ]).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError('Spectrum features contain non-finite values')
    return x


class DualEncoder(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config
        self.spectrum_encoder = nn.Sequential(
            nn.Linear(c.spectrum_dim, c.hidden_dim), nn.ReLU(), nn.Dropout(c.dropout),
            nn.Linear(c.hidden_dim, c.embedding_dim))
        self.molecule_encoder = nn.Sequential(
            nn.Linear(c.fingerprint_dim, c.hidden_dim), nn.ReLU(),
            nn.Linear(c.hidden_dim, c.embedding_dim))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / c.temperature)))

    def encode_spectra(self, x):
        return F.normalize(self.spectrum_encoder(x), dim=-1)

    def encode_molecules(self, x):
        return F.normalize(self.molecule_encoder(x), dim=-1)

    def forward(self, spectra, fingerprints):
        # Keep the loss and similarity matrix in float32 even during CUDA autocast.
        s = self.encode_spectra(spectra).float()
        m = self.encode_molecules(fingerprints).float()
        return self.logit_scale.exp().clamp(1, 100) * (s @ m.T)


def contrastive_loss(logits, n_positive):
    """First B columns are paired molecules; later columns are negative-only molecules."""
    if n_positive < 2 or logits.shape[0] != n_positive or logits.shape[1] < n_positive:
        raise ValueError('InfoNCE needs >=2 unique paired structures and aligned positives')
    labels = torch.arange(n_positive, device=logits.device)
    return (F.cross_entropy(logits, labels) +
            F.cross_entropy(logits[:, :n_positive].T, labels)) / 2


def load_encoder(checkpoint, device='cpu'):
    # Checkpoints contain tensors and primitive metadata only (no pickled model class).
    ckpt = torch.load(Path(checkpoint), map_location='cpu', weights_only=True)
    model = DualEncoder(ModelConfig(**ckpt['model_config']))
    model.load_state_dict(ckpt['model_state'])
    return model.to(device).eval(), ckpt


class ContrastiveScorer(Scorer):
    name = 'prakhar-contrastive'

    def __init__(self, checkpoint, alpha=1.0, device=None, cache_size=50000):
        if not 0 <= alpha <= 1:
            raise ValueError('alpha must be between 0 and 1')
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.model, self.checkpoint = load_encoder(checkpoint, self.device)
        self.alpha = float(alpha)
        self.cache_size = max(0, cache_size)
        self.cache = OrderedDict()
        self.name = f"{self.checkpoint.get('experiment', 'contrastive')}-alpha-{alpha:g}"

    @torch.inference_mode()
    def score(self, spectra, candidates):
        if len(candidates) == 0:
            return np.empty(0, dtype=np.float32)
        if self.alpha == 0:
            return candidates.cosine.to_numpy(dtype=np.float32)
        if not spectra:
            raise ValueError('At least one query spectrum is required')
        x = torch.from_numpy(np.stack([spectrum_features(s) for s in spectra])).to(self.device)
        query = F.normalize(self.model.encode_spectra(x).mean(0), dim=0)
        smiles = candidates.smiles.tolist()
        missing = list(dict.fromkeys(s for s in smiles if s not in self.cache))
        fresh = {}
        for start in range(0, len(missing), 1024):
            chunk = missing[start:start + 1024]
            fp = torch.from_numpy(morgan_fps(chunk).astype(np.float32)).to(self.device)
            emb = self.model.encode_molecules(fp).cpu().numpy()
            fresh.update(zip(chunk, emb))
        # Keep a local copy until scoring finishes, even when a query exceeds the LRU size.
        embeddings = np.stack([fresh[s] if s in fresh else self.cache[s] for s in smiles])
        for s in smiles:
            self.cache[s] = fresh[s] if s in fresh else self.cache[s]
            self.cache.move_to_end(s)
        while len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        scores = embeddings @ query.cpu().numpy()
        if self.alpha < 1:
            scores = self.alpha * scores + (1 - self.alpha) * candidates.cosine.to_numpy()
        if not np.isfinite(scores).all():
            raise ValueError('Non-finite candidate scores')
        return np.asarray(scores, dtype=np.float32)


def model_metadata(model):
    return asdict(model.config)
