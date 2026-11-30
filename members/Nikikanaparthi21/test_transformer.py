"""Quick offline unit tests; no Kaggle data required."""
import numpy as np
import pandas as pd
import pytest
import torch

from members.Nikikanaparthi21.model_transformer import PeakSetTransformer, TransformerFingerprintScorer, spectrum_arrays


def test_shapes_and_padding():
    torch.manual_seed(0)
    x = torch.rand(2, 64, 3)
    mask = torch.zeros(2, 64, dtype=torch.bool)
    mask[:, :6] = True
    for variant in (1, 2):
        m = PeakSetTransformer(variant).eval()
        with torch.no_grad():
            y = m(x, mask, torch.tensor([0, 10]), torch.tensor([0.1, 0.0]))
        assert y.shape == (2, 2048)
        assert torch.isfinite(y).all()
        # A padded peak must never change the attended precursor output.
        x2 = x.clone()
        x2[:, 6:] = 500
        with torch.no_grad():
            y2 = m(x2, mask, torch.tensor([0, 10]), torch.tensor([0.1, 0.0]))
        assert torch.allclose(y, y2, atol=1e-5)


def test_training_gradient():
    m = PeakSetTransformer(1)
    x = torch.rand(2, 64, 3)
    mask = torch.ones(2, 64, dtype=torch.bool)
    loss = torch.nn.BCEWithLogitsLoss()(m(x, mask), torch.ones(2, 2048))
    loss.backward()
    assert torch.isfinite(loss)
    assert m.head.weight.grad is not None


def test_scorer_with_checkpoint(tmp_path):
    m = PeakSetTransformer(2)
    checkpoint = tmp_path / "test.pt"
    torch.save({"variant": 2, "state_dict": m.state_dict()}, checkpoint)
    scorer = TransformerFingerprintScorer(str(checkpoint), device="cpu")
    spectra = [{"mz": np.array([60., 75., 80.]), "intensity": np.array([0.5, 0.3, 0.2]),
                "precursor_mz": 100.0, "adduct": "[M+H]+", "collision_energy": np.nan}]
    candidates = pd.DataFrame({"smiles": ["CCO", "CCN"], "cosine": [0.2, 0.3]})
    scores = scorer.score(spectra, candidates)
    assert scores.shape == (2,)
    assert np.all(np.isfinite(scores))
    x, mask, adduct, ce = spectrum_arrays(spectra[0])
    assert x.shape == (64, 3) and mask[0] and ce == 0
