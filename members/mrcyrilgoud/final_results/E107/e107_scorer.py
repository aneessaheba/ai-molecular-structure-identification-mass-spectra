"""E107 scorer for Kaggle: alpha * E102 + (1 - alpha) * tuned cosine, over training-library and COCONUT candidates.

e107_package.py copies this file verbatim into the notebook's `scorer` cell, so it imports only the team src, numpy
and pandas; the E102 model is passed in. The tuned cosine is E104/E105's: top-32 peaks on both sides (Anees's E006
setting), every reference spectrum of a candidate (no first-50 cap), library frequency prior removed. COCONUT
structures within 15 ppm of the query's median neutral mass join as extra candidates through the shared rank(),
with no spectra (cosine 0), as in e107_sweep.py's class1_db and hide_true_db conditions.
"""
import copy

import numpy as np
import pandas as pd

from src.data.spectra import neutral_mass
from src.models.base import Scorer
from src.models.library_search import query_molecule

ALPHA = 0.91   # repeated 5-fold CV pick for 0.36 x Class 1 + 0.64 x hide_true, both with COCONUT (E107)
TOP_N = 32     # peaks per spectrum, reference and query
PPM = 15


def derive_top_n(lib, top_n=TOP_N):
    """Shallow copy of a ReferenceLibrary with each stored spectrum cut to its top_n most intense peaks and
    re-normalised (05_class2_e104.ipynb's helper, unchanged)."""
    new = copy.copy(lib)
    n_spec = len(lib.pstart)
    starts = np.zeros(n_spec, np.int64)
    lens = np.zeros(n_spec, np.int64)
    mz_parts, in_parts, offset = [], [], 0
    for j in range(n_spec):
        a, n = int(lib.pstart[j]), int(lib.plen[j])
        mz, it = lib.mz[a:a + n], lib.inten[a:a + n]
        if n > top_n:
            keep = np.sort(np.argpartition(-it, top_n)[:top_n])  # stored peaks are m/z-sorted
            mz = mz[keep]
            it = it[keep].astype(np.float64)
            norm = np.linalg.norm(it)
            it = (it / norm if norm > 0 else it).astype(np.float32)
            n = top_n
        starts[j], lens[j] = offset, n
        mz_parts.append(mz)
        in_parts.append(it)
        offset += n
    new.mz = np.concatenate(mz_parts) if mz_parts else np.empty(0, np.float32)
    new.inten = np.concatenate(in_parts) if in_parts else np.empty(0, np.float32)
    new.pstart, new.plen = starts, lens
    return new


def top_n_peaks(spectrum, n=TOP_N):
    """A cleaned query spectrum cut to its n most intense peaks and re-normalised (lb_proxy.top_n_peaks)."""
    mz, intensity = spectrum['mz'], spectrum['intensity']
    if len(mz) <= n:
        return spectrum
    keep = np.sort(np.argpartition(-intensity, n)[:n])  # cleaned peaks are m/z-sorted
    kept = intensity[keep].astype(np.float64)
    norm = np.linalg.norm(kept)
    return dict(spectrum, mz=mz[keep], intensity=(kept / norm if norm > 0 else kept).astype(np.float32))


class TunedCosine:
    """Per candidate: mean over query spectra of the best cosine against all its reference spectra. Candidates
    without reference spectra (COCONUT, struct_idx -1) get 0."""

    def __init__(self, lib):
        self.lib = derive_top_n(lib)

    def __call__(self, spectra, candidates):
        ranked = query_molecule(self.lib, [top_n_peaks(s) for s in spectra], ppm=PPM, use_cosine=True,
                                max_ref_per_struct=None)
        idx = np.array([s for s, _ in ranked], dtype=np.int64)
        value = np.array([v for _, v in ranked], dtype=float)
        table = pd.Series(value - 1e-3 * self.lib.prior[idx] if idx.size else value, index=idx)
        return table.reindex(candidates.struct_idx.to_numpy()).fillna(0.0).to_numpy(float)


class Coconut:
    """SMILES of the database structures within PPM of the query's median neutral mass."""

    def __init__(self, path):
        table = pd.read_parquet(path, columns=['smiles', 'mass'])
        if not table.mass.is_monotonic_increasing:
            raise ValueError(f'{path}: expected a mass-sorted table')
        self.masses, self.smiles = table.mass.to_numpy(), table.smiles.to_numpy()

    def __call__(self, spectra):
        values = [neutral_mass(s['precursor_mz'], s['adduct']) for s in spectra]
        values = [m for m in values if np.isfinite(m)]
        if not values:
            return []
        mass = float(np.median(values))
        tol = mass * PPM * 1e-6
        lo, hi = np.searchsorted(self.masses, [mass - tol, mass + tol])
        return self.smiles[lo:hi].tolist()


class E107(Scorer):
    def __init__(self, fp, lib, coconut_path=None, alpha=ALPHA):
        self.fp, self.cosine, self.alpha = fp, TunedCosine(lib), float(alpha)
        self.database = Coconut(coconut_path) if coconut_path is not None else None
        self.name = f'E107-linear-{self.alpha:g}' + ('+db' if self.database is not None else '')

    def extra_candidates(self, spectra):
        return self.database(spectra) if self.database is not None else []

    def score(self, spectra, candidates):
        fp = np.asarray(self.fp.score(spectra, candidates))   # float32, as E103 and e107_sweep used it
        cos = np.asarray(self.cosine(spectra, candidates), dtype=float)
        return self.alpha * fp + (1 - self.alpha) * cos
