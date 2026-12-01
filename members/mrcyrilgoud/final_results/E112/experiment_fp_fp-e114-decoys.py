"""E114: fp-0158 fine-tuned against PubChem same-mass decoys (env E114_INIT, E114_DECOYS). Otherwise fp-0158.

Track A experiment: spectra -> molecular fingerprint -> score per candidate. AGENT-EDITABLE.

Contract (the harness and evaluate.py rely on it; keep it working):
  python -m members.mrcyrilgoud.autoresearch.experiment_fp --smoke                 # < 60 s, CPU
  python -m members.mrcyrilgoud.autoresearch.experiment_fp --train --budget 300 --out DIR --device mps [--init DIR]
  build_scorer(artifact_dir, device) -> object with .score(spectra, candidates) -> np.ndarray

Inputs available in TRAIN_CACHE (see prepare.py): X.npy (E102 features), peaks_mz/peaks_int/precursor
(raw cleaned peaks, to bin differently), y.npy, fp_bits.npy, structures.parquet, rows.parquet (is_val split).
Training must stop within --budget seconds of wall-clock time (data loading excluded).

Two parts, and the harness tells them apart:
  train()       setup and the network's training. Everything it runs, except what it reaches only through
                fit_scorer, decides the network.
  fit_scorer()  fits made after training on the finished network (mass-error density, fragment weight), and
                with FPScorer everything used at scoring time.
A change that touches only the second part trains no network: the harness calls train(init=<the best commit's
artifact>), which loads that network, skips training and redoes the fits, so the change is compared on the same
networks, without seed noise. Keep that split: put a new fit in fit_scorer, not in train().

Starting point = E102: 1512-dim input (binned peaks + neutral losses + metadata) -> MLP 1024x2 ->
2048 Morgan bits, BCE, Adam 1e-3, batch 256; candidates scored by Tanimoto to the mean predicted bits.
"""
import argparse
import functools
import json
import os
import re
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import sparse
from scipy.special import logsumexp

from autoresearch.config import TRAIN_CACHE
from autoresearch.prepare import featurize   # the features X.npy was built with
from src.features.featurize import morgan_fps

SEED = int(os.environ.get("AR_SEED", 0))
CFG = dict(hidden=2048, layers=2, dropout=0.3, lr=2e-3, batch=256, weight_decay=0.0, n_bits=4096,
           maccs=167)   # MACCS keys appended to the Morgan bits as auxiliary BCE targets only (not ranked, not scored)
MACCS_AUX = 0.04        # MACCS BCE weight next to the Morgan BCE mean (= its share in fp-0110's joint mean, 167/4263)
LOGIT_CLIP = 8.0        # per-spectrum log-odds cap, ~ the old p.clip(1e-4, 1 - 1e-4)
WARMUP, LR_FLOOR = 0.05, 0.02   # fraction of the budget spent warming up; final LR as a fraction of peak
RANK_K, RANK_W = 64, 0.025
FT_INIT = os.environ.get("E114_INIT")                 # fine-tune: start from this network state (a model.pt-style file)
FT_DECOYS = os.environ.get("E114_DECOYS")             # PubChem same-mass decoys per training structure (e114_decoys.py)
FT_LR = float(os.environ.get("E114_LR", "3e-4"))       # peak learning rate when fine-tuning (fp-0158 trained at 2e-3)
ISO_W = float(os.environ.get("E114_ISO_W", "0.05"))    # weight of the listwise loss against the PubChem decoys     # mass-neighbour negatives per row; weight of the listwise loss next to BCE
E_MASS = 5.48579909e-4
ABBREV = {"FA": "CH2O2", "Hac": "C2H4O2", "HAc": "C2H4O2", "ACN": "C2H3N", "MeOH": "CH4O", "TFA": "C2HF3O2"}
PPM_EDGES = np.array([0, .5, 1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 100, 200, 500, 1e3, 1e4, 1e5])
H_MASS = 1.00782503207
FRAG_TRAIN = 0.94                               # budget share for training the network; the rest is fit_scorer's
FRAG_ROWS, FRAG_K = 300, 16                     # val rows and mass neighbours for the fragment-weight fit
FRAG_ISO, ISO_PPM = 16, 5.0                     # plus up to this many same-mass isomers (DEV3-like lists) per fit row
FRAG_GRID = np.r_[0.0, np.geomspace(0.5, 300, 30)]
RARE_KAPPA = np.array([0.0, 0.5, 1, 2, 4, 8, 16, 32, 64])   # a bit's LLR is shrunk by n/(n+κ), n = training structures with it
ROBUST_EPS = np.array([0.0, 0.003, 0.01, 0.03, 0.1, 0.3])   # robust bit likelihood: p_eff = (1-ε) p + ε prior (net wrong w.p. ε)
KNN_PEAKS, KNN_BIN = 16, 0.01                      # analogue search: peaks kept per reference spectrum, bin (Da)
KNN_K, KNN_MIN, KNN_FIT_S = 32, 0.05, 8.0          # hits per query spectrum, min cosine, seconds the fit may spend on it
KNN_T = np.array([0.02, 0.05, 0.15, 1.0])          # softmax temperature over the hits' cosines
KNN_W = np.r_[0.0, np.geomspace(0.5, 128, 9)]      # weight of the analogue-support term (0 = old scorer, exact)
KNN_ALPHA = np.array([0.0, 0.2, 0.35, 0.5])        # neutral-loss share of the analogue cosine (0 = fragment peaks only)
KNN_M = 256                                        # wide hit pool for the candidate-side (best-analogue) support
KNN_T2 = np.array([0.01, 0.03, 0.1])               # its softmax temperature over the candidate's cos x Tanimoto products
KNN2_W = np.r_[0.0, np.geomspace(0.5, 128, 9)]     # its weight (0 = old scorer, exact)
KNN_MPEAKS, KNN3_FIT_S = 32, 4.0                   # consensus spectra: bins kept per structure / query; fit seconds for it
KNN_T3 = np.array([0.01, 0.03, 0.1])               # best-analogue softmax temperature over consensus-spectrum hits
KNN3_W = np.r_[0.0, np.geomspace(0.5, 128, 9)]     # its weight (0 = old scorer, exact)


def _formula_mass(f):
    from rdkit import Chem
    f = ABBREV.get(f, f)
    parts = re.findall(r"([A-Z][a-z]?)(\d*)", f)
    if "".join(e + n for e, n in parts) != f:
        return None
    try:
        pt = Chem.GetPeriodicTable()
        return sum(pt.GetMostCommonIsotopeMass(e) * int(n or 1) for e, n in parts)
    except Exception:
        return None


@functools.lru_cache(maxsize=None)
def adduct_shift(adduct):
    """'[2M+Na]+' -> (n_M, added mass incl. electrons, |charge|), so m/z = (n_M * M + add) / |z|; None if unparseable."""
    m = re.fullmatch(r"\[?(\d*)M((?:[+-]\d*[A-Za-z][A-Za-z0-9]*)*)\]?(\d*)([+-])", adduct.replace(" ", ""))
    if m is None:
        return None
    add = 0.0
    for sign, k, f in re.findall(r"([+-])(\d*)([A-Za-z][A-Za-z0-9]*)", m.group(2)):
        fm = _formula_mass(f)
        if fm is None:
            return None
        add += (1 if sign == "+" else -1) * int(k or 1) * fm
    z = int(m.group(3) or 1)
    return int(m.group(1) or 1), add - (z if m.group(4) == "+" else -z) * E_MASS, z


def ppm_error(precursor, adduct, M):
    """|ppm| between an observed precursor m/z and the one a structure of exact mass M would give (NaN if unknown)."""
    sh = adduct_shift(str(adduct))
    if sh is None:
        return np.full(np.shape(M), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        pred = (sh[0] * np.asarray(M, np.float64) + sh[1]) / sh[2]
        return np.where(np.asarray(precursor) > 0, np.abs(precursor - pred) / pred * 1e6, np.nan)


def fit_mass_error(mass):
    """Empirical log-density of the true structure's |ppm| precursor error over training rows, binned by PPM_EDGES."""
    adduct = pd.read_parquet(TRAIN_CACHE / "rows.parquet", columns=["adduct"]).adduct.astype(str)
    y, pre = np.load(TRAIN_CACHE / "y.npy"), np.load(TRAIN_CACHE / "precursor.npy").astype(np.float64)
    M = np.where(mass[y] > 0, mass[y], np.nan)
    ppm = np.full(len(y), np.nan)
    for a, idx in adduct.groupby(adduct).indices.items():   # one vectorised pass per adduct string
        ppm[idx] = ppm_error(pre[idx], a, M[idx])
    n = max(1, int(np.isfinite(ppm).sum()))
    counts = np.histogram(ppm[np.isfinite(ppm)], PPM_EDGES)[0]
    return np.log((counts + 1) / (n * np.diff(PPM_EDGES)))


def mass_logdens_of(logdens, ppm):
    """Binned log-density of |ppm| errors; NaN / beyond 1e5 -> last (widest) bin."""
    i = np.searchsorted(PPM_EDGES, ppm, side="right") - 1
    return logdens[np.clip(i, 0, len(logdens) - 1)]


@functools.lru_cache(maxsize=200_000)
def fragment_masses(smiles):
    """Neutral masses of depth-1 fragments (MetFrag-style): both sides of every acyclic bond cut and of every
    disconnecting pair of non-aromatic bonds in a ring of <= 8 atoms. Hydrogen shifts are added later as ion variants."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles)
    if m is None or m.GetNumBonds() == 0:
        return np.zeros(0)
    pt = Chem.GetPeriodicTable()
    w = np.array([pt.GetMostCommonIsotopeMass(a.GetSymbol()) + H_MASS * a.GetTotalNumHs() for a in m.GetAtoms()])
    n = len(w)
    ends = np.array([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in m.GetBonds()])
    arom = np.array([b.GetIsAromatic() for b in m.GetBonds()])
    cuts = [(b.GetIdx(), b.GetIdx()) for b in m.GetBonds() if not b.IsInRing()]
    cuts += [(r[i], r[j]) for r in m.GetRingInfo().BondRings() if len(r) <= 8   # aromatic rings don't open in CID
             for i in range(len(r)) for j in range(i + 1, len(r)) if not (arom[r[i]] or arom[r[j]])]
    if not cuts:
        return np.zeros(0)
    cuts = np.array(cuts)
    C = len(cuts)
    A = np.zeros((C, n, n), np.float32)
    A[:, ends[:, 0], ends[:, 1]] = A[:, ends[:, 1], ends[:, 0]] = 1
    for k in (0, 1):
        A[np.arange(C), ends[cuts[:, k], 0], ends[cuts[:, k], 1]] = 0
        A[np.arange(C), ends[cuts[:, k], 1], ends[cuts[:, k], 0]] = 0
    reach = np.zeros((C, n), np.float32)
    reach[np.arange(C), ends[cuts[:, 0], 0]] = 1
    for _ in range(n):                              # batched BFS over all cuts at once
        nxt = np.minimum(reach + np.matmul(reach[:, None, :], A)[:, 0], 1)
        if (nxt == reach).all():
            break
        reach = nxt
    side = reach @ w
    split = reach.sum(1) < n
    return np.unique(np.round(np.r_[side[split], w.sum() - side[split]], 5))


def frag_explained(frags, sp):
    """sqrt-intensity fraction of a spectrum's sub-precursor peaks matched by a fragment ion [F+kH]+/- (k -1..2 / -2..1)."""
    mz, it = np.asarray(sp["mz"], np.float64), np.sqrt(np.maximum(np.asarray(sp["intensity"], np.float64), 0))
    pre = float(sp.get("precursor_mz") or 0)
    if pre > 0:
        mz, it = mz[mz < pre - 0.5], it[mz < pre - 0.5]
    if len(frags) == 0 or it.sum() <= 0:
        return 0.0
    a = str(sp.get("adduct") or "").strip()
    neg = a.endswith("-") if a[-1:] in "+-" and a else str(sp.get("ionization_mode")).lower().startswith("n")
    k, e = (np.array([-2, -1, 0, 1]), E_MASS) if neg else (np.array([-1, 0, 1, 2]), -E_MASS)
    ions = np.sort((frags[:, None] + k * H_MASS + e).ravel())
    i = np.searchsorted(ions, mz).clip(1, len(ions) - 1)
    d = np.minimum(np.abs(mz - ions[i - 1]), np.abs(ions[i] - mz))
    return float(it[d <= np.maximum(0.005, 15e-6 * mz)].sum() / it.sum())


def neg_mode(sp):
    """True for a negative-mode spectrum (adduct charge sign, else ionization_mode), as frag_explained decides it."""
    a = str(sp.get("adduct") or "").strip()
    return a.endswith("-") if a[-1:] in "+-" and a else str(sp.get("ionization_mode")).lower().startswith("n")


def top_peaks(mz, it, pre):
    """Zero-padded peak rows (R, P) -> (bins (R, KNN_PEAKS), values float32, neutral-loss bins): each row's KNN_PEAKS strongest
    fragment peaks (below precursor - 0.5) at KNN_BIN resolution, sqrt intensity scaled to unit norm; all zero for rows with < 3
    such peaks. The loss bins hold precursor - m/z of the same peaks (0 where the precursor is unknown)."""
    if mz.shape[1] < KNN_PEAKS:
        pad = ((0, 0), (0, KNN_PEAKS - mz.shape[1]))
        mz, it = np.pad(mz, pad), np.pad(it, pad)
    keep = (mz > 0) & ((pre[:, None] <= 0) | (mz < pre[:, None] - 0.5))
    it = np.where(keep, np.sqrt(np.maximum(it, 0)), 0.0)
    j = np.argpartition(-it, KNN_PEAKS - 1, axis=1)[:, :KNN_PEAKS]
    mzj = np.take_along_axis(mz, j, 1)
    v, b = np.take_along_axis(it, j, 1), np.rint(mzj / KNN_BIN).astype(np.int64)
    n = np.linalg.norm(v, axis=1, keepdims=True)
    v = np.where(((v > 0).sum(1, keepdims=True) >= 3) & (n > 0), v / np.maximum(n, 1e-12), 0.0)
    bn = np.rint((pre[:, None] - mzj) / KNN_BIN).astype(np.int64)
    return np.where(v > 0, b, 0), v.astype(np.float32), np.where((v > 0) & (pre[:, None] > 0), bn, 0)


class SpecBank:
    """Analogue search: cosine of a query spectrum against reference spectra (sparse KNN_BIN bins, the query spread over
    +-1 bin), within its ion mode, as (1-α)·fragment-peak cosine + α·neutral-loss cosine (a cheap modified cosine: an analogue
    that differs by a substituent keeps the fragments without it and the losses of the fragments with it). Each reference row
    carries the id of its structure."""

    def __init__(self, bins, vals, neg, struct, nl=None, nlv=None):
        self.bins, self.vals, self.neg, self.struct, self.nl = bins, vals, np.asarray(neg, bool), np.asarray(struct), nl
        self.nlv = nlv                                  # loss-bin values when they differ from the fragment values (consensus spectra)
        self.n = len(vals)
        self.T = self._mat(bins, vals)
        self.Tn = self._mat(nl, nlv if nlv is not None else np.where(nl > 0, vals, 0)) if nl is not None else None

    def _mat(self, bins, vals):
        r, c = np.nonzero(vals > 0)
        return sparse.csr_matrix((vals[r, c].astype(np.float32), (bins[r, c], r)),
                                 shape=(int(bins.max(initial=0)) + 2, self.n))

    def subset(self, m):
        """The bank restricted to the reference rows where m is True."""
        return SpecBank(self.bins[m], self.vals[m], self.neg[m], self.struct[m], None if self.nl is None else self.nl[m],
                        None if self.nlv is None else self.nlv[m])

    def _cos(self, T, b, v):
        """Sparse cosine: (reference rows that share a bin, their dot products); cost grows with the touched entries, not the bank."""
        cols, vals = (b[:, None] + np.arange(-1, 2)).ravel(), np.repeat(v, 3)
        ok = (cols >= 0) & (cols < T.shape[0])
        if not ok.any():
            return np.zeros(0, np.int64), np.zeros(0)
        q = sparse.csr_matrix((vals[ok].astype(np.float32), (np.zeros(int(ok.sum()), np.int64), cols[ok])), shape=(1, T.shape[0]))
        r = (q @ T).tocsr()
        return r.indices.astype(np.int64), r.data.astype(np.float64)

    def search(self, sp, alphas=(0.0,), k=KNN_K):
        """Per α: (reference rows, cosines) of the k best matches above KNN_MIN, best first (empty if none)."""
        b, v, bn = top_peaks(np.asarray(sp["mz"], np.float64)[None], np.asarray(sp["intensity"], np.float64)[None],
                             np.array([float(sp.get("precursor_mz") or 0)]))
        keep = v[0] > 0
        nk = keep & (bn[0] > 0)
        return self.search_vec(b[0][keep], v[0][keep], bn[0][nk], v[0][nk], neg_mode(sp), alphas, k)

    def search_vec(self, qb, qv, qnb, qnv, neg, alphas=(0.0,), k=KNN_K):
        """search() for a query given as nonzero fragment bins/values, loss bins/values and its ion mode."""
        empty = [(np.zeros(0, np.int64), np.zeros(0)) for _ in alphas]
        if len(qb) == 0 or self.n == 0:
            return empty
        fi, fv = self._cos(self.T, qb, qv)
        ni, nv = (self._cos(self.Tn, qnb, qnv) if self.Tn is not None and any(alphas) and len(qnb)
                  else (np.zeros(0, np.int64), np.zeros(0)))
        rows = np.union1d(fi, ni)                       # every reference with a nonzero cosine
        rows = rows[self.neg[rows] == neg] if len(rows) else rows
        if len(rows) == 0:
            return empty
        sf, sn = np.zeros(len(rows)), np.zeros(len(rows))
        for i, val, s in ((fi, fv, sf), (ni, nv, sn)):
            p = np.searchsorted(rows, i)
            hit = (p < len(rows)) & (rows[np.minimum(p, len(rows) - 1)] == i)
            s[p[hit]] = val[hit]
        k = min(k, len(rows))
        out = []
        for a in alphas:
            s = sf if a == 0 else (1 - a) * sf + a * sn
            j = np.argpartition(-s, k - 1)[:k] if len(rows) > k else np.arange(len(rows))
            j = j[np.argsort(-s[j], kind="stable")]
            j = j[s[j] > KNN_MIN]
            out.append((rows[j], s[j]))
        return out


def knn_support(Fc, R, cos, temps):
    """Fc (n, bits), R (k, bits) 0/1 float32 fingerprints of candidates and of the hits' structures, cos (k,) -> (n, len(temps)):
    softmax(cos/T)-weighted mean of cos x Tanimoto(candidate, hit), leaving out hits with the candidate's own fingerprint
    (a library candidate gets no support from its own spectra; only from analogues, as a novel structure does)."""
    tan = tanimoto(Fc, R)
    other = tan < 0.9999
    out = []
    for t in temps:
        a = np.exp((cos - cos.max()) / t)[None] * other
        out.append((a * cos * tan).sum(1) / (a.sum(1) + 1e-12))
    return np.stack(out, 1)


def tanimoto(Fc, R):
    inter = Fc @ R.T
    return inter / (Fc.sum(1)[:, None] + R.sum(1)[None] - inter + 1e-9)


def knn_best_support(Fc, R, cos, temps):
    """Candidate-side analogue support over a wide hit pool (KNN_M): per candidate a smooth max, softmax(cos x Tanimoto / T)-
    weighted, of cos x Tanimoto(candidate, hit), leaving out hits with its own fingerprint. knn_support's weights follow the
    cosine alone (all candidates look at the same few best spectra); here each candidate finds the matching spectrum of the
    reference structure it resembles most, even when that spectrum isn't among the query's top KNN_K."""
    tan = tanimoto(Fc, R)
    other = tan < 0.9999
    prod = np.where(other, cos[None] * tan, 0.0)
    out = []
    for t in temps:
        a = np.exp((prod - prod.max(1, keepdims=True)) / t) * other
        out.append((a * prod).sum(1) / (a.sum(1) + 1e-12))
    return np.stack(out, 1)


def build_bank(rows, struct):
    """SpecBank over the given (sorted) cache rows and their structure ids; rows with < 3 fragment peaks are dropped
    (bank.src = the positions in `rows` that were kept)."""
    meta = pd.read_parquet(TRAIN_CACHE / "rows.parquet", columns=["adduct", "ionization_mode"]).iloc[rows]
    a = meta.adduct.astype(str).str.strip()
    last = a.str[-1:]
    neg = np.where(last.isin(["+", "-"]).values & (a != "").values, (last == "-").values,
                   meta.ionization_mode.astype(str).str.lower().str.startswith("n").values)
    mz_all, it_all = np.load(TRAIN_CACHE / "peaks_mz.npy", mmap_mode="r"), np.load(TRAIN_CACHE / "peaks_int.npy", mmap_mode="r")
    pre_all = np.load(TRAIN_CACHE / "precursor.npy", mmap_mode="r")
    B, V, N = [], [], []
    for c in np.array_split(np.arange(len(rows)), max(1, -(-len(rows) // 20_000))):   # chunks: bounded RAM
        r = rows[c]
        b, v, bn = top_peaks(np.asarray(mz_all[r], np.float64), np.asarray(it_all[r], np.float64), np.asarray(pre_all[r], np.float64))
        B.append(b.astype(np.int32))
        V.append(v)
        N.append(bn.astype(np.int32))
    B, V, N = np.concatenate(B), np.concatenate(V), np.concatenate(N)
    ok = (V > 0).any(1)
    bank = SpecBank(B[ok], V[ok], neg[ok], np.asarray(struct)[ok], N[ok])
    bank.src = np.flatnonzero(ok)
    return bank


def _top_sum(b, v):
    """Sum of values per bin, the KNN_MPEAKS largest kept, unit norm."""
    u, inv = np.unique(b, return_inverse=True)
    s = np.bincount(inv, weights=v)
    j = np.argsort(-s, kind="stable")[:KNN_MPEAKS]
    return u[j], s[j] / max(np.linalg.norm(s[j]), 1e-12)


def merged_bank(bank):
    """SpecBank of consensus spectra, one per (structure, ion mode): the sum of the structure's unit-norm reference spectra
    (collision energies, instruments, adducts), its KNN_MPEAKS strongest fragment bins and loss bins kept, each at unit norm.
    A query compared with it meets each reference compound once, with its fragments from every energy at hand."""
    key = bank.struct.astype(np.int64) * 2 + bank.neg
    uk, g = np.unique(key, return_inverse=True)
    G = len(uk)

    def top(bins, vals):
        r, c = np.nonzero(vals > 0)
        m = sparse.csr_matrix((vals[r, c].astype(np.float32), (g[r], bins[r, c].astype(np.int64))),
                              shape=(G, int(bins.max(initial=0)) + 1))
        m.sum_duplicates()
        rid = np.repeat(np.arange(G), np.diff(m.indptr))
        o = np.lexsort((-m.data, rid))                  # per group, strongest bin first
        ro = rid[o]
        pos = np.arange(len(o)) - m.indptr[ro]
        k = pos < KNN_MPEAKS
        B, V = np.zeros((G, KNN_MPEAKS), np.int32), np.zeros((G, KNN_MPEAKS), np.float32)
        B[ro[k], pos[k]], V[ro[k], pos[k]] = m.indices[o][k], m.data[o][k]
        return B, V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)

    B, V = top(bank.bins, bank.vals)
    NB, NV = top(bank.nl, np.where(bank.nl > 0, bank.vals, 0)) if bank.nl is not None else (None, None)
    return SpecBank(B, V, (uk % 2).astype(bool), uk // 2, NB, NV)


def merged_queries(spectra):
    """Per ion mode among a molecule's spectra: its consensus query (fragment bins, values, loss bins, values, neg), built
    like merged_bank's from the spectra's top_peaks vectors."""
    parts = {}
    for sp in spectra:
        b, v, bn = top_peaks(np.asarray(sp["mz"], np.float64)[None], np.asarray(sp["intensity"], np.float64)[None],
                             np.array([float(sp.get("precursor_mz") or 0)]))
        k = v[0] > 0
        if k.any():
            parts.setdefault(neg_mode(sp), []).append((b[0][k], v[0][k], bn[0][k]))
    out = []
    for neg, ps in parts.items():
        b, v, bn = (np.concatenate([p[i] for p in ps]) for i in range(3))
        out.append((*_top_sum(b, v), *_top_sum(bn[bn > 0], v[bn > 0]), neg))
    return out


def maccs_of(m):
    """167 MACCS keys of an RDKit mol as uint8 (zeros if m is None)."""
    from rdkit.Chem import MACCSkeys
    if m is None:
        return np.zeros(167, np.uint8)
    return np.frombuffer(MACCSkeys.GenMACCSKeys(m).ToBitString().encode(), np.uint8) - 48


def structure_table():
    """Per structure: CFG n_bits Morgan bits (same generator as morgan_fps; the cache's fp_bits is 2048 only) followed
    by CFG maccs MACCS keys, and the exact-mass order, whose RANK_K nearest stand in for DEV2's same-mass candidate list."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
    RDLogger.DisableLog("rdApp.*")
    smi = pd.read_parquet(TRAIN_CACHE / "structures.parquet", columns=["smiles"]).smiles.tolist()
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=CFG["n_bits"])
    mass = np.full(len(smi), -1.0)
    packed = np.zeros((len(smi), CFG["n_bits"] // 8), np.uint8)
    keys = np.zeros((len(smi), CFG["maccs"]), np.uint8)
    for i, s in enumerate(smi):                     # one mol at a time: no Mol list kept in RAM
        m = Chem.MolFromSmiles(s)
        if m is not None:
            mass[i] = CalcExactMolWt(m)
            packed[i] = np.packbits(gen.GetFingerprintAsNumPy(m).astype(np.uint8))
            if CFG["maccs"]:
                keys[i] = maccs_of(m)
    order = np.argsort(mass, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return np.concatenate([np.unpackbits(packed, axis=1), keys], 1), order, rank, mass, smi


def lr_scale(frac):
    """Time-driven one-cycle: linear warmup, then cosine down to LR_FLOOR by the end of the budget."""
    if frac < WARMUP:
        return 0.1 + 0.9 * frac / WARMUP
    t = min(1.0, (frac - WARMUP) / (1 - WARMUP))
    return float(LR_FLOOR + (1 - LR_FLOOR) * 0.5 * (1 + np.cos(np.pi * t)))


class Block(nn.Module):
    """Pre-norm residual block: x + Drop(GELU(Linear(LN(x)))). Same params as one plain layer."""

    def __init__(self, h, dropout):
        super().__init__()
        self.f = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.GELU(), nn.Dropout(dropout))

    def forward(self, x):
        return x + self.f(x)


class Net(nn.Module):
    def __init__(self, d_in, cfg):
        super().__init__()
        h = cfg["hidden"]
        self.f = nn.Sequential(
            nn.Linear(d_in, h),
            *[Block(h, cfg["dropout"]) for _ in range(cfg["layers"])],
            nn.LayerNorm(h),
            nn.Linear(h, cfg["n_bits"] + cfg.get("maccs", 0)),
        )

    def forward(self, x):
        return self.f(x)


def load_cache(limit=None):
    y = np.load(TRAIN_CACHE / "y.npy")
    is_val = pd.read_parquet(TRAIN_CACHE / "rows.parquet", columns=["is_val"]).is_val.values
    if not limit:
        return np.load(TRAIN_CACHE / "X.npy"), y, is_val, np.arange(len(y))   # float16, ~2 GB
    idx = np.sort(np.random.default_rng(SEED).choice(len(y), min(limit, len(y)), replace=False))
    return np.asarray(np.load(TRAIN_CACHE / "X.npy", mmap_mode="r")[idx]), y[idx], is_val[idx], idx


def fit_frag_weight(net, Xt, FP, lp, gk, y, rows, order, rank, mass, smi, logdens, deadline, bank=None, mbank=None):
    """Robust-likelihood ε, rare-bit shrinkage and fragment-term weight next to LLR + mass term: joint grid argmin (ROBUST_EPS x
    RARE_KAPPA x FRAG_GRID; gk = per-κ bit gains) of the CE of the true structure vs its FRAG_K mass neighbours plus up to FRAG_ISO
    structures within ISO_PPM of its mass (the isomers that crowd DEV3 lists, where the term matters) on held-out val rows, scored
    exactly like score() (Morgan bits only). rows = [(position in Xt, cache row)]. Then, at that ε and κ, the analogue-support
    weight, temperature and neutral-loss share of the cosine with the fragment weight (KNN_ALPHA x KNN_T x KNN_W x FRAG_GRID) on
    the rows the bank search got to; kept only if it lowers the CE. Then, at that α and T, the best-analogue term's weight and
    temperature with knn_w and the fragment weight (KNN_T2 x KNN2_W x KNN_W x FRAG_GRID), again kept only if it lowers the CE.
    Then the same best-analogue term over the consensus-spectrum bank mbank (KNN_T3 x KNN3_W x KNN2_W x FRAG_GRID), likewise.
    Returns (frag_w, κ, ε, knn_w, knn_T, knn_α, knn2_w, knn_T2, knn3_w, knn_T3, rows used, knn rows, knn3 rows, mean list size)."""
    nb_bits = CFG["n_bits"]
    FP, lp = FP[:, :nb_bits], lp[:nb_bits]
    q = torch.sigmoid(lp)                               # the (clamped) prior score() mixes in
    nk = gk.shape[0]
    meta = pd.read_parquet(TRAIN_CACHE / "rows.parquet", columns=["adduct", "ionization_mode"])
    mz_all, it_all = np.load(TRAIN_CACHE / "peaks_mz.npy", mmap_mode="r"), np.load(TRAIN_CACHE / "peaks_int.npy", mmap_mode="r")
    pre_all = np.load(TRAIN_CACHE / "precursor.npy", mmap_mode="r")
    offs = np.array([o for o in range(-FRAG_K // 2, FRAG_K // 2 + 1) if o])
    ms = mass[order]                                    # sorted exact masses: isomers are contiguous
    rng = np.random.default_rng(SEED)
    base, frag, sizes, lists = [], [], [], []
    net.eval()
    for j, (r, orig) in enumerate(rows):
        if j >= 5 and time.time() > deadline:
            break
        t = int(y[r])
        nb = order[np.clip(rank[t] + offs, 0, len(order) - 1)]
        if mass[t] > 0:
            lo, hi = np.searchsorted(ms, mass[t] * (1 - ISO_PPM * 1e-6)), np.searchsorted(ms, mass[t] * (1 + ISO_PPM * 1e-6))
            iso = np.setdiff1d(order[lo:hi], np.r_[nb, t])
            if len(iso) > FRAG_ISO:
                iso = rng.choice(iso, FRAG_ISO, replace=False)
            nb = np.r_[nb, iso]
        nb = np.unique(nb[nb != t])
        same = (FP[torch.from_numpy(nb).to(FP.device)] == FP[t]).all(1).cpu().numpy()   # identical fp can't lose
        cand = np.r_[t, nb[~same]]
        Fc = FP[torch.from_numpy(cand).to(FP.device)].float()
        with torch.no_grad():
            z = net(Xt[r:r + 1].float())[0, :nb_bits].clamp(-LOGIT_CLIP, LOGIT_CLIP)
            pz = torch.sigmoid(z)
            ze = torch.stack([z if e == 0 else torch.logit((1 - e) * pz + e * q) for e in ROBUST_EPS])   # (ε, bits)
            v = ((ze - lp)[:, None, :] * gk[None]).reshape(-1, nb_bits)                                # (ε·κ, bits)
        s = (Fc @ v.T).cpu().numpy().astype(np.float64)   # (cands, ε·κ); float32 on device
        sp = dict(mz=np.asarray(mz_all[orig][mz_all[orig] > 0]), intensity=np.asarray(it_all[orig][mz_all[orig] > 0]),
                  precursor_mz=float(pre_all[orig]), adduct=meta.adduct.iat[orig], ionization_mode=meta.ionization_mode.iat[orig])
        ppm = ppm_error(sp["precursor_mz"], sp["adduct"], np.where(mass[cand] > 0, mass[cand], np.nan))
        if np.isfinite(ppm).any():
            s = s + mass_logdens_of(logdens, ppm)[:, None]
        base.append(s)
        frag.append(np.array([frag_explained(fragment_masses(smi[c]), sp) for c in cand]))
        sizes.append(len(cand))
        lists.append((cand, sp))
    net.train()
    if not base:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0.0
    ce = 0.0
    for b, f in zip(base, frag):                        # (cands, ε·κ, w) per row; ε = κ = 0 (old LLR) wins ties
        m = b[:, :, None] + f[:, None, None] * FRAG_GRID[None, None, :]
        ce = ce + logsumexp(m, 0) - m[0]
    e, i, j = np.unravel_index(int(np.argmin(ce)), (len(ROBUST_EPS), nk, len(FRAG_GRID)))
    w, kw, kt = float(FRAG_GRID[j]), 0.0, 0.0
    knn, knn2, ka, kw2, kt2 = [], [], 0.0, 0.0, 0.0
    t_end = max(deadline, time.time() + KNN_FIT_S)      # its own time: the rows and fit above stay exactly as before
    for cand, sp in lists if bank is not None else []:
        if len(knn) >= 5 and time.time() > t_end:
            break
        hits = bank.search(sp, KNN_ALPHA, KNN_M)        # best first: the first KNN_K are the old hits
        kn = np.zeros((len(KNN_ALPHA), len(cand), len(KNN_T)))
        kn2 = np.zeros((len(KNN_ALPHA), len(cand), len(KNN_T2)))
        if any(len(idx) for idx, _ in hits):
            Fc = FP[torch.from_numpy(cand).to(FP.device)].float().cpu().numpy()
            u = np.unique(np.concatenate([bank.struct[idx] for idx, _ in hits]).astype(np.int64))
            Ru = FP[torch.from_numpy(u).to(FP.device), :nb_bits].float().cpu().numpy()   # each hit structure gathered once
            for a, (idx, cos) in enumerate(hits):
                if len(idx):
                    R = Ru[np.searchsorted(u, bank.struct[idx])]
                    kn[a] = knn_support(Fc, R[:KNN_K], cos[:KNN_K], KNN_T)
                    kn2[a] = knn_best_support(Fc, R, cos, KNN_T2)
        knn.append(kn)
        knn2.append(kn2)
    if knn:
        sel = e * nk + i
        ce2 = 0.0
        for b, f, kn in zip(base, frag, knn):           # (cands, α, T, knn_w, w) per row at the chosen ε, κ
            m = (b[:, sel, None, None, None, None] + kn.transpose(1, 0, 2)[:, :, :, None, None] * KNN_W[None, None, None, :, None]
                 + f[:, None, None, None, None] * FRAG_GRID[None, None, None, None, :])
            ce2 = ce2 + logsumexp(m, 0) - m[0]
        a2, t2, k2, j2 = np.unravel_index(int(np.argmin(ce2)), ce2.shape)
        if KNN_W[k2] > 0 and ce2[a2, t2, k2, j2] < ce2[:, :, 0].min() - 1e-6:
            w, kw, kt, ka = float(FRAG_GRID[j2]), float(KNN_W[k2]), float(KNN_T[t2]), float(KNN_ALPHA[a2])
        ce3 = 0.0                                       # then the best-analogue term: (cands, T2, knn2_w, knn_w, w) at that α, T
        for b, f, kn, kn2 in zip(base, frag, knn, knn2):
            m = (b[:, sel, None, None, None, None] + kn2[a2][:, :, None, None, None] * KNN2_W[None, None, :, None, None]
                 + kn[a2][:, t2, None, None, None, None] * KNN_W[None, None, None, :, None]
                 + f[:, None, None, None, None] * FRAG_GRID[None, None, None, None, :])
            ce3 = ce3 + logsumexp(m, 0) - m[0]
        ref = ce3[0, 0].min() if kw > 0 else ce3[0, 0, 0].min()   # the CE of what stage 2 chose, on the same rows
        t3, q3, k3, j3 = np.unravel_index(int(np.argmin(ce3)), ce3.shape)
        if KNN2_W[q3] > 0 and ce3[t3, q3, k3, j3] < ref - 1e-6:
            w, kw, kw2, kt2 = float(FRAG_GRID[j3]), float(KNN_W[k3]), float(KNN2_W[q3]), float(KNN_T2[t3])
            kt, ka = float(KNN_T[t2]), float(KNN_ALPHA[a2])
    knn3, kw3, kt3 = [], 0.0, 0.0                       # then the best-analogue term over consensus spectra (mbank), at that α
    t_end3 = time.time() + KNN3_FIT_S
    for cand, sp in lists[:len(knn)] if mbank is not None else []:
        if len(knn3) >= 5 and time.time() > t_end3:
            break
        kn3, nq = np.zeros((len(cand), len(KNN_T3))), 0
        for qb, qv, qnb, qnv, neg in merged_queries([sp]):
            idx, cos = mbank.search_vec(qb, qv, qnb, qnv, neg, (float(KNN_ALPHA[a2]),), KNN_M)[0]
            nq += 1
            if len(idx):
                Fc = FP[torch.from_numpy(cand).to(FP.device), :nb_bits].float().cpu().numpy()
                R = FP[torch.from_numpy(mbank.struct[idx].astype(np.int64)).to(FP.device), :nb_bits].float().cpu().numpy()
                kn3 = kn3 + knn_best_support(Fc, R, cos, KNN_T3)
        knn3.append(kn3 / max(nq, 1))
    if knn3:                                            # (cands, T3, knn3_w, knn2_w, w) at the chosen ε, κ, knn_w, T, T2
        ce4 = 0.0
        for b, f, kn, kn2, kn3 in zip(base, frag, knn, knn2, knn3):
            m = (b[:, sel, None, None, None, None] + kw * kn[a2][:, t2, None, None, None, None]
                 + kn3[:, :, None, None, None] * KNN3_W[None, None, :, None, None]
                 + kn2[a2][:, t3, None, None, None, None] * KNN2_W[None, None, None, :, None]
                 + f[:, None, None, None, None] * FRAG_GRID[None, None, None, None, :])
            ce4 = ce4 + logsumexp(m, 0) - m[0]
        t4, q4, k4, j4 = np.unravel_index(int(np.argmin(ce4)), ce4.shape)
        if KNN3_W[q4] > 0 and ce4[t4, q4, k4, j4] < ce4[:, 0].min() - 1e-6:   # vs the best without it on the same rows
            w, kw2, kw3, kt3 = float(FRAG_GRID[j4]), float(KNN2_W[k4]), float(KNN3_W[q4]), float(KNN_T3[t4])
            kt, ka, kt2 = float(KNN_T[t2]), float(KNN_ALPHA[a2]), float(KNN_T2[t3])
    return (w, float(RARE_KAPPA[i]), float(ROBUST_EPS[e]), kw, kt, ka, kw2, kt2, kw3, kt3, len(base), len(knn), len(knn3),
            float(np.mean(sizes)))


def _sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def fit_scorer(net, Xt, FP, lp, y, is_val, row_idx, order, rank, mass, smi, fit_s):
    """Fits made after training, on the finished network: the precursor mass-error density, then the fragment-term
    weight, the rare-bit shrinkage κ and the robust-likelihood ε (given fit_s seconds), then the analogue-support term over a bank
    of training spectra. Returns (mass_logdens, dict(frag_w=[w, κ/N, ε(, knn_w, knn_T, knn_α)], ...)); when the analogue term is used,
    mass_logdens is a dict that also holds the bank (the save in train() stays as it is).
    Code reached only from here and from FPScorer can change without retraining the network (see the module docstring)."""
    mass_logdens = torch.from_numpy(fit_mass_error(mass).astype(np.float32))
    rows = [(r, row_idx[r]) for r in np.random.default_rng(SEED).permutation(np.flatnonzero(is_val))[:FRAG_ROWS]]
    # n = training-row structures carrying each bit: the val true structures are unseen, as DEV3's are. Counts stay float32
    # on the device (MPS has no float64); score() gets the same gain from the stored prior as p / (p + κ/N).
    nb_bits = CFG["n_bits"]
    seen = torch.from_numpy(np.unique(y[~is_val]).astype(np.int64)).to(FP.device)
    n_tr = sum(FP[c, :nb_bits].float().sum(0) for c in seen.split(8192)).cpu().numpy().astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        g = np.where(RARE_KAPPA[:, None] > 0, n_tr / (n_tr + RARE_KAPPA[:, None]), 1.0)
    gk = torch.from_numpy(g.astype(np.float32)).to(FP.device)
    # Analogue bank over every loaded spectrum. The fit searches its training rows only, so val true structures (unseen, like
    # DEV3's) are never a hit's structure; the saved bank keeps the val rows too: more reference structures at scoring time.
    t_bank = time.time()
    full = build_bank(row_idx, y)
    bank = full.subset(~is_val[full.src])
    mbank = merged_bank(bank)                           # consensus spectra of the training structures (score() builds the full one)
    t_bank = time.time() - t_bank
    w, kappa, eps, kw, kt, ka, kw2, kt2, kw3, kt3, n, n_knn, n_knn3, size = fit_frag_weight(
        net, Xt, FP, lp, gk, y, rows, order, rank, mass, smi, mass_logdens.numpy().astype(np.float64), time.time() + fit_s, bank,
        mbank)
    use_bank = kw > 0 or kw2 > 0 or kw3 > 0
    fits = dict(frag_w=[w, kappa / FP.shape[0], eps] + ([kw, kt, ka, kw2, kt2, kw3, kt3] if use_bank else []), rare_kappa=kappa,
                robust_eps=eps, knn_w=kw, knn_t=kt, knn_alpha=ka, knn2_w=kw2, knn_t2=kt2, knn3_w=kw3, knn_t3=kt3, knn_rows=n_knn,
                knn3_rows=n_knn3, bank_rows=bank.n, mbank_rows=mbank.n, saved_bank_rows=full.n, bank_s=round(t_bank, 1),
                frag_rows=n, frag_list=round(size, 1))
    if use_bank:                                        # the full bank rides in model.pt; structures as packed Morgan bits
        u, inv = np.unique(full.struct, return_inverse=True)
        ut = torch.from_numpy(u.astype(np.int64)).to(FP.device)
        packed = np.concatenate([np.packbits(FP[c, :nb_bits].cpu().numpy(), axis=1) for c in ut.split(8192)])
        mass_logdens = dict(logdens=mass_logdens, knn_bins=torch.from_numpy(full.bins.astype(np.int32)),
                            knn_vals=torch.from_numpy(full.vals.astype(np.float16)), knn_neg=torch.from_numpy(full.neg),
                            knn_struct=torch.from_numpy(inv.astype(np.int32)), knn_fp=torch.from_numpy(packed),
                            knn_nl=torch.from_numpy(full.nl.astype(np.int32)))
    return mass_logdens, fits


def train(budget_s, out, device="mps", limit=None, init=None):
    """Setup, the network (trained here, or loaded from the artifact directory `init`), then fit_scorer."""
    torch.manual_seed(SEED)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    X, y, is_val, row_idx = load_cache(limit)
    t_tab = time.time()
    fp, order, rank, mass, smi = structure_table()
    t_tab = time.time() - t_tab
    train_s = FRAG_TRAIN * budget_s              # the rest of the budget is fit_scorer's
    Xt = torch.from_numpy(X).to(device)
    yt = torch.from_numpy(y.astype(np.int64)).to(device)
    FP = torch.from_numpy(fp).to(device)
    d_in = X.shape[1]
    prior = torch.from_numpy(fp.mean(0, dtype=np.float64).astype(np.float32))   # per-bit base rate (CPU)
    lp = torch.logit(prior.clamp(1e-3, 1 - 1e-3)).to(device)            # the same prior term score() uses
    order_t, rank_t = torch.from_numpy(order).to(device), torch.from_numpy(rank).to(device)
    offs = torch.tensor([o for o in range(-RANK_K // 2, RANK_K // 2 + 1) if o], device=device)
    del X, fp                            # the device copies are all we need (saves ~2.7 GB on MPS)
    tr = np.flatnonzero(~is_val)
    va = torch.from_numpy(np.flatnonzero(is_val)[:20_000]).to(device)
    net = Net(d_in, CFG).to(device)
    base_lr, ft = CFG["lr"], bool(FT_INIT) and not init
    if ft:                                   # fine-tune: continue from a trained network at a lower learning rate
        net.load_state_dict(torch.load(FT_INIT, map_location=device)["state"])
        base_lr = FT_LR
    DI = DF = None
    if FT_DECOYS and ISO_W > 0 and not init:
        dz = np.load(FT_DECOYS)
        assert dz["idx"].shape[0] == len(order), "decoys do not match the structure table"
        DI = torch.from_numpy(dz["idx"].astype(np.int64)).to(device)          # (n_structures, D), -1 = none
        DF = torch.from_numpy(dz["fp"]).to(device)                            # (n_decoys, n_bits / 8) packed
        shifts = torch.arange(7, -1, -1, device=device, dtype=torch.uint8)    # np.packbits is big-endian
    opt = torch.optim.Adam(net.parameters(), lr=base_lr, weight_decay=CFG["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(SEED)
    nb_bits = CFG["n_bits"]
    lpm = lp[:nb_bits]                   # ranking and scoring use the Morgan bits only

    def val_loss():                      # Morgan bits only: comparable with the Morgan-only runs
        if len(va) == 0:
            return float("nan")
        net.eval()
        with torch.no_grad():
            total = sum(loss_fn(net(Xt[b].float())[:, :nb_bits], FP[yt[b], :nb_bits].float()).item() * len(b)
                        for b in va.split(4096))
        net.train()
        return total / len(va)

    t0, step, epoch, best, history = time.time(), 0, 0, float("inf"), []
    done = bool(init)
    if init:                                 # a network trained by this same code: load it, train nothing
        net.load_state_dict(torch.load(Path(init) / "model.pt", map_location=device)["state"])
        history.append(dict(epoch=0, step=0, seconds=0.0, val_loss=val_loss(), init=str(init)))
        torch.save({"cfg": CFG, "d_in": d_in, "prior": prior, "state": net.state_dict()}, out / "model.pt")
    while not done:
        perm = torch.from_numpy(rng.permutation(tr)).to(device)
        for b in perm.split(CFG["batch"]):
            for g in opt.param_groups:
                g["lr"] = base_lr * lr_scale((time.time() - t0) / train_s)
            yb = yt[b]
            zf, Tf = net(Xt[b].float()), FP[yb].float()
            z, T = zf[:, :nb_bits], Tf[:, :nb_bits]
            neg = order_t[(rank_t[yb][:, None] + offs).clamp(0, len(order_t) - 1)]   # (B, K) by mass
            Fn = FP[neg, :nb_bits].float()
            s = torch.cat([(T * (z - lpm)).sum(1, keepdim=True),            # score() on true + negatives
                           torch.einsum("bkn,bn->bk", Fn, z - lpm)], 1)
            same = torch.cat([torch.zeros_like(neg[:, :1], dtype=torch.bool),
                              (Fn == T[:, None]).all(-1)], 1)               # identical fp (or self) can't lose
            ce = nn.functional.cross_entropy(s.masked_fill(same, -1e9), torch.zeros_like(yb))
            loss = loss_fn(z, T) + MACCS_AUX * loss_fn(zf[:, nb_bits:], Tf[:, nb_bits:]) + RANK_W * ce
            if DI is not None:                   # the true structure against its PubChem same-mass decoys
                di = DI[yb]
                pk = DF[di.clamp(min=0)]
                Fd = ((pk.unsqueeze(-1) >> shifts) & 1).reshape(pk.shape[0], pk.shape[1], -1)[..., :nb_bits].float()
                bad = (di < 0) | (Fd == T[:, None]).all(-1)
                si = torch.cat([(T * (z - lpm)).sum(1, keepdim=True),
                                torch.einsum("bkn,bn->bk", Fd, z - lpm).masked_fill(bad, -1e9)], 1)
                ok = (~bad).any(1)
                if bool(ok.any()):
                    loss = loss + ISO_W * nn.functional.cross_entropy(si[ok], torch.zeros_like(yb[ok]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % 100 == 0:
                _sync(device)
                if time.time() - t0 > train_s:
                    done = True
                    break
        epoch += 1
        vl = val_loss()
        history.append(dict(epoch=epoch, step=step, seconds=round(time.time() - t0, 1), val_loss=vl))
        if ft or not vl > best:              # fine-tune keeps its last epoch; also saves when val is empty (nan)
            best = vl
            torch.save({"cfg": CFG, "d_in": d_in, "prior": prior, "state": net.state_dict()}, out / "model.pt")
        if time.time() - t0 > train_s:
            done = True
    ck = torch.load(out / "model.pt", map_location=device)
    net.load_state_dict(ck["state"])         # the checkpoint score() uses
    # The fits get what is left of the budget; with a loaded network, the share a trained one leaves them.
    fit_s = (1 - FRAG_TRAIN) * budget_s - 3 if init else t0 + budget_s - 3 - time.time()
    mass_logdens, fits = fit_scorer(net, Xt, FP, lp, y, is_val, row_idx, order, rank, mass, smi, fit_s)
    torch.save(ck | {"mass_logdens": mass_logdens}, out / "model.pt")
    (out / "frag.json").write_text(json.dumps(dict(frag_w=fits["frag_w"], rows=fits["frag_rows"])))
    history[-1].update(**fits, seconds_total=round(time.time() - t0, 1), table_s=round(t_tab, 1),
                       ft=dict(init=ft, decoys=DI is not None, lr=base_lr, iso_w=ISO_W if DI is not None else 0.0))
    (out / "history.json").write_text(json.dumps(history, indent=1))
    return history


class FPScorer:
    name = "ar-fp"

    def __init__(self, artifact, device="cpu"):
        ck = torch.load(Path(artifact) / "model.pt", map_location="cpu")
        self.cfg, self.device = ck["cfg"], device
        p_raw = np.asarray(ck["prior"], np.float32)[:ck["cfg"]["n_bits"]]
        p = p_raw.clip(1e-3, 1 - 1e-3)
        self.logit_prior = np.log(p / (1 - p))
        ml, self.bank = ck.get("mass_logdens"), None
        if isinstance(ml, dict):                            # mass log-density plus the analogue bank
            self.bank = SpecBank(ml["knn_bins"].numpy(), ml["knn_vals"].float().numpy(),   # int32 bins: every cache spectrum
                                 ml["knn_neg"].numpy(), ml["knn_struct"].numpy().astype(np.int64),
                                 ml["knn_nl"].numpy() if "knn_nl" in ml else None)
            self.knn_fp, ml = ml["knn_fp"].numpy(), ml["logdens"]
        self.mass_logdens = np.asarray(ml, np.float64) if ml is not None else None
        fj = Path(artifact) / "frag.json"
        fw = json.loads(fj.read_text())["frag_w"] if fj.exists() else 0.0
        fw = fw if isinstance(fw, list) else [fw]
        self.frag_w, eps = fw[0], (fw[1] if len(fw) > 1 else 0.0)
        self.robust_eps = fw[2] if len(fw) > 2 else 0.0   # p_eff = (1-ε) p + ε prior: caps each bit's negative evidence
        self.knn_w, self.knn_t = (fw[3], fw[4]) if len(fw) > 4 and self.bank is not None else (0.0, 1.0)
        self.knn_alpha = fw[5] if len(fw) > 5 else 0.0     # neutral-loss share of the analogue cosine
        self.knn2_w, self.knn_t2 = (fw[6], fw[7]) if len(fw) > 7 and self.bank is not None else (0.0, 1.0)   # best-analogue term
        self.knn3_w, self.knn_t3 = (fw[8], fw[9]) if len(fw) > 9 and self.bank is not None else (0.0, 1.0)   # ... over consensus spectra
        self.mbank = merged_bank(self.bank) if self.knn3_w > 0 else None
        self.prior = p.astype(np.float64)
        # rare-bit shrinkage n/(n+κ) of each bit's LLR, as p/(p + κ/N) from the stored prior (1 = none)
        self.bit_gain = (p_raw / (p_raw + eps) if eps > 0 else np.ones_like(p_raw)).astype(np.float32)
        self.net = Net(ck["d_in"], self.cfg).to(device)
        self.net.load_state_dict(ck["state"])
        self.net.eval()

    def predict_logit(self, spectra):
        """Per-bit log-odds pooled over this molecule's spectra, each one a piece of evidence."""
        x = torch.from_numpy(np.stack([featurize(s) for s in spectra])).to(self.device)
        with torch.no_grad():
            z = self.net(x)[:, :self.cfg["n_bits"]].clamp(-LOGIT_CLIP, LOGIT_CLIP)   # MACCS outputs are training-only
        return z.mean(0).cpu().numpy().astype(np.float32)

    def predict(self, spectra):
        return 1.0 / (1.0 + np.exp(-self.predict_logit(spectra)))

    def mass_loglik(self, spectra, smiles):
        """Log-density of each candidate's precursor |ppm| error under the training distribution for true structures,
        averaged over spectra with a parseable adduct (0 if none). Unparseable SMILES fall into the widest bin."""
        from rdkit import Chem, RDLogger
        from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
        RDLogger.DisableLog("rdApp.*")
        mols = [Chem.MolFromSmiles(s) for s in smiles]
        M = np.array([CalcExactMolWt(m) if m is not None else np.nan for m in mols])
        terms = []
        for sp in spectra:
            ppm = ppm_error(float(sp.get("precursor_mz") or np.nan), sp.get("adduct"), M)
            if np.isfinite(ppm).any():
                terms.append(mass_logdens_of(self.mass_logdens, ppm))
        return np.mean(terms, 0) if terms else np.zeros(len(smiles))

    def frag_term(self, spectra, smiles):
        """Fraction of each spectrum's fragment intensity explained by the candidate's depth-1 cleavages, mean over spectra."""
        frags = [fragment_masses(s) for s in smiles]
        return np.mean([[frag_explained(f, sp) for f in frags] for sp in spectra], 0)

    def knn_term(self, spectra, F):
        """Weighted analogue support, mean over spectra: knn_w x cosine-weighted Tanimoto of each candidate to the structures of
        the spectrum's KNN_K best-matching reference spectra, plus knn2_w x its best-analogue support over the KNN_M best
        (both leave out the candidate's own fingerprint); plus knn3_w x the best-analogue support over the KNN_M best consensus
        spectra for the molecule's consensus query (once per ion mode, mean over modes)."""
        out = []
        for sp in spectra if self.knn_w > 0 or self.knn2_w > 0 else []:
            idx, cos = self.bank.search(sp, (self.knn_alpha,), KNN_M if self.knn2_w > 0 else KNN_K)[0]
            t = np.zeros(len(F))
            if len(idx):
                R = np.unpackbits(self.knn_fp[self.bank.struct[idx]], axis=1)[:, :F.shape[1]].astype(np.float32)
                if self.knn_w > 0:
                    t = t + self.knn_w * knn_support(F, R[:KNN_K], cos[:KNN_K], [self.knn_t])[:, 0]
                if self.knn2_w > 0:
                    t = t + self.knn2_w * knn_best_support(F, R, cos, [self.knn_t2])[:, 0]
            out.append(t)
        t = np.mean(out, 0) if out else np.zeros(len(F))
        if self.knn3_w > 0:
            t3 = []
            for qb, qv, qnb, qnv, neg in merged_queries(spectra):
                idx, cos = self.mbank.search_vec(qb, qv, qnb, qnv, neg, (self.knn_alpha,), KNN_M)[0]
                if len(idx):
                    R = np.unpackbits(self.knn_fp[self.mbank.struct[idx]], axis=1)[:, :F.shape[1]].astype(np.float32)
                    t3.append(knn_best_support(F, R, cos, [self.knn_t3])[:, 0])
                else:
                    t3.append(np.zeros(len(F)))
            if t3:
                t = t + self.knn3_w * np.mean(t3, 0)
        return t

    def score(self, spectra, candidates):
        if len(candidates) == 0:
            return np.zeros(0)
        F = morgan_fps(candidates.smiles.tolist(), self.cfg["n_bits"]).astype(np.float32)
        z = self.predict_logit(spectra)
        if self.robust_eps > 0:                             # robust bit likelihood: the net is wrong w.p. ε, then the bit follows the prior
            pe = (1 - self.robust_eps) / (1 + np.exp(-z.astype(np.float64))) + self.robust_eps * self.prior
            z = np.log(pe / (1 - pe)).astype(np.float32)
        s = F @ (self.bit_gain * (z - self.logit_prior))    # log-odds of its bits vs the base rate
        if self.mass_logdens is not None:
            s = s + self.mass_loglik(spectra, candidates.smiles.tolist())
        if self.frag_w > 0:
            s = s + self.frag_w * self.frag_term(spectra, candidates.smiles.tolist())
        if self.knn_w > 0 or self.knn2_w > 0 or self.knn3_w > 0:
            s = s + self.knn_term(spectra, F)
        return (s - s.mean()) / (s.std() + 1e-6)            # z-scored: order unchanged, scale comparable


def build_scorer(artifact, device="cpu"):
    return FPScorer(artifact, device)


def smoke():
    """Tiny end-to-end check on training-cache rows only (no DEV data)."""
    with tempfile.TemporaryDirectory() as d:
        h = train(budget_s=3, out=d, device="cpu", limit=2000)
        print({k: h[-1][k] for k in ("frag_w", "frag_rows", "frag_list", "knn_w", "knn_t", "knn_alpha", "knn2_w", "knn_t2",
                                     "knn3_w", "knn_t3", "knn_rows", "knn3_rows", "bank_rows", "mbank_rows", "bank_s",
                                     "seconds_total", "table_s")})
        sc = build_scorer(d, "cpu")
        sc.frag_w = sc.frag_w or 1.0                  # exercise the fragment term even if the tiny fit picks 0
        if sc.bank is None:                           # exercise the analogue term too: a bank of 300 rows over the 10 candidates
            cands = pd.read_parquet(TRAIN_CACHE / "structures.parquet").iloc[:10]
            sc.bank = build_bank(np.arange(300), np.arange(300) % 10)
            sc.knn_fp = np.packbits(morgan_fps(cands.smiles.tolist(), sc.cfg["n_bits"]).astype(np.uint8), axis=1)
            sc.knn_w, sc.knn_t = 1.0, 0.05
        sc.knn_alpha = sc.knn_alpha or 0.35           # exercise the neutral-loss cosine too
        sc.knn2_w, sc.knn_t2 = sc.knn2_w or 1.0, (sc.knn_t2 if sc.knn2_w else 0.03)   # and the best-analogue term
        if sc.mbank is None:                          # and its consensus-spectrum version
            sc.mbank, sc.knn3_w, sc.knn_t3 = merged_bank(sc.bank), 1.0, 0.03
        rows = pd.read_parquet(TRAIN_CACHE / "rows.parquet").iloc[:3]
        mz, it = np.load(TRAIN_CACHE / "peaks_mz.npy", mmap_mode="r"), np.load(TRAIN_CACHE / "peaks_int.npy", mmap_mode="r")
        pre = np.load(TRAIN_CACHE / "precursor.npy", mmap_mode="r")
        spectra = [dict(mz=np.asarray(mz[i][mz[i] > 0]), intensity=np.asarray(it[i][mz[i] > 0], np.float32),
                        precursor_mz=float(pre[i]), adduct=r.adduct, ionization_mode=r.ionization_mode,
                        collision_energy=r.collision_energy) for i, r in enumerate(rows.itertuples())]
        cands = pd.read_parquet(TRAIN_CACHE / "structures.parquet").iloc[:10]
        s = sc.score(spectra, cands)
        assert s.shape == (10,) and np.isfinite(s).all(), s
    print("SMOKE OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--budget", type=float, default=300)
    ap.add_argument("--out")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--init", help="artifact directory whose network to load instead of training one")
    a = ap.parse_args()
    if a.smoke:
        smoke()
    elif a.train:
        h = train(a.budget, a.out, a.device, init=a.init)
        print(json.dumps(h[-1]))
