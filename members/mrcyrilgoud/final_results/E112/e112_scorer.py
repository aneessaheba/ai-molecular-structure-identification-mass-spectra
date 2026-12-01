"""E112 scorer: the E108 fusion with three ideas from the public Kaggle stack, re-implemented here.

    E108 base     z(fp-0158 + rank-0136) + z(analog search E602), over the training library + COCONUT
    prior         the top 60 re-ordered by z(fused) + PRIOR_W x pop, pop = ln(1 + PubChem substances)
                  + ln(1 + PubMed articles) from the public dataset dmitriigluzdov/casmi26-pubchem-popularity-prior
    channel       PubChem structures within 10 ppm that neither the training library nor COCONUT holds, scored by our
                  fingerprint model + 0.15 x pop; the best 5 take ranks 2,4,6,8,10 (1,3,5,7,9 when the first leads
                  the second by 1.0), and none enter when the best library cosine reaches 0.7 (E110)
    dedup         one slot per tautomer-canonical InChIKey14, the identity Kaggle scores

No model of the public stack is used: only its public data (documentation counts and the PubChem tier).
Measured offline in e112_offline.py; settings are E110's and the stack's, not fitted on the holdout.

Used by the Kaggle notebook (casmi-cyril-e112) and by e112_holdout.py:
    scorer = build(model_dir, lib, train_path, tier_root)
    sub = submit(scorer, test_path, lib, out_path)
"""
import importlib
import importlib.abc
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.base import Scorer

PRIOR_W, PRIOR_TOP = 0.10, 60
CH_PPM, CH_FIT, CH_POP, CH_W, CH_N = 10, 300, 200, 0.15, 5
GATE, LEAD = 0.7, 1.0
SLOTS, SLOTS_FIRST = (2, 4, 6, 8, 10), (1, 3, 5, 7, 9)
K = 25


def zscore(scores):
    """E108's standardisation within one list (population std); non-finite scores rank last."""
    s = np.asarray(scores, dtype=float)
    ok = np.isfinite(s)
    if not ok.any():
        return np.zeros(len(s))
    s = np.where(ok, s, s[ok].min())
    sd = s.std()
    return (s - s.mean()) / sd if sd > 0 else np.zeros(len(s))


def _z(x):
    """E110's standardisation (pandas sample std), kept so the prior and the channel match the offline numbers."""
    s = x.std()
    return (x - x.mean()) / (s if s > 0 else 1.0)


# ---------------------------------------------------------------- PubChem tier (public dataset)

def _find(root, name):
    hits = sorted(Path(root).rglob(name))
    if len(hits) != 1:
        raise FileNotFoundError(f'expected one {name} under {root}, found {hits}')
    return hits[0]


class Tier:
    """Memory-mapped PubChem tier, rows sorted by neutral mass: structures from ahmedberatozer/casmi26-pubchem-tier
    (arrays_root), aligned counts from dmitriigluzdov/casmi26-pubchem-popularity-prior (counts_root)."""

    def __init__(self, counts_root, arrays_root=None):
        load = lambda root, n: np.load(_find(root, n), mmap_mode='r')
        a = arrays_root or counts_root
        self.mass, self.off, self.buf = load(a, 'pc_mass.npy'), load(a, 'pc_off.npy'), load(a, 'pc_smiles.npy')
        self.ik14, self.lsid, self.lpmid = (load(counts_root, n) for n in ('pc_ik14.npy', 'pc_lsid.npy', 'pc_lpmid.npy'))
        assert len(self.ik14) == len(self.mass) == len(self.off) - 1, 'tier arrays and counts are not aligned'

    def window(self, mass, ppm=CH_PPM):
        tol = mass * ppm * 1e-6
        lo, hi = np.searchsorted(self.mass, [mass - tol, mass + tol])
        return int(lo), int(hi)

    def smiles(self, rows):
        return [bytes(self.buf[self.off[r]:self.off[r + 1]]).decode() for r in rows]

    def frame(self, lo, hi):
        return pd.DataFrame({'row': np.arange(lo, hi), 'inchikey14': np.asarray(self.ik14[lo:hi]).astype(str),
                             'lsid': np.asarray(self.lsid[lo:hi], np.float32),
                             'lpmid': np.asarray(self.lpmid[lo:hi], np.float32)})


def target_mass(spectra):
    from src.data.spectra import neutral_mass
    m = [neutral_mass(s['precursor_mz'], s['adduct']) for s in spectra]
    m = [x for x in m if np.isfinite(x)]
    return float(np.median(m)) if m else np.nan


def cheap_score(fp, spectra, smiles):
    """The fingerprint scorer without its fragment and analogue terms: fingerprint log-odds and mass error only."""
    names = [k for k in ('frag_w', 'knn_w', 'knn2_w', 'knn3_w') if hasattr(fp, k)]
    keep = {k: getattr(fp, k) for k in names}
    for k in names:
        setattr(fp, k, 0.0)
    try:
        return np.asarray(fp.score(spectra, pd.DataFrame({'smiles': smiles})), float)
    finally:
        for k, v in keep.items():
            setattr(fp, k, v)


class Channel:
    """E110's PubChem channel: the best CH_N proposals outside our pool and the lead of the first over the second."""

    def __init__(self, tier, fp, known):
        self.tier, self.fp, self.known = tier, fp, known

    def proposals(self, spectra):
        mass = target_mass(spectra)
        if not np.isfinite(mass):
            return [], 0.0
        w = self.tier.frame(*self.tier.window(mass))
        w = w[~w.inchikey14.isin(self.known)].drop_duplicates('inchikey14').reset_index(drop=True)
        if not len(w):
            return [], 0.0
        w['pop'] = w.lsid + w.lpmid
        w['smiles'] = self.tier.smiles(w.row.values)
        w['s1'] = cheap_score(self.fp, spectra, w.smiles.tolist())
        pick = set(w.nlargest(CH_FIT, 's1').index) | set(w.nlargest(CH_POP, 'pop').index)
        short = w.loc[sorted(pick)].copy()
        # The scorer standardises over the rows it is given; that is affine, so scoring the shortlist alone gives
        # the same z as E110, which scored it together with the pool.
        short['s2'] = np.asarray(self.fp.score(spectra, short[['smiles']]), float)
        short['S'] = _z(short.s2) + CH_W * short['pop']
        short = short.sort_values('S', ascending=False)
        s = short.S.values
        return short.smiles.head(CH_N).tolist(), float(s[0] - s[1]) if len(s) > 1 else 9.0


# ---------------------------------------------------------------- the scorer

class E112Scorer(Scorer):
    name = 'e112'

    def __init__(self, pair, analog, pop, channel=None, prior=PRIOR_W, dedup=True):
        """pair: autoresearch CombinedScorer with the COCONUT table; analog: Vrishin's AnalogSearchScorer;
        pop: Series InChIKey14 -> documentation score; channel: Channel or None."""
        self.pair, self.analog, self.pop, self.channel = pair, analog, pop, channel
        self.prior, self.dedup = prior, dedup
        self._props, self._keys = {}, {}

    def _proposals(self, spectra):
        k = id(spectra)
        if k not in self._props:
            self._props = {k: self.channel.proposals(spectra) if self.channel is not None else ([], 0.0)}
        return self._props[k]

    def extra_candidates(self, spectra):
        return list(self.pair.extra_candidates(spectra)) + list(self._proposals(spectra)[0])

    def _tkey(self, smiles):
        if smiles not in self._keys:
            from src.evaluation.metric import smiles_to_ik14
            try:
                self._keys[smiles] = smiles_to_ik14(smiles, tautomer=True)
            except Exception:
                self._keys[smiles] = None
            if len(self._keys) > 200_000:
                self._keys.clear()
        return self._keys[smiles]

    def order(self, spectra, candidates):
        """Labels of `candidates`, best first."""
        prop_smiles, lead = self._proposals(spectra)
        is_prop = (candidates.smiles.isin(set(prop_smiles)) & (candidates.n_spectra == 0)).values
        base = candidates[~is_prop]
        order = []
        if len(base):
            fused = zscore(self.pair.score(spectra, base)) + zscore(self.analog.score(spectra, base))
            b = base.assign(fused=fused).sort_values(['fused', 'n_spectra'], ascending=False, kind='stable')
            b = b.drop_duplicates('inchikey14')
            if self.prior:
                head, tail = b.iloc[:PRIOR_TOP].copy(), b.iloc[PRIOR_TOP:]
                head['S'] = _z(head.fused) + self.prior * head.inchikey14.map(self.pop).fillna(0.0).values
                b = pd.concat([head.sort_values('S', ascending=False, kind='stable'), tail])
            order = list(b.index)
        props = []
        if is_prop.any() and (not len(base) or float(base.cosine.max()) < GATE):
            p = candidates[is_prop]
            rank_of = {s: i for i, s in enumerate(prop_smiles)}
            props = list(p.assign(o=p.smiles.map(rank_of)).sort_values('o').index)
        slots = set((SLOTS_FIRST if lead >= LEAD else SLOTS)[:len(props)])
        merged, pos = [], 1
        while order or props:
            merged.append(props.pop(0) if props and (pos in slots or not order) else order.pop(0))
            pos += 1
        if self.dedup:
            keep, rest, seen = [], [], set()
            for label in merged:
                if len(keep) >= K:
                    rest.append(label)
                    continue
                key = self._tkey(candidates.at[label, 'smiles'])
                if key is not None and key in seen:
                    rest.append(label)
                    continue
                if key is not None:
                    seen.add(key)
                keep.append(label)
            merged = keep + rest
        return merged

    def score(self, spectra, candidates):
        final = np.full(len(candidates), -1e9)
        where = {label: i for i, label in enumerate(candidates.index)}
        for r, label in enumerate(self.order(spectra, candidates)):
            final[where[label]] = -float(r)
        return final


# ---------------------------------------------------------------- building it

OLD_AR = 'members.mrcyrilgoud.autoresearch'


class _OldName(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Resolves members.mrcyrilgoud.autoresearch[.x] to the installed module autoresearch[.x] (not a second copy).
    Experiment files saved before the autoresearch harness moved repos still import it by that name; on Kaggle the
    parent packages `members` and `members.mrcyrilgoud` do not exist, so empty ones stand in."""
    PARENTS = ('members', 'members.mrcyrilgoud')

    def __init__(self):
        self.specs = {}

    def find_spec(self, name, path=None, target=None):
        if name in self.PARENTS:
            return importlib.util.spec_from_loader(name, self, is_package=True)
        if name == OLD_AR or name.startswith(OLD_AR + '.'):
            return importlib.util.spec_from_loader(name, self, is_package=name == OLD_AR)
        return None

    def create_module(self, spec):
        if spec.name in self.PARENTS:
            return None
        module = importlib.import_module('autoresearch' + spec.name[len(OLD_AR):])
        self.specs[module.__name__] = module.__spec__
        return module

    def exec_module(self, module):
        if module.__name__ in self.specs:
            module.__spec__ = self.specs[module.__name__]   # the import system set it to the alias's spec


def alias_old_package():
    """Install the alias unless the old name already imports (locally lb_proxy provides it)."""
    try:
        importlib.import_module(OLD_AR + '.config')
    except ModuleNotFoundError:
        sys.meta_path.insert(0, _OldName())
        importlib.import_module(OLD_AR + '.config')


def analog_matrices(lib, check_rows=200):
    """Vrishin's analog index ({mode: (csr, row ids)}), vectorised; sampled rows checked against his builder."""
    import model_analog_coconut as V
    from scipy.sparse import coo_matrix, diags
    out = {}
    for mode in sorted({str(x) for x in lib.meta.ionization_mode.dropna().unique()}):
        row_ids = np.flatnonzero(lib.meta.ionization_mode.astype(str).values == mode)
        starts, lens = lib.pstart[row_ids], lib.plen[row_ids]
        rows = np.repeat(np.arange(len(row_ids)), lens)
        src = np.repeat(starts - (np.cumsum(lens) - lens), lens) + np.arange(int(lens.sum()))
        col = (lib.mz[src] / V.BIN_SIZE).astype(int)
        ok = (col >= 0) & (col < int(V.MAX_MZ / V.BIN_SIZE))
        m = coo_matrix((lib.inten[src][ok].astype(np.float32), (rows[ok], col[ok])),
                       shape=(len(row_ids), int(V.MAX_MZ / V.BIN_SIZE)), dtype=np.float32).tocsr()
        m.sum_duplicates()
        norms = np.sqrt(np.asarray(m.multiply(m).sum(1)).ravel())
        m = (diags(np.where(norms > 0, 1.0 / np.maximum(norms, 1e-30), 0.0).astype(np.float32)) @ m).tocsr()
        out[mode] = (m.astype(np.float32), row_ids.astype(np.int64))
    rng = np.random.default_rng(0)
    for mode, (m, rows) in out.items():
        for i in rng.choice(len(rows), size=min(check_rows, len(rows)), replace=False):
            ref = V._normalised_sparse_row(*lib.peaks(int(rows[i]))).toarray().ravel()
            diff = float(np.abs(m[i].toarray().ravel() - ref).max())
            assert diff <= 1e-5, f'analog matrix row {i} ({mode}) differs from the original builder by {diff}'
    return out


def analog_scorer(lib):
    import model_analog_coconut as V

    class AnalogScorer(V.AnalogSearchScorer):
        """His AnalogSearchScorer with score() unchanged, over the prebuilt index and without a table of its own."""

        def __init__(self, lib, matrices):   # his __init__ would rebuild the index row by row
            self.top_k, self.baseline_weight, self._coconut = V.TOP_K, 0.0, None
            self.lib, self.matrices, self.name = lib, matrices, 'analog-search'

    return AnalogScorer(lib, analog_matrices(lib))


def load_pop(tier_root):
    pool = pd.read_csv(_find(tier_root, 'pool_popularity.csv'), usecols=['inchikey14', 'pop'])
    return pool.groupby('inchikey14')['pop'].max()


def build(model_dir, lib, train_path, tier_root, tier_arrays=None, rank_run=None, prior=PRIOR_W, dedup=True,
          channel=True, log=print):
    """E112Scorer from the packaged pair (model_dir), a ReferenceLibrary and the two public PubChem datasets
    (tier_root: documentation counts; tier_arrays: the mass-sorted structures, default the same folder)."""
    import pyarrow.parquet as pq
    from autoresearch.kaggle_scorer import build as build_pair
    t0 = time.time()
    alias_old_package()
    pair = build_pair(model_dir, rank_run, use_database=True)
    log(f'pair loaded ({time.time() - t0:.0f}s)')
    analog = analog_scorer(lib)
    log(f'analog index built and checked ({time.time() - t0:.0f}s): '
        + ', '.join(f'{m} {x.shape[0]}' for m, (x, _) in analog.matrices.items()))
    pop = load_pop(tier_root)
    log(f'documentation prior: {len(pop)} structures ({time.time() - t0:.0f}s)')
    ch = None
    if channel:
        train = set(pq.read_table(train_path, columns=['inchikey14']).column(0).unique().to_pylist())
        ch = Channel(Tier(tier_root, tier_arrays), pair.fp, train | set(pair.db.inchikey14))
        log(f'PubChem channel: {len(ch.tier.mass)} tier structures, {len(ch.known)} known ({time.time() - t0:.0f}s)')
    return E112Scorer(pair, analog, pop, ch, prior, dedup)


def submit(scorer, test_path, lib, out_path, ppm=15, log=print, limit=None):
    """src.evaluation.validate.make_submission with one shared ReferenceLibrary and progress lines."""
    from src.evaluation.validate import rank
    from src.models.library_search import candidate_table, prepare_queries
    test = pd.read_parquet(test_path)
    queries = prepare_queries(test)
    mols = list(test.molecule_id.drop_duplicates())[:limit]
    rows, t0 = [], time.time()
    for i, mol in enumerate(mols):
        ranked = rank(scorer, queries[mol], candidate_table(lib, queries[mol], ppm=ppm))
        smiles = list(ranked.drop_duplicates('inchikey14').smiles[:K]) or ['CCO']
        rows.append({'molecule_id': mol, 'smiles': ';'.join(smiles)})
        if (i + 1) % 25 == 0 or i + 1 == len(mols):
            log(f'{i + 1}/{len(mols)} molecules, {time.time() - t0:.0f}s')
    sub = pd.DataFrame(rows)
    sub.to_csv(out_path, index=False)
    return sub
