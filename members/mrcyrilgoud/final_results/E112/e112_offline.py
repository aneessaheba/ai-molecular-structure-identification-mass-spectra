"""E112 offline: which public-stack pieces help the base fusion on the 250 holdout molecules.

Re-ranks saved scores only; no model runs. Inputs:
  E108/candidate_scores.csv   every holdout candidate with the base fusion's score (Colab run), both conditions
  E108/per_molecule.csv       that run's own ranks, to check the base is rebuilt exactly
  E110/rows_holdout_*.parquet PubChem channel rows for fp-0158 (proposals outside our pool)
  pool_popularity.csv         public documentation counts (dmitriigluzdov/casmi26-pubchem-popularity-prior)

Pieces: tautomer-exact dedup, documentation prior z(score) + w x pop over the top 60, PubChem channel (E110 rule).
The prior is scored twice: as is (holdout truths are well documented, so optimistic) and with each truth's pop set
to the median pop of its own list's other candidates (no documentation advantage, pessimistic).
Kaggle's matching rule, test-matched weights, w1/w2 from lb_proxy's calibration; paired bootstrap against the base.

Run from the repo root:  .venv/bin/python -m members.mrcyrilgoud.personal_work.e112_offline
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from members.mrcyrilgoud.personal_work import e110_proxy as C
from members.mrcyrilgoud.personal_work import lb_proxy as P

HERE = Path(__file__).resolve().parent
OUT = HERE / 'E112'
POP = P.REPO / 'data/external/pubchem_tier/pool_popularity.csv'
TOP = 60                      # the stack re-orders its top 60 with the prior
WEIGHTS = (0.05, 0.10, 0.15, 0.25)
SHARES = (0.10, 0.20, 0.30)


def load():
    import os
    c = pd.read_csv(os.environ.get('E112_SCORES', HERE / 'E108/candidate_scores.csv'))   # E114 swaps in other pairs
    per = pd.read_csv(HERE / 'E108/per_molecule.csv')
    labels = pq.read_table(P.TRAIN_PATH, columns=['inchikey14', 'normalized_smiles'],
                           filters=[('ingest_lib', '=', 'enveda-np-examples')]).to_pandas().drop_duplicates('inchikey14')
    truths = dict(zip(labels.inchikey14, labels.normalized_smiles))
    _, hrows = C.E._load('holdout')
    props = C.proposals_by_molecule(hrows)
    keys = P.TautomerKeys()
    keys.add(list(c.smiles.unique()) + list(truths.values()) + [s for sm, _ in props.values() for s in sm])
    c['tkey'] = c.smiles.map(keys.keys)
    pop = pd.read_csv(POP, usecols=['inchikey14', 'pop']).groupby('inchikey14')['pop'].max()
    c['pop'] = c.inchikey14.map(pop)
    truth_key = {m: keys[s] for m, s in truths.items()}
    props = {m: ([keys[s] for s in sm], lead) for m, (sm, lead) in props.items()}
    return c, per, truth_key, props


def _z(x):
    s = x.std()
    return (x - x.mean()) / (s if s > 0 else 1.0)


def order(g, prior=None, pessimistic=False, truth=None, truth_pop=None):
    """Candidates best first: fused score, one row per InChIKey14 (as make_submission writes), then the prior.
    pessimistic: the truth's pop becomes its list's median; truth_pop: the truth's pop becomes this value."""
    g = g.sort_values(['fused', 'n_spectra'], ascending=False, kind='stable').drop_duplicates('inchikey14')
    if prior:
        head, tail = g.iloc[:TOP].copy(), g.iloc[TOP:]
        pop = head['pop'].fillna(0.0)
        is_t = (head.tkey == truth).values
        if pessimistic and is_t.any() and (~is_t).any():
            pop = pop.where(~is_t, float(pop[~is_t].median()))
        elif truth_pop is not None:
            pop = pop.where(~is_t, float(truth_pop))
        head['S'] = _z(head.fused) + prior * pop
        g = pd.concat([head.sort_values('S', ascending=False, kind='stable'), tail])
    return g


def final_rank(g, truth, dedup=False, channel=None):
    """1-based rank of the truth in the 25 guesses (0 if absent), Kaggle identity."""
    base = list(g.tkey)
    merged = base
    if channel is not None:
        prop_keys, lead = channel
        props = [] if float(g.cosine.max()) >= C.GATE else list(prop_keys)
        slots = set((C.SLOTS_FIRST if lead >= C.LEAD else C.SLOTS)[:len(props)])
        merged, pos, b = [], 1, list(base)
        while b or props:
            merged.append(props.pop(0) if props and (pos in slots or not b) else b.pop(0))
            pos += 1
    if dedup:
        seen, out = set(), []
        for k in merged:
            if k is None or (isinstance(k, float) and np.isnan(k)) or k not in seen:
                out.append(k)
                if isinstance(k, str):
                    seen.add(k)
        merged = out
    for i, k in enumerate(merged[:P.K], start=1):
        if isinstance(k, str) and k == truth:
            return i
    return 0


def variants():
    v = {'base fusion': {}, 'tautomer dedup': dict(dedup=True), 'PubChem channel': dict(channel=True)}
    for w in WEIGHTS:
        v[f'prior {w:.2f}'] = dict(prior=w)
        v[f'prior {w:.2f} pessimistic'] = dict(prior=w, pessimistic=True)
    v['prior 0.15 + dedup'] = dict(prior=0.15, dedup=True)
    v['prior 0.15 + dedup + channel'] = dict(prior=0.15, dedup=True, channel=True)
    v['prior 0.15 pess. + dedup + channel'] = dict(prior=0.15, pessimistic=True, dedup=True, channel=True)
    v['dedup + channel'] = dict(dedup=True, channel=True)
    v['E112: prior 0.10 + dedup + channel'] = dict(prior=0.10, dedup=True, channel=True)
    v['E112, truth pop at list median'] = dict(prior=0.10, pessimistic=True, dedup=True, channel=True)
    return v


def truth_populations():
    """pop of true structures from other populations: DEV3 molecules of each public library whose structure is in
    COCONUT (measured compounds, not the synthetic enveda-180), and random COCONUT natural products."""
    import pickle
    dev = pickle.load(open(P.REPO / 'data/processed/autoresearch/dev.pkl', 'rb'))
    pool = pd.read_csv(POP, usecols=['inchikey14', 'pop', 'np_coconut'])
    pop = pool.groupby('inchikey14')['pop'].max()
    t = pd.DataFrame([(m['true_key'], m['lib']) for m in dev['dev3'] if m['true_in_db'] and m['lib'] != 'enveda-180'],
                     columns=['ik', 'lib']).drop_duplicates('ik')
    t['pop'] = t.ik.map(pop).fillna(0.0)
    out = {'public libraries pooled': t['pop'].values}
    for lib in ('gnps', 'pluskal_ms2', 'spectraverse', 'massbank'):
        out[lib] = t.loc[t.lib == lib, 'pop'].values
    out['random COCONUT NP'] = pool.loc[pool.np_coconut > 0, 'pop'].sample(5000, random_state=0).fillna(0.0).values
    out['holdout truths (as is)'] = None
    return out


def resampled(groups, truth_key, mols, wv, w1, w2, base, draws=10):
    """Proxy change of the prior when each truth's pop is drawn from another population (mean over draws)."""
    lines = ['Prior with each truth\'s pop drawn from another population (mean of %d draws; proxy change vs base):' % draws]
    for name, pops in truth_populations().items():
        res = []
        for w in (0.10, 0.15):
            ds = []
            for seed in range(draws if pops is not None else 1):
                rng = np.random.default_rng(seed)
                tp = {m: (rng.choice(pops) if pops is not None else None) for m in mols.index}
                x = {cond: np.array([1.0 / r if (r := final_rank(order(groups[m, cond], w, truth=truth_key[m], truth_pop=tp[m]),
                                                                    truth_key[m])) else 0.0 for m in mols.index])
                     for cond in P.CONDITIONS}
                ds.append(P.proxy_score(wv @ (x['class1'] - base['class1']), wv @ (x['class2'] - base['class2']), w1, w2))
            res.append(f'w {w:.2f}: {np.mean(ds):+.4f}')
        med = float(np.median(pops)) if pops is not None else float('nan')
        n = len(pops) if pops is not None else 250
        lines.append(f'  {name:26s} n {n:5d}  median pop {med:5.2f}   ' + '   '.join(res))
    return lines


def main():
    OUT.mkdir(exist_ok=True)
    cal = json.loads(P.CALIBRATION.read_text())
    w1, w2 = cal['w1'], cal['w2']
    c, per, truth_key, props = load()
    mols = per[per.condition == 'class1'].set_index('molecule')
    weights = pd.Series(P.spectra_weights(mols.n_query.values), index=mols.index)
    groups = {k: g for k, g in c.groupby(['molecule', 'condition'])}
    lines = [f'E112 offline, 250 holdout molecules; Kaggle rule, test-matched weights, w1 {w1:.3f} / w2 {w2:.3f}',
             f'pop known for {c["pop"].notna().mean():.1%} of candidate rows; truth rows {c.loc[c.is_true, "pop"].notna().mean():.1%}']
    # check: the base rebuilds the saved run's own ranks
    rebuilt = {(m, cond): final_rank(order(g), truth_key[m]) for (m, cond), g in groups.items()}
    saved = per.set_index(['molecule', 'condition']).fused_kaggle.fillna(0).astype(int)
    agree = sum(rebuilt[k] == saved[k] for k in saved.index)
    lines.append(f'base rebuilt: {agree} of {len(saved)} ranks equal the saved base-fusion run\'s fused_kaggle')
    rows, rr = [], {}
    for name, opt in variants().items():
        r = {}
        for (m, cond), g in groups.items():
            gg = order(g, opt.get('prior'), opt.get('pessimistic', False), truth_key[m])
            ch = props.get(m, ([], 0.0)) if opt.get('channel') else None
            r[m, cond] = final_rank(gg, truth_key[m], opt.get('dedup', False), ch)
        rr[name] = {cond: np.array([1.0 / r[m, cond] if r[m, cond] else 0.0 for m in mols.index]) for cond in P.CONDITIONS}
    base = rr['base fusion']
    wv = weights.values
    for name, x in rr.items():
        c1, c2 = wv @ x['class1'], wv @ x['class2']
        d1, d2 = x['class1'] - base['class1'], x['class2'] - base['class2']
        delta = P.proxy_score(wv @ d1, wv @ d2, w1, w2)
        lo, hi = P.bootstrap_interval(d1, d2, wv, w1, w2) if name != 'base fusion' else (0.0, 0.0)
        rows.append(dict(variant=name, class1=c1, class2=c2, proxy=P.proxy_score(c1, c2, w1, w2), delta=delta, lo=lo, hi=hi,
                         moved_up=int(((d1 > 1e-12) | (d2 > 1e-12)).sum()), moved_down=int(((d1 < -1e-12) | (d2 < -1e-12)).sum())))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / 'variants.csv', index=False)
    gain = json.loads((HERE / 'E110/proxy_fp-0158+rank-0136.json').read_text())['dev']['gain']
    lines.append('')
    lines.append(t.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    lines.append('')
    lines.append(f'Extended proxy (+ share x {gain:.3f}, the channel\'s gain per test molecule outside our pool, E110 DEV):')
    for name in [n for n in rr if 'channel' in n]:
        p = t.set_index('variant').proxy[name]
        lines.append(f'  {name:36s} ' + '  '.join(f'{s:.0%}: {p + s * gain:.3f}' for s in SHARES))
    lines.append('')
    lines += resampled(groups, truth_key, mols, wv, w1, w2, base)
    text = '\n'.join(lines)
    (OUT / 'offline.txt').write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
