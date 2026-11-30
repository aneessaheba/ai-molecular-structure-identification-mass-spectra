"""Expected public LB for E112 v5 (fp-e114-decoys + rank-0136, prior 0.10, dedup, channel).

Per holdout molecule reciprocal ranks under three documentation assumptions, then a public-board simulation
(124 molecules; Class 1 with prob w1, Class 2 with prob w2, outside our pool but reachable through PubChem with
prob `share` -> a channel reciprocal rank drawn from the 424 DEV molecules, else 0)."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path('/Users/cyrilgoud/Desktop/repos/personal/ai-molecular-structure-identification-mass-spectra')
sys.path.insert(0, str(REPO))
os.chdir(REPO)
from members.mrcyrilgoud.personal_work import e110_pubchem_channel as E
from members.mrcyrilgoud.personal_work import e112_offline as O
from members.mrcyrilgoud.personal_work import lb_proxy as P

HERE = REPO / 'members/mrcyrilgoud/personal_work'
RUN = 'fp-e114-decoys'
os.environ['E112_SCORES'] = str(HERE / 'E114' / 'holdout' / f'{RUN}_candidate_scores.csv')
E.OUT = HERE / 'E110' / RUN

cal = json.loads(P.CALIBRATION.read_text())
w1, w2 = cal['w1'], cal['w2']
c, per, tk, props = O.load()
mols = per[per.condition == 'class1'].set_index('molecule')
wv = P.spectra_weights(mols.n_query.values)
groups = {k: g for k, g in c.groupby(['molecule', 'condition'])}


def rr(prior=None, pessimistic=False, truth_pop=None, dedup=True, channel=True):
    out = {}
    for cond in P.CONDITIONS:
        v = []
        for m in mols.index:
            g = O.order(groups[m, cond], prior, pessimistic, tk[m], None if truth_pop is None else truth_pop[m])
            r = O.final_rank(g, tk[m], dedup, props.get(m, ([], 0.0)) if channel else None)
            v.append(1.0 / r if r else 0.0)
        out[cond] = np.array(v)
    return out


variants = {'base fusion (no prior/channel/dedup)': rr(dedup=False, channel=False),
            'E112 as measured (holdout documentation)': rr(0.10)}
pops = O.truth_populations()
for name in ('public libraries pooled', 'random COCONUT NP'):
    draws = []
    for seed in range(10):
        rng = np.random.default_rng(seed)
        draws.append(rr(0.10, truth_pop={m: rng.choice(pops[name]) for m in mols.index}))
    variants[f'E112, truth documentation like {name}'] = {k: np.mean([d[k] for d in draws], 0) for k in P.CONDITIONS}
variants['E112, truth pop at list median'] = rr(0.10, pessimistic=True)

# channel reciprocal rank per DEV molecule (E112 rule; lead unknown here, so slots 2,4,6,8,10, i.e. slightly low)
dev = pd.read_csv(HERE / 'E110' / RUN / 'dev_per_molecule.csv')
slot = {1: 2, 2: 4, 3: 6, 4: 8, 5: 10}
ch = np.array([1.0 / slot[r] if (l < 0.7 and r in slot) else 0.0 for r, l in zip(dev.rank_015, dev.lib_max)])
np_like = dev.lib.isin(['gnps', 'pluskal_ms2', 'spectraverse']).values
print(f'w1 {w1:.3f} / w2 {w2:.3f}; DEV channel rr (slots 2..10 only): all {ch.mean():.3f}, NP-like {ch[np_like].mean():.3f} '
      f'(E110 with rank-1 promotion: 0.308 / 0.233)')

rng = np.random.default_rng(0)
N, NP = 20000, P.PUBLIC_MOLECULES
p = wv / wv.sum()


def sim(x, share, chan):
    idx = rng.choice(len(p), size=(N, NP), p=p)
    u = rng.random((N, NP))
    cidx = rng.integers(0, len(chan), (N, NP))
    d = np.where(u < w1, x['class1'][idx], np.where(u < w1 + w2, x['class2'][idx],
                 np.where(u < w1 + w2 + share, chan[cidx], 0.0))).mean(1)
    return d.mean(), *np.percentile(d, [2.5, 97.5])


print('\nproxy (no out-of-pool credit) and public-board 95% range, 124 molecules:')
for name, x in variants.items():
    c1, c2 = wv @ x['class1'], wv @ x['class2']
    m, lo, hi = sim(x, 0.0, ch)
    print(f'  {name:52s} C1 {c1:.3f} C2 {c2:.3f} proxy {P.proxy_score(c1, c2, w1, w2):.3f}  public {lo:.3f}-{hi:.3f}')

print('\nwith out-of-pool share s (truth outside train+COCONUT, in PubChem), channel rr drawn from DEV (all / NP-like):')
scale_all, scale_np = 0.308 / ch.mean(), 0.233 / ch[np_like].mean()
for name in ('E112, truth documentation like public libraries pooled', 'E112, truth documentation like random COCONUT NP'):
    x = variants[name]
    print(f'  {name}')
    for s in (0.0, 0.1, 0.2, 0.3, 0.4):
        a = sim(x, s, np.clip(ch * scale_all, 0, 1))
        b = sim(x, s, np.clip(ch[np_like] * scale_np, 0, 1))
        print(f'    s {s:.1f}: all-lib gain  mean {a[0]:.3f} [{a[1]:.3f}, {a[2]:.3f}]   NP-like gain  mean {b[0]:.3f} [{b[1]:.3f}, {b[2]:.3f}]')

e106 = pd.read_csv(HERE / 'lb_proxy_results' / 'autoresearch_fp-0153_rank-0128_db.csv') if (HERE / 'lb_proxy_results' / 'autoresearch_fp-0153_rank-0128_db.csv').exists() else None
print('\nE106 for reference: proxy 0.267, public 0.291; calibration residuals on DB submissions: E106 -0.024, E602 +0.029, E107 +0.005')

# paired with E106 on the same public draws: E112 public ~ 0.291 + delta
e106 = e106.set_index('molecule').loc[mols.index]
x106 = {'class1': np.nan_to_num(1.0 / e106.class1_kaggle.values).clip(0), 'class2': np.nan_to_num(1.0 / e106.class2_kaggle.values).clip(0)}
x106 = {k: np.where(np.isfinite(v), v, 0.0) for k, v in x106.items()}
print(f'E106 rebuilt proxy {P.proxy_score(wv @ x106["class1"], wv @ x106["class2"], w1, w2):.3f}')
print('\npaired delta vs E106 on the same 124 public molecules (E106 gets 0 outside the pool); 0.291 + delta:')
for name in ('E112 as measured (holdout documentation)', 'E112, truth documentation like public libraries pooled',
             'E112, truth documentation like random COCONUT NP'):
    x = variants[name]
    for s in (0.0, 0.2, 0.4):
        idx = rng.choice(len(p), size=(N, NP), p=p)
        u = rng.random((N, NP))
        chan = np.clip(ch[np_like] * scale_np, 0, 1)
        cv = chan[rng.integers(0, len(chan), (N, NP))]
        a = np.where(u < w1, x['class1'][idx], np.where(u < w1 + w2, x['class2'][idx], np.where(u < w1 + w2 + s, cv, 0.0))).mean(1)
        b = np.where(u < w1, x106['class1'][idx], np.where(u < w1 + w2, x106['class2'][idx], 0.0)).mean(1)
        d = a - b
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f'  {name:52s} s {s:.1f}: delta {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  P(delta>0) {np.mean(d > 0):.2f}  -> {0.291 + d.mean():.3f}')
