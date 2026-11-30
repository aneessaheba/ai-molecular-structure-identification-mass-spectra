"""E114 step 4: paired comparison of E112 built on each network (fp-0158, decoy fine-tune, control fine-tune).

Reads E114/holdout/<run>_candidate_scores.csv (e114_holdout.py, same machine) and each run's E110 channel rows.
Per molecule and condition: the base (E108 fusion) rank and E112's rank (prior 0.10, dedup, channel), and E112 with
each truth's documentation set to its list's median (no documentation advantage). Kaggle rule, test-matched weights,
w1/w2 from lb_proxy; paired bootstrap over molecules against fp-0158. Writes E114/compare.txt.

Run from the repo root:  .venv/bin/python -m members.mrcyrilgoud.personal_work.e114_compare
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from members.mrcyrilgoud.personal_work import e110_pubchem_channel as E
from members.mrcyrilgoud.personal_work import e112_offline as O
from members.mrcyrilgoud.personal_work import lb_proxy as P

HERE = Path(__file__).resolve().parent
RUNS = ('fp-0158', 'fp-e114-decoys', 'fp-e114-control')
SETTINGS = {'E108 base': {}, 'E112': dict(prior=0.10, dedup=True, channel=True),
            'E112, truth pop at list median': dict(prior=0.10, pessimistic=True, dedup=True, channel=True)}


def ranks(run):
    os.environ['E112_SCORES'] = str(HERE / 'E114' / 'holdout' / f'{run}_candidate_scores.csv')
    E.OUT = HERE / 'E110' if run == 'fp-0158' else HERE / 'E110' / run
    c, per, tk, props = O.load()
    out = {}
    for (m, cond), g in c.groupby(['molecule', 'condition']):
        for name, opt in SETTINGS.items():
            gg = O.order(g, opt.get('prior'), opt.get('pessimistic', False), tk[m])
            ch = props.get(m, ([], 0.0)) if opt.get('channel') else None
            out[name, m, cond] = O.final_rank(gg, tk[m], opt.get('dedup', False), ch)
    return out, per


def main():
    cal = json.loads(P.CALIBRATION.read_text())
    w1, w2 = cal['w1'], cal['w2']
    res, per = {}, None
    for run in RUNS:
        res[run], per = ranks(run)
    mols = per[per.condition == 'class1'].set_index('molecule')
    names, wv = list(mols.index), P.spectra_weights(mols.n_query.values)
    rr = lambda r, s, cond: np.array([1.0 / r[s, m, cond] if r[s, m, cond] else 0.0 for m in names])
    lines = [f'E114: E112 on each network, 250 holdout molecules, Kaggle rule, test-matched weights, '
             f'w1 {w1:.3f} / w2 {w2:.3f}; delta vs fp-0158, paired 95% bootstrap', '']
    for s in SETTINGS:
        lines.append(s)
        base = {cond: rr(res['fp-0158'], s, cond) for cond in P.CONDITIONS}
        for run in RUNS:
            x = {cond: rr(res[run], s, cond) for cond in P.CONDITIONS}
            c1, c2 = wv @ x['class1'], wv @ x['class2']
            d1, d2 = x['class1'] - base['class1'], x['class2'] - base['class2']
            delta = P.proxy_score(wv @ d1, wv @ d2, w1, w2)
            ci = P.bootstrap_interval(d1, d2, wv, w1, w2) if run != 'fp-0158' else (0.0, 0.0)
            lines.append(f'  {run:16s} Class 1 {c1:.4f}  Class 2 {c2:.4f}  proxy {P.proxy_score(c1, c2, w1, w2):.4f}  '
                         f'delta {delta:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]')
        lines.append('')
    text = '\n'.join(lines)
    (HERE / 'E114' / 'compare.txt').write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
