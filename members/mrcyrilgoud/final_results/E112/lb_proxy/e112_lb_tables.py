"""Write E112's holdout per-molecule ranks (Kaggle rule) in lb_proxy's table format: E112.csv (as submitted) and
E112_core.csv (the same network and fusion without the prior, channel and dedup)."""
import os, sys
import numpy as np, pandas as pd
REPO = '/Users/cyrilgoud/Desktop/repos/personal/ai-molecular-structure-identification-mass-spectra'
sys.path.insert(0, REPO); os.chdir(REPO)
HERE = f'{REPO}/members/mrcyrilgoud/personal_work'
os.environ['E112_SCORES'] = f'{HERE}/E114/holdout/fp-e114-decoys_candidate_scores.csv'
from pathlib import Path
from members.mrcyrilgoud.personal_work import e110_pubchem_channel as E
from members.mrcyrilgoud.personal_work import e112_offline as O
from members.mrcyrilgoud.personal_work import lb_proxy as P
E.OUT = Path(HERE) / 'E110' / 'fp-e114-decoys'


def main():
    c, per, tk, props = O.load()
    mols = per[per.condition == 'class1'].set_index('molecule')
    groups = {k: g for k, g in c.groupby(['molecule', 'condition'])}
    for name, opt in (('E112', dict(prior=0.10, dedup=True, channel=True)), ('E112_core', {})):
        rows = []
        for m in mols.index:
            row = {'molecule': m, 'n_query': int(mols.n_query[m])}
            for cond in P.CONDITIONS:
                r = O.final_rank(O.order(groups[m, cond], opt.get('prior'), False, tk[m]), tk[m], opt.get('dedup', False),
                                 props.get(m, ([], 0.0)) if opt.get('channel') else None)
                row[f'{cond}_kaggle'] = float(r) if r else np.nan
            rows.append(row)
        t = pd.DataFrame(rows)
        t['weight'] = P.spectra_weights(t.n_query.values)
        t.to_csv(P.OUT / f'{name}.csv', index=False)
        w = t.weight.values
        print(name, 'Class 1 %.4f Class 2 %.4f' % tuple(w @ np.nan_to_num(P.reciprocal(t[f'{c}_kaggle'])) for c in P.CONDITIONS))


if __name__ == '__main__':
    main()
