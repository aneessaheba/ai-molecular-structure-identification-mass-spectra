"""E112's holdout table with the truths' documentation drawn by lb_proxy.test_like_documentation (20 draws, mean
reciprocal ranks): lb_proxy_results/E112_doc_stress.csv."""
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
    rr = {cond: np.zeros(len(mols)) for cond in P.CONDITIONS}
    draws = 20
    for seed in range(draws):
        rng = np.random.default_rng(seed)
        for cond in P.CONDITIONS:
            pops = P.test_like_documentation(cond, rng)
            for i, m in enumerate(mols.index):
                r = O.final_rank(O.order(groups[m, cond], 0.10, False, tk[m], pops[m]), tk[m], True, props.get(m, ([], 0.0)))
                rr[cond][i] += (1.0 / r if r else 0.0) / draws
    t = pd.DataFrame({'molecule': mols.index, 'n_query': mols.n_query.values, 'class1_rr': rr['class1'], 'class2_rr': rr['class2']})
    t['weight'] = P.spectra_weights(t.n_query.values)
    t.to_csv(P.OUT / 'E112_doc_stress.csv', index=False)
    print('E112 with test-like truth documentation: Class 1 %.4f Class 2 %.4f' % (t.weight @ t.class1_rr, t.weight @ t.class2_rr))


if __name__ == '__main__':
    main()
