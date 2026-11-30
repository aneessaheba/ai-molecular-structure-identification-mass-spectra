"""E112 end-to-end check: the packaged scorer, as the Kaggle notebook builds it, on the 250 holdout molecules (Class 1).

Two settings of one loaded scorer:
  off    prior 0, no channel, no dedup: must equal the base fusion on this machine (Mac: Class 1 0.887)
  e112   prior 0.10, channel, dedup: the submission

Class 2 is not scored: it needs the pair refitted without the hidden structures (lb_proxy's `unseen`), which the
offline measurement (e112_offline.py) already covers. Library excludes enveda-np-examples, as lb_proxy does.

Run from the repo root after e112_package:  .venv/bin/python -m members.mrcyrilgoud.personal_work.e112_holdout [limit]
"""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from members.mrcyrilgoud.personal_work import lb_proxy as P

HERE = Path(__file__).resolve().parent
OUT = HERE / 'E112'
MODEL = P.REPO / 'kaggle_upload/casmi-cyril-e112-model'
TIER = P.REPO / 'data/external/pubchem_tier'
SETTINGS = {'off': dict(prior=0.0, channel=False, dedup=False), 'e112': dict(prior=0.10, channel=True, dedup=True)}


def main(limit=None):
    P.load_autoresearch()
    code = OUT / 'code_check'
    code.mkdir(parents=True, exist_ok=True)
    for name in ('e112_scorer.py', 'model_analog_coconut.py'):
        shutil.copy(MODEL / name, code / name)
    sys.path.insert(0, str(code))
    import e112_scorer as E
    from src.evaluation.validate import VAL_LIB, rank
    from src.models.library_search import ReferenceLibrary
    t0 = time.time()
    queries, cands, truths = P.load_holdout()
    mols = list(queries)[:limit]
    lib = ReferenceLibrary(str(P.REF_DIR), exclude_libs=[VAL_LIB])
    scorer = E.build(MODEL, lib, P.TRAIN_PATH, TIER, prior=0.10, dedup=True, channel=True,
                     log=lambda m: print(m, flush=True))
    channel = scorer.channel
    keys = P.TautomerKeys()
    keys.add(list(truths.values()))
    rows = []
    for name, s in SETTINGS.items():
        scorer.prior, scorer.dedup, scorer.channel = s['prior'], s['dedup'], channel if s['channel'] else None
        scorer._props = {}
        t1 = time.time()
        for i, mol in enumerate(mols):
            top = rank(scorer, queries[mol], cands[mol]).drop_duplicates('inchikey14').head(P.K)
            keys.add(list(top.smiles))
            hit = P.first_hit([keys[x] for x in top.smiles], keys[truths[mol]])
            rows.append(dict(setting=name, molecule=mol, n_query=len(queries[mol]), rank=hit or 0,
                             n_extra=int((top.struct_idx == -1).sum())))
            if (i + 1) % 25 == 0:
                print(f'{name} {i + 1}/{len(mols)} {time.time() - t1:.0f}s', flush=True)
    per = pd.DataFrame(rows)
    import os
    tag = os.environ.get('E112_TAG', '')                     # e.g. pd233: a run under another environment
    stem = 'holdout_class1' + (f'_{tag}' if tag else '')
    per.to_csv(OUT / f'{stem}.csv', index=False)
    lines = [f'E112 end-to-end, Class 1, {len(mols)} holdout molecules, Kaggle rule ({time.time() - t0:.0f}s)']
    for name, g in per.groupby('setting', sort=False):
        w = P.spectra_weights(g.n_query.values) if len(g) > 10 else np.full(len(g), 1 / len(g))
        rr = np.where(g['rank'] > 0, 1.0 / g['rank'].clip(lower=1), 0.0)
        lines.append(f'  {name:5s} Class 1 test-matched {w @ rr:.4f}  unweighted {rr.mean():.4f}')
    a, b = (per[per.setting == k].set_index('molecule')['rank'] for k in SETTINGS)
    lines.append(f'  molecules whose rank changed: {int((a != b).sum())}')
    text = '\n'.join(lines)
    import pandas
    text += f'\n  pandas {pandas.__version__}'
    (OUT / f'{stem}.txt').write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
