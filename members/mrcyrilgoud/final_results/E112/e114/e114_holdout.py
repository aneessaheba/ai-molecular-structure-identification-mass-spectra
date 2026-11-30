"""E114 step 3: E112 on the 250 holdout molecules with a given Track A run in the pair (both conditions).

    .venv/bin/python -m members.mrcyrilgoud.personal_work.e114_holdout fp-e114-decoys

Rebuilds the base fusion's candidate lists exactly as its notebook did (lb_proxy.load_holdout, the pair's COCONUT window,
Class 2 without the truth's library entries and with the pair's unseen twin), scores them with <run> + rank-0136
(Track B refitted on <run>'s DEV scores, as combine.py does) and takes the analog-search scores from
E108/candidate_scores.csv, which do not depend on Track A. Writes E114/holdout/<run>_candidate_scores.csv in
the same format; e112_offline reads it with E112_SCORES=<that file> (and E110_FP=<run> for the channel rows).
Run every compared network through this script on the same machine: Track B's scores depend on the environment.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from members.mrcyrilgoud.personal_work import lb_proxy as P

HERE = Path(__file__).resolve().parent
OUT = HERE / 'E114' / 'holdout'


def zscore(scores):
    s = np.asarray(scores, dtype=float)
    ok = np.isfinite(s)
    if not ok.any():
        return np.zeros(len(s))
    s = np.where(ok, s, s[ok].min())
    sd = s.std()
    return (s - s.mean()) / sd if sd > 0 else np.zeros(len(s))


def main(run):
    t0 = time.time()
    P.load_autoresearch()
    from src.evaluation.validate import _add_extra
    OUT.mkdir(parents=True, exist_ok=True)
    queries, cands, truths = P.load_holdout()
    keys = P.TautomerKeys()
    hidden = P.library_aliases(cands, truths, keys)
    pair = P.build_scorer(f'autoresearch:{run}+rank-0136+db')
    pair_u = pair.unseen(set().union(*hidden.values()))
    for name, s in (('pair', pair), ('unseen twin', pair_u)):
        lost = [k for k in ('gbm', 'prior', 'bank') if s.state.get(k) is None]
        assert not lost, f'{run} {name}: Track B fitted without {lost}'
    print(f'{run}: pair and twin fitted ({time.time() - t0:.0f}s)', flush=True)
    frames = []
    for i, (mol, spectra) in enumerate(queries.items()):
        for cond, p in (('class1', pair), ('class2', pair_u)):
            c = cands[mol]
            if cond == 'class2':
                c = c[~c.inchikey14.isin(hidden[mol])]
            c = _add_extra(c, p.extra_candidates(spectra)).reset_index(drop=True)
            s = np.asarray(p.score(spectra, c), float) if len(c) else np.zeros(0)
            frames.append(c[['smiles', 'inchikey14', 'n_spectra', 'cosine']].assign(
                molecule=mol, condition=cond, is_true=c.inchikey14 == mol, pair=s))
        if (i + 1) % 50 == 0:
            print(f'{run}: {i + 1}/{len(queries)} molecules ({time.time() - t0:.0f}s)', flush=True)
    new = pd.concat(frames, ignore_index=True)
    saved = pd.read_csv(HERE / 'E108/candidate_scores.csv')
    key = ['molecule', 'condition', 'smiles']
    new = new.merge(saved[key + ['analog']].drop_duplicates(key), on=key, how='left')
    missing = int(new.analog.isna().sum())
    assert missing == 0, f'{missing} candidates have no saved analog score: the lists differ from the saved run\'s'
    assert len(new) == len(saved), f'{len(new)} rows against the saved run\'s {len(saved)}'
    new['fused'] = np.concatenate([zscore(g.pair) + zscore(g.analog)
                                   for _, g in new.groupby(['molecule', 'condition'], sort=False)])
    path = OUT / f'{run}_candidate_scores.csv'
    new.to_csv(path, index=False)
    print(f'{run}: wrote {path} ({len(new)} rows, {time.time() - t0:.0f}s)')


if __name__ == '__main__':
    main(sys.argv[1])
