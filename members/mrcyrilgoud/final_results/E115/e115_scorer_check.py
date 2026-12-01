"""E115 step 2: which of our scorers orders the public stack's own candidates better, and what the stage rules do.

The stack's cached main lists for our 250 holdout molecules (E111/inputs, from the public panel benchmark) are
re-scored through the stage's own code path (e115_stage.score_list, apply_rules) with

    e106       fp-0153 + rank-0128 (lb_proxy spec autoresearch:fp-0153+rank-0128+db)
    e112core   z(fp-e114-decoys + rank-0136) + z(Vrishin's analog search)

Class 1 hides the molecule's own enveda-np-examples spectra; Class 2 hides every reference spectrum of the true
structure and uses the scorers' unseen twins, as lb_proxy does. Reported per scorer and class:
  alone    MRR@25 of the truth when the stack's top-25 pool candidates are ordered by our score only
  stage    MRR@25 after the stage rules (re-order ranks 2-25, insert), against the stack's own order

Limits (as E111): the stack trained on these molecules, so it is right at rank 1 in 241 / 245 of 250 lists and
'stage' can show almost nothing; 'alone' is the fair comparison of the two scorers. Generated candidates (no
published SMILES) are left out of the lists here. It cannot predict a Kaggle score.

    .venv/bin/python -m members.mrcyrilgoud.personal_work.e115_scorer_check [limit]
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from members.mrcyrilgoud.personal_work import e111_route_a_check as R
from members.mrcyrilgoud.personal_work import e115_stage as S
from members.mrcyrilgoud.personal_work import lb_proxy as L

OUT = Path(__file__).resolve().parent / 'E115'
SPECS = {'e106': 'autoresearch:fp-0153+rank-0128+db', 'e112core': 'autoresearch:fp-e114-decoys+rank-0136+db'}


def zscore(scores):          # e112_scorer.zscore
    s = np.asarray(scores, dtype=float)
    ok = np.isfinite(s)
    if not ok.any():
        return np.zeros(len(s))
    s = np.where(ok, s, s[ok].min())
    sd = s.std()
    return (s - s.mean()) / sd if sd > 0 else np.zeros(len(s))


def scorers(name, hidden_all):
    """{condition: (score_fn, extra_fn)}."""
    pair = L.build_scorer(SPECS[name])
    twin = pair.unseen(hidden_all)
    if name == 'e106':
        return {c: ((lambda sp, cd, m=m: m.score(sp, cd)), m.extra_candidates) for c, m in (('class1', pair), ('class2', twin))}
    from members.mrcyrilgoud.personal_work.viki_scorer import build as build_analog
    analog = build_analog('E601')
    analog_twin = analog.unseen(hidden_all)
    out = {}
    for c, m, a in (('class1', pair, analog), ('class2', twin, analog_twin)):
        out[c] = ((lambda sp, cd, m=m, a=a: zscore(m.score(sp, cd)) + zscore(a.score(sp, cd))), m.extra_candidates)
    return out


def rr(lst, truth_set):
    for i, s in enumerate(lst[:S.K]):
        if s in truth_set:
            return 1.0 / (i + 1)
    return 0.0


def main(limit=None):
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    lists = R.stack_lists()
    queries, cands, truths = L.load_holdout()
    tkeys = L.TautomerKeys()
    mapping = R.molecule_map(truths, tkeys, {m for m, _ in lists})
    hidden = L.library_aliases(cands, truths, tkeys)
    hidden_all = set().union(*hidden.values())
    cfg = dict(S.DEFAULTS)
    keys = S.Keys(cfg['max_smiles_len'])
    rows = []
    for name in SPECS:
        fns = scorers(name, hidden_all)
        print(f'{name} built ({time.time() - t0:.0f}s)', flush=True)
        for i, (mol, spectra) in enumerate(queries.items()):
            if limit and i >= limit:
                break
            for condition, (score_fn, extra_fn) in fns.items():
                t = lists[mapping[mol], condition]
                t = t[t.pool_row >= 0].head(S.K)
                lst = list(dict.fromkeys(t.smiles))
                truth = set(t.smiles[t.is_truth])
                own = cands[mol] if condition == 'class1' else cands[mol][~cands[mol].inchikey14.isin(hidden[mol])]
                scores, own_top, lead = S.score_list(score_fn, extra_fn, own, spectra, lst, keys, cfg)
                z = S.zscores(scores)
                alone = [s for _, s in sorted(zip(z, lst), key=lambda p: -p[0])]
                staged, done = S.apply_rules(lst, z, cfg, own_top, lead)
                challenged, _ = S.apply_rules(lst, z, {**cfg, 'challenge': True}, own_top, lead, unsure=True)
                own_is_truth = bool(own_top) and keys.taut(own_top) == mapping[mol]
                if own_is_truth:
                    truth = truth | {own_top}
                rows.append(dict(scorer=name, condition=condition, molecule=mol, n_query=len(spectra), n=len(lst),
                                 stack_rr=rr(lst, truth), alone=rr(alone, truth), stage=rr(staged, truth),
                                 challenge=rr(challenged, truth), actions='+'.join(sorted(done)),
                                 own_lead=round(lead, 3), own_is_truth=own_is_truth,
                                 own_inserted='insert' in done))
            if (i + 1) % 50 == 0:
                print(f'  {name} {i + 1} molecules ({time.time() - t0:.0f}s)', flush=True)
    per = pd.DataFrame(rows)
    per.to_csv(OUT / 'scorer_check_per_molecule.csv', index=False)
    lines = [f'E115 scorer check on the stack\'s cached holdout lists, {per.molecule.nunique()} molecules, '
             f'test-matched weights ({time.time() - t0:.0f}s)',
             f'{"scorer":9s} {"class":7s} {"stack":>6s} {"alone":>6s} {"stage":>6s} {"up":>3s} {"down":>4s} '
             f'{"inserts":>7s} {"right":>5s} {"+challenge":>10s} {"up":>3s} {"down":>4s}']
    for (name, condition), g in per.groupby(['scorer', 'condition'], sort=False):
        w = L.spectra_weights(g.n_query.values) if len(g) > 10 else np.full(len(g), 1 / len(g))
        lines.append(f'{name:9s} {condition:7s} {w @ g.stack_rr:6.3f} {w @ g.alone:6.3f} {w @ g.stage:6.3f} '
                     f'{int((g.stage > g.stack_rr).sum()):3d} {int((g.stage < g.stack_rr).sum()):4d} '
                     f'{int(g.own_inserted.sum()):7d} {int((g.own_inserted & g.own_is_truth).sum()):5d} '
                     f'{w @ g.challenge:10.3f} {int((g.challenge > g.stack_rr).sum()):3d} {int((g.challenge < g.stack_rr).sum()):4d}')
    text = '\n'.join(lines)
    (OUT / 'scorer_check.txt').write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
