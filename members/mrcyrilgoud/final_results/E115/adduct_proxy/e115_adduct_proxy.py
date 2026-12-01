"""E115: lb_proxy difference between the stage notebook and its adduct-switch variant.

lb_proxy cannot run the public stack, so this replays the one stage the switch touches. On the stack's cached
main lists for our 250 holdout molecules (the E111 inputs) it runs, per class:

    stack list -> the public notebook's training-anchor stage (D-L1), adduct switch off / on -> E115 stage

The anchor stage is the notebook's own code: its cell is read from the pinned source notebook, written to
E115/adduct_proxy/dl1_cell.py and imported, and called as its driver calls it (tau 0.6, 6 matched peaks, 5 anchors,
lambda 0.35, two steps, rank 1 locked). The 250 holdout molecules stand in for the test set (its within-test
graph); the reference spectra are train.parquet without enveda-np-examples (Class 1) and also without every
spectrum of the hidden structures (Class 2), as lb_proxy defines the classes.

Limits: these are the stack's main lists, not its final lists, and the stack trained on these molecules, so the
truth is at rank 1 in almost every list and both stages lock rank 1. The proxy can register very little here.

    CASMI_AUTORESEARCH=<export of casmi-autoresearch 77c2fbc> \\
        .venv/bin/python -m members.mrcyrilgoud.personal_work.e115_adduct_proxy
"""
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from members.mrcyrilgoud.personal_work import e111_route_a_check as R
from members.mrcyrilgoud.personal_work import e115_package as P
from members.mrcyrilgoud.personal_work import e115_scorer_check as C
from members.mrcyrilgoud.personal_work import e115_stage as S
from members.mrcyrilgoud.personal_work import lb_proxy as L

OUT = Path(__file__).resolve().parent / 'E115' / 'adduct_proxy'
VAL_LIB = 'enveda-np-examples'
VAL_ADDUCTS = ['[M+H]+', '[M+NH4]+', '[M-H2O+H]+', '[M-2H2O+H]+', '[M+Na]+', '[M+K]+', '[M-H]-', '[M-H2O-H]-',
               '[M+CH2O2-H]-', '[M+Cl]-']          # src.evaluation.validate.load_validation
LIB_COLS = ['inchikey14', 'normalized_smiles', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']


def anchor_module():
    """The public notebook's training-anchor cell as an importable module (its last line runs nothing here:
    it is guarded by a global the pipeline sets)."""
    nb, _ = P.load_source(P.SOURCE_DIR)
    cells = [P.text_of(c) for c in nb['cells'] if c['cell_type'] == 'code' and 'def _dl1_build_spectra' in P.text_of(c)]
    assert len(cells) == 1
    path = OUT / 'dl1_cell.py'
    path.write_text(cells[0])
    spec = importlib.util.spec_from_file_location('dl1_cell', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def base_library(adducts, rows_per_group=8):
    """train.parquet without the holdout library, the stage's two adducts, first `rows_per_group` rows per
    (structure, adduct): exactly the rows the stage's loader uses, in file order."""
    path = OUT / 'lib_base.parquet'
    if path.exists():
        return path
    seen, writer = {}, None
    source = pq.ParquetFile(L.TRAIN_PATH)
    for batch in source.iter_batches(batch_size=65536, columns=['ingest_lib'] + LIB_COLS):
        t = pa.Table.from_batches([batch])
        light = t.select(['ingest_lib', 'inchikey14', 'adduct']).to_pandas()
        keep = (light.ingest_lib != VAL_LIB) & light.adduct.isin(adducts)
        key = light.inchikey14.astype(str) + '|' + light.adduct.astype(str)
        rank = key[keep].groupby(key[keep]).cumcount() + key[keep].map(seen).fillna(0).astype(int)
        for k, n in key[keep].value_counts().items():
            seen[k] = seen.get(k, 0) + int(n)
        mask = np.zeros(len(light), dtype=bool)
        mask[np.flatnonzero(keep.to_numpy())[(rank < rows_per_group).to_numpy()]] = True
        part = t.filter(pa.array(mask)).select(LIB_COLS)
        if writer is None:
            writer = pq.ParquetWriter(path.with_suffix('.tmp'), part.schema)
        writer.write_table(part)
    writer.close()
    path.with_suffix('.tmp').replace(path)
    return path


def library_without(base, hidden, name):
    path = OUT / name
    t = pq.read_table(base)
    keep = ~pd.Series(t.column('inchikey14').to_pylist()).isin(hidden).to_numpy()
    pq.write_table(t.filter(pa.array(keep)), path)
    return path


def anchor_stage(D, lists, test, library, structures):
    """The stage's driver without its file handling: returns (lists after the stage, audit counts)."""
    spectra = D._dl1_build_spectra(test, set(lists), None)
    graph, deltas = D._dl1_build_graph(spectra, None, tau=0.6)
    lib_edges, raw = D._dl1_library_edges(spectra, library, None, tau=0.6, top_m=100, min_matches=6, k=5)
    s1 = D._dl1_network_scores(lists, graph, None, None, lib_edges, structures, deltas)
    step1 = D._dl1_rerank(lists, s1, lam=0.35)
    s2 = D._dl1_network_scores(lists, graph, None, step1, lib_edges, structures, deltas)
    out = D._dl1_lock_rank1(lists, D._dl1_rerank(lists, s2, lam=0.35))
    return out, dict(with_spectra=len(spectra), with_neighbours=len(graph), with_library_anchors=len(lib_edges),
                     changed_lists=sum(out[m] != lists[m] for m in lists))


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    D = anchor_module()
    cal = json.loads(L.CALIBRATION.read_text())
    w1, w2 = cal['w1'], cal['w2']
    stack = R.stack_lists()
    queries, cands, truths = L.load_holdout()
    tkeys = L.TautomerKeys()
    mapping = R.molecule_map(truths, tkeys, {m for m, _ in stack})
    hidden = L.library_aliases(cands, truths, tkeys)
    hidden_all = set().union(*hidden.values())
    test = pq.read_table(L.TRAIN_PATH, filters=[('ingest_lib', '=', VAL_LIB)]).to_pandas()
    test = test[test.adduct.isin(VAL_ADDUCTS)].assign(molecule_id=lambda d: d.inchikey14)
    tests = {'off': test, 'on': S.alias_adducts(test)}
    moved = tests['on'].adduct.to_numpy() != test.adduct.to_numpy()
    print(f'adduct switch relabels {int(moved.sum())} spectra of {test.molecule_id[moved].nunique()} molecules', flush=True)
    switched = set(test.molecule_id[moved])
    base = base_library(list(D._DL1_ADDUCTS))
    libs = {'class1': base, 'class2': library_without(base, hidden_all, 'lib_class2.parquet')}
    print(f'libraries written ({time.time() - t0:.0f}s)', flush=True)

    cfg = dict(S.DEFAULTS)
    keys = S.Keys(cfg['max_smiles_len'])
    fns = C.scorers('e112core', hidden_all)
    print(f'E112 core built ({time.time() - t0:.0f}s)', flush=True)
    rows, audits = [], {}
    for condition in ('class1', 'class2'):
        lists, truth, n_query = {}, {}, {}
        for mol in queries:
            t = stack[mapping[mol], condition]
            t = t[t.pool_row >= 0].head(S.K)
            lists[mol] = list(dict.fromkeys(t.smiles))
            truth[mol] = set(t.smiles[t.is_truth])
            n_query[mol] = len(queries[mol])
        # our scores do not depend on the order of the list: score once, apply the rules to each order
        score_fn, extra_fn = fns[condition]
        ours = {}
        for mol, spectra in queries.items():
            own = cands[mol] if condition == 'class1' else cands[mol][~cands[mol].inchikey14.isin(hidden[mol])]
            scores, own_top, lead = S.score_list(score_fn, extra_fn, own, spectra, lists[mol], keys, cfg)
            ours[mol] = (dict(zip(lists[mol], S.zscores(scores))), own_top, lead)
            if own_top and keys.taut(own_top) == mapping[mol]:
                truth[mol] = truth[mol] | {own_top}
        print(f'{condition}: lists scored ({time.time() - t0:.0f}s)', flush=True)
        library, structures = D._dl1_load_library(libs[condition], None)
        variants = {'stack': lists}
        for switch, frame in tests.items():
            variants[f'anchor_{switch}'], audits[condition, switch] = anchor_stage(D, lists, frame, library, structures)
            print(f'{condition} anchor stage, switch {switch}: {audits[condition, switch]} ({time.time() - t0:.0f}s)', flush=True)
        for mol in queries:
            z, own_top, lead = ours[mol]
            row = dict(condition=condition, molecule=mol, n_query=n_query[mol], switched=mol in switched)
            for name, v in variants.items():
                row[name] = C.rr(v[mol], truth[mol])
                if name != 'stack':
                    staged, _ = S.apply_rules(v[mol], [z[s] for s in v[mol]], cfg, own_top, lead)
                    row[name.replace('anchor', 'stage')] = C.rr(staged, truth[mol])
            rows.append(row)
    per = pd.DataFrame(rows)
    per.to_csv(OUT / 'per_molecule.csv', index=False)
    c1, c2 = (per[per.condition == c].set_index('molecule') for c in ('class1', 'class2'))
    weights = L.spectra_weights(c1.n_query.values)
    names = ['stack', 'anchor_off', 'anchor_on', 'stage_off', 'stage_on']
    label = dict(stack='stack main list', anchor_off='+ anchor stage', anchor_on='+ anchor stage, switch on',
                 stage_off='+ anchor + our stage  (stage notebook)', stage_on='+ anchor, switch on + our stage  (adduct notebook)')
    lines = [f'E115 adduct switch on the lb_proxy holdout, {len(c1)} molecules, w1 {w1:.3f} / w2 {w2:.3f} '
             f'({time.time() - t0:.0f}s)', f'{"":52s} Class 1  Class 2   proxy']
    for n in names:
        a, b = weights @ c1[n].values, weights @ c2[n].values
        lines.append(f'{label[n]:52s} {a:7.4f}  {b:7.4f}  {L.proxy_score(a, b, w1, w2):.4f}')
    for a, b, text in (('stage_on', 'stage_off', 'adduct notebook - stage notebook'),
                       ('anchor_on', 'anchor_off', 'switch alone (no stage of ours)')):
        d1, d2 = c1[a].values - c1[b].values, c2[a].values - c2[b].values
        lo, hi = L.bootstrap_interval(d1, d2, weights, w1, w2)
        lines.append(f'{text}: proxy {L.proxy_score(weights @ d1, weights @ d2, w1, w2):+.4f} [{lo:+.4f}, {hi:+.4f}] | '
                     f'truth moved up/down: Class 1 {int((d1 > 0).sum())}/{int((d1 < 0).sum())}, '
                     f'Class 2 {int((d2 > 0).sum())}/{int((d2 < 0).sum())}; of the {int(c1.switched.sum())} relabelled '
                     f'molecules {int(((d1 != 0) & c1.switched.values).sum())} / {int(((d2 != 0) & c2.switched.values).sum())} changed')
    for (condition, switch), a in audits.items():
        lines.append(f'  anchor stage {condition} switch {switch}: {a}')
    sw1, sw2 = c1[c1.switched], c2[c2.switched]
    lines.append(f'  relabelled molecules, truth reciprocal rank: Class 1 stack {sw1['stack'].mean():.3f}, stage notebook '
                 f'{sw1.stage_off.mean():.3f}, adduct notebook {sw1.stage_on.mean():.3f}; Class 2 {sw2['stack'].mean():.3f}, '
                 f'{sw2.stage_off.mean():.3f}, {sw2.stage_on.mean():.3f}')
    text = '\n'.join(lines)
    (OUT / 'summary.txt').write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
