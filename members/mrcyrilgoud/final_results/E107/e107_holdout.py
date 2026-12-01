"""E107 package check: the packaged notebook's scorer cell on the 250 holdout molecules, in e107_sweep.py's three
conditions at the packaged alpha. Every per-molecule rank must equal the sweep's (E107/per_molecule.csv).

The scorer is executed from kaggle_upload/casmi-cyril-e107/notebook.ipynb, not imported from e107_scorer.py, and E102
is loaded with the model_mlp.py of the casmi-cyril-weights copy, as the notebook does. The library excludes
enveda-np-examples, as the shared evaluate() does. Writes E107/package_check.txt.

Run from the repo root after e107_package:  .venv/bin/python -m members.mrcyrilgoud.personal_work.e107_holdout
"""
import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd

from members.mrcyrilgoud.personal_work import e107_package as PK

HERE = Path(__file__).resolve().parent
OUT = HERE / 'E107'
CONDITIONS = {'class1': dict(hide_true=False, db=False),
              'class1_db': dict(hide_true=False, db=True),
              'hide_true_db': dict(hide_true=True, db=True)}


def load_packaged():
    namespace = {'__name__': 'e107_packaged'}
    exec(compile(PK.scorer_cell(), f'{PK.OUT / "notebook.ipynb"}#scorer', 'exec'), namespace)
    spec = importlib.util.spec_from_file_location('cyril_model_mlp', PK.WEIGHTS / 'model_mlp.py')
    model_mlp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model_mlp)
    return namespace, model_mlp


def main():
    from src.evaluation.validate import VAL_LIB, evaluate
    from src.models.library_search import ReferenceLibrary
    t0 = time.time()
    E, model_mlp = load_packaged()
    lib = ReferenceLibrary('data/processed', exclude_libs=[VAL_LIB])
    fp = model_mlp.FingerprintMLP(PK.WEIGHTS / 'E102.pt', device='cpu')
    scorer = E['E107'](fp, lib, PK.COCONUT)
    database, alpha = scorer.database, scorer.alpha
    sweep = pd.read_csv(OUT / 'per_molecule.csv')
    curve = pd.read_csv(OUT / 'curve.csv')
    lines = [f'E107 package check: notebook scorer cell, alpha {alpha:g}, 250 holdout molecules']
    mismatched = 0
    for name, c in CONDITIONS.items():
        scorer.database = database if c['db'] else None
        res = evaluate(scorer, ref_dir='data/processed', hide_true=c['hide_true'], verbose=False)
        got = res['per_molecule'].set_index('molecule')['rank'].fillna(0)
        ref = sweep[(sweep.model == 'E107') & np.isclose(sweep.alpha, alpha) & (sweep.condition == name)]
        ref = ref.set_index('molecule')['rank'].fillna(0)
        assert len(ref) == len(got) == 250 and set(ref.index) == set(got.index), name
        diff = int((got != ref.loc[got.index]).sum())
        mismatched += diff
        saved = curve[(curve.model == 'E107') & np.isclose(curve.alpha, alpha) & (curve.condition == name)].mrr.iloc[0]
        lines.append(f'  {name:13s} MRR@25 {res["mrr"]:.4f} (sweep {saved:.4f})  molecules with a different rank: {diff}')
    lines.append(f'  {"PASS" if mismatched == 0 else "FAIL"}: {mismatched} rank differences ({time.time() - t0:.0f}s)')
    text = '\n'.join(lines)
    (OUT / 'package_check.txt').write_text(text + '\n')
    print(text)
    if mismatched:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
