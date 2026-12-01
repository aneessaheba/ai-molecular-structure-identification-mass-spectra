"""Build the E112 Kaggle submission folders (nothing is uploaded).

    .venv/bin/python -m members.mrcyrilgoud.personal_work.e112_package

Writes kaggle_upload/casmi-cyril-e112-model/ (dataset) and kaggle_upload/casmi-cyril-e112/ (notebook), both
git-ignored. The dataset is E106's package for the newer pair fp-0158 + rank-0136 (the ranker fitted on every DEV
molecule, as package_kaggle does) plus e112_scorer.py and Vrishin's model_analog_coconut.py from his PR branch.
The notebook also attaches the team src, the offline RDKit wheels and the public PubChem documentation dataset.
"""
import json
import pickle
import shutil
import subprocess
import time
from pathlib import Path

from members.mrcyrilgoud.personal_work import lb_proxy as P

FP_RUN, RANK_RUN = 'fp-e114-decoys', 'rank-0136'   # E114: fp-0158 fine-tuned against PubChem decoys (was fp-0158)
OWNER, DATASET, NOTEBOOK = 'mrcyrilgoud', 'casmi-cyril-e112-model', 'casmi-cyril-e112'
PUBCHEM = 'dmitriigluzdov/casmi26-pubchem-popularity-prior'
PUBCHEM_TIER = 'ahmedberatozer/casmi26-pubchem-tier'
SOURCES = [f'{OWNER}/casmiteamsrc', f'{OWNER}/{DATASET}', 'tngmai20042005/casmi26-offline-rdkit-2026033', PUBCHEM]
# PUBCHEM_TIER is not attached: PUBCHEM already holds the same tier arrays in its casmi26-pubchem-tier/ folder, and
# attaching both made two pc_mass.npy (Kaggle run v1 of casmi-cyril-e112 failed on it).
VIKI = ('origin/Viki2183/analog-coconut', 'members/Viki2183/model_analog_coconut.py')
HERE = Path(__file__).resolve().parent
OUT = P.REPO / 'kaggle_upload'
CAND_DIR = P.REPO / 'data/processed/candidates'
DESCRIPTION = (
    f'E112 for the CASMI 2026 notebook {OWNER}/{NOTEBOOK}: autoresearch pair {FP_RUN} + {RANK_RUN} fused with '
    'Vrishin\'s analog search (members/Viki2183/model_analog_coconut.py), plus a PubChem documentation prior, a PubChem '
    'candidate channel and tautomer de-duplication re-implemented from ideas in public Kaggle notebooks (dmitriigluzdov, '
    'alexchilton). Uses the public datasets dmitriigluzdov/casmi26-pubchem-popularity-prior and '
    'ahmedberatozer/casmi26-pubchem-tier (PubChem, courtesy of the '
    'U.S. National Library of Medicine; LOTUS CC BY 4.0). Candidate table: COCONUT (CC0).')


def notebook():
    cells = [
        ('markdown', '# Cyril E112: fused fingerprint models with PubChem documentation prior and channel'),
        ('code', """import os
from pathlib import Path
PRIOR_W = 0.10      # documentation prior on the top 60 (0 = off)
CHANNEL = True      # PubChem candidate channel
DEDUP = True        # one slot per tautomer-canonical InChIKey14
LIMIT = None        # molecules to score (None = all); only for a dry run
# Kaggle's submission rerun always scores every molecule. The interactive check run (the visible placeholder test)
# scores CHECK_LIMIT molecules and pads the rest with a placeholder, so a version can be submitted sooner.
CHECK_LIMIT = 0       # 0 = the check run scores every molecule too (v5); 20 made v4 submittable sooner
VISIBLE_TEST_SHA = 'f300cbe427300469664a60d074db35c0f02cf2ad184f0778599ceec7175d6802'   # sorted molecule_ids
INPUT = Path(os.environ.get('CASMI_INPUT', '/kaggle/input'))
WORK = Path(os.environ.get('CASMI_WORKING', '/kaggle/working'))
_wheel = next(INPUT.glob('**/rdkit-*.whl'), None)
WHEELS = _wheel.parent if _wheel else None"""),
        ('code', """import sys, json, time, shutil, subprocess, hashlib, importlib.util
import numpy as np
import pandas as pd

def unique_match(pattern):
    matches = list(INPUT.glob(pattern))
    if len(matches) != 1:
        raise ValueError(f'Expected one {pattern}; found {matches}.')
    return matches[0]

MODEL = unique_match('**/e112_scorer.py').parent
SOURCE = unique_match('**/casmi_src')
TEST_PATH = unique_match('**/test.parquet')
TIER = unique_match('**/pool_popularity.csv').parent   # its casmi26-pubchem-tier/ folder holds the tier arrays
_ids = pd.read_parquet(TEST_PATH, columns=['molecule_id']).molecule_id.drop_duplicates().astype(str).sort_values()
TEST_SHA = hashlib.sha256('\\n'.join(_ids).encode()).hexdigest()
# A check run only if Kaggle says it is not a rerun AND the test is exactly the visible placeholder; otherwise score all.
RERUN = bool(os.environ.get('KAGGLE_IS_COMPETITION_RERUN')) or TEST_SHA != VISIBLE_TEST_SHA
if not RERUN and LIMIT is None and CHECK_LIMIT:
    LIMIT = CHECK_LIMIT
print('competition rerun:', RERUN, '| test molecules:', len(_ids), '| scoring:', LIMIT or 'all')
if importlib.util.find_spec('rdkit') is None:
    assert WHEELS is not None, 'Attach compatible RDKit wheels.'
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--no-index', '--find-links', str(WHEELS), 'rdkit'])
import rdkit, torch, lightgbm
torch.set_num_threads(max(1, os.cpu_count() or 1))
sys.path.insert(0, str(SOURCE))

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

for name, expected in json.loads((MODEL / 'checksums.json').read_text()).items():
    assert digest(MODEL / name) == expected, f'Checksum mismatch: {name}'
spec = importlib.util.spec_from_file_location('ar_kaggle_scorer', MODEL / 'kaggle_scorer.py')
ks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ks)
code = ks.install(MODEL, WORK / 'ar_code').parent
for name in ('e112_scorer.py', 'model_analog_coconut.py'):
    shutil.copy(MODEL / name, code / name)
import e112_scorer as E
print('RDKit', rdkit.__version__, '| LightGBM', lightgbm.__version__, '| torch', torch.__version__, '| pandas', pd.__version__,
      '| CPUs', os.cpu_count())"""),
        ('code', """from src.data.build_reference import build as build_reference
from src.models.library_search import ReferenceLibrary
REF = WORK / 'cyril_reference'
t0 = time.time()
build_reference(str(TEST_PATH.parent / 'train.parquet'), str(REF))
lib = ReferenceLibrary(str(REF))
print(f'reference built in {time.time() - t0:.0f}s')
scorer = E.build(MODEL, lib, TEST_PATH.parent / 'train.parquet', TIER, prior=PRIOR_W, dedup=DEDUP, channel=CHANNEL)"""),
        ('code', """t0 = time.time()
sub = E.submit(scorer, TEST_PATH, lib, WORK / 'submission.csv', limit=LIMIT)
print(f'scoring {time.time() - t0:.0f}s')
expected = pd.read_parquet(TEST_PATH, columns=['molecule_id']).molecule_id.drop_duplicates()
if LIMIT is not None:
    assert not RERUN, 'a competition rerun must score every molecule'
    pad = expected[~expected.isin(sub.molecule_id)]
    sub = pd.concat([sub, pd.DataFrame({'molecule_id': pad.values, 'smiles': 'CCO'})], ignore_index=True)
    sub.to_csv(WORK / 'submission.csv', index=False)
    print(f'check run: scored {LIMIT} molecules, padded {len(pad)} with CCO (this file is never scored)')
assert set(sub.molecule_id) == set(expected)
assert list(sub.columns) == ['molecule_id', 'smiles'] and sub.molecule_id.is_unique
assert sub.smiles.notna().all()
assert sub.smiles.map(lambda s: 1 <= len(s.split(';')) <= 25 and all(s.split(';'))).all()
from rdkit import Chem
assert all(Chem.MolFromSmiles(s) is not None for row in sub.smiles for s in row.split(';'))
print('Validated submission:', sub.shape)
sub.head()"""),
    ]

    def cell(i, kind, src):
        c = {'id': f'cell-{i}', 'cell_type': kind, 'metadata': {}, 'source': src.splitlines(keepends=True)}
        if kind == 'code':
            c |= {'execution_count': None, 'outputs': []}
        return c

    return {'cells': [cell(i, k, s) for i, (k, s) in enumerate(cells)], 'nbformat': 4, 'nbformat_minor': 5,
            'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                         'language_info': {'name': 'python'}}}


def ledger_row(track, run_id):
    """A run's row in the autoresearch history ledger (casmi-autoresearch/history/results_<track>.tsv)."""
    import csv
    with open(P.AR_REPO / 'history' / f'results_{track}.tsv', newline='') as fh:
        rows = [r for r in csv.DictReader(fh, delimiter='\t') if r['id'] == run_id]
    if rows:
        return rows[-1]
    if run_id.startswith('fp-e114'):         # E114 runs were trained outside the loop (e114_finetune.py)
        h = json.loads((P.load_autoresearch().RUNS / run_id / 'artifact' / 'history.json').read_text())[-1]
        return dict(commit='fp-0158 network (db7db1c01d), fine-tuned by personal_work/e114_finetune.py',
                    description=f"E114: fp-0158 fine-tuned 6 epochs on a Colab T4, {h.get('ft')}")
    raise SystemExit(f'{run_id} is not in history/results_{track}.tsv')


def selection_only():
    """Write ar_selection.json for an already fitted package (the fit's own run stopped before it)."""
    P.load_autoresearch()
    import autoresearch.package_kaggle as PK
    ds = OUT / DATASET
    assert (ds / f'rank_state_{RANK_RUN}.pkl').exists(), 'no fitted rank state; run the full build'
    f, r = ledger_row('fp', FP_RUN), ledger_row('rank', RANK_RUN)
    selection = dict(created=time.strftime('%Y-%m-%d %H:%M'), experiment='E112', fp_run=FP_RUN, fp_commit=f['commit'],
                     fp_description=f['description'], fp_dev=PK.metrics_of(FP_RUN), default_rank_run=RANK_RUN,
                     rank_runs={RANK_RUN: dict(commit=r['commit'], description=r['description'], dev=PK.metrics_of(RANK_RUN),
                                               portable_max_diff=0.0)},
                     candidate_table=json.loads((CAND_DIR / 'manifest.json').read_text()), candidate_ppm=PK.PPM,
                     analog=f'{VIKI[0]}:{VIKI[1]}', public_data=[PUBCHEM, PUBCHEM_TIER])
    sums = finish(ds, OUT / NOTEBOOK, selection)
    print(f'wrote ar_selection.json and checksums ({len(sums)} files)')


def finish(ds, nb, selection=None):
    """Code files, selection, checksums, metadata and notebook; refresh() re-runs only this."""
    import autoresearch.package_kaggle as PK
    shutil.copy(HERE / 'e112_scorer.py', ds / 'e112_scorer.py')
    (ds / 'model_analog_coconut.py').write_bytes(
        subprocess.check_output(['git', 'show', f'{VIKI[0]}:{VIKI[1]}'], cwd=P.REPO))
    if selection is not None:
        (ds / 'ar_selection.json').write_text(json.dumps(selection, indent=1))
    sums = {p.name: PK.sha256(p) for p in sorted(ds.iterdir())
            if p.is_file() and p.name not in ('checksums.json', 'dataset-metadata.json')}
    (ds / 'checksums.json').write_text(json.dumps(sums, indent=1))
    (ds / 'dataset-metadata.json').write_text(json.dumps(dict(
        title=DATASET, id=f'{OWNER}/{DATASET}', licenses=[{'name': 'CC0-1.0'}], description=DESCRIPTION), indent=1))
    (nb / 'notebook.ipynb').write_text(json.dumps(notebook(), indent=1))
    (nb / 'kernel-metadata.json').write_text(json.dumps(dict(
        id=f'{OWNER}/{NOTEBOOK}', title=NOTEBOOK, code_file='notebook.ipynb', language='python', kernel_type='notebook',
        is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False, dataset_sources=SOURCES,
        competition_sources=[PK.COMPETITION], kernel_sources=[], model_sources=[]), indent=1))
    return sums


def refresh():
    P.load_autoresearch()
    sums = finish(OUT / DATASET, OUT / NOTEBOOK)
    print(f'refreshed code, checksums ({len(sums)} files) and notebook')


def main():
    C = P.load_autoresearch()
    import autoresearch.package_kaggle as PK
    from autoresearch.evaluate import load_module, rank_items, training_set
    from autoresearch.kaggle_scorer import MODULES, portable
    ds, nb = PK.fresh_dir(OUT / DATASET), PK.fresh_dir(OUT / NOTEBOOK)
    t0 = time.time()
    fp_dir = C.RUNS / FP_RUN
    for name in MODULES:
        shutil.copy(C.AR_DIR / name, ds / name)
    shutil.copy(fp_dir / C.TRACKS['fp']['file'], ds / 'experiment_fp.py')
    for name in ('model.pt', 'frag.json'):
        shutil.copy(fp_dir / 'artifact' / name, ds / name)
    shutil.copy(CAND_DIR / 'structures.parquet', ds / 'structures.parquet')
    shutil.copy(CAND_DIR / 'manifest.json', ds / 'candidates_manifest.json')
    shutil.copy(HERE / 'e112_scorer.py', ds / 'e112_scorer.py')
    (ds / 'model_analog_coconut.py').write_bytes(
        subprocess.check_output(['git', 'show', f'{VIKI[0]}:{VIKI[1]}'], cwd=P.REPO))

    items = rank_items(fp_dir / 'eval' / 'fp_scores.parquet')
    train = training_set(items)
    code = C.RUNS / RANK_RUN / C.TRACKS['rank']['file']
    rank = load_module(code)
    state = rank.fit([(c.copy(), i) for c, i in train])
    lost = [part for part in ('gbm', 'prior', 'bank') if state.get(part) is None]
    assert not lost, f'{RANK_RUN} was fitted without {lost}; check the installed packages'
    worst = PK.check_portable(rank, state, items)
    shutil.copy(code, ds / f'experiment_rank_{RANK_RUN}.py')
    with open(ds / f'rank_state_{RANK_RUN}.pkl', 'wb') as f:
        pickle.dump(portable(state), f)
    print(f'{RANK_RUN}: fitted on {len(train)} DEV lists in {time.time() - t0:.0f}s, portable max diff {worst:g}', flush=True)

    f, r = ledger_row('fp', FP_RUN), ledger_row('rank', RANK_RUN)
    selection = dict(created=time.strftime('%Y-%m-%d %H:%M'), experiment='E112', fp_run=FP_RUN, fp_commit=f['commit'],
                     fp_description=f['description'], fp_dev=PK.metrics_of(FP_RUN), default_rank_run=RANK_RUN,
                     rank_runs={RANK_RUN: dict(commit=r['commit'], description=r['description'], dev=PK.metrics_of(RANK_RUN),
                                               portable_max_diff=worst)},
                     candidate_table=json.loads((CAND_DIR / 'manifest.json').read_text()), candidate_ppm=PK.PPM,
                     analog=f'{VIKI[0]}:{VIKI[1]}', public_data=[PUBCHEM, PUBCHEM_TIER])
    sums = finish(ds, nb, selection)
    size = sum(p.stat().st_size for p in ds.iterdir()) / 2**20
    print(f'wrote {ds} ({size:.0f} MB, {len(sums)} files) and {nb} in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    import sys
    {'--refresh': refresh, '--selection': selection_only}.get((sys.argv[1:] or [''])[0], main)()
