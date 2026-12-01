"""Build the E107 Kaggle notebook folder (nothing is uploaded).

    .venv/bin/python -m members.mrcyrilgoud.personal_work.e107_package

Writes kaggle_upload/casmi-cyril-e107/ (git-ignored): notebook.ipynb and kernel-metadata.json. E107 needs no new
dataset. The notebook attaches four that are already on Kaggle:
  casmiteamsrc            the team src (identical to this repo's src for every file E107 uses)
  casmi-cyril-weights     E102.pt and model_mlp.py, as E103's notebook used them
  casmi-cyril-ar-model    E106's dataset, for its COCONUT table structures.parquet
  the offline RDKit wheels
e107_scorer.py is copied verbatim into the notebook's `scorer` cell; e107_holdout.py checks that cell on the 250
holdout molecules. The notebook stops if E102, model_mlp.py or the COCONUT table differ from the local files.
"""
import hashlib
import json
from pathlib import Path

from members.mrcyrilgoud.personal_work.e107_scorer import ALPHA

HERE = Path(__file__).resolve().parent
MEMBER = HERE.parent
REPO = MEMBER.parents[1]
OWNER, NOTEBOOK = 'mrcyrilgoud', 'casmi-cyril-e107'
SOURCES = [f'{OWNER}/casmiteamsrc', f'{OWNER}/casmi-cyril-weights', f'{OWNER}/casmi-cyril-ar-model',
           'tngmai20042005/casmi26-offline-rdkit-2026033']
COMPETITION = 'enveda-CASMI26-molecule-id-mass-spectra'
OUT = REPO / 'kaggle_upload' / NOTEBOOK
SCORER = HERE / 'e107_scorer.py'
WEIGHTS = REPO / 'kaggle_upload/weights_unpack/casmi-cyril-weights'
COCONUT = REPO / 'data/processed/candidates/structures.parquet'
TITLE = '# Cyril E107: E102 blended with the tuned library search, with COCONUT candidates'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def expected_hashes():
    """The files the notebook must find on Kaggle, hashed from the local copies E107 was measured with."""
    e102 = json.loads((MEMBER / 'final_results/E102/training.json').read_text())['checkpoint_sha256']
    hashes = {'E102.pt': sha256(WEIGHTS / 'E102.pt'), 'model_mlp.py': sha256(WEIGHTS / 'model_mlp.py'),
              'structures.parquet': sha256(COCONUT)}
    assert hashes['E102.pt'] == e102, 'local E102.pt differs from its training report'
    assert hashes['model_mlp.py'] == sha256(MEMBER / 'model_mlp.py'), 'weights model_mlp.py differs from the member copy'
    return hashes


def notebook():
    hashes = expected_hashes()
    cells = [
        ('title', 'markdown', TITLE),
        ('config', 'code', f"""import os
from pathlib import Path
ALPHA = {ALPHA}        # weight on E102; 1 - ALPHA on the tuned cosine (E107's cross-validated pick)
COCONUT = True      # COCONUT structures in the mass window join as extra candidates
INPUT = Path(os.environ.get('CASMI_INPUT', '/kaggle/input'))
WORK = Path(os.environ.get('CASMI_WORKING', '/kaggle/working'))
_wheel = next(INPUT.glob('**/rdkit-*.whl'), None)
WHEELS = _wheel.parent if _wheel else None"""),
        ('setup', 'code', f"""import sys, json, time, subprocess, hashlib, importlib.util
import numpy as np
import pandas as pd

def unique_match(pattern):
    matches = list(INPUT.glob(pattern))
    if len(matches) != 1:
        raise ValueError(f'Expected one {{pattern}}; found {{matches}}.')
    return matches[0]

WEIGHTS = unique_match('**/E102.pt').parent                   # casmi-cyril-weights
DATABASE = unique_match('**/candidates_manifest.json').parent  # casmi-cyril-ar-model
SOURCE = unique_match('**/casmi_src')
TEST_PATH = unique_match('**/test.parquet')
if importlib.util.find_spec('rdkit') is None:
    assert WHEELS is not None, 'Attach compatible RDKit wheels.'
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--no-index', '--find-links', str(WHEELS), 'rdkit'])
import rdkit, torch
torch.set_num_threads(max(1, os.cpu_count() or 1))
sys.path.insert(0, str(SOURCE))

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

EXPECTED = {json.dumps(hashes, indent=1)}
for path in (WEIGHTS / 'E102.pt', WEIGHTS / 'model_mlp.py', DATABASE / 'structures.parquet'):
    assert digest(path) == EXPECTED[path.name], f'Checksum mismatch: {{path}}'
spec = importlib.util.spec_from_file_location('cyril_model_mlp', WEIGHTS / 'model_mlp.py')
model_mlp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model_mlp)
print('RDKit', rdkit.__version__, '| torch', torch.__version__, '| pandas', pd.__version__, '| numpy', np.__version__,
      '| CPUs', os.cpu_count())"""),
        ('scorer', 'code', SCORER.read_text().rstrip('\n')),
        ('build', 'code', """from src.data.build_reference import build as build_reference
from src.models.library_search import ReferenceLibrary
REF = WORK / 'cyril_reference'
t0 = time.time()
build_reference(str(TEST_PATH.parent / 'train.parquet'), str(REF))
lib = ReferenceLibrary(str(REF))
fp = model_mlp.FingerprintMLP(WEIGHTS / 'E102.pt', device='cpu')
scorer = E107(fp, lib, DATABASE / 'structures.parquet' if COCONUT else None, ALPHA)
print(f'{scorer.name}: reference and scorer built in {time.time() - t0:.0f}s')"""),
        ('submit', 'code', """from src.evaluation.validate import make_submission
t0 = time.time()
sub = make_submission(scorer, str(TEST_PATH), str(REF), str(WORK / 'submission.csv'), ppm=PPM)
print(f'scoring {time.time() - t0:.0f}s')
expected = pd.read_parquet(TEST_PATH, columns=['molecule_id']).molecule_id.drop_duplicates()
assert list(sub.columns) == ['molecule_id', 'smiles']
assert sub.molecule_id.is_unique and set(sub.molecule_id) == set(expected)
assert sub.smiles.notna().all()
assert sub.smiles.map(lambda s: 1 <= len(s.split(';')) <= 25 and all(s.split(';'))).all()
from rdkit import Chem
assert all(Chem.MolFromSmiles(s) is not None for row in sub.smiles for s in row.split(';'))
print('Validated submission:', sub.shape)
sub.head()"""),
    ]

    def cell(cid, kind, src):
        c = {'id': cid, 'cell_type': kind, 'metadata': {}, 'source': src.splitlines(keepends=True)}
        if kind == 'code':
            c |= {'execution_count': None, 'outputs': []}
        return c

    return {'cells': [cell(*c) for c in cells], 'nbformat': 4, 'nbformat_minor': 5,
            'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                         'language_info': {'name': 'python'}}}


def kernel_metadata():
    return dict(id=f'{OWNER}/{NOTEBOOK}', title=NOTEBOOK, code_file='notebook.ipynb', language='python',
                kernel_type='notebook', is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=False,
                dataset_sources=SOURCES, competition_sources=[COMPETITION], kernel_sources=[], model_sources=[])


def scorer_cell(path=OUT / 'notebook.ipynb'):
    """Source of the packaged notebook's scorer cell."""
    cells = json.loads(Path(path).read_text())['cells']
    found = [c for c in cells if c['id'] == 'scorer']
    if len(found) != 1:
        raise ValueError(f'{path}: expected one scorer cell, found {len(found)}')
    return ''.join(found[0]['source'])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'notebook.ipynb').write_text(json.dumps(notebook(), indent=1) + '\n')
    (OUT / 'kernel-metadata.json').write_text(json.dumps(kernel_metadata(), indent=1) + '\n')
    assert scorer_cell() == SCORER.read_text().rstrip('\n')
    print(f'wrote {OUT.relative_to(REPO)}/notebook.ipynb and kernel-metadata.json')


if __name__ == '__main__':
    main()
