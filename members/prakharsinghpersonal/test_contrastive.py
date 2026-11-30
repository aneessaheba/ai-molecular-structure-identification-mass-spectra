"""CPU tests with synthetic spectra; none of these scores are competition results."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from members.prakharsinghpersonal.model_contrastive import (
    ContrastiveScorer, DualEncoder, ModelConfig, contrastive_loss, model_metadata)
from members.prakharsinghpersonal.train_contrastive import (
    FeatureStore, HardNegativePool, TrainConfig, prepare_features, train)
from members.prakharsinghpersonal.evaluate_contrastive import evaluate_run, package_run, select_blend
from src.data.build_reference import build
from src.evaluation.metric import smiles_to_ik14
from src.evaluation.validate import evaluate
from src.models.base import CosineScorer

torch.set_num_threads(1)


def test_infonce_extra_columns_and_gradients():
    logits = torch.tensor([[3., 1., 2.], [0., 4., 1.]], requires_grad=True)
    actual = contrastive_loss(logits, 2)
    expected = (torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1])) +
                torch.nn.functional.cross_entropy(logits[:, :2].T, torch.tensor([0, 1]))) / 2
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.all(logits.grad[:, 2] > 0)  # Extra columns are negatives, never positives.
    with pytest.raises(ValueError):
        contrastive_loss(torch.ones(1, 1), 1)


def test_hard_negatives_exclude_batch_and_heldout():
    structures = pd.DataFrame({'formula': ['C6H14O'] * 6 + ['C7H16']})
    pool = HardNegativePool(structures, allowed_ids=[0, 1, 2, 3, 6])
    extra = pool.sample(np.array([0, 1]), 3, np.random.default_rng(42))
    assert set(extra) == {2, 3}
    assert len(extra) == len(set(extra))
    assert not len(pool.sample(np.array([0, 1]), 0, np.random.default_rng(42)))


def test_scorer_checkpoint_permutation_cache_and_blend(tmp_path):
    cfg = ModelConfig(hidden_dim=16, embedding_dim=8, dropout=0)
    model = DualEncoder(cfg)
    path = tmp_path / 'test.pt'
    torch.save({'model_config': model_metadata(model), 'model_state': model.state_dict()}, path)
    spectra = [dict(mz=np.array([20., 30., 40.]), intensity=np.array([.3, .5, .8]),
                    adduct='[M+H]+', collision_energy=np.nan, precursor_mz=120.)]
    c = pd.DataFrame({'smiles': ['CCCCCCO', 'CCCCCOC', 'CCCCOCC'], 'cosine': [.1, .2, .3]})
    scorer = ContrastiveScorer(path, device='cpu', cache_size=1)
    scores = scorer.score(spectra, c)
    order = [2, 0, 1]
    np.testing.assert_allclose(scorer.score(spectra, c.iloc[order]), scores[order], atol=1e-6)
    assert len(scorer.cache) == 1
    blend = ContrastiveScorer(path, alpha=.3, device='cpu')
    np.testing.assert_allclose(blend.score(spectra, c), .3 * scores + .7 * c.cosine, atol=1e-6)
    assert scorer.score(spectra, c.iloc[:0]).shape == (0,)
    with pytest.raises(ValueError):
        scorer.score([], c)


@pytest.fixture
def small_data(tmp_path):
    smiles = ['CCCCCCO', 'CCCCCOC', 'CCCCOCC', 'CCCOCCC', 'CCCCCC=O', 'CCCCC(C)=O',
              'CCCCCCN', 'CCCCNCC', 'CCCNCCC', 'CCCCCCC', 'CCCCCCCC', 'CCCCCCCO',
              'CCCCCCCCO', 'CCCCCCCCCO', 'CC(CCCC)O', 'CCC(CC)CO', 'CCCCCCCl', 'CCCCCCBr']
    rows = []
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s)
        for repeat in range(3):
            rows.append(dict(ingest_lib='enveda-np-examples' if i >= 14 and repeat < 2 else 'gnps',
                             normalized_smiles=s, inchikey14=smiles_to_ik14(s, tautomer=False),
                             molecular_formula=rdMolDescriptors.CalcMolFormula(mol),
                             ionization_mode='positive', adduct='[M+H]+',
                             precursor_mz=rdMolDescriptors.CalcExactMolWt(mol) + 1.007276,
                             precursor_error_ppm=0., collision_energy_ev=[20.],
                             ms2_mzs=[15 + i * .1, 25 + i * .1, 40 + i * .1],
                             ms2_normalized_intensities=[.2, .5, 1.]))
    path = tmp_path / 'train.parquet'
    pd.DataFrame(rows).to_parquet(path, index=False)
    cache = tmp_path / 'cache'
    manifest = prepare_features(path, cache, sample=None, val_frac=.25)
    return path, cache, manifest


def test_structure_exclusion_cache_and_epoch_sampling(small_data):
    path, cache, manifest = small_data
    assert manifest['structures'] == 14  # Four held-out keys, including their gnps spectra, removed.
    assert manifest['external_validation_structures_excluded'] == 4
    assert prepare_features(path, cache, sample=None, val_frac=.25) == manifest
    with pytest.raises(ValueError, match='changed'):
        prepare_features(path, cache, sample=10, val_frac=.25)
    store = FeatureStore(cache)
    assert not (set(store.train_ids) & set(store.val_ids))
    rows, ids = store.epoch_pairs(store.train_ids, 42)
    assert len(ids) == len(set(ids)) == len(store.train_ids)
    np.testing.assert_array_equal(store.ids[rows], ids)
    np.testing.assert_array_equal(rows, store.epoch_pairs(store.train_ids, 42)[0])
    assert any(not np.array_equal(rows, store.epoch_pairs(store.train_ids, seed)[0]) for seed in [43, 44])


def test_resume_matches_uninterrupted_training(small_data, tmp_path, monkeypatch):
    from members.prakharsinghpersonal import train_contrastive as module
    _, cache, _ = small_data
    cfg = TrainConfig(epochs=2, batch_size=4, hard_negatives=2, amp=False)
    model_cfg = ModelConfig(hidden_dim=16, embedding_dim=8)
    full = train(cache, tmp_path / 'full', 'E302', cfg, model_cfg, device='cpu')
    real_save = module.atomic_save

    def interrupted_save(value, path):
        real_save(value, path)
        if Path(path).name == 'last.pt' and value['epoch'] == 0:
            raise RuntimeError('Simulated runtime disconnection after epoch checkpoint')

    monkeypatch.setattr(module, 'atomic_save', interrupted_save)
    with pytest.raises(RuntimeError, match='disconnection'):
        train(cache, tmp_path / 'resumed', 'E302', cfg, model_cfg, device='cpu')
    monkeypatch.setattr(module, 'atomic_save', real_save)
    resumed = train(cache, tmp_path / 'resumed', 'E302', cfg, model_cfg, device='cpu')
    a = torch.load(full.parent / 'last.pt', weights_only=True)
    b = torch.load(resumed.parent / 'last.pt', weights_only=True)
    for key in a['model_state']:
        torch.testing.assert_close(a['model_state'][key], b['model_state'][key], rtol=0, atol=0)
    assert [r['val_loss'] for r in a['history']] == [r['val_loss'] for r in b['history']]
    assert train(cache, tmp_path / 'resumed', 'E302', cfg, model_cfg, device='cpu') == resumed


def test_blend_selection_cannot_see_confirmation():
    rows = {}
    for exp in ('E301', 'E302'):
        rows[exp] = {}
        for alpha in (0., .1, .2, .3, .5, .75, 1.):
            rows[exp][alpha] = [dict(molecule='tune', rank=1 if alpha == .2 else 2,
                                    rr=1. if alpha == .2 else .5),
                               dict(molecule='confirm', rank=1, rr=1.)]
    a, _ = select_blend(rows, {'tune'})
    for exp in rows:
        for alpha in rows[exp]:
            rows[exp][alpha][1]['rr'] = 0.0 if alpha == .2 else 1.0
    b, _ = select_blend(rows, {'tune'})
    assert a == b
    assert a['alpha'] == .2


def test_end_to_end_shared_protocol_export(small_data, tmp_path, monkeypatch):
    import src.evaluation.validate as validation
    path, cache, _ = small_data
    run = tmp_path / 'run'
    for exp, n_hard in [('E301', 0), ('E302', 3)]:
        train(cache, run / exp, exp, TrainConfig(epochs=1, batch_size=4, hard_negatives=n_hard),
              ModelConfig(hidden_dim=16, embedding_dim=8), device='cpu')
    ref = tmp_path / 'ref'
    build(str(path), str(ref))
    queries, candidates = validation.load_validation(str(ref), train_path=str(path))
    monkeypatch.setattr('members.prakharsinghpersonal.evaluate_contrastive.load_validation',
                        lambda **kw: (queries, candidates))
    measured, selection = evaluate_run(run, ref_dir=ref, device='cpu')
    baseline = evaluate(CosineScorer(), ref_dir=str(ref), verbose=False)
    assert measured['baseline']['mrr'] == baseline['mrr']
    for exp in ('E301', 'E302'):
        expected = evaluate(ContrastiveScorer(run / exp / 'best.pt', device='cpu'),
                            ref_dir=str(ref), verbose=False)
        for key in ('mrr', 'top1', 'top10', 'top25'):
            assert measured[exp][key] == expected[key]
    assert measured['E303_confirmation']['n'] == 2
    assert (run / 'results/figure.png').stat().st_size > 1000
    assert 'Pending' in (run / 'results/README.md').read_text()
    exported = package_run(Path(__file__).resolve().parents[2], run, tmp_path / 'export')
    import zipfile
    with zipfile.ZipFile(exported[0]) as z:
        assert 'E301.pt' in z.namelist()
        assert 'casmi_src/members/prakharsinghpersonal/model_contrastive.py' in z.namelist()
        assert not any('last.pt' in s or 'train.parquet' in s for s in z.namelist())
        z.extractall(tmp_path / 'offline/input/prakhar-dataset')
    assert json.loads((run / 'results/selection.json').read_text()) == selection
    # Execute the real Kaggle notebook from only the exported source in a clean process.
    # Socket audit hooks make accidental network calls fail during the entire inference run.
    competition = tmp_path / 'offline/input/competition'
    competition.mkdir(parents=True)
    import shutil
    shutil.copy2(path, competition / 'train.parquet')
    test = pd.read_parquet(path)
    test = test[test.ingest_lib == 'enveda-np-examples'].copy()
    test['molecule_id'] = test.inchikey14
    test = test.drop(columns=['normalized_smiles', 'inchikey14', 'molecular_formula', 'ingest_lib'])
    test.to_parquet(competition / 'test.parquet', index=False)
    working = tmp_path / 'offline/working'
    working.mkdir(parents=True)
    root = Path(__file__).resolve().parents[2]
    runner = '''import json, sys
def audit(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo', 'socket.sendto'):
        raise RuntimeError('Network access attempted during offline inference')
sys.addaudithook(audit)
notebook = json.loads(open(sys.argv[1]).read())
scope = {'display': lambda *args: None}
for cell in notebook['cells']:
    if cell['cell_type'] == 'code':
        source = cell['source']
        if isinstance(source, list):
            source = ''.join(source)
        source = source.replace('/kaggle/input', sys.argv[2]).replace('/kaggle/working', sys.argv[3])
        exec(compile(source, '<offline-kaggle-cell>', 'exec'), scope)
assert str(scope['source_root']) in sys.modules['members.prakharsinghpersonal.model_contrastive'].__file__
'''
    command = [sys.executable, '-c', runner, str(root / 'members/prakharsinghpersonal/02_kaggle_submission.ipynb'),
               str(competition.parent), str(working)]
    # Test both supported input layouts: extracted dataset and saved training-output ZIP.
    for layout in ('extracted', 'training-output-zip'):
        if layout == 'training-output-zip':
            shutil.rmtree(tmp_path / 'offline/input/prakhar-dataset')
            output = tmp_path / 'offline/input/training-output/exports'
            output.mkdir(parents=True)
            shutil.copy2(exported[0], output / 'casmi-prakhar-kaggle-dataset.zip')
        result = subprocess.run(command, cwd=working, text=True, capture_output=True, timeout=90)
        assert result.returncode == 0, layout + ': ' + result.stdout + result.stderr
        sub = pd.read_csv(working / 'submission.csv')
        assert len(sub) == 4 and sub.molecule_id.is_unique


def test_streaming_reference_is_identical_to_team_builder(small_data, tmp_path):
    from members.prakharsinghpersonal.build_reference_streaming import build as streaming_build
    path, _, _ = small_data
    original, streamed = tmp_path / 'original_ref', tmp_path / 'streamed_ref'
    # The historical checkpoint reference retains top-64, while current main defaults to 32.
    build(str(path), str(original), top_n=64)
    streaming_build(str(path), str(streamed))
    for name in ('ref_meta.parquet', 'structures.parquet'):
        pd.testing.assert_frame_equal(pd.read_parquet(original / name), pd.read_parquet(streamed / name))
    with np.load(original / 'ref_peaks.npz') as a, np.load(streamed / 'ref_peaks.npz') as b:
        for name in ('mz', 'intensity'):
            np.testing.assert_array_equal(a[name], b[name])


def test_portable_notebooks_compile_and_payload_matches_source():
    import ast
    import hashlib
    root = Path(__file__).resolve().parents[2]
    files, expected = None, None
    for name in ('01_colab_contrastive.ipynb', '02_kaggle_submission.ipynb', '03_kaggle_training.ipynb'):
        notebook_path = root / 'members/prakharsinghpersonal' / name
        # Colab restores the payload, not a recursive copy of its enclosing notebook.
        if not notebook_path.is_file() and name != '02_kaggle_submission.ipynb':
            continue
        n = json.loads(notebook_path.read_text())
        assert n['nbformat'] == 4
        for cell in n['cells']:
            if cell['cell_type'] == 'code':
                assert not cell['outputs'] and cell['execution_count'] is None
                source = ''.join(cell['source']) if isinstance(cell['source'], list) else cell['source']
                tree = ast.parse(source)
                for node in tree.body:
                    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                        if node.targets[0].id == 'SOURCE_FILES':
                            files = ast.literal_eval(node.value)
                        if node.targets[0].id == 'EXPECTED_PAYLOAD_SHA256':
                            expected = ast.literal_eval(node.value)
    if files is not None:
        from members.prakharsinghpersonal.build_notebooks import SHARED_SOURCE_REVISION
        assert hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest() == expected
        for name, contents in files.items():
            if name == 'members/__init__.py':
                continue
            if name.startswith('src/') and (root / '.git').exists():
                expected_source = subprocess.check_output(
                    ['git', 'show', f'{SHARED_SOURCE_REVISION}:{name}'], cwd=root, text=True)
            else:
                expected_source = (root / name).read_text()
            assert expected_source == contents, f'Stale notebook payload: {name}'
    else:
        for name in ('model_contrastive.py', 'train_contrastive.py', 'evaluate_contrastive.py'):
            ast.parse((root / 'members/prakharsinghpersonal' / name).read_text())
