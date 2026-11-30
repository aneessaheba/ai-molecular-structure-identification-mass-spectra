"""Shared-protocol evaluation, split-safe blend selection, figures and Kaggle packaging."""
import argparse
from datetime import datetime
import gc
import json
from pathlib import Path
import subprocess
import sys
import zipfile
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.evaluation.validate import load_validation
from members.prakharsinghpersonal.model_contrastive import ContrastiveScorer
from members.prakharsinghpersonal.train_contrastive import write_json

ALPHAS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)


def ranks_from_scores(molecule, candidates, scores):
    if len(candidates) == 0:
        return dict(molecule=molecule, rank=None, rr=0.0, n_candidates=0)
    c = candidates.assign(score=np.asarray(scores, dtype=float))
    ranked = c.sort_values(['score', 'n_spectra'], ascending=False, kind='stable')
    keys = ranked.inchikey14.tolist()[:25]
    pos = keys.index(molecule) + 1 if molecule in keys else None
    return dict(molecule=molecule, rank=pos, rr=1.0 / pos if pos else 0.0,
                n_candidates=len(candidates))


def metrics(rows):
    df = pd.DataFrame(rows)
    if len(df) == 0:
        raise ValueError('No validation molecules')
    return dict(mrr=float(df.rr.mean()), top1=float((df['rank'] == 1).mean()),
                top10=float((df['rank'] <= 10).mean()),
                top25=float(df['rank'].notna().mean()), n=len(df))


def select_blend(component_rows, tune_keys):
    """Select model+alpha on tuning molecules only; confirmation scores are never inspected."""
    tuning = []
    for exp in sorted(component_rows):
        for alpha in ALPHAS:
            rows = [r for r in component_rows[exp][alpha] if r['molecule'] in tune_keys]
            tuning.append(dict(experiment=exp, alpha=alpha, **metrics(rows)))
    # Stable ties prefer smaller alpha, preserving the library baseline when gains are absent.
    tuning.sort(key=lambda r: (-r['mrr'], r['alpha'], r['experiment']))
    return tuning[0], tuning


def evaluate_run(run_dir, ref_dir='data/processed', out=None, seed=42, device=None):
    run_dir = Path(run_dir)
    out = Path(out) if out else run_dir / 'results'
    out.mkdir(parents=True, exist_ok=True)
    queries, candidate_tables = load_validation(ref_dir=str(ref_dir))
    keys = np.array(sorted(queries))
    if len(keys) < 4:
        raise ValueError('Need at least four external validation molecules for blend selection')
    np.random.default_rng(seed).shuffle(keys)
    tune_keys = set(keys[:len(keys) // 2])
    confirmation_keys = set(keys[len(keys) // 2:])
    write_json(out / 'blend_split.json', dict(seed=seed, tuning=sorted(tune_keys),
                                             confirmation=sorted(confirmation_keys)))
    baseline = [ranks_from_scores(m, c, c.cosine.to_numpy()) for m, c in candidate_tables.items()]
    components, checkpoints = {}, {}
    for exp in ('E301', 'E302'):
        scorer = ContrastiveScorer(run_dir / exp / 'best.pt', device=device)
        checkpoints[exp] = {k: v for k, v in scorer.checkpoint.items() if k != 'model_state'}
        rows = {a: [] for a in ALPHAS}
        for mol, spectra in queries.items():
            c = candidate_tables[mol]
            clip = scorer.score(spectra, c)
            baseline_scores = c.cosine.to_numpy(dtype=np.float32)
            for alpha in ALPHAS:
                rows[alpha].append(ranks_from_scores(mol, c, alpha * clip + (1 - alpha) * baseline_scores))
        components[exp] = rows
        del scorer
        gc.collect()
    selected, sweep = select_blend(components, tune_keys)
    chosen_rows = components[selected['experiment']][selected['alpha']]
    results = {'baseline': metrics(baseline),
               'E301': metrics(components['E301'][1.0]),
               'E302': metrics(components['E302'][1.0]),
               'E303_full_exploratory': metrics(chosen_rows),
               'E303_confirmation': metrics([r for r in chosen_rows if r['molecule'] in confirmation_keys]),
               'baseline_confirmation': metrics([r for r in baseline if r['molecule'] in confirmation_keys])}
    selection = dict(experiment=selected['experiment'], alpha=selected['alpha'],
                     tuning_mrr=selected['mrr'], tuning_n=len(tune_keys),
                     confirmation_n=len(confirmation_keys),
                     rule='Max tuning MRR@25; ties prefer smaller alpha, then E301',
                     note='Full-set blended score includes tuning molecules; confirmation is separate.')
    write_json(out / 'selection.json', selection)
    write_json(out / 'metrics.json', results)
    write_json(out / 'checkpoint_metadata.json', checkpoints)
    pd.DataFrame(sweep).to_csv(out / 'blend_tuning.csv', index=False)
    for name, rows in [('baseline', baseline), ('E301', components['E301'][1.0]),
                       ('E302', components['E302'][1.0]), ('E303', chosen_rows)]:
        per = pd.DataFrame(rows)
        per['blend_partition'] = np.where(per.molecule.isin(tune_keys), 'tuning', 'confirmation')
        per.to_csv(out / f'{name}_per_molecule.csv', index=False)
    make_figure(run_dir, out, results)
    make_handoff(run_dir, out, results, selection, checkpoints)
    print(json.dumps(results, indent=2))
    return results, selection


def make_figure(run_dir, out, results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout='constrained')
    for exp, color in [('E301', '#2563eb'), ('E302', '#c2410c')]:
        history = json.loads((Path(run_dir) / exp / 'history.json').read_text())
        axes[0].plot([r['epoch'] for r in history], [r['train_loss'] for r in history],
                     '--', color=color, label=f'{exp} train')
        axes[0].plot([r['epoch'] for r in history], [r['val_loss'] for r in history],
                     color=color, label=f'{exp} held-out')
    axes[0].set(xlabel='Epoch', ylabel='Symmetric InfoNCE', title='Training and structure-held-out loss')
    axes[0].legend(fontsize=8)
    names = ['baseline', 'E301', 'E302', 'E303_full_exploratory']
    scores = [results[n]['mrr'] for n in names]
    bars = axes[1].bar(['Library', 'E301', 'E302', 'E303*'], scores,
                       color=['#64748b', '#2563eb', '#c2410c', '#15803d'])
    axes[1].bar_label(bars, fmt='%.4f', fontsize=9)
    axes[1].set(ylim=(0, 1.05), ylabel='MRR@25', title='Shared validation (all molecules)')
    fig.suptitle('Prakhar: spectrum–molecule retrieval\n*E303 includes blend tuning; see separate confirmation score', fontsize=11)
    fig.savefig(Path(out) / 'figure.png', dpi=180)
    plt.close(fig)


def make_handoff(run_dir, out, results, selection, checkpoints):
    rows = []
    for exp, key, description in [
        ('E301', 'E301', 'Dual MLP, symmetric InfoNCE'),
        ('E302', 'E302', 'Same-formula hard negatives'),
        ('E303', 'E303_full_exploratory', 'Blend selected on tuning half (full score exploratory)')]:
        m = results[key]
        rows.append(f"| {exp} | {description} | {m['mrr']:.6f} | {m['top1']:.4f} | {m['top10']:.4f} | Pending |")
    baseline = results['baseline']
    text = ['# Hand-off: Prakhar (@prakharsinghpersonal)', '',
            'Measured results generated from this run. Kaggle training/submission evidence is separate.', '',
            '| Experiment | Model | Local MRR@25 | Top-1 | Top-10 | Kaggle |',
            '|---|---|---|---|---|---|',
            f"| E002 rerun | Library cosine | {baseline['mrr']:.6f} | {baseline['top1']:.4f} | {baseline['top10']:.4f} | Pending |", *rows, '']
    for exp in ('E301', 'E302'):
        ckpt = checkpoints[exp]
        signature = ckpt['signature']
        history = json.loads((Path(run_dir) / exp / 'history.json').read_text())
        feature = signature['features_manifest']
        text += [f'## {exp}', '',
                 'Input: 1,000 intensity bins and 12 metadata values; molecule: 2,048 Morgan bits. '
                 'MLP encoders produce L2-normalized embeddings; query spectra are averaged and re-normalized.',
                 f"Model configuration: `{json.dumps(ckpt['model_config'], sort_keys=True)}`.",
                 f"Training configuration: `{json.dumps(signature['train_config'], sort_keys=True)}`.",
                 f"Data: {feature['spectra']:,} spectra, {feature['train_structures']:,} training structures, "
                 f"{feature['val_structures']:,} early-stopping structures. All {feature['external_validation_structures_excluded']} "
                 'external-validation structure identities are excluded before splitting.',
                 f"Ran {len(history)} epochs, selected epoch {ckpt['epoch'] + 1}; "
                 f"training time {history[-1]['elapsed_seconds'] / 60:.1f} minutes. "
                 f"Hardware/environment: `{json.dumps(ckpt['environment'], sort_keys=True)}`.", '']
        if exp == 'E302':
            text += ['Extra negatives are distinct training structures with the same formula; positives '
                     'anywhere in the batch are excluded. Extra molecule columns enter spectrum→molecule '
                     'InfoNCE; the reverse loss uses paired molecules only. Validation loss uses the same '
                     'fixed random-negative batches for both variants.',
                     f"Total extra negative columns across training: {sum(r['extra_negatives'] for r in history):,}.", '']
    confirm, base_confirm = results['E303_confirmation'], results['baseline_confirmation']
    text += ['## E303: frozen blend', '',
             f"Selected {selection['experiment']} with alpha={selection['alpha']:g}; score = alpha × CLIP cosine "
             '+ (1−alpha) × library cosine. Model/alpha were selected on the deterministic tuning half only.',
             f"Separate confirmation: n={confirm['n']}, blend MRR={confirm['mrr']:.6f}, "
             f"library MRR={base_confirm['mrr']:.6f}. Full-set E303 includes tuning molecules and is exploratory.", '',
             '## Ineffective approaches and interpretation', '']
    ineffective = [exp for exp in ('E301', 'E302') if results[exp]['mrr'] <= baseline['mrr']]
    if ineffective:
        for exp in ineffective:
            text += [f"- {exp}: MRR={results[exp]['mrr']:.6f}, below/equal to library={baseline['mrr']:.6f}. "
                     'A plausible explanation is that 1 Da bins discard fine fragment-mass detail and '
                     'retrieval must generalize to held-out structures, whereas the library has direct reference '
                     'spectra. This explanation is a hypothesis, not a measured causal result.']
    else:
        text += ['No standalone model failed to beat the library in this run. Do not invent a failed experiment; '
                 'a separately measured ineffective ablation is still needed if the course requirement applies.']
    text += ['', '## Figure', '', '![Training curves and measured validation MRR](figure.png)', '',
             '## Scope and remaining evidence', '',
             'This scorer reranks structures already in the reference library and does not propose unseen '
             'structures. It therefore does not solve novelty Classes 2/3 by itself. Local evaluation follows '
             'the team validator (stored InChIKey14), rather than reimplementing Kaggle tautomer canonicalization.',
             'Kaggle scores, leaderboard screenshots, team membership, and PR submission remain unverified. '
             'Import the offline submission notebook, attach the exported private dataset and competition, '
             'and run with internet off. Submit each model in its own available daily slot. '
             'Add real scores/screenshots to the shared submission log after the competition run.', '']
    (Path(out) / 'README.md').write_text('\n'.join(text))
    date = datetime.now(ZoneInfo('America/Los_Angeles')).date().isoformat()
    log = []
    descriptions = dict(E301='Dual MLP + symmetric InfoNCE', E302='E301 + 3 same-formula hard negatives',
                        E303=f"Blend {selection['experiment']}, alpha={selection['alpha']:g}")
    for exp in ('E301', 'E302', 'E303'):
        key = 'E303_full_exploratory' if exp == 'E303' else exp
        takeaway = ('Full score includes tuning; separate confirmation MRR '
                    f"{confirm['mrr']:.6f} (n={confirm['n']})") if exp == 'E303' else (
                        'Below/equal library; see hand-off analysis' if exp in ineffective else 'Improved over rerun library')
        log.append(f"| {exp} | {date} | prakhar | {descriptions[exp]} | Learn spectrum/structure alignment directly | "
                   f"{results[key]['mrr']:.6f} | | {takeaway} | `members/prakharsinghpersonal/01_colab_contrastive.ipynb` |")
    (Path(out) / 'experiment_log_rows.md').write_text('\n'.join(log) + '\n')


def prepare_offline_wheels(directory, python_versions=('3.11', '3.12', '3.13'), rdkit_version=None):
    """Download Linux wheels while Colab has internet; Kaggle inference never downloads them."""
    from importlib.metadata import version
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rdkit_version = rdkit_version or version('rdkit')
    for python_version in python_versions:
        abi = 'cp' + python_version.replace('.', '')
        subprocess.run([
            sys.executable, '-m', 'pip', 'download', '--only-binary=:all:',
            '--platform', 'manylinux_2_28_x86_64', '--platform', 'manylinux2014_x86_64',
            '--platform', 'manylinux_2_17_x86_64', '--implementation', 'cp', '--abi', abi,
            '--abi', 'abi3', '--abi', 'none', '--python-version', python_version,
            '--dest', str(directory), f'rdkit=={rdkit_version}',
        ], check=True)
    write_json(directory / 'wheel_manifest.json', dict(rdkit=rdkit_version,
               python_versions=list(python_versions), platform='Linux x86_64',
               wheels=sorted(p.name for p in directory.glob('*.whl'))))
    return directory


def package_run(repo_root, run_dir, out, wheel_dir=None):
    """Export only best weights + inference source; exclude raw data, feature caches and last.pt."""
    root, run_dir, out = Path(repo_root), Path(run_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    result_dir = run_dir / 'results'
    selection = json.loads((result_dir / 'selection.json').read_text())
    metadata = json.loads((result_dir / 'checkpoint_metadata.json').read_text())
    runtime = dict(rdkit=metadata['E301']['environment']['packages']['rdkit'],
                   torch_minimum='2.4', shared_source='bundled casmi_src')
    with zipfile.ZipFile(out / 'casmi-prakhar-kaggle-dataset.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for exp in ('E301', 'E302'):
            z.write(run_dir / exp / 'best.pt', f'{exp}.pt')
        z.write(result_dir / 'selection.json', 'selection.json')
        z.writestr('runtime.json', json.dumps(runtime, indent=2))
        if wheel_dir is not None:
            wheel_dir = Path(wheel_dir)
            if not list(wheel_dir.glob('*.whl')):
                raise FileNotFoundError('No offline wheels found; run prepare_offline_wheels first')
            for p in sorted(wheel_dir.iterdir()):
                if p.is_file() and p.suffix in ('.whl', '.json'):
                    z.write(p, f'offline_wheels/{p.name}')
        for p in sorted((root / 'src').rglob('*.py')):
            z.write(p, f'casmi_src/{p.relative_to(root)}')
        for name in ('__init__.py', 'model_contrastive.py', 'build_reference_streaming.py'):
            z.write(root / 'members/prakharsinghpersonal' / name, f'casmi_src/members/prakharsinghpersonal/{name}')
        z.writestr('casmi_src/members/__init__.py', '')
    with zipfile.ZipFile(out / 'casmi-prakhar-handoff.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(result_dir.iterdir()):
            if p.is_file():
                z.write(p, f'members/prakharsinghpersonal/{p.name}')
        for exp in ('E301', 'E302'):
            z.write(run_dir / exp / 'history.json', f'members/prakharsinghpersonal/{exp}_history.json')
        for p in sorted((root / 'members/prakharsinghpersonal').glob('*')):
            if p.is_file() and p.suffix in ('.py', '.ipynb', '.md') and p.name != 'README.md':
                z.write(p, f'members/prakharsinghpersonal/{p.name}')
    print('Kaggle dataset selection:', selection)
    return [out / 'casmi-prakhar-kaggle-dataset.zip', out / 'casmi-prakhar-handoff.zip']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', default='members/prakharsinghpersonal/weights/run')
    p.add_argument('--ref-dir', default='data/processed')
    p.add_argument('--package-dir', default='members/prakharsinghpersonal/weights/export')
    args = p.parse_args()
    evaluate_run(args.run_dir, args.ref_dir)
    wheel_dir = prepare_offline_wheels(Path(args.package_dir) / 'offline_wheels')
    package_run(Path.cwd(), args.run_dir, args.package_dir, wheel_dir=wheel_dir)


if __name__ == '__main__':
    main()
