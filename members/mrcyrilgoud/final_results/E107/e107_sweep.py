"""E107: E103's blend re-run on the tuned library search, alpha swept with hide_true off and on (CPU, minutes).

E103 blended E102 with the shared 50-spectra library cosine, alpha * E102 + (1 - alpha) * cosine, and picked
alpha in-sample from 0.1 / 0.2 / 0.3 / 0.5. E107 keeps that formula and swaps in the tuned library search
(Anees's E006: every reference spectrum, top-32 peaks on both sides), computed as in E104
(lb_proxy.AllSpectraCosine). Every point goes through the shared src.evaluation.validate.evaluate in three
conditions:

  class1        hide_true=False, library candidates only (the straight E103 re-run)
  class1_db     hide_true=False, plus COCONUT candidates
  hide_true_db  hide_true=True,  plus COCONUT candidates

hide_true=True removes the true structure from the library candidates. E102 and E103 propose no candidates of
their own, so without a database every alpha scores 0. With COCONUT the truth comes back without spectra
(cosine 0), as a test molecule known only to a structure database would. The COCONUT window is autoresearch's
(median neutral mass of the query spectra, +-15 ppm), the one E106 used.

alpha is chosen by E104's repeated 5-fold CV over molecules, maximising w * class1_db + (1 - w) * hide_true_db
for w in WEIGHTS. 0.36 is the leaderboard proxy's Class 1 share (w1 0.162 / w2 0.290), the mix autoresearch
uses. E103's own rule (select on class1 alone) is cross-validated too. The original E103 (alpha 0.2 on the
50-spectra cosine) is re-scored here in the same conditions for comparison.

Before reporting, the script checks that re-ranking the saved candidate scores reproduces every evaluate()
rank, compares the tuned cosine and E102 scores with E104's Colab values, and checks the exact anchors.

Run from the repository root:
    .venv/bin/python -m members.mrcyrilgoud.personal_work.e107_sweep
"""
import argparse
import functools
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from members.mrcyrilgoud.personal_work import lb_proxy as P
from src.models.base import Scorer

HERE = Path(__file__).resolve().parent          # members/mrcyrilgoud/personal_work (git-ignored)
MEMBER = HERE.parent
REPO = MEMBER.parents[1]
OUT = HERE / 'E107'
COCONUT = REPO / 'data/processed/candidates/structures.parquet'
E104_SCORES = HERE / 'E104/candidate_scores.csv'
PPM = 15
K = 25
# E103's points (0.1, 0.2, 0.3, 0.5) and E104's 0.05 grid up to 0.75, then 0.01 steps: E102's Tanimoto scores
# vary far less than cosine, so a truth with cosine 0 only passes library decoys at roughly alpha >= 0.8.
ALPHAS = tuple(sorted({round(float(a), 2) for a in np.arange(0.0, 0.79, 0.05)}
                      | {round(float(a), 2) for a in np.arange(0.80, 1.0001, 0.01)}))
CONDITIONS = {'class1': dict(hide_true=False, db=False),
              'class1_db': dict(hide_true=False, db=True),
              'hide_true_db': dict(hide_true=True, db=True)}
CLASS1_SHARE = 0.36
WEIGHTS = (1.0, CLASS1_SHARE, 0.0)
E103_ALPHA = 0.2
# Anchors the run must reproduce: (condition, alpha) -> (expected MRR@25, tolerance, source). The local reference
# build differs slightly from the Colab one E104 used (lb_proxy measured the same 0.9286 locally).
ANCHORS = {('class1', 0.0): (0.9285680097680097, 2e-3, 'E104 all-spectra top-32 cosine (Colab)'),
           ('class1', 1.0): (0.47101694812075345, 1e-3, 'E102 final evaluation (Colab)')}
# Approximate anchors from lb_proxy's raw-InChIKey14 Class 2 (it also hides the truth's library tautomers).
NEAR = {('hide_true_db', 0.0): (0.0415, 'lb_proxy E105:0+db class2_local'),
        ('hide_true_db', 1.0): (0.2731, 'lb_proxy E102+db class2_local')}


def coconut_window(masses, smiles, spectra, ppm=PPM):
    """SMILES of the database structures within ppm of the query's median neutral mass (autoresearch's window)."""
    from src.data.spectra import neutral_mass
    values = [neutral_mass(s['precursor_mz'], s['adduct']) for s in spectra]
    values = [m for m in values if np.isfinite(m)]
    if not values:
        return []
    mass = float(np.median(values))
    tol = mass * ppm * 1e-6
    lo, hi = np.searchsorted(masses, [mass - tol, mass + tol])
    return smiles[lo:hi].tolist()


class Database:
    def __init__(self, path=COCONUT):
        table = pd.read_parquet(path, columns=['smiles', 'mass'])
        if not table.mass.is_monotonic_increasing:
            raise ValueError(f'{path}: expected a mass-sorted table')
        self.masses, self.smiles = table.mass.to_numpy(), table.smiles.to_numpy()

    def __call__(self, spectra):
        return coconut_window(self.masses, self.smiles, spectra)


def query_key(spectra):
    return tuple((s['precursor_mz'], s['adduct'], s['ionization_mode'], s['mz'].tobytes(), s['intensity'].tobytes())
                 for s in spectra)


class Parts:
    """E102 Tanimoto (float32, as E103 used it) and the tuned cosine for one candidate table, cached."""

    def __init__(self, fp, cosine):
        self.fp, self.cosine, self.cache = fp, cosine, {}

    def __call__(self, spectra, candidates):
        key = (query_key(spectra), tuple(candidates.smiles), tuple(candidates.struct_idx))
        if key not in self.cache:
            self.cache[key] = (np.asarray(self.fp.score(spectra, candidates)),
                               np.asarray(self.cosine(spectra, candidates), dtype=float))
        return self.cache[key]


class Blend(Scorer):
    """E103's formula alpha * E102 + (1 - alpha) * cosine. cosine='tuned' is E006's search (E107);
    'shared' is the candidates.cosine column E103 used. With a database, its structures in the mass window join
    as extra candidates (the shared pipeline gives them n_spectra 0 and cosine 0)."""

    def __init__(self, parts, alpha, cosine='tuned', database=None):
        if cosine not in ('tuned', 'shared'):
            raise ValueError(cosine)
        self.parts, self.alpha, self.cos, self.database = parts, float(alpha), cosine, database
        self.name = (f'E107-linear-{alpha:g}' if cosine == 'tuned' else f'E103-linear-{alpha:g}') + (
            '+db' if database is not None else '')

    def extra_candidates(self, spectra):
        return self.database(spectra) if self.database is not None else []

    def score(self, spectra, candidates):
        fp, tuned = self.parts(spectra, candidates)
        cos = tuned if self.cos == 'tuned' else candidates.cosine.to_numpy()
        return self.alpha * fp + (1 - self.alpha) * cos


def candidate_tables(queries, cands, parts, database):
    """Each condition's candidate lists exactly as evaluate() builds them, with both scores per candidate."""
    from src.evaluation.validate import _add_extra
    frames = []
    for condition, spec in CONDITIONS.items():
        for mol, spectra in queries.items():
            c = cands[mol]
            if spec['hide_true']:
                c = c[c.inchikey14 != mol]
            if spec['db']:
                c = _add_extra(c, database(spectra))
            fp, cos = parts(spectra, c)
            frames.append(pd.DataFrame({
                'condition': condition, 'molecule': mol, 'order': np.arange(len(c)),
                'struct_idx': c.struct_idx.to_numpy(), 'inchikey14': c.inchikey14.to_numpy(),
                'source': np.where(c.struct_idx.to_numpy() >= 0, 'library', 'coconut'),
                'n_spectra': c.n_spectra.to_numpy(), 'is_true': (c.inchikey14 == mol).to_numpy(),
                'fp': fp, 'cos_tuned': cos, 'cos_shared': c.cosine.to_numpy(float)}))
    return pd.concat(frames, ignore_index=True)


def reranked(table, alpha, helpers, cosine='cos_tuned'):
    """{(condition, molecule): rank} from the candidate table (shared ordering; None outside the top 25)."""
    out = {}
    for (condition, mol), g in table.groupby(['condition', 'molecule'], sort=False):
        hit = np.flatnonzero(g.is_true.to_numpy())
        if not hit.size:
            out[condition, mol] = None
            continue
        score = float(alpha) * g.fp.to_numpy() + (1 - float(alpha)) * g[cosine].to_numpy()
        position = helpers.truth_rank(score.astype(float), g.n_spectra.to_numpy(float), int(hit[0]))
        out[condition, mol] = position if position <= K else None
    return out


def compare_with_e104(table, path=E104_SCORES):
    """Local tuned cosine and E102 scores against E104's Colab values, matched by molecule and candidate."""
    if not path.exists():
        return {'available': False}
    e104 = pd.read_csv(path, usecols=['molecule', 'inchikey14', 'fp', 'cos_all32'], dtype={'fp': np.float32})
    local = table[table.condition == 'class1'][['molecule', 'inchikey14', 'fp', 'cos_tuned']]
    both = local.rename(columns={'fp': 'fp_local'}).merge(e104, on=['molecule', 'inchikey14'], how='outer',
                                                          indicator=True)
    matched = both[both._merge == 'both']
    cos_diff = (matched.cos_tuned - matched.cos_all32).abs()
    fp_diff = (matched.fp_local.astype(float) - matched.fp.astype(float)).abs()
    return {'available': True, 'matched': int(len(matched)),
            'only_local': int((both._merge == 'left_only').sum()), 'only_e104': int((both._merge == 'right_only').sum()),
            'cos_max_abs_diff': float(cos_diff.max()), 'cos_diff_over_1e-6': int((cos_diff > 1e-6).sum()),
            'fp_max_abs_diff': float(fp_diff.max()), 'fp_diff_over_1e-6': int((fp_diff > 1e-6).sum())}


def run(args):
    os.chdir(REPO)  # the shared evaluator reads data/raw/train.parquet relative to the repository root
    from members.mrcyrilgoud import model_mlp
    from members.mrcyrilgoud.personal_work.e105_gate import load_helpers
    from src.evaluation import validate

    t0 = time.time()
    helpers = load_helpers()
    # Memoise the shared InChIKey14 helper that _add_extra calls for every database SMILES; results are unchanged.
    validate.smiles_to_ik14 = functools.lru_cache(maxsize=None)(validate.smiles_to_ik14)
    fp = model_mlp.FingerprintMLP(P.checkpoint('E102'), device='cpu')
    queries, cands = validate.load_validation(str(P.REF_DIR), str(P.TRAIN_PATH), ppm=PPM)
    if args.limit:
        keep = list(queries)[:args.limit]
        validate._CACHE[(str(P.REF_DIR), PPM)] = ({m: queries[m] for m in keep}, {m: cands[m] for m in keep})
        queries, cands = validate.load_validation(str(P.REF_DIR), ppm=PPM)
    parts = Parts(fp, P.all_spectra_cosine())
    database = Database()
    print(f'Loaded E102, {len(queries)} validation molecules, tuned cosine and COCONUT ({time.time() - t0:.0f}s)')

    molecules = list(queries)
    rows, ranks = [], {}
    runs = [('E107', a, 'tuned') for a in ALPHAS] + [('E103', E103_ALPHA, 'shared')]
    for model, alpha, cosine in runs:
        for condition, spec in CONDITIONS.items():
            scorer = Blend(parts, alpha, cosine, database if spec['db'] else None)
            result = validate.evaluate(scorer, ref_dir=str(P.REF_DIR), ppm=PPM, hide_true=spec['hide_true'],
                                       verbose=False)
            per = result['per_molecule']
            if list(per.molecule) != molecules:
                raise RuntimeError('evaluate() molecule order changed between runs')
            ranks[model, alpha, condition] = per
            rows.append(dict(model=model, alpha=alpha, cosine=cosine, condition=condition,
                             hide_true=spec['hide_true'], coconut=spec['db'], mrr=result['mrr'],
                             top1=result['top1'], top10=result['top10'], top25=result['top25'],
                             mean_candidates=float(per.n_candidates.mean())))
        print(f'  {model} alpha {alpha:<4g} ' + '  '.join(
            f'{r["condition"]} {r["mrr"]:.4f}' for r in rows[-len(CONDITIONS):]) + f'  ({time.time() - t0:.0f}s)')
    curve = pd.DataFrame(rows)

    # ---- checks before anything is reported
    table = candidate_tables(queries, cands, parts, database)
    mismatches = 0
    for model, alpha, cosine in runs:
        again = reranked(table, alpha, helpers, 'cos_tuned' if cosine == 'tuned' else 'cos_shared')
        for condition in CONDITIONS:
            per = ranks[model, alpha, condition]
            for mol, position in zip(per.molecule, per['rank']):
                expected = None if pd.isna(position) else int(position)
                if again[condition, mol] != expected:
                    mismatches += 1
    if mismatches:
        raise RuntimeError(f'{mismatches} evaluate() ranks differ from re-ranking the candidate table')
    checks = {'rerank_mismatches': 0, 'e104_scores': compare_with_e104(table)}
    mrr = {(r.condition, r.alpha): r.mrr for r in curve[curve.model == 'E107'].itertuples()}
    for key, (expected, tol, source) in ANCHORS.items():
        if args.limit:
            break
        if abs(mrr[key] - expected) > tol:
            raise RuntimeError(f'Anchor {key}: {mrr[key]:.6f} vs {expected:.6f} ({source})')
    checks['anchors'] = {f'{c} alpha {a:g}': dict(measured=mrr[c, a], expected=e, source=s)
                         for (c, a), (e, _, s) in ANCHORS.items()}
    checks['near'] = {f'{c} alpha {a:g}': dict(measured=mrr[c, a], reference=e, source=s)
                      for (c, a), (e, s) in NEAR.items()}
    truth_missing = table[table.condition == 'hide_true_db'].groupby('molecule').is_true.any()
    checks['hide_true_db_truth_not_in_coconut'] = sorted(truth_missing[~truth_missing].index)

    # ---- selection: in-sample curve and repeated 5-fold CV over alpha
    rr = {c: np.stack([ranks['E107', a, c].rr.to_numpy() for a in ALPHAS]) for c in CONDITIONS}
    e103 = {c: ranks['E103', E103_ALPHA, c].rr.to_numpy() for c in CONDITIONS}
    base = {'tuned cosine alone': {c: rr[c][ALPHAS.index(0.0)] for c in CONDITIONS},
            'E102 alone': {c: rr[c][ALPHAS.index(1.0)] for c in CONDITIONS},
            f'E103 (alpha {E103_ALPHA:g}, 50-spectra cosine)': e103}
    objectives = [("E103's rule: class1", {'class1': 1.0})]
    objectives += [(f'w={w:g}: class1_db / hide_true_db',
                    {'class1_db': w, 'hide_true_db': 1 - w}) for w in WEIGHTS]
    selection = []
    for label, mix in objectives:
        objective = sum(w * rr[c] for c, w in mix.items())
        oof, picks = helpers.cv_oof(objective, rr, folds=5, repeats=20, seed=0)
        in_sample = int(np.argmax(objective.mean(1)))  # ties: smallest alpha, as in E103
        mode = int(np.argmax(picks))
        row = dict(objective=label, in_sample_alpha=ALPHAS[in_sample],
                   in_sample_objective=float(objective[in_sample].mean()), cv_modal_alpha=ALPHAS[mode],
                   cv_modal_share=float(picks[mode] / picks.sum()),
                   cv_objective=float(sum(w * oof[c] for c, w in mix.items()).mean()),
                   **{f'cv_{c}': float(oof[c].mean()) for c in CONDITIONS})
        for name, values in base.items():
            ci = helpers.paired_ci(sum(w * oof[c] for c, w in mix.items()), sum(w * values[c] for c, w in mix.items()))
            row[f'vs {name}'] = f"{ci['delta']:+.4f} [{ci['ci_low']:+.4f}, {ci['ci_high']:+.4f}]"
        selection.append(row)
    selection = pd.DataFrame(selection)

    OUT.mkdir(parents=True, exist_ok=True)
    curve.to_csv(OUT / 'curve.csv', index=False)
    pd.concat([per.assign(model=m, alpha=a, condition=c) for (m, a, c), per in ranks.items()]).to_csv(
        OUT / 'per_molecule.csv', index=False)
    table.to_csv(OUT / 'candidate_scores.csv', index=False)
    selection.to_csv(OUT / 'selection.csv', index=False)
    summary = dict(alphas=list(ALPHAS), conditions=CONDITIONS, class1_share=CLASS1_SHARE, molecules=len(molecules),
                   limit=args.limit, checks=checks, seconds=round(time.time() - t0, 1),
                   e102_checkpoint=model_mlp.file_hash(P.checkpoint('E102')))
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2, default=str))
    text = describe(curve, selection, checks, len(molecules))
    (OUT / 'summary.txt').write_text(text)
    plot(curve, selection, OUT / 'alpha_sweep.png')
    print(text)
    print(f'Outputs in {OUT} ({time.time() - t0:.0f}s)')


def describe(curve, selection, checks, n):
    e107 = curve[curve.model == 'E107'].pivot(index='alpha', columns='condition', values='mrr')[list(CONDITIONS)]
    lines = [f'E107: E103 blend on the tuned library search, {n} molecules, MRR@25 (raw InChIKey14)', '',
             'alpha    ' + '  '.join(f'{c:>12}' for c in CONDITIONS)]
    for alpha, row in e107.iterrows():
        lines.append(f'{alpha:<5g}    ' + '  '.join(f'{row[c]:>12.4f}' for c in CONDITIONS))
    e103 = curve[curve.model == 'E103'].set_index('condition').mrr
    lines += ['', f'E103 as submitted (alpha {E103_ALPHA:g}, 50-spectra cosine, this machine): '
              + ', '.join(f'{c} {e103[c]:.4f}' for c in CONDITIONS), '', 'Alpha selection (repeated 5-fold CV, 20 repeats):']
    for r in selection.itertuples(index=False):
        r = r._asdict()
        lines.append(f"  {r['objective']}: in-sample alpha {r['in_sample_alpha']:g}, CV modal alpha "
                     f"{r['cv_modal_alpha']:g} ({r['cv_modal_share']:.0%} of folds); CV "
                     + ', '.join(f"{c} {r[f'cv_{c}']:.4f}" for c in CONDITIONS))
    for col in [c for c in selection.columns if c.startswith('vs ')]:
        lines.append(f'  objective delta {col}: ' + '; '.join(selection[col]))
    e104 = checks['e104_scores']
    lines += ['', 'Checks:', f"  evaluate() ranks reproduced from candidate_scores.csv: mismatches {checks['rerank_mismatches']}"]
    if e104['available']:
        lines.append(f"  vs E104 (Colab) scores: {e104['matched']} candidates matched, {e104['only_local']} only here, "
                     f"{e104['only_e104']} only in E104; tuned cosine max |diff| {e104['cos_max_abs_diff']:.2e} "
                     f"({e104['cos_diff_over_1e-6']} > 1e-6); E102 max |diff| {e104['fp_max_abs_diff']:.2e} "
                     f"({e104['fp_diff_over_1e-6']} > 1e-6)")
    for name, a in checks['anchors'].items():
        lines.append(f"  anchor {name}: {a['measured']:.6f} (expected {a['expected']:.6f}, {a['source']})")
    for name, a in checks['near'].items():
        lines.append(f"  near {name}: {a['measured']:.4f} (reference {a['reference']:.4f}, {a['source']})")
    lines.append(f"  hide_true_db molecules whose truth is not in COCONUT: {checks['hide_true_db_truth_not_in_coconut']}")
    return '\n'.join(lines) + '\n'


def plot(curve, selection, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    surface, ink, muted, grid = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
    series = {'class1': ('#2a78d6', 'Class 1, library only (E103 re-run)'),
              'class1_db': ('#eb6834', 'Class 1, + COCONUT'),
              'hide_true_db': ('#1baf7a', 'hide_true, + COCONUT')}
    fig, ax = plt.subplots(figsize=(8, 4.8), facecolor=surface)
    ax.set_facecolor(surface)
    e107 = curve[curve.model == 'E107']
    for condition, (color, label) in series.items():
        c = e107[e107.condition == condition]
        ax.plot(c.alpha, c.mrr, color=color, lw=2, label=label, zorder=3)
    # Selective direct labels: both Class 1 curves start at the same value, and the two + COCONUT curves end
    # within 0.003 of each other at alpha 1, so those are labelled once / nudged apart.
    labels = [('class1', 0, -6, 0, 'right'), ('hide_true_db', 0, -6, 0, 'right'), ('class1', -1, 6, 0, 'left'),
              ('class1_db', -1, 6, 7, 'left'), ('hide_true_db', -1, 6, -7, 'left')]
    for condition, index, dx, dy, ha in labels:
        point = e107[e107.condition == condition].iloc[index]
        ax.annotate(f'{point.mrr:.3f}', (point.alpha, point.mrr), xytext=(dx, dy), textcoords='offset points',
                    va='center', ha=ha, fontsize=9, color=ink)
    mix = selection[selection.objective.str.startswith(f'w={CLASS1_SHARE:g}')].iloc[0]
    ax.axvline(mix.cv_modal_alpha, color=muted, lw=1, ls=(0, (3, 3)), zorder=2)
    ax.annotate(f'CV pick, {CLASS1_SHARE:.0%} Class 1 mix: alpha {mix.cv_modal_alpha:g}',
                (mix.cv_modal_alpha, 0.98), xycoords=('data', 'axes fraction'), xytext=(-4, 0),
                textcoords='offset points', ha='right', va='top', fontsize=9, color=muted)
    ax.set(xlim=(-0.08, 1.1), ylim=(0, 1), xlabel='Fingerprint weight alpha (E102)', ylabel='MRR@25')
    ax.set_title('E107: E103 blend on the tuned library search', loc='left', color=ink, fontsize=12)
    ax.grid(axis='y', color=grid, lw=0.8)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(grid)
    ax.tick_params(colors=muted, labelsize=9)
    ax.xaxis.label.set_color(muted)
    ax.yaxis.label.set_color(muted)
    ax.legend(loc='center left', frameon=False, fontsize=9, labelcolor=ink)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=surface)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--limit', type=int, default=None, help='first N molecules only (debugging; skips anchors)')
    run(parser.parse_args(argv))


if __name__ == '__main__':
    main()
