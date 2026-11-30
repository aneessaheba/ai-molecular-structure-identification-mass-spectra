import argparse
import hashlib
import json
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

# On macOS LightGBM and PyTorch each load their own OpenMP runtime, and the process segfaults once both are in
if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from autoresearch import config as C  # noqa: E402
from autoresearch.evaluate import info_of, load_module, rank_input, rank_items, training_set  # noqa: E402
from autoresearch.prepare import CAND_DIR, CAND_TABLE_PATH, load_table, window  # noqa: E402
from src.data.spectra import neutral_mass  # noqa: E402
from src.models.base import Scorer  # noqa: E402

MODULES = ("config.py", "prepare.py", "evaluate.py", "export.py")
LGB_KEY = "__lightgbm_model_str__"
DATASET, NOTEBOOK = "casmi-cyril-ar-model", "casmi-cyril-ar"
OWNER = "mrcyrilgoud"
SOURCES = [f"{OWNER}/casmiteamsrc", f"{OWNER}/{DATASET}", "tngmai20042005/casmi26-offline-rdkit-2026033"]
COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
COCONUT = (
    "Candidate table: COCONUT (https://coconut.naturalproducts.net), CC0, standardised to uncharged "
    "largest-fragment structures without stereochemistry, one row per InChIKey first block."
)


class CombinedScorer(Scorer):
    name = "autoresearch"

    def __init__(self, fp_scorer, rank_module, rank_state, db=None, refit=None):
        self.fp, self.rank, self.state, self.db, self.refit = fp_scorer, rank_module, rank_state, db, refit

    def unseen(self, keys):
        # Track B refitted with these structures shown without spectra in every DEV list, because anything it
        # keeps per structure across lists would otherwise know them as measured compounds
        if self.refit is None:
            return self
        twin = CombinedScorer(self.fp, self.rank, self.refit(keys), self.db)
        twin.name = self.name
        return twin

    def extra_candidates(self, spectra):
        q = [neutral_mass(s["precursor_mz"], s["adduct"]) for s in spectra]
        q = [m for m in q if np.isfinite(m)]
        if self.db is None or not q:
            return []
        lo, hi = window(self.db.mass.values, float(np.median(q)), C.PPM)
        return self.db.smiles.values[lo:hi].tolist()

    def score(self, spectra, candidates):
        c = rank_input(candidates, np.asarray(self.fp.score(spectra, candidates), float))
        return self.rank.score(self.state, c, info_of(spectra))


def fit_rank(rank, items):
    return rank.fit(training_set(items)), lambda keys: rank.fit(training_set(items, novel=set(keys)))


# LightGBM models become their text dump, which loads in any LightGBM version, unlike a pickled sklearn wrapper
def portable(state):
    import lightgbm as lgb

    if isinstance(state, lgb.LGBMModel):
        return {LGB_KEY: state.booster_.model_to_string()}
    if isinstance(state, lgb.Booster):
        return {LGB_KEY: state.model_to_string()}
    if isinstance(state, dict):
        return {k: portable(v) for k, v in state.items()}
    if isinstance(state, (list, tuple)):
        return type(state)(portable(v) for v in state)
    return state


def restore(state):
    if isinstance(state, dict):
        if LGB_KEY in state:
            import lightgbm as lgb

            return lgb.Booster(model_str=state[LGB_KEY])
        return {k: restore(v) for k, v in state.items()}
    if isinstance(state, (list, tuple)):
        return type(state)(restore(v) for v in state)
    return state


def load_package(root, rank_run=None, use_database=True, device="cpu"):
    import pandas as pd

    root = Path(root)
    sel = json.loads((root / "ar_selection.json").read_text())
    rank_run = rank_run or sel["default_rank_run"]
    if rank_run not in sel["rank_runs"]:
        raise ValueError(f"rank run {rank_run} is not in this package: {sorted(sel['rank_runs'])}")
    fp = load_module(root / "experiment_fp.py").build_scorer(root, device=device)
    with open(root / f"rank_state_{rank_run}.pkl", "rb") as f:
        state = restore(pickle.load(f))
    db = pd.read_parquet(root / "structures.parquet") if use_database else None
    return CombinedScorer(fp, load_module(root / f"experiment_rank_{rank_run}.py"), state, db)


def _results(track):
    from autoresearch.run_loop import Results

    return Results(track)


def best_run(track):
    best = _results(track).best()
    if best is None:
        raise SystemExit(f"results_{track}.tsv has no best run yet")
    return best["id"]


def holdout(a):
    from src.evaluation.validate import evaluate, load_validation

    fp_dir = C.RUNS_DIR / (a.fp_run or best_run("fp"))
    rank_dir = C.RUNS_DIR / (a.rank_run or best_run("rank"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rank = load_module(rank_dir / C.TRACKS["rank"]["file"])
    state, refit = fit_rank(rank, rank_items(fp_dir / "eval" / "fp_scores.parquet"))
    with open(out / "rank_state.pkl", "wb") as f:
        pickle.dump(state, f)
    fp_scorer = load_module(fp_dir / C.TRACKS["fp"]["file"]).build_scorer(fp_dir / "artifact", device="cpu")
    use_db = CAND_TABLE_PATH.exists() and not a.no_db
    scorer = CombinedScorer(fp_scorer, rank, state, load_table() if use_db else None, refit)
    # The holdout queries are keyed by InChIKey14
    holdout_keys = set(load_validation(str(C.REF_DIR))[0])
    res = {
        "holdout": evaluate(scorer, ref_dir=str(C.REF_DIR)),
        "holdout_hide_true": evaluate(scorer.unseen(holdout_keys), ref_dir=str(C.REF_DIR), hide_true=True),
    }
    result = {
        "fp_run": fp_dir.name,
        "rank_run": rank_dir.name,
        "database_candidates": use_db,
        **{k: {m: float(v[m]) for m in ("mrr", "top1", "top10", "top25")} for k, v in res.items()},
    }
    (out / "holdout.json").write_text(json.dumps(result, indent=2))
    print("saved holdout:", (out / "holdout.json").resolve())


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 2**20), b""):
            h.update(block)
    return h.hexdigest()


def row_of(track, run_id):
    rows = [r for r in _results(track).rows() if r["id"] == run_id]
    if not rows:
        raise SystemExit(f"{run_id} is not in results_{track}.tsv")
    return rows[0]


def holdout_of(fp_run, rank_run):
    found = {}
    for f in sorted(C.RUNS_DIR.glob("**/holdout.json"), key=lambda p: p.stat().st_mtime):
        d = json.loads(f.read_text())
        if d.get("fp_run") == fp_run and d.get("rank_run") == rank_run:
            key = "with_database" if d.get("database_candidates") else "library_only"
            found[key] = {k: d[k] for k in ("holdout", "holdout_hide_true")} | {"file": str(f.relative_to(C.REPO_DIR))}
    return found


def metrics_of(run_id):
    m = json.loads((C.RUNS_DIR / run_id / "eval" / "metrics.json").read_text())
    return {k: round(float(m[k]), 4) for k in sorted(m) if k.startswith("dev") and isinstance(m[k], (int, float))}


def check_portable(rank, state, items, n=300):
    back = restore(pickle.loads(pickle.dumps(portable(state))))
    worst = 0.0
    for it in items[:n]:
        if len(it["cands"]) > 1:
            a = np.asarray(rank.score(state, it["cands"].copy(), it["info"]), float)
            b = np.asarray(rank.score(back, it["cands"].copy(), it["info"]), float)
            worst = max(worst, float(np.max(np.abs(a - b))))
    assert worst < 1e-9, f"portable rank state changes scores by up to {worst}"
    return worst


def notebook(default_rank, rank_runs):
    cells = [
        ("markdown", "# Cyril: autoresearch fingerprint model + re-ranker submission"),
        ("code", f"""import os
from pathlib import Path
RANK_RUN = None  # None = the package default ({default_rank}), packaged: {', '.join(rank_runs)}
USE_DATABASE = True  # False = training-library candidates only (what E103 used)
MODEL = None  # set the three roots by hand if the automatic search finds more than one match
SOURCE = None
TEST_PATH = None
INPUT = Path(os.environ.get("CASMI_INPUT", "/kaggle/input"))  # overridden only for a local dry run
WORK = Path(os.environ.get("CASMI_WORKING", "/kaggle/working"))
_wheel = next(INPUT.glob("**/rdkit-*.whl"), None)  # offline RDKit wheels, used only if RDKit is missing
WHEELS = _wheel.parent if _wheel else None"""),
        ("code", """import sys, json, time, shutil, subprocess, hashlib, importlib.util
import numpy as np
import pandas as pd


def unique_match(pattern):
    matches = list(INPUT.glob(pattern))
    if len(matches) != 1:
        raise ValueError(f"Expected one {pattern}, found {matches}. Configure an explicit path.")
    return matches[0]


MODEL = Path(MODEL) if MODEL else unique_match("**/ar_selection.json").parent
SOURCE = Path(SOURCE) if SOURCE else unique_match("**/casmi_src")
TEST_PATH = Path(TEST_PATH) if TEST_PATH else unique_match("**/test.parquet")
if importlib.util.find_spec("rdkit") is None:
    assert WHEELS is not None, "Attach compatible RDKit wheels and set WHEELS."
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-index", "--find-links", str(WHEELS), "rdkit"])
import rdkit, torch, lightgbm
sys.path.insert(0, str(SOURCE))


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


checksums = json.loads((MODEL / "checksums.json").read_text())
for name, expected_hash in checksums.items():
    assert digest(MODEL / name) == expected_hash, f"Checksum mismatch: {name}"
selection = json.loads((MODEL / "ar_selection.json").read_text())

# The experiment files import autoresearch.*, so the shipped modules go into a package folder
CODE_DIR = WORK / "ar_code"
(CODE_DIR / "autoresearch").mkdir(parents=True, exist_ok=True)
for name in selection["modules"]:
    shutil.copy(MODEL / name, CODE_DIR / "autoresearch" / name)
sys.path.insert(0, str(CODE_DIR))
from autoresearch.export import load_package
from src.data.build_reference import build
from src.evaluation.validate import make_submission

RANK_RUN = RANK_RUN or selection["default_rank_run"]
scorer = load_package(MODEL, RANK_RUN, use_database=USE_DATABASE)
print("fp run:", selection["fp_run"], "rank run:", RANK_RUN)
print("candidates:", "library and database" if USE_DATABASE else "library only")
print("rdkit:", rdkit.__version__, "lightgbm:", lightgbm.__version__, "torch:", torch.__version__)"""),
        ("code", """REF_DIR = WORK / "cyril_reference"
t0 = time.time()
build(str(TEST_PATH.parent / "train.parquet"), str(REF_DIR))
t1 = time.time()
sub = make_submission(scorer, str(TEST_PATH), str(REF_DIR), str(WORK / "submission.csv"))
expected = pd.read_parquet(TEST_PATH, columns=["molecule_id"]).molecule_id.drop_duplicates()
assert list(sub.columns) == ["molecule_id", "smiles"]
assert sub.molecule_id.is_unique and set(sub.molecule_id) == set(expected)
assert sub.smiles.notna().all()
assert sub.smiles.map(lambda s: 1 <= len(s.split(";")) <= 25 and all(s.split(";"))).all()
from rdkit import Chem
assert all(Chem.MolFromSmiles(s) is not None for row in sub.smiles for s in row.split(";"))
print(f"reference: {t1 - t0:.0f}s, scoring: {time.time() - t1:.0f}s")
print("validated submission:", sub.shape)
sub.head()"""),
    ]

    def cell(i, kind, src):
        c = {"id": f"cell-{i}", "cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            c |= {"execution_count": None, "outputs": []}
        return c

    return {
        "cells": [cell(i, k, s) for i, (k, s) in enumerate(cells)],
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
    }


def fresh_dir(path):
    if path.exists():
        ours = (path / "ar_selection.json").exists() or (path / "kernel-metadata.json").exists() or not any(path.iterdir())
        if not ours:
            raise SystemExit(f"{path} exists and was not written by this script; pick another --out")
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def package(a):
    fp_run = a.fp_run or best_run("fp")
    rank_runs = a.rank_run or [best_run("rank")]
    fp_dir = C.RUNS_DIR / fp_run
    out = Path(a.out)
    ds, nb = fresh_dir(out / DATASET), fresh_dir(out / NOTEBOOK)
    t0 = time.time()

    for name in MODULES:
        shutil.copy(C.AR_DIR / name, ds / name)
    shutil.copy(fp_dir / C.TRACKS["fp"]["file"], ds / "experiment_fp.py")
    for name in ("model.pt", "frag.json"):
        shutil.copy(fp_dir / "artifact" / name, ds / name)
    shutil.copy(CAND_TABLE_PATH, ds / "structures.parquet")
    shutil.copy(CAND_DIR / "manifest.json", ds / "candidates_manifest.json")

    items = rank_items(fp_dir / "eval" / "fp_scores.parquet")
    ranks = {}
    for run in rank_runs:
        code = C.RUNS_DIR / run / C.TRACKS["rank"]["file"]
        rank = load_module(code)
        state, _ = fit_rank(rank, items)
        worst = check_portable(rank, state, items)
        shutil.copy(code, ds / f"experiment_rank_{run}.py")
        with open(ds / f"rank_state_{run}.pkl", "wb") as f:
            pickle.dump(portable(state), f)
        r = row_of("rank", run)
        ranks[run] = dict(
            commit=r["commit"],
            description=r["description"],
            dev=metrics_of(run),
            holdout=holdout_of(fp_run, run),
            portable_max_diff=worst,
        )
        print(f"{run} portable state max diff: {worst:g}", flush=True)

    f = row_of("fp", fp_run)
    selection = dict(
        created=time.strftime("%Y-%m-%d %H:%M"),
        fp_run=fp_run,
        fp_commit=f["commit"],
        fp_description=f["description"],
        fp_dev=metrics_of(fp_run),
        default_rank_run=rank_runs[0],
        rank_runs=ranks,
        modules=list(MODULES),
        candidate_table=json.loads((CAND_DIR / "manifest.json").read_text()),
        candidate_ppm=C.PPM,
    )
    (ds / "ar_selection.json").write_text(json.dumps(selection, indent=1))
    sums = {p.name: sha256(p) for p in sorted(ds.iterdir()) if p.is_file()}
    (ds / "checksums.json").write_text(json.dumps(sums, indent=1))
    dataset_meta = dict(
        title=DATASET,
        id=f"{OWNER}/{DATASET}",
        licenses=[{"name": "CC0-1.0"}],
        description=f"Autoresearch pair {fp_run} + {', '.join(rank_runs)} for the CASMI 2026 notebook "
                    f"{OWNER}/{NOTEBOOK}. {COCONUT}",
    )
    (ds / "dataset-metadata.json").write_text(json.dumps(dataset_meta, indent=1))

    (nb / "notebook.ipynb").write_text(json.dumps(notebook(rank_runs[0], rank_runs), indent=1))
    kernel_meta = dict(
        id=f"{OWNER}/{NOTEBOOK}",
        title=NOTEBOOK,
        code_file="notebook.ipynb",
        language="python",
        kernel_type="notebook",
        is_private=True,
        enable_gpu=False,
        enable_tpu=False,
        enable_internet=False,
        dataset_sources=SOURCES,
        competition_sources=[COMPETITION],
        kernel_sources=[],
        model_sources=[],
    )
    (nb / "kernel-metadata.json").write_text(json.dumps(kernel_meta, indent=1))
    size = sum(p.stat().st_size for p in ds.iterdir()) / 2**20
    print(f"dataset: {size:.0f} MB, {len(sums)} files, {time.time() - t0:.0f}s")
    print("saved dataset:", ds.resolve())
    print("saved notebook:", nb.resolve())


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("holdout", help="score the pair on the team's 250-molecule val set")
    h.add_argument("--fp-run", default=None, help="default: best fp run")
    h.add_argument("--rank-run", default=None, help="default: best rank run")
    h.add_argument("--out", default=str(C.RUNS_DIR / "combined"))
    h.add_argument("--no-db", action="store_true", help="training-library candidates only (the old behaviour)")
    p = sub.add_parser("package", help="write the offline Kaggle dataset and notebook folders")
    p.add_argument("--fp-run", default=None, help="default: best fp run")
    p.add_argument("--rank-run", action="append", default=None, help="repeatable, the first is the default")
    p.add_argument("--out", default=str(C.REPO_DIR / "kaggle_upload"))
    a = ap.parse_args()
    holdout(a) if a.cmd == "holdout" else package(a)


if __name__ == "__main__":
    main()
