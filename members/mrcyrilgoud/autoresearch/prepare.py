import argparse
import hashlib
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# Run as a script (python -I autoresearch/prepare.py), so the repo root is not on the path yet
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autoresearch import config as C  # noqa: E402
from src.data.dataset import TEST_ADDUCTS, VAL_LIB, load_training, validation_keys  # noqa: E402
from src.data.spectra import formula_mass, neutral_mass  # noqa: E402
from src.features.featurize import bin_spectrum, metadata_vector, morgan_fp  # noqa: E402
from src.models.library_search import ReferenceLibrary, prepare_queries, query_molecule  # noqa: E402

QUERY_COLS = [
    "ingest_lib", "inchikey14", "normalized_smiles", "adduct", "ionization_mode",
    "precursor_mz", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities",
]
CAND_DIR = C.REF_DIR / "candidates"
CAND_TABLE_PATH = CAND_DIR / "structures.parquet"


# experiment_fp imports this, so the training cache and the scorer use the same 1512 features
def featurize(s):
    v = np.empty(1512, np.float32)
    v[:1000] = bin_spectrum(s["mz"], s["intensity"])
    v[1000:1500] = bin_spectrum(s["precursor_mz"] - np.asarray(s["mz"]), s["intensity"], max_mz=500)
    v[1500:] = metadata_vector(s["adduct"], s["collision_energy"], s["precursor_mz"])
    return v


def _quota(libs, n):
    q = {lib: int(n * share) for lib, share in C.DEV_LIB_SHARE.items() if lib in libs}
    rest = [l for l in libs if l not in q]
    each = (n - sum(q.values())) // max(len(rest), 1)
    return q | {l: each for l in rest}


def _sample(pairs, n, rng, taken):
    out = []
    for lib, q in _quota(sorted(pairs.ingest_lib.unique()), n).items():
        pool = pairs[(pairs.ingest_lib == lib) & ~pairs.inchikey14.isin(taken)]
        pick = pool.sample(min(q, len(pool)), random_state=int(rng.integers(2**31)))
        taken.update(pick.inchikey14)
        out.append(pick)
    return pd.concat(out, ignore_index=True)


def select_dev(sizes, seed=C.SEED):
    columns = ["ingest_lib", "inchikey14", "adduct", "precursor_error_ppm"]
    meta = pq.read_table(C.TRAIN_PATH, columns=columns).to_pandas()
    meta["row"] = np.arange(len(meta))
    # Same precursor error limit as load_training
    ok = (
        (meta.ingest_lib != VAL_LIB)
        & meta.adduct.isin(TEST_ADDUCTS)
        & (meta.precursor_error_ppm.abs().fillna(0) <= 20)
        & ~meta.inchikey14.isin(validation_keys(str(C.TRAIN_PATH)))
    )
    meta = meta[ok]
    pairs = meta[["inchikey14", "ingest_lib"]].drop_duplicates()
    n_libs = pairs.groupby("inchikey14").size()
    rng = np.random.default_rng(seed)
    # _sample adds to taken, so DEV1 and DEV2 share no structure
    taken = set()
    chosen = {
        "dev1": _sample(pairs[pairs.inchikey14.map(n_libs) >= 2], sizes["dev1"], rng, taken),
        "dev2": _sample(pairs, sizes["dev2"], rng, taken),
    }
    rows = {}
    for name, sel in chosen.items():
        m = meta.merge(sel, on=["inchikey14", "ingest_lib"])
        m = m.sample(frac=1, random_state=seed).groupby(["inchikey14", "ingest_lib"]).head(C.MAX_SPECTRA_PER_MOL)
        rows[name] = np.sort(m.row.values)
    return rows


def read_rows(rows, columns=QUERY_COLS):
    pf = pq.ParquetFile(C.TRAIN_PATH)
    parts, start = [], 0
    for rg in range(pf.metadata.num_row_groups):
        n = pf.metadata.row_group(rg).num_rows
        lo, hi = np.searchsorted(rows, [start, start + n])
        if hi > lo:
            parts.append(pf.read_row_group(rg, columns=columns).take(rows[lo:hi] - start).to_pandas())
        start += n
    return pd.concat(parts, ignore_index=True).assign(row=rows)


_LIB = None


def _table(item):
    mol_id, spectra = item
    ranked = query_molecule(_LIB, spectra, ppm=C.PPM, max_ref_per_struct=None)
    cols = ["struct_idx", "smiles", "inchikey14", "formula", "mass", "n_spectra", "cosine"]
    if not ranked:
        return mol_id, pd.DataFrame(columns=cols)
    idx = np.array([s for s, _ in ranked])
    score = np.array([v for _, v in ranked]) - 1e-3 * _LIB.prior[idx]
    st = _LIB.structs.iloc[idx]
    return mol_id, pd.DataFrame({
        "struct_idx": idx,
        "smiles": st.smiles.values,
        "inchikey14": st.inchikey14.values,
        "formula": st.formula.values,
        "mass": st.mass.values,
        "n_spectra": _LIB.spec_count[idx],
        "cosine": score,
    })


def _tables(lib, queries, workers):
    # Forked workers share the library through this global instead of pickling it
    global _LIB
    _LIB = lib
    try:
        if workers <= 1:
            return dict(map(_table, queries.items()))
        with mp.get_context("fork").Pool(workers) as pool:
            return dict(pool.imap_unordered(_table, queries.items(), chunksize=4))
    finally:
        _LIB = None


def build_dev(sizes, workers):
    t0 = time.time()
    rows = select_dev(sizes)
    df = read_rows(np.union1d(rows["dev1"], rows["dev2"]))
    df["molecule_id"] = df.inchikey14 + "|" + df.ingest_lib
    rng = np.random.default_rng(C.SEED + 1)
    out = {}
    for name in ("dev1", "dev2"):
        part = df[df.row.isin(rows[name])]
        queries = prepare_queries(part)
        info = part.drop_duplicates("molecule_id").set_index("molecule_id")
        if name == "dev1":
            tables = {}
            for lib_name, ids in info.groupby("ingest_lib").groups.items():
                lib = ReferenceLibrary(str(C.REF_DIR), exclude_libs=[VAL_LIB, lib_name])
                tables.update(_tables(lib, {m: queries[m] for m in ids}, workers))
                print(f"  dev1 {lib_name}: {len(ids)} molecules, {time.time() - t0:.0f}s", flush=True)
        else:
            tables = _tables(ReferenceLibrary(str(C.REF_DIR), exclude_libs=[VAL_LIB]), queries, workers)
        mols = []
        for mol_id, spectra in queries.items():
            cands, key = tables[mol_id], info.loc[mol_id, "inchikey14"]
            if name == "dev2":
                cands = cands.assign(masked=rng.random(len(cands)) < C.DEV2_DECOY_MASK_RATE)
                cands.loc[cands.inchikey14 == key, "masked"] = True
                # Shuffled, so the candidate order can't give the answer away
                cands = cands.sample(frac=1, random_state=int(rng.integers(2**31)))
            mols.append(dict(
                id=mol_id,
                true_key=key,
                lib=info.loc[mol_id, "ingest_lib"],
                spectra=spectra,
                cands=cands.reset_index(drop=True),
                true_in_pool=bool((cands.inchikey14 == key).any()),
            ))
        out[name] = mols
        in_pool = np.mean([m["true_in_pool"] for m in mols])
        print(f"{name}: {len(mols)} molecules, true structure in pool {in_pool:.1%}, {time.time() - t0:.0f}s", flush=True)
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(C.DEV_PATH, "wb") as f:
        pickle.dump(out, f)
    print("saved DEV sets:", C.DEV_PATH.resolve())
    return out


def _standardise(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    RDLogger.DisableLog("rdApp.*")
    try:
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if mol is None:
            return None
        if "." in smiles:
            mol = rdMolStandardize.LargestFragmentChooser().choose(mol)
        if any(a.GetFormalCharge() for a in mol.GetAtoms()):
            mol = rdMolStandardize.Uncharger().uncharge(mol)
        key = Chem.MolToInchiKey(mol)
        return (key[:14], Chem.MolToSmiles(mol, isomericSmiles=False), CalcMolFormula(mol)) if key else None
    except Exception:
        return None


def build_candidates(csv, smiles_col="canonical_smiles"):
    t0 = time.time()
    raw = pd.read_csv(csv, usecols=[smiles_col], dtype=str)[smiles_col].dropna().drop_duplicates()
    with mp.get_context("fork").Pool() as pool:
        rows = [r for r in pool.imap(_standardise, raw.values, chunksize=2000) if r]
    df = pd.DataFrame(rows, columns=["inchikey14", "smiles", "formula"]).drop_duplicates("inchikey14")
    # NaN for charged formulas and unsupported elements
    df["mass"] = df.formula.map(formula_mass)
    df = df.dropna(subset=["mass"]).sort_values("mass").reset_index(drop=True)
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(CAND_TABLE_PATH, index=False)
    info = dict(
        source=Path(csv).name,
        sha256=hashlib.sha256(Path(csv).read_bytes()).hexdigest(),
        rows_in=int(len(raw)),
        structures=int(len(df)),
        built=time.strftime("%Y-%m-%d %H:%M"),
    )
    (CAND_DIR / "manifest.json").write_text(json.dumps(info, indent=2))
    print(f"candidate structures: {len(df):,} from {len(raw):,} SMILES ({time.time() - t0:.0f}s)")
    print("saved candidate table:", CAND_TABLE_PATH.resolve())


def window(masses, mass, ppm=C.PPM):
    tol = mass * ppm * 1e-6
    return np.searchsorted(masses, [mass - tol, mass + tol])


def load_table():
    return pd.read_parquet(CAND_TABLE_PATH)


def _counts(masses, queries):
    n = np.array([np.diff(window(masses, m))[0] for m in queries])
    return dict(
        queries=int(len(n)),
        with_candidates=float((n > 0).mean()),
        median=float(np.median(n)),
        p90=float(np.percentile(n, 90)),
        max=int(n.max()),
    )


def coverage():
    db = load_table()
    keys, lib = set(db.inchikey14), pd.read_parquet(C.REF_DIR / "structures.parquet")
    both = np.sort(np.concatenate([db.mass.values, lib.mass.values[~lib.inchikey14.isin(keys).values]]))
    out = dict(table=json.loads((CAND_DIR / "manifest.json").read_text()), ppm=C.PPM)

    hold = (
        pq.read_table(
            C.TRAIN_PATH,
            columns=["ingest_lib", "inchikey14", "molecular_formula"],
            filters=[("ingest_lib", "=", "enveda-np-examples")],
        )
        .to_pandas()
        .drop_duplicates("inchikey14")
    )
    hold_mass = hold.molecular_formula.map(formula_mass).dropna().values
    out["holdout"] = dict(
        molecules=int(len(hold)),
        true_in_table=float(hold.inchikey14.isin(keys).mean()),
        true_in_library=float(hold.inchikey14.isin(set(lib.inchikey14)).mean()),
        candidates_table=_counts(db.mass.values, hold_mass),
        candidates_table_plus_library=_counts(both, hold_mass),
    )
    with open(C.DEV_PATH, "rb") as f:
        dev = pickle.load(f)
    for s, mols in dev.items():
        true = pd.Series([m["true_key"] for m in mols])
        by_lib = true.isin(keys).groupby(pd.Series([m["lib"] for m in mols])).mean().round(3).to_dict()
        out[s] = dict(molecules=int(len(mols)), true_in_table=float(true.isin(keys).mean()), by_library=by_lib)

    columns = ["molecule_id", "precursor_mz", "adduct"]
    test = pq.read_table(C.TRAIN_PATH.parent / "test.parquet", columns=columns).to_pandas()
    test["mass"] = [neutral_mass(p, a) for p, a in zip(test.precursor_mz, test.adduct)]
    q = test.groupby("molecule_id").mass.median().dropna().values
    out["test"] = dict(
        candidates_library=_counts(np.sort(lib.mass.values), q),
        candidates_table=_counts(db.mass.values, q),
        candidates_table_plus_library=_counts(both, q),
    )
    (CAND_DIR / "coverage.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print("saved coverage:", (CAND_DIR / "coverage.json").resolve())


def build_db_sets(dev, seed=C.SEED + 2):
    db = load_table()
    masses, keys, rng = db.mass.values, set(db.inchikey14), np.random.default_rng(seed)

    def with_database(mol, hide_true):
        c = mol["cands"].drop(columns="masked", errors="ignore")
        c["masked"] = (c.inchikey14 == mol["true_key"]).values & hide_true
        q = [neutral_mass(s["precursor_mz"], s["adduct"]) for s in mol["spectra"]]
        q = [m for m in q if np.isfinite(m)]
        if q:
            lo, hi = window(masses, float(np.median(q)), C.PPM)
            add = db.iloc[lo:hi]
            add = add[~add.inchikey14.isin(c.inchikey14)].assign(struct_idx=-1, n_spectra=0, cosine=0.0, masked=True)
            c = pd.concat([c, add[c.columns]], ignore_index=True) if len(c) else add[c.columns]
        # Shuffled, so the candidate order can't give the answer away
        c = c.sample(frac=1, random_state=int(rng.integers(2**31))).reset_index(drop=True)
        return dict(
            mol,
            cands=c,
            true_in_pool=bool((c.inchikey14 == mol["true_key"]).any()),
            true_in_db=mol["true_key"] in keys,
        )

    # DEV3 also takes the DEV1 molecules whose true structure the database holds, the test-like group
    in_db = [m for m in dev["dev1"] if m["true_key"] in keys]
    out = {
        "dev3": [with_database(m, True) for m in dev["dev2"] + in_db],
        "dev4": [with_database(m, False) for m in dev["dev1"]],
    }
    for name, mols in out.items():
        n = np.array([len(m["cands"]) for m in mols])
        in_pool = np.mean([m["true_in_pool"] for m in mols])
        in_table = np.mean([m["true_in_db"] for m in mols])
        print(
            f"{name}: {len(mols)} molecules, median {np.median(n):.0f} candidates (max {n.max()}), "
            f"true structure in pool {in_pool:.1%}, in the database {in_table:.1%}",
            flush=True,
        )
    return out


def _packed_fp(smiles):
    v = morgan_fp(smiles)
    return np.packbits(v), bool(v.any())


def build_train_cache(exclude_keys, workers, max_per_structure=3, sample=None, val_frac=0.02, top_n=64):
    t0 = time.time()
    d = C.TRAIN_CACHE
    d.mkdir(parents=True, exist_ok=True)
    # load_training leaves out the holdout library
    df = load_training(max_per_structure=max_per_structure, sample=sample, top_n=top_n)
    df = df[~df.inchikey14.isin(exclude_keys)].reset_index(drop=True)
    keys, y = np.unique(df.inchikey14.values, return_inverse=True)
    smiles = df.groupby("inchikey14").smiles.first().reindex(keys).values
    with mp.get_context("fork").Pool(workers) as pool:
        packed = pool.map(_packed_fp, smiles, chunksize=2000)
    fp = np.stack([p for p, _ in packed])
    valid = np.array([ok for _, ok in packed])
    df, y = df[valid[y]].reset_index(drop=True), y[valid[y]]

    n = len(df)
    X = np.lib.format.open_memmap(d / "X.npy", "w+", np.float16, (n, 1512))
    pmz = np.zeros((n, top_n), np.float32)
    pint = np.zeros((n, top_n), np.float16)
    for i, r in enumerate(df.itertuples(index=False)):
        X[i] = featurize(r._asdict())
        pmz[i, :len(r.mz)] = r.mz
        pint[i, :len(r.mz)] = r.intensity
    X.flush()
    val_struct = np.random.default_rng(C.SEED).random(len(keys)) < val_frac
    np.save(d / "peaks_mz.npy", pmz)
    np.save(d / "peaks_int.npy", pint)
    np.save(d / "precursor.npy", df.precursor_mz.values.astype(np.float32))
    np.save(d / "y.npy", y.astype(np.int32))
    np.save(d / "fp_bits.npy", fp)
    pd.DataFrame({"inchikey14": keys, "smiles": smiles}).to_parquet(d / "structures.parquet")
    pd.DataFrame({
        "lib": df.ingest_lib.values,
        "adduct": df.adduct.values,
        "ionization_mode": df.ionization_mode.values,
        "collision_energy": df.collision_energy.values,
        "is_val": val_struct[y],
    }).to_parquet(d / "rows.parquet")
    print(f"train cache: {n:,} spectra, {valid.sum():,} structures, {time.time() - t0:.0f}s", flush=True)
    print("saved train cache:", d.resolve())


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--only",
        choices=["fetch", "dev", "train", "dev3", "candidates", "coverage"],
        help="fetch loads data/raw/ from Drive, dev3 rebuilds DEV3 and DEV4 from the existing DEV1, DEV2 and "
             "candidate table, candidates builds the candidate table from --csv, coverage measures its coverage",
    )
    ap.add_argument("--sample", type=int, default=None, help="training spectra (quick tests)")
    ap.add_argument("--dev-size", type=int, default=None, help="molecules per DEV set (quick tests)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--drive-dir", default=None, help="Drive folder holding train.parquet (if not in data/raw)")
    ap.add_argument("--csv", help="with --only candidates, the structure database's CSV")
    ap.add_argument("--smiles-col", default="canonical_smiles", help="with --only candidates, its SMILES column")
    args = ap.parse_args()
    if args.only == "candidates":
        if not args.csv:
            ap.error("--only candidates needs --csv")
        return build_candidates(args.csv, args.smiles_col)
    if args.only == "coverage":
        return coverage()
    if args.only == "fetch" or not C.TRAIN_PATH.exists():
        from autoresearch.compute import DRIVE_DIR, fetch

        fetch(args.drive_dir or DRIVE_DIR)
        if args.only == "fetch":
            return
    if not (C.REF_DIR / "ref_meta.parquet").exists():
        from src.data.build_reference import build

        print("building the reference library ...", flush=True)
        build(str(C.TRAIN_PATH), str(C.REF_DIR))
    sizes = {k: args.dev_size or v for k, v in C.DEV_SIZE.items()}
    if args.only in (None, "dev"):
        dev = build_dev(sizes, args.workers)
    else:
        with open(C.DEV_PATH, "rb") as f:
            dev = pickle.load(f)
    if args.only != "train" and CAND_TABLE_PATH.exists():
        dev.update(build_db_sets(dev))
        # Swapped in whole, because a running evaluation may be reading the file
        tmp = C.DEV_PATH.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(dev, f)
        os.replace(tmp, C.DEV_PATH)
        print("saved DEV sets with DEV3 and DEV4:", C.DEV_PATH.resolve())
    if args.only in (None, "train"):
        build_train_cache({m["true_key"] for s in dev.values() for m in s}, args.workers, sample=args.sample)
    extra = {"dev3": json.loads((CAND_DIR / "manifest.json").read_text()), "dev4": True} if "dev3" in dev else {}
    src_files = ("src/data/spectra.py", "src/models/library_search.py", "src/features/featurize.py")
    manifest = dict(
        created=time.strftime("%Y-%m-%d %H:%M"),
        sizes=sizes,
        sample=args.sample,
        **extra,
        ppm=C.PPM,
        mask_rate=C.DEV2_DECOY_MASK_RATE,
        seed=C.SEED,
        code={f: _sha(C.AR_DIR / f) for f in ("config.py", "prepare.py", "evaluate.py")},
        src={f: _sha(C.REPO_DIR / f) for f in src_files},
    )
    C.MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    print("saved manifest:", C.MANIFEST_PATH.resolve())


if __name__ == "__main__":
    main()
