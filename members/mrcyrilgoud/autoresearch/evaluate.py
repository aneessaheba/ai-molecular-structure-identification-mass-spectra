import argparse
import hashlib
import importlib.util
import json
import pickle
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from autoresearch import config as C

SETS = ("dev1", "dev2", "dev3", "dev4")
N_FOLDS = 5
CLASS2_SIM = "unseen in fitted lists"


def load_dev():
    with open(C.DEV_PATH, "rb") as f:
        return pickle.load(f)


def load_module(path):
    spec = importlib.util.spec_from_file_location(f"ar_{Path(path).stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def manifest_hash():
    return hashlib.sha256(C.MANIFEST_PATH.read_bytes()).hexdigest()[:16]


def inputs_stamp(track, fp_run=None, compute="local"):
    stamp = {"dev": manifest_hash(), "metric": C.metric_id(track)}
    if C.TRACKS[track]["trains"]:
        stamp["compute"] = compute
    if track == "rank":
        stamp["fp_run"] = fp_run
        stamp["class2"] = CLASS2_SIM
    return stamp


def view(mol, set_name, track):
    # struct_idx is -1 for database candidates, so in DEV3 "a library row without spectra" would be the answer
    c = mol["cands"].drop(columns="struct_idx", errors="ignore")
    if "masked" in c:
        hide = c.pop("masked").values.astype(bool)
        if track == "fp":
            hide[:] = True
        c.loc[hide, ["cosine", "n_spectra"]] = 0
    c["has_spectra"] = c.n_spectra > 0
    return c


def info_of(spectra):
    return dict(
        n_query_spectra=len(spectra),
        precursor_mz=float(np.median([s["precursor_mz"] for s in spectra])),
        ionization_mode=spectra[0]["ionization_mode"],
    )


def rank_input(cands, fp):
    return cands.assign(has_spectra=cands.n_spectra > 0, fp=fp)


def rank_items(fp_scores_path):
    fp = {k: g.set_index("inchikey14").fp for k, g in pd.read_parquet(fp_scores_path).groupby(["set", "id"])}
    items = []
    for s, mols in load_dev().items():
        for mol in mols:
            c = view(mol, s, "rank")
            f = fp.get((s, mol["id"]))
            c = rank_input(c, c.inchikey14.map(f).fillna(0.0).values if f is not None else 0.0)
            items.append(dict(
                set=s,
                mol=mol,
                cands=c,
                info=info_of(mol["spectra"]),
                label=(c.inchikey14 == mol["true_key"]).astype(int).values,
                fold=zlib.crc32(mol["id"].encode()) % N_FOLDS,
            ))
    return items


def without_spectra(cands, keys):
    hide = cands.inchikey14.isin(keys).values if len(keys) else np.zeros(len(cands), bool)
    if not hide.any():
        return cands
    c = cands.copy()
    c.loc[hide, ["cosine", "n_spectra"]] = 0
    c["has_spectra"] = c.n_spectra > 0
    return c


def hides_truth(it):
    return not bool((it["cands"].n_spectra.values[it["label"] == 1] > 0).any())


def training_set(items, skip_fold=None, novel=()):
    # DEV2 and DEV3 hold the same molecules, so only the sets the metric is made of are fitted
    return [
        (without_spectra(it["cands"], novel).assign(label=it["label"]), it["info"])
        for it in items
        if it["fold"] != skip_fold and len(it["cands"]) and it["set"] in C.MIX_SETS
    ]


def result_row(set_name, mol, cands, scores, k=C.K):
    rr, rank = 0.0, None
    if len(cands):
        s = np.asarray(scores, dtype=float)
        assert s.shape == (len(cands),), f"expected {len(cands)} scores, got {s.shape}"
        # Score descending, ties broken by more library spectra
        order = np.lexsort((-cands.n_spectra.values, -np.where(np.isfinite(s), s, -np.inf)))
        hit = np.flatnonzero(cands.inchikey14.values[order][:k] == mol["true_key"])
        if hit.size:
            rank = int(hit[0] + 1)
            rr = 1.0 / rank
    return dict(set=set_name, id=mol["id"], rank=rank, rr=rr, in_db=mol.get("true_in_db"))


def subset(per, key):
    p = per[per.set == key.removesuffix("_in_db")]
    return p[p.in_db == True] if key.endswith("_in_db") else p  # noqa: E712


def summarize(per):
    m = {}
    for s in SETS:
        p = per[per.set == s]
        m[s] = float(p.rr.mean()) if len(p) else 0.0
        m[f"{s}_top1"] = float((p["rank"] == 1).mean()) if len(p) else 0.0
        m[f"{s}_top10"] = float((p["rank"] <= 10).mean()) if len(p) else 0.0
        if len(p) and p.in_db.notna().any():
            m[f"{s}_in_db"] = float(p.rr[p.in_db == True].mean())  # noqa: E712
    m["dev_mix"] = sum(w * m.get(k, 0.0) for k, w in C.DEV_MIX_WEIGHTS.items())
    return m


def eval_fp(code, artifact, out, device):
    mod = load_module(code)
    dev = load_dev()
    # Kaggle feasibility first, on 30 DEV2 molecules, before RDKit fingerprints are cached
    cpu = mod.build_scorer(artifact, device="cpu")
    sample = dev["dev2"][:30]
    t0 = time.time()
    for mol in sample:
        cpu.score(mol["spectra"], view(mol, "dev2", "fp"))
    extra = dict(
        cpu_sec_per_mol=(time.time() - t0) / max(len(sample), 1),
        artifact_mb=sum(f.stat().st_size for f in Path(artifact).rglob("*") if f.is_file()) / 2**20,
    )
    scorer = cpu if device == "cpu" else mod.build_scorer(artifact, device=device)
    rows, exports = [], []
    for s in SETS:
        for mol in dev.get(s, []):
            c = view(mol, s, "fp")
            sc = np.asarray(scorer.score(mol["spectra"], c), float) if len(c) else np.zeros(0)
            rows.append(result_row(s, mol, c, sc))
            exports.append(pd.DataFrame({"set": s, "id": mol["id"], "inchikey14": c.inchikey14.values, "fp": sc}))
    pd.concat(exports, ignore_index=True).to_parquet(out / "fp_scores.parquet")
    return pd.DataFrame(rows), extra


def eval_rank(code, fp_run):
    mod = load_module(code)
    items = rank_items(C.RUNS_DIR / fp_run / "eval" / "fp_scores.parquet")
    rows = []
    for k in range(N_FOLDS):
        fold = [it for it in items if it["fold"] == k]
        # Lists that hide their truth are scored by a fit in which those structures show no spectra in any list
        novel = {it["mol"]["true_key"] for it in fold if hides_truth(it)}
        as_is = mod.fit(training_set(items, skip_fold=k))
        unseen = mod.fit(training_set(items, skip_fold=k, novel=novel)) if novel else as_is
        for it in fold:
            hidden = hides_truth(it)
            c = without_spectra(it["cands"], novel) if hidden else it["cands"]
            sc = mod.score(unseen if hidden else as_is, c.copy(), it["info"]) if len(c) else np.zeros(0)
            rows.append(result_row(it["set"], it["mol"], c, sc))
    return pd.DataFrame(rows), {}


def p_better(per_new, per_best, metric, n=2000, seed=0):
    weights = C.DEV_MIX_WEIGHTS if metric == "dev_mix" else {metric: 1.0}
    rng = np.random.default_rng(seed)
    deltas = np.zeros(n)
    for key, w in weights.items():
        a = subset(per_new, key).set_index("id").rr
        d = (a - subset(per_best, key).set_index("id").rr.reindex(a.index).fillna(0.0)).values
        if len(d):
            deltas += w * d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float((deltas > 0).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=list(C.TRACKS), required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--fp-run", help="Track B: the Track A run whose scores to use")
    ap.add_argument("--compute", default="local", help="where a training track trained (recorded only)")
    ap.add_argument("--device", default="cpu", help="scoring device, CPU like the smoke test and Kaggle")
    a = ap.parse_args()
    run_dir = Path(a.run_dir)
    code, out = run_dir / C.TRACKS[a.track]["file"], run_dir / "eval"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.track == "fp":
        per, m = eval_fp(code, run_dir / "artifact", out, a.device)
    else:
        per, m = eval_rank(code, a.fp_run)
    m |= summarize(per)
    m["metric"] = m[C.TRACKS[a.track]["metric"]]
    m["inputs"] = inputs_stamp(a.track, a.fp_run, a.compute)
    m["eval_s"] = time.time() - t0
    problems = []
    if m.get("cpu_sec_per_mol", 0) > C.MAX_CPU_SEC_PER_MOL:
        problems.append(f"CPU {m['cpu_sec_per_mol']:.2f}s/molecule")
    if m.get("artifact_mb", 0) > C.MAX_ARTIFACT_MB:
        problems.append(f"artifact {m['artifact_mb']:.0f} MB")
    m["infeasible"] = "; ".join(problems)
    per.to_csv(out / "per_molecule.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m))


if __name__ == "__main__":
    main()
