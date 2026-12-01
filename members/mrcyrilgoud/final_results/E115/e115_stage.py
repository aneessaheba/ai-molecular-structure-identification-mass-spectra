import json
import math
import os
import sys
import time
from pathlib import Path

K = 25
DEFAULTS = {
    "scorer": "e112core",  # e112core or e106
    "reorder": True,  # ranks 2 to 25 by -gamma ln(rank) + lam z(our score)
    "lam": 0.35,  # weight of our z-score, the stack's NPX weight
    "gamma": 1.5,  # weight of ln(rank), the stack's APRIOR and NPX value
    "insert": True,  # our best missing candidate enters the list
    "insert_lead": 1.0,  # its lead over our next candidate, in z of our own list
    "insert_pos": 3,  # the rank it enters at
    "challenge": False,  # our pick among the stack's top ranks may take rank 1
    "challenge_lead": 1.0,  # its lead over the stack's leader, in z of the list
    "challenge_depth": 5,  # deepest stack rank a challenger may come from
    "lib_gate": 0.825,  # a library match at or above this vouches for the leader
    "ppm": 15,  # mass window of our own candidate list
    "alias_top": 40,  # rows of our list checked for a tautomer of a stack candidate
    "max_smiles_len": 250,  # longer SMILES skip the tautomer step
}
ADDUCT_ALIAS = {
    "[M+NH4]+": ("[M+H]+", 17.026547),  # 18.033823 - 1.007276
    "[M+CH2O2-H]-": ("[M-H]-", 46.005477),  # 44.998201 + 1.007276
    "[M+HCOO]-": ("[M-H]-", 46.005477),
    "[M+CHO2]-": ("[M-H]-", 46.005477),
}


def alias_adducts(tbl, alias=None, on=True):
    if not on:
        return tbl
    import pandas as pd

    alias = alias or ADDUCT_ALIAS
    out = tbl.copy()
    mid = out["molecule_id"].astype(str)
    adduct = out["adduct"].astype(str)
    # A molecule with any [M+H]+ or [M-H]- spectrum keeps all of its rows as they are
    covered = set(mid[adduct.isin({dst for dst, _ in alias.values()})])
    prec = pd.to_numeric(out["precursor_mz"], errors="coerce")
    new_adduct = adduct.copy()
    for src, (dst, shift) in alias.items():
        rows = (adduct == src) & ~mid.isin(covered)
        new_adduct[rows] = dst
        prec[rows] = prec[rows] - shift
    out["adduct"] = new_adduct.astype(object)
    out["precursor_mz"] = prec
    return out


def zscores(values):
    finite = [v for v in values if v is not None and math.isfinite(v)]
    if len(finite) < 2:
        return [0.0] * len(values)
    mean = sum(finite) / len(finite)
    sd = math.sqrt(sum((v - mean) ** 2 for v in finite) / len(finite))
    if sd <= 0:
        return [0.0] * len(values)
    return [(v - mean) / sd if v is not None and math.isfinite(v) else 0.0 for v in values]


def reorder(lst, z, lam, gamma, lock=1):
    assert len(lst) == len(z)
    head, tail = list(lst[:lock]), list(range(lock, len(lst)))
    key = {i: -gamma * math.log(i + 1) + lam * z[i] for i in tail}
    return head + [lst[i] for i in sorted(tail, key=lambda i: -key[i])]


def insert(lst, cand, pos, k=K):
    assert cand not in lst
    at = min(pos - 1, len(lst))
    return (lst[:at] + [cand] + lst[at:])[:k]


def challenge(lst, z, depth, lead):
    assert len(lst) == len(z)
    rivals = range(1, min(depth, len(lst)))
    if not rivals:
        return list(lst)
    best = max(rivals, key=lambda i: (z[i], -i))
    if z[best] - z[0] < lead:
        return list(lst)
    return [lst[best], lst[0]] + [x for i, x in enumerate(lst) if i not in (0, best)]


def apply_rules(lst, z, cfg, own_top=None, own_lead=0.0, unsure=False):
    new, done = list(lst), set()
    z_of = dict(zip(lst, z))
    if cfg.get("challenge") and unsure:
        swapped = challenge(
            new,
            [z_of[s] for s in new],
            cfg["challenge_depth"],
            cfg["challenge_lead"],
        )
        if swapped != new:
            new, done = swapped, done | {"challenge"}
    if cfg.get("reorder"):
        moved = reorder(new, [z_of[s] for s in new], cfg["lam"], cfg["gamma"])
        if moved != new:
            new, done = moved, done | {"reorder"}
    if cfg.get("insert") and own_top and own_top not in new and own_lead >= cfg["insert_lead"]:
        new, done = insert(new, own_top, cfg["insert_pos"]), done | {"insert"}
    return new, done


def valid_list(lst):
    return (
        1 <= len(lst) <= K
        and len(set(lst)) == len(lst)
        and all(isinstance(s, str) and s and ";" not in s and "\n" not in s for s in lst)
    )


class Keys:
    def __init__(self, max_len):
        self.max_len, self._raw, self._taut = max_len, {}, {}

    def raw(self, smiles):
        if smiles not in self._raw:
            from src.evaluation.metric import smiles_to_ik14

            try:
                self._raw[smiles] = smiles_to_ik14(smiles, tautomer=False)
            except Exception:
                self._raw[smiles] = None
        return self._raw[smiles]

    def taut(self, smiles):
        if smiles not in self._taut:
            from src.evaluation.metric import smiles_to_ik14

            key = None
            # Tautomer canonicalisation can take seconds on a large molecule
            if isinstance(smiles, str) and len(smiles) <= self.max_len:
                try:
                    key = smiles_to_ik14(smiles, tautomer=True)
                except Exception:
                    key = None
            self._taut[smiles] = key or self.raw(smiles)
        return self._taut[smiles]


def score_list(score_fn, extra_fn, library_cands, spectra, lst, keys, cfg):
    import numpy as np
    from src.evaluation.validate import _add_extra

    # The ranker's features are relative to the list, so the stack's candidates are scored inside our own list
    own = _add_extra(library_cands, extra_fn(spectra))
    union = _add_extra(own, [s for s in lst if keys.raw(s)])
    if not len(union):
        return [float("nan")] * len(lst), None, 0.0
    values = np.asarray(score_fn(spectra, union), dtype=float)
    union = union.assign(score=values).sort_values(
        ["score", "n_spectra"],
        ascending=False,
        kind="stable",
    )
    by_raw = union.groupby("inchikey14").score.max()
    head = union.head(cfg["alias_top"])
    by_taut = {}
    for s, v in zip(head.smiles, head.score):
        k = keys.taut(s)
        if k is not None and (k not in by_taut or v > by_taut[k]):
            by_taut[k] = v
    out = []
    for s in lst:
        v = max(
            float(by_raw.get(keys.raw(s), float("-inf"))),
            float(by_taut.get(keys.taut(s), float("-inf"))),
        )
        out.append(v if math.isfinite(v) else float("nan"))
    finite = values[np.isfinite(values)]
    sd = float(finite.std()) if len(finite) > 1 else 0.0
    top = union.iloc[0]
    top_key = keys.taut(top.smiles)
    rest = [v for s, v in zip(head.smiles[1:], head.score[1:]) if keys.taut(s) != top_key]
    lead = (float(top.score) - float(rest[0])) / sd if rest and sd > 0 else 0.0
    listed = {keys.taut(s) for s in lst}
    own_top = top.smiles if top_key is not None and top_key not in listed else None
    return out, own_top, lead


def digest(path):
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def build_scorer(kind, model, lib, work, log=print):
    import importlib.util
    import shutil

    model, work = Path(model), Path(work)
    for name, expected in json.loads((model / "checksums.json").read_text()).items():
        assert digest(model / name) == expected, f"checksum mismatch: {name}"
    spec = importlib.util.spec_from_file_location("ar_kaggle_scorer", model / "kaggle_scorer.py")
    ks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ks)
    code = ks.install(model, work / "ar_code").parent
    if kind == "e106":
        pair = ks.build(model, None, use_database=True)
        return (lambda spectra, cands: pair.score(spectra, cands)), pair.extra_candidates
    assert kind == "e112core", kind
    for name in ("e112_scorer.py", "model_analog_coconut.py"):
        shutil.copy(model / name, code / name)
    import e112_scorer as E
    from autoresearch.kaggle_scorer import build as build_pair

    E.alias_old_package()
    pair = build_pair(model, None, use_database=True)
    log("pair: loaded")
    analog = E.analog_scorer(lib)
    log("analog index: built")

    def fused(spectra, cands):
        return E.zscore(pair.score(spectra, cands)) + E.zscore(analog.score(spectra, cands))

    return fused, pair.extra_candidates


def unsure_molecules(sub, evidence, pre_extlib, gate):
    import pandas as pd

    if not (evidence and pre_extlib and os.path.exists(evidence) and os.path.exists(pre_extlib)):
        return set()
    lib_max = (
        pd.read_parquet(evidence, columns=["molecule_id", "library_max"])
        .groupby("molecule_id")
        .library_max.max()
    )
    lib_max = {str(k): float(v) for k, v in lib_max.items()}
    pre = dict(pd.read_csv(pre_extlib, dtype=str, keep_default_na=False).values)
    return {
        str(m)
        for m, x in zip(sub.molecule_id, sub.smiles)
        if not lib_max.get(str(m), 0.0) >= gate and pre.get(m, x).split(";")[0] == x.split(";")[0]
    }


def run(c, log=print):
    t0 = time.time()
    cfg = {**DEFAULTS, **(c.get("cfg") or {})}
    deadline = t0 + float(c["deadline_s"]) if c.get("deadline_s") else None
    work = Path(c["work"])
    work.mkdir(parents=True, exist_ok=True)
    if c.get("source") and str(c["source"]) not in sys.path:
        sys.path.insert(0, str(c["source"]))
    import numpy as np
    import pandas as pd
    import torch

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    from src.models.library_search import ReferenceLibrary, candidate_table, prepare_queries

    audit = {
        "status": "started",
        "cfg": cfg,
        "versions": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "python": sys.version.split()[0],
        },
    }
    # Without scikit-learn the ranker drops parts of itself and still returns scores
    try:
        import lightgbm
        import rdkit
        import sklearn

        audit["versions"].update(
            lightgbm=lightgbm.__version__,
            rdkit=rdkit.__version__,
            sklearn=sklearn.__version__,
        )
    except ImportError as e:
        raise SystemExit(f"missing package: {e}")

    sub = pd.read_csv(c["sub"], dtype=str, keep_default_na=False)
    assert list(sub.columns) == ["molecule_id", "smiles"], list(sub.columns)
    ref = c.get("ref")
    if not ref:
        from src.data.build_reference import build as build_reference

        ref = work / "reference"
        build_reference(str(c["train"]), str(ref))
    lib = ReferenceLibrary(str(ref))
    audit["reference_s"] = round(time.time() - t0)
    log(f"reference seconds: {audit['reference_s']}")
    score_fn, extra_fn = build_scorer(cfg["scorer"], c["model"], lib, work, log)
    audit["scorer_s"] = round(time.time() - t0)
    queries = prepare_queries(pd.read_parquet(c["test"]))
    unsure = set()
    if cfg["challenge"]:
        unsure = unsure_molecules(sub, c.get("evidence"), c.get("pre_extlib"), cfg["lib_gate"])
    only = set(map(str, c["only"])) if c.get("only") else None
    keys = Keys(cfg["max_smiles_len"])
    counts = {
        "scored": 0,
        "skipped_deadline": 0,
        "skipped_other": 0,
        "failed": 0,
        "changed": 0,
        "reorder": 0,
        "insert": 0,
        "challenge": 0,
        "rank1_changed": 0,
    }
    new, rows = [], []
    t1 = time.time()
    for mid, text in zip(sub.molecule_id, sub.smiles):
        lst = [s for s in text.split(";") if s][:K]
        if (only is not None and str(mid) not in only) or mid not in queries or not lst:
            counts["skipped_other"] += 1
            new.append(text)
            continue
        if deadline is not None and time.time() > deadline:
            counts["skipped_deadline"] += 1
            new.append(text)
            continue
        try:
            own = candidate_table(lib, queries[mid], ppm=cfg["ppm"])
            scores, own_top, lead = score_list(score_fn, extra_fn, own, queries[mid], lst, keys, cfg)
            out, done = apply_rules(lst, zscores(scores), cfg, own_top, lead, str(mid) in unsure)
            assert valid_list(out) and (set(out) - set(lst)) <= {own_top}, (mid, out[:3])
        except Exception as e:
            counts["failed"] += 1
            log(f"failed molecule: {mid} {e!r}")
            new.append(text)
            continue
        counts["scored"] += 1
        counts["changed"] += out != lst
        counts["rank1_changed"] += out[0] != lst[0]
        for name in done:
            counts[name] += 1
        rows.append(
            {
                "molecule_id": mid,
                "n": len(lst),
                "actions": "+".join(sorted(done)),
                "own_lead": round(lead, 3),
                "scored": sum(math.isfinite(v) for v in scores),
                "moved": sum(a != b for a, b in zip(out, lst)),
                "first_move": next((i + 1 for i, (a, b) in enumerate(zip(out, lst)) if a != b), 0),
            }
        )
        new.append(";".join(out))
        if counts["scored"] % 25 == 0:
            log(f"molecules scored: {counts['scored']}, seconds: {time.time() - t1:.0f}")
    res = sub.copy()
    res["smiles"] = new
    assert len(res) == len(sub) and (res.molecule_id == sub.molecule_id).all()
    assert res.smiles.map(lambda s: 1 <= len(s.split(";")) <= K and all(s.split(";"))).all()
    tmp = str(c["out"]) + ".tmp"
    res.to_csv(tmp, index=False)
    os.replace(tmp, c["out"])
    audit.update(
        status="done",
        counts=counts,
        molecules=len(sub),
        unsure=len(unsure),
        scoring_s=round(time.time() - t1),
        total_s=round(time.time() - t0),
        s_per_molecule=round((time.time() - t1) / max(1, counts["scored"]), 2),
    )
    Path(c["audit"]).write_text(json.dumps(audit, indent=1))
    if rows:
        pd.DataFrame(rows).to_csv(Path(c["audit"]).with_suffix(".csv"), index=False)
    log(f"saved submission: {c['out']}")
    log(f"counts: {counts}")
    log(f"total seconds: {audit['total_s']}")
    return audit


if __name__ == "__main__":
    # The notebook's kernel may still hold the GPU
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    run(json.loads(Path(sys.argv[1]).read_text()), log=lambda m: print(m, flush=True))
