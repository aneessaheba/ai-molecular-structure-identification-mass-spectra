"""Track B experiment: combine per-candidate evidence into one ranking score. AGENT-EDITABLE.

Contract (evaluate.py relies on it; keep it working):
  fit(train) -> state
      train: list of (cands, info) for 4/5 of the DEV molecules (5-fold CV run by evaluate.py).
      cands has a `label` column (1 = correct structure). Must finish in well under a minute.
  score(state, cands, info) -> np.ndarray, one score per row (higher = better)
  python -m members.mrcyrilgoud.autoresearch.experiment_rank --smoke

cands columns: smiles, inchikey14, formula, mass, n_spectra (reference spectra, 0 if none),
  cosine (library-search score, 0 if no spectra), has_spectra, fp (Track A's best fingerprint score)
info: n_query_spectra, precursor_mz, ionization_mode
Allowed: numpy, pandas, scipy, scikit-learn, lightgbm. No file or network access.

Starting point = E103: 0.2 * fp + 0.8 * cosine.
"""
import numpy as np
import pandas as pd

ALPHA = 0.2


def _blend(cands, t, k, lo, pen=0.0):
    fp = cands.fp.values.astype(float)
    cos = cands.cosine.values.astype(float)
    if len(cos) == 0:
        return np.zeros(0)
    a = lo + (1 - lo) / (1 + np.exp(-k * (t - cos.max())))
    has = cands.has_spectra.values.astype(float)
    return a * fp + (1 - a) * cos - pen * has * (1 - cos)


def _mrr(train, t, k, lo, pen=0.0):
    tot, n = 0.0, 0
    for cands, _ in train:
        if len(cands) == 0 or cands.label.sum() == 0:
            continue
        s = _blend(cands, t, k, lo, pen)
        y = cands.label.values.astype(bool)
        r = 1 + (s > s[y].max()).sum()
        tot += 1.0 / r if r <= 25 else 0.0
        n += 1
    return tot / max(n, 1)


def fit(train):
    best = (-1.0, (0.5, 10.0, ALPHA, 0.0))
    for t in (0.3, 0.5, 0.7):
        for k in (5.0, 10.0, 20.0):
            for lo in (0.05, 0.2, 0.4):
                for pen in (0.0, 0.1, 0.2, 0.35, 0.5, 0.8, 1.2, 2.0, 3.5, 6.0, 12.0, 30.0):
                    m = _mrr(train, t, k, lo, pen)
                    if m > best[0] + 1e-9:
                        best = (m, (t, k, lo, pen))
    t, k, lo, pen = best[1]
    state = {"t": t, "k": k, "lo": lo, "pen": pen, "gbm": None, "prior": None, "mix": None,
             "bank": None}
    _fit_bank(train, state)
    _fit_prior(train, state)
    state["gbm"] = _fit_gbm(train, state)
    state.pop("_oof", None)
    return state


def _rank_of(x):
    return np.argsort(np.argsort(-x, kind="stable"), kind="stable").astype(float)


_FPCACHE = {}
_NTOP = 40


def _bv(smi):
    """Cached Morgan bit vector (None if the SMILES does not parse)."""
    if smi not in _FPCACHE:
        v = None
        try:
            from rdkit import Chem, RDLogger
            from rdkit.Chem import rdFingerprintGenerator
            RDLogger.DisableLog("rdApp.*")
            if "gen" not in _FPCACHE:
                _FPCACHE["gen"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
            m = Chem.MolFromSmiles(smi)
            if m is not None:
                v = _FPCACHE["gen"].GetFingerprint(m)
        except Exception:
            v = None
        _FPCACHE[smi] = v
    return _FPCACHE[smi]


def _bits(smi):
    """Cached on-bit indices of the Morgan vector (None if the SMILES does not parse)."""
    key = ("bits", smi)
    if key not in _FPCACHE:
        v = _bv(smi)
        _FPCACHE[key] = None if v is None else np.fromiter(v.GetOnBits(), dtype=np.int64)
    return _FPCACHE[key]


def _head(fp, base):
    return np.argsort(np.minimum(_rank_of(fp), _rank_of(base)), kind="stable")[:_NTOP]


def _prior_rows(state, cands):
    """Head candidates of one list as (inchikey14, on-bits, has_spectra), plus its true inchikeys."""
    rows = []
    if len(cands) < 2:
        return rows, set()
    fp = cands.fp.values.astype(float)
    base = _blend(cands, state["t"], state["k"], state["lo"], state["pen"])
    has = cands.has_spectra.values.astype(float)
    ik, smi = cands.inchikey14.values, cands.smiles.values
    for i in _head(fp, base):
        b = _bits(smi[i])
        if b is not None:
            rows.append((ik[i], b, int(has[i] > 0.5)))
    return rows, set(ik[cands.label.values.astype(bool)])


def _train_prior(per, idx):
    """Measured-compound prior: logistic regression on Morgan bits, library structures (with
    spectra) vs database-only structures, over the unique head candidates of the given lists.
    The lists' own true structures are left out so the prior never sees a target."""
    from scipy.sparse import csr_matrix
    from sklearn.linear_model import LogisticRegression
    lab = set().union(*[per[i][1] for i in idx]) if len(idx) else set()
    seen = {}
    for i in idx:
        for ik, b, y in per[i][0]:
            if ik not in lab and ik not in seen:
                seen[ik] = (b, y)
    vals = list(seen.values())
    y = np.array([v[1] for v in vals], int)
    if len(vals) < 200 or y.sum() < 20 or (1 - y).sum() < 20:
        return None
    ind = np.concatenate([v[0] for v in vals])
    ptr = np.concatenate([[0], np.cumsum([len(v[0]) for v in vals])])
    X = csr_matrix((np.ones(len(ind)), ind, ptr), shape=(len(vals), 2048))
    lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=200)
    lr.fit(X, y)
    return lr.coef_[0].astype(float), float(lr.intercept_[0])


def _fit_prior(train, state):
    """Full-train prior for scoring; out-of-fold priors (5 folds by list index) for the train lists
    so the ranker learns on prior values it would see at test time."""
    try:
        per = [_prior_rows(state, c) for c, _ in train]
        idx = np.arange(len(train))
        state["prior"] = _train_prior(per, idx)
        oof = {}
        for k in range(5):
            m = _train_prior(per, idx[idx % 5 != k])
            for i in idx[idx % 5 == k]:
                oof[id(train[i][0])] = m
        state["_oof"] = oof
    except Exception:
        state["prior"] = None
        state["_oof"] = {}


def _prior_feats(state, cands, fp, base, has):
    """Prior log-odds for head candidates without spectra, raw, gap to the best and rank among them."""
    n = len(fp)
    out = np.full((n, 3), np.nan)
    oof = state.get("_oof", {})
    m = oof[id(cands)] if id(cands) in oof else state.get("prior")
    if m is None:
        return out
    w, b0 = m
    smi = cands.smiles.values
    idx, s = [], []
    for i in _head(fp, base):
        if has[i] < 0.5:
            bits = _bits(smi[i])
            if bits is not None:
                idx.append(i)
                s.append(b0 + w[bits].sum())
    if idx:
        s = np.array(s)
        out[idx, 0] = s
        out[idx, 1] = s - s.max()
        out[idx, 2] = _rank_of(s)
    return out


def _csr(bit_list):
    from scipy.sparse import csr_matrix
    ind = np.concatenate(bit_list) if bit_list else np.zeros(0, np.int64)
    ptr = np.concatenate([[0], np.cumsum([len(b) for b in bit_list])])
    return csr_matrix((np.ones(len(ind), np.float32), ind, ptr), shape=(len(bit_list), 2048))


# Process-wide neighbour cache (pure structure-structure Tanimoto, no labels): every library
# structure any fit has banked gets a global id; every query SMILES keeps its top-_KNN neighbours
# plus all >= 0.7 among the ids it has been compared with. A fit's bank is a mask over the ids, so
# each query is compared with each library structure once per process, not once per list per fit.
_GREG = {"key": {}, "code": {}, "gc": [], "bits": [], "blocks": [], "n": 0, "q": {},
         "gca": np.zeros(0, np.int64), "tok": None}
_KNN = 24


def _gid(ik, smi, bits):
    key = (ik, smi)
    g = _GREG["key"].get(key)
    if g is None:
        g = len(_GREG["gc"])
        _GREG["key"][key] = g
        _GREG["gc"].append(_GREG["code"].setdefault(ik, len(_GREG["code"])))
        _GREG["bits"].append(bits)
    return g


def _flush():
    """Newly registered structures become one sparse block (bits x structures)."""
    n, m = _GREG["n"], len(_GREG["bits"])
    if m > n:
        B = _csr(_GREG["bits"][n:m])
        _GREG["blocks"].append((n, m, B.T.tocsr(), np.asarray(B.sum(1), float).ravel()))
        _GREG["gca"] = np.array(_GREG["gc"], np.int64)
        _GREG["n"] = m


def _keep(ids, vals):
    if len(ids) <= _KNN:
        return ids, vals
    s = np.union1d(np.argpartition(-vals, _KNN - 1)[:_KNN], np.flatnonzero(vals >= 0.7))
    return ids[s], vals[s]


def _knn_update(smis, qb):
    """Bring the cached neighbours of the query SMILES up to every registered structure."""
    Q = _GREG["q"]
    rows = {}
    for r, s in enumerate(smis):
        if s not in rows and (s not in Q or Q[s][2] < _GREG["n"]):
            rows[s] = r
    for lo, hi, BT, cnt in _GREG["blocks"]:
        sub = [r for s, r in rows.items() if (Q[s][2] if s in Q else 0) <= lo]
        if not sub:
            continue
        cq = np.array([len(qb[r]) for r in sub], float)
        inter = (_csr([qb[r] for r in sub]) @ BT).toarray().astype(float)
        tan = inter / (cq[:, None] + cnt[None, :] - inter)
        k = min(_KNN, tan.shape[1])
        top = np.argpartition(-tan, k - 1, axis=1)[:, :k]
        for j, r in enumerate(sub):
            sel = np.union1d(top[j], np.flatnonzero(tan[j] >= 0.7))
            ids, vals = sel + lo, tan[j, sel]
            if smis[r] in Q:
                ids = np.concatenate([Q[smis[r]][0], ids])
                vals = np.concatenate([Q[smis[r]][1], vals])
            Q[smis[r]] = _keep(ids, vals) + (hi,)


def _bank_mask(bank):
    if bank.get("tok") != _GREG["tok"]:
        bank["g"] = np.array([_gid(k, s, _bits(s)) for k, s in bank["keys"]], np.int64)
        bank["tok"] = _GREG["tok"]
    _flush()
    if bank.get("_mn") != _GREG["n"]:
        m = np.zeros(_GREG["n"], bool)
        m[bank["g"]] = True
        bank["_mask"], bank["_mn"] = m, _GREG["n"]
    return bank["_mask"]


def _bank_dense(bank, qb, qik):
    """Tanimoto of the queries to every bank structure (same inchikey14 set to 0)."""
    cq = np.array([len(b) for b in qb], float)
    inter = (_csr(qb) @ bank["BT"]).toarray().astype(float)
    tan = inter / (cq[:, None] + bank["cnt"][None, :] - inter)
    for r, k in enumerate(qik):
        if k in bank["col"]:
            tan[r, bank["col"][k]] = 0.0
    return tan


def _fit_bank(train, state):
    """Bank of every library structure (has spectra) in the train lists, as sparse Morgan bits. No
    labels are used: at test time the bank is the spectral library itself."""
    try:
        seen = {}
        for c, _ in train:
            h = _has(c)
            for k, s in zip(c.inchikey14.values[h], c.smiles.values[h]):
                if k not in seen:
                    b = _bits(s)
                    if b is not None and len(b):
                        seen[k] = (s, b)
        if len(seen) < 50:
            return
        if _GREG["tok"] is None:
            import uuid
            _GREG["tok"] = uuid.uuid4().hex
        keys = list(seen)
        B = _csr([seen[k][1] for k in keys])
        state["bank"] = {"BT": B.T.tocsr(), "cnt": np.asarray(B.sum(1), float).ravel(),
                         "col": {k: j for j, k in enumerate(keys)},
                         "keys": [(k, seen[k][0]) for k in keys],
                         "g": np.array([_gid(k, *seen[k]) for k in keys], np.int64),
                         "tok": _GREG["tok"]}
    except Exception:
        state["bank"] = None


def _bank_feats(state, cands, fp, base, has, dense=False):
    """Nearest measured structures for head candidates without spectra: Tanimoto to the library
    bank plus the list's own library rows (same inchikey14 excluded); max, top-5 mean, log count
    >= 0.7, gap to the best and rank among them. NaN elsewhere. Bank values come from the
    neighbour cache restricted to this fit's bank (exact); `dense` recomputes them directly."""
    n = len(fp)
    out = np.full((n, 5), np.nan)
    bank = state.get("bank")
    if bank is None:
        return out
    smi = np.asarray(cands.smiles.values, dtype=object)
    ik = np.asarray(cands.inchikey14.values, dtype=object)
    q, qb = [], []
    for i in _head(fp, base):
        if has[i] < 0.5:
            b = _bits(smi[i])
            if b is not None and len(b):
                q.append(i)
                qb.append(b)
    if not q:
        return out
    col = bank["col"]
    vs, miss = [None] * len(q), list(range(len(q)))
    if not dense:
        if _GREG["tok"] is None:
            import uuid
            _GREG["tok"] = uuid.uuid4().hex
        mask = _bank_mask(bank)
        _knn_update([smi[i] for i in q], qb)
        gca, code, miss = _GREG["gca"], _GREG["code"], []
        for r, i in enumerate(q):
            ids, vals, _ = _GREG["q"][smi[i]]
            v = vals[mask[ids] & (gca[ids] != code.get(ik[i], -1))]
            if len(v) < 5:
                miss.append(r)
            vs[r] = v
    if miss:
        tan = _bank_dense(bank, [qb[r] for r in miss], [ik[q[r]] for r in miss])
        for j, r in enumerate(miss):
            vs[r] = tan[j]
    eb, ek = [], []
    for k, s in zip(ik[has > 0.5], smi[has > 0.5]):
        if k not in col:
            b = _bits(s)
            if b is not None and len(b):
                eb.append(b)
                ek.append(k)
    if eb:
        cq = np.array([len(b) for b in qb], float)
        ie = (_csr(qb) @ _csr(eb).T).toarray().astype(float)
        te = ie / (cq[:, None] + np.array([len(b) for b in eb], float)[None, :] - ie)
        te[ik[q][:, None] == np.array(ek, dtype=object)[None, :]] = 0.0
        vs = [np.concatenate([v, t]) for v, t in zip(vs, te)]
    st = np.array([[v.max(), -np.partition(-v, min(5, len(v)) - 1)[:5].mean(), (v >= 0.7).sum()]
                   for v in vs])
    mx = st[:, 0]
    out[q, 0] = mx
    out[q, 1] = st[:, 1]
    out[q, 2] = np.log1p(st[:, 2])
    out[q, 3] = mx - mx.max()
    out[q, 4] = _rank_of(mx)
    return out


def _sim_feats(smiles, fp, cos, base):
    """Structure-similarity evidence for the head of the list: Tanimoto of each candidate to the
    library hits (cosine-weighted analog evidence) and to the top fp candidates; NaN elsewhere."""
    from rdkit import DataStructs
    n = len(fp)
    out = np.full((n, 4), np.nan)
    head = _head(fp, base)
    bv = {i: _bv(smiles[i]) for i in head}
    anchors_c = [j for j in np.argsort(-cos, kind="stable")[:5] if cos[j] > 0.05]
    anchors_f = list(np.argsort(-fp, kind="stable")[:3])
    for j in anchors_c + anchors_f:
        if j not in bv:
            bv[j] = _bv(smiles[j])
    for i in head:
        if bv[i] is None:
            continue
        ta = [(cos[j], DataStructs.TanimotoSimilarity(bv[i], bv[j])) for j in anchors_c
              if j != i and bv[j] is not None]
        tf = [DataStructs.TanimotoSimilarity(bv[i], bv[j]) for j in anchors_f
              if j != i and bv[j] is not None]
        if ta:
            out[i, 0] = max(c * t for c, t in ta)
            out[i, 1] = ta[0][1] if anchors_c and anchors_c[0] != i else np.nan
            out[i, 2] = max(t for _, t in ta)
        if tf:
            out[i, 3] = float(np.mean(tf))
    return out


def _feats(state, cands, info):
    """Per-candidate features, each also expressed relative to the list (rank, gap to best)."""
    fp = cands.fp.values.astype(float)
    cos = cands.cosine.values.astype(float)
    has = cands.has_spectra.values.astype(float)
    n = len(fp)
    base = _blend(cands, state["t"], state["k"], state["lo"], state["pen"])
    cs = np.sort(cos)[::-1]
    max_cos = cs[0]
    second = cs[1] if n > 1 else 0.0
    fs = np.sort(fp)[::-1]
    fp_second = fs[1] if n > 1 else fs[0]
    gate = state["lo"] + (1 - state["lo"]) / (1 + np.exp(-state["k"] * (state["t"] - max_cos)))
    # candidate-group evidence: fp within the no-spectra subset and within the candidate's formula
    nos = has < 0.5
    fp_ns = np.where(nos, fp, -1.0)
    best_ns = fp_ns.max()
    best_has_fp = fp[~nos].max() if (~nos).any() else 0.0
    fdf = pd.DataFrame({"f": cands.formula.values, "fp": fp, "ns": fp_ns})
    g = fdf.groupby("f")
    f_max = g.fp.transform("max").values
    f_mean = g.fp.transform("mean").values
    f_cnt = g.fp.transform("size").values.astype(float)
    f_rank = g.fp.rank(ascending=False, method="first").values - 1.0
    dev_ppm = np.zeros(n)
    try:
        off = float(info.get("precursor_mz", 0.0)) - cands.mass.values.astype(float)
        dev_ppm = np.minimum(np.abs(off - np.median(off)), 0.05)
    except Exception:
        pass
    ik = pd.Series(cands.inchikey14.values)
    ik_cnt = ik.groupby(ik).transform("size").values.astype(float)
    sim = _sim_feats(cands.smiles.values, fp, cos, base)
    pri = _prior_feats(state, cands, fp, base, has)
    bnk = _bank_feats(state, cands, fp, base, has)
    cols = list(sim.T) + list(pri.T) + list(bnk.T) + [
        np.where(nos, _rank_of(fp_ns), n), np.where(nos, fp - best_ns, -1.0),
        np.full(n, best_ns), np.full(n, best_has_fp), np.full(n, best_ns - best_has_fp),
        f_max, fp - f_max, f_mean, np.log(f_cnt), f_rank, np.log(f_cnt / n),
        dev_ppm, np.log(ik_cnt),
        fp, cos, has, np.log1p(cands.n_spectra.values.astype(float)),
        base, base - base.max(), _rank_of(base),
        fp - fs[0], fp - fp_second, _rank_of(fp), (fp - fp.mean()) / (fp.std() + 1e-6),
        cos - max_cos, _rank_of(cos),
        np.full(n, max_cos), np.full(n, max_cos - second), np.full(n, gate),
        np.full(n, np.log(n)), np.full(n, has.mean()), np.full(n, has.sum()),
        np.full(n, float(info.get("n_query_spectra", 1))),
        np.full(n, float(info.get("precursor_mz", 0.0))),
        np.full(n, float(info.get("ionization_mode", "positive") == "positive")),
    ]
    return np.column_stack(cols)


def _gbm_params():
    return dict(objective="lambdarank", n_estimators=150, learning_rate=0.05, num_leaves=15,
                min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                reg_lambda=5.0, lambdarank_truncation_level=25, random_state=0,
                n_jobs=1, deterministic=True, force_row_wise=True, verbose=-1)


def _all_feats(state, train):
    """Feature matrix per train list, computed once (None for lists too short to rank)."""
    return [_feats(state, c, i) if len(c) > 1 else None for c, i in train]


def _has(cands):
    return cands.has_spectra.values.astype(float) > 0.5


def _truth_has(cands):
    return bool(_has(cands)[cands.label.values.astype(bool)].any())


def _build(F, train, idx, sel=None):
    X, y, grp = [], [], []
    for i in idx:
        cands = train[i][0]
        if F[i] is None or cands.label.sum() == 0:
            continue
        r = np.ones(len(cands), bool) if sel is None else sel(cands)
        lab = cands.label.values.astype(int)[r]
        if r.sum() < 2 or lab.sum() == 0:
            continue
        X.append(F[i][r])
        y.append(lab)
        grp.append(int(r.sum()))
    if not X:
        return None
    return np.vstack(X), np.concatenate(y), np.array(grp)


def _train_gbm(F, train, idx, sel=None, min_groups=30):
    import lightgbm as lgb
    built = _build(F, train, idx, sel)
    if built is None or built[2].size < min_groups:
        return None
    X, y, grp = built
    m = lgb.LGBMRanker(**_gbm_params())
    m.fit(X, y, group=grp)
    return m


def _list_mrr(fn, train, idx):
    tot, n = 0.0, 0
    for i in idx:
        cands = train[i][0]
        if len(cands) == 0 or cands.label.sum() == 0:
            continue
        s = np.asarray(fn(i), float)
        y = cands.label.values.astype(bool)
        r = 1 + (s > s[y].max()).sum()
        tot += 1.0 / r if r <= 25 else 0.0
        n += 1
    return tot / max(n, 1)


def _list_vec(Fi, cands):
    """List-level input for the library-match classifier: the features of the top-cosine library
    candidate next to those of the best-fp candidate without spectra."""
    h = _has(cands)
    cos = np.where(h, cands.cosine.values.astype(float), -1.0)
    fp = np.where(h, -np.inf, cands.fp.values.astype(float))
    return np.concatenate([Fi[int(np.argmax(cos))], Fi[int(np.argmax(fp))]])


def _train_mix(F, train, idx):
    """Mixture ranker P(i) = P(truth has spectra) P(i | library rows) + P(no spectra) P(i | database
    rows): one LambdaRank per class trained only on that class's rows of that class's lists, and a
    list-level classifier for which class holds the truth."""
    import lightgbm as lgb
    ok = [i for i in idx if F[i] is not None and train[i][0].label.sum() > 0]
    i1 = [i for i in ok if _truth_has(train[i][0])]
    i2 = [i for i in ok if not _truth_has(train[i][0])]
    m1 = _train_gbm(F, train, i1, sel=_has, min_groups=10)
    m2 = _train_gbm(F, train, i2, sel=lambda c: ~_has(c), min_groups=10)
    both = [i for i in ok if 0 < _has(train[i][0]).sum() < len(train[i][0])]
    if m1 is None or m2 is None or len(both) < 20:
        return None
    Xc = np.vstack([_list_vec(F[i], train[i][0]) for i in both])
    yc = np.array([int(_truth_has(train[i][0])) for i in both])
    if yc.sum() < 5 or (1 - yc).sum() < 5:
        return None
    clf = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=7, min_child_samples=20,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0,
                             random_state=0, n_jobs=1, deterministic=True, force_row_wise=True, verbose=-1)
    clf.fit(Xc, yc)
    return {"m1": m1, "m2": m2, "clf": clf, "T1": 1.0, "T2": 1.0, "b": 1.0, "g": 0.0}


def _mix_parts(mix, Fi, cands):
    h = _has(cands)
    s1 = mix["m1"].predict(Fi[h]) if h.any() else np.zeros(0)
    s2 = mix["m2"].predict(Fi[~h]) if (~h).any() else np.zeros(0)
    lg = 0.0
    if h.any() and (~h).any():
        lg = float(mix["clf"].predict(_list_vec(Fi, cands)[None, :], raw_score=True)[0])
    return h, np.asarray(s1, float), np.asarray(s2, float), lg


def _lse(z):
    return z.max() + np.log(np.exp(z - z.max()).sum())


def _mix_combine(parts, T1, T2, b, g):
    h, s1, s2, lg = parts
    out = np.zeros(len(h))
    a = b * lg + g
    if h.any():
        z = s1 / T1
        out[h] = -np.logaddexp(0.0, -a) + z - _lse(z)
    if (~h).any():
        z = s2 / T2
        out[~h] = -np.logaddexp(0.0, a) + z - _lse(z)
    return out


def _calibrate_mix(mix, parts, train, hold):
    """Per-class softmax temperatures by held-out log-likelihood of the truth, then the classifier's
    logit scale/offset by held-out MRR of the combined score."""
    for key, cls, si in (("T1", True, 1), ("T2", False, 2)):
        rows = []
        for i in hold:
            c = train[i][0]
            if i not in parts or c.label.sum() == 0 or _truth_has(c) != cls:
                continue
            h = parts[i][0]
            m = h if cls else ~h
            y = c.label.values.astype(bool)[m]
            if m.sum() > 1 and y.any():
                rows.append((parts[i][si], y))
        if len(rows) >= 5:
            Ts = np.geomspace(0.05, 5.0, 25)
            ll = [np.mean([_lse(s[y] / T) - _lse(s / T) for s, y in rows]) for T in Ts]
            mix[key] = float(Ts[int(np.argmax(ll))])
    best = (-1.0, 1.0, 0.0)
    for b in (0.5, 1.0, 1.5):
        for g in (-1.0, -0.5, 0.0, 0.5, 1.0):
            m = _list_mrr(lambda i: _mix_combine(parts[i], mix["T1"], mix["T2"], b, g)
                          if i in parts else np.zeros(len(train[i][0])), train, hold)
            if m > best[0] + 1e-9:
                best = (m, b, g)
    mix["b"], mix["g"] = best[1], best[2]
    return best[0]


def _mix_score(mix, Fi, cands):
    return _mix_combine(_mix_parts(mix, Fi, cands), mix["T1"], mix["T2"], mix["b"], mix["g"])


def _fit_gbm(train, state):
    """LambdaRank over list-relative features; used only if it beats the grid blend on held-out
    train lists. The class mixture replaces it only if it beats it there too."""
    try:
        F = _all_feats(state, train)
        idx = np.arange(len(train))
        hold = [i for i in idx if i % 5 == 0]
        rest = [i for i in idx if i % 5 != 0]
        m = _train_gbm(F, train, rest)
        if m is None:
            return None
        grid = _list_mrr(lambda i: _blend(train[i][0], state["t"], state["k"], state["lo"], state["pen"]),
                         train, hold)
        gbm = _list_mrr(lambda i: m.predict(F[i]) if F[i] is not None else np.zeros(len(train[i][0])),
                        train, hold)
        if gbm <= grid + 0.002:
            return None
        try:
            mix = _train_mix(F, train, rest)
            if mix is not None:
                parts = {i: _mix_parts(mix, F[i], train[i][0]) for i in hold if F[i] is not None}
                if _calibrate_mix(mix, parts, train, hold) > gbm + 0.003:
                    full = _train_mix(F, train, idx)
                    if full is not None:
                        full.update({k: mix[k] for k in ("T1", "T2", "b", "g")})
                        state["mix"] = full
        except Exception:
            state["mix"] = None
        return _train_gbm(F, train, idx)
    except Exception:
        return None


def score(state, cands, info):
    m, mix = state.get("gbm"), state.get("mix")
    if (m is not None or mix is not None) and len(cands) > 1:
        X = _feats(state, cands, info)
        if mix is not None:
            return np.asarray(_mix_score(mix, X, cands), float)
        return np.asarray(m.predict(X), float)
    return _blend(cands, state["t"], state["k"], state["lo"], state["pen"])


_SMOKE_SMILES = ["CCO", "CCN", "c1ccccc1O", "CC(=O)O", "CCCCO", "OCC(O)CO", "c1ccncc1", "CC(C)O",
                 "O=C(O)c1ccccc1", "CCOC(C)=O", "NCC(=O)O", "C1CCOC1"]


def _fake(n, rng):
    return pd.DataFrame({"smiles": rng.choice(_SMOKE_SMILES, n),
                         "inchikey14": [f"K{rng.integers(1_000_000)}" for _ in range(n)],
                         "formula": ["C"] * n, "mass": 16.0, "n_spectra": rng.integers(0, 5, n),
                         "cosine": rng.random(n), "has_spectra": rng.random(n) < 0.5,
                         "fp": rng.random(n)})


def smoke():
    rng = np.random.default_rng(0)
    info = dict(n_query_spectra=3, precursor_mz=300.0, ionization_mode="positive")
    train = [(_fake(12, rng).assign(label=lambda d: (np.arange(len(d)) == 0).astype(int)), info)
             for _ in range(40)]
    state = fit(train)
    assert state["prior"] is not None and "_oof" not in state
    assert state["bank"] is not None
    c = _fake(30, rng)
    bf = _bank_feats(state, c, c.fp.values, c.fp.values, c.has_spectra.values.astype(float))
    assert np.isfinite(bf).any(axis=1).sum() > 0 and (np.nan_to_num(bf[:, 0]) <= 1.0).all(), bf
    other = {"bank": None}
    _fit_bank([(_fake(12, rng), info) for _ in range(30)], other)
    for st in (other, state, {"bank": dict(state["bank"], tok=None)}):
        args = (c, c.fp.values, c.fp.values, c.has_spectra.values.astype(float))
        a, b = _bank_feats(st, *args), _bank_feats(st, *args, dense=True)
        assert np.allclose(np.nan_to_num(a, nan=-9), np.nan_to_num(b, nan=-9)), (a, b)
    s = np.asarray(score(state, _fake(9, rng), info), float)
    assert s.shape == (9,) and np.isfinite(s).all(), s
    state["_oof"] = {}
    F = _all_feats(state, train)
    idx = np.arange(len(train))
    state["gbm"] = _train_gbm(F, train, idx)
    assert state["gbm"] is not None
    s = np.asarray(score(state, _fake(9, rng), info), float)
    assert s.shape == (9,) and np.isfinite(s).all(), s
    mix = _train_mix(F, train, idx)
    assert mix is not None
    parts = {i: _mix_parts(mix, F[i], train[i][0]) for i in idx}
    assert 0.0 <= _calibrate_mix(mix, parts, train, idx) <= 1.0
    state["mix"] = mix
    s = np.asarray(score(state, _fake(9, rng), info), float)
    assert s.shape == (9,) and np.isfinite(s).all(), s
    print("SMOKE OK")


if __name__ == "__main__":
    import sys
    if "--smoke" in sys.argv:
        smoke()
