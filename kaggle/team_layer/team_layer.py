# ── Stage 9 (ours): team analog-consensus tail re-rank ────────────────────────────────────────
# Group 1 (DATA 266) layer, appended after the pipeline's last stage.
#
# What it does: for each test molecule it finds the training spectra most similar to the query
# spectra at ANY precursor mass (analog search, same ionisation mode), and scores every candidate
# already on the pipeline's list by its fingerprint similarity to the structures of those analogs,
# weighted by spectral similarity. The pipeline order and this order are then fused by reciprocal
# rank, on the tail of the list only. The first LOCK ranks are never touched.
#
# Where the parts come from in our repository:
#   - analog retrieval and the similarity-weighted Tanimoto score: members/Viki2183 (E601/E602)
#   - peak cleaning (1% floor, top-32 peaks, sqrt intensity, same-mode only): src/data/spectra.py,
#     tuned in E005/E006
#   - leave-the-leader-alone rank fusion: the lesson from E103/E711, where touching confident
#     library hits cost more than it gained
#
# The stage fails closed: on any error, or if the session is short of time, submission.csv is left
# byte-for-byte as the previous stage wrote it.

import time as _tl_time

_TL_VERSION = '1.0.0'
_TL_ON = bool(globals().get('ENABLE_TEAM_LAYER', True))
_TL_W = float(globals().get('TEAM_LAYER_W', 0.50))          # weight of our rank in the fusion
_TL_K = float(globals().get('TEAM_LAYER_K', 5.0))           # reciprocal-rank constant
_TL_LOCK = int(globals().get('TEAM_LAYER_LOCK', 2))         # ranks 1..LOCK are never moved
_TL_TOPK = int(globals().get('TEAM_LAYER_TOPK', 20))        # analogs per query spectrum
_TL_MAX_PER = int(globals().get('TEAM_LAYER_MAX_PER', 4))   # training spectra kept per structure and mode
_TL_MAX_Q = int(globals().get('TEAM_LAYER_MAX_Q', 8))       # query spectra used per molecule
_TL_MIN_SIM = float(globals().get('TEAM_LAYER_MIN_SIM', 0.30))  # molecules with weaker analog evidence are skipped
_TL_CAP_S = float(globals().get('TEAM_LAYER_BUDGET_S', 1500.0))
_TL_SESSION_S = float(globals().get('TEAM_LAYER_SESSION_S', 8.75 * 3600))
_TL_NBINS = 1000


def tl_bin(mz, inten, precursor_mz, top_n=32, min_rel=0.01):
    """Cleaned, sqrt-scaled, L2-normalised 1 Da binned spectrum as (bins, values); empty if unusable."""
    import numpy as np
    mz = np.asarray(mz, dtype=np.float64)
    inten = np.asarray(inten, dtype=np.float64)
    if mz.size == 0 or inten.size != mz.size:
        return np.empty(0, np.int32), np.empty(0, np.float32)
    keep = np.isfinite(mz) & np.isfinite(inten) & (inten > 0) & (mz > 0) & (mz < _TL_NBINS)
    if precursor_mz is not None and np.isfinite(precursor_mz):
        keep &= mz <= float(precursor_mz) + 2.0
    mz, inten = mz[keep], inten[keep]
    if mz.size == 0:
        return np.empty(0, np.int32), np.empty(0, np.float32)
    keep = inten >= min_rel * inten.max()
    mz, inten = mz[keep], inten[keep]
    if mz.size > top_n:
        idx = np.argpartition(-inten, top_n - 1)[:top_n]
        mz, inten = mz[idx], inten[idx]
    bins = np.minimum(mz.astype(np.int64), _TL_NBINS - 1)
    vec = np.zeros(_TL_NBINS, dtype=np.float64)
    np.add.at(vec, bins, np.sqrt(inten))
    nz = np.flatnonzero(vec)
    vals = vec[nz]
    norm = float(np.sqrt((vals * vals).sum()))
    if norm <= 0:
        return np.empty(0, np.int32), np.empty(0, np.float32)
    return nz.astype(np.int32), (vals / norm).astype(np.float32)


def tl_build_bank(train_path, max_per=4, exclude_keys=None, exclude_libs=(), deadline=None):
    """One sparse row per kept training spectrum, split by ionisation mode.

    Returns {mode: (csr_matrix, struct_ids)} and the list of structure SMILES.
    At most `max_per` spectra are kept per (structure, mode), which bounds memory and time.
    """
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    from scipy import sparse

    exclude_keys = set(exclude_keys or ())
    pf = pq.ParquetFile(str(train_path))
    meta_cols = ['ingest_lib', 'inchikey14', 'normalized_smiles', 'ionization_mode']
    meta = pf.read(columns=meta_cols).to_pandas()
    ok = meta['inchikey14'].notna() & meta['normalized_smiles'].notna() & meta['ionization_mode'].notna()
    if exclude_libs:
        ok &= ~meta['ingest_lib'].isin(list(exclude_libs))
    if exclude_keys:
        ok &= ~meta['inchikey14'].isin(exclude_keys)
    order = meta.loc[ok].groupby(['inchikey14', 'ionization_mode'], sort=False).cumcount()
    keep = np.zeros(len(meta), dtype=bool)
    keep[order.index[order.values < max_per]] = True

    keys = meta.loc[keep, 'inchikey14']
    uniq = pd.Index(keys.unique())
    struct_of_row = np.full(len(meta), -1, dtype=np.int64)
    struct_of_row[np.flatnonzero(keep)] = uniq.get_indexer(keys)
    first = meta.loc[keep].drop_duplicates('inchikey14').set_index('inchikey14')['normalized_smiles']
    smiles = first.reindex(uniq).astype(str).tolist()
    modes_all = meta['ionization_mode'].astype(str).to_numpy()
    del meta, order, keys, first

    parts = {}   # mode -> lists of (indptr pieces)
    offset = 0
    for rg in range(pf.metadata.num_row_groups):
        if deadline is not None and _tl_time.monotonic() > deadline:
            raise TimeoutError('team layer: bank build over budget')
        n_rg = pf.metadata.row_group(rg).num_rows
        sel = np.flatnonzero(keep[offset:offset + n_rg])
        if sel.size:
            tbl = pf.read_row_group(rg, columns=['precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
            tbl = tbl.take(pa.array(sel))
            prec = tbl.column('precursor_mz').to_numpy(zero_copy_only=False)
            mzc = tbl.column('ms2_mzs').combine_chunks()
            inc = tbl.column('ms2_normalized_intensities').combine_chunks()
            mo = mzc.offsets.to_numpy()
            io = inc.offsets.to_numpy()
            mv = mzc.values.to_numpy(zero_copy_only=False)
            iv = inc.values.to_numpy(zero_copy_only=False)
            for j, row in enumerate(sel):
                b, v = tl_bin(mv[mo[j]:mo[j + 1]], iv[io[j]:io[j + 1]], prec[j])
                if b.size < 3:
                    continue
                g = offset + int(row)
                p = parts.setdefault(modes_all[g], {'b': [], 'v': [], 'n': [], 's': []})
                p['b'].append(b); p['v'].append(v); p['n'].append(b.size); p['s'].append(struct_of_row[g])
        offset += n_rg

    bank = {}
    for mode, p in parts.items():
        indptr = np.concatenate([[0], np.cumsum(p['n'])]).astype(np.int64)
        mat = sparse.csr_matrix(
            (np.concatenate(p['v']), np.concatenate(p['b']), indptr),
            shape=(len(p['n']), _TL_NBINS), dtype=np.float32)
        bank[mode] = (mat, np.asarray(p['s'], dtype=np.int64))
    return bank, smiles


def tl_fp_factory():
    """SMILES -> 2048-bit Morgan fingerprint (radius 2), cached; None if the SMILES does not parse."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    cache = {}

    def fp(smi):
        if smi not in cache:
            out = None
            try:
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:
                    out = gen.GetFingerprint(mol)
            except Exception:
                out = None
            cache[smi] = out
        return cache[smi]
    return fp


def tl_analogs(bank, spectra, topk=20, max_q=8):
    """[(similarity, struct_id)] over the molecule's query spectra; spectra = [(mode, mz, inten, precursor)]."""
    import numpy as np
    out = []
    for mode, mz, inten, prec in spectra[:max_q]:
        entry = bank.get(str(mode))
        if entry is None:
            continue
        mat, sid = entry
        b, v = tl_bin(mz, inten, prec)
        if b.size < 3:
            continue
        q = np.zeros(_TL_NBINS, dtype=np.float32)
        q[b] = v
        sims = mat.dot(q)
        k = min(topk, sims.size)
        if k <= 0:
            continue
        idx = np.argpartition(-sims, k - 1)[:k]
        for i in idx:
            if sims[i] > 0:
                out.append((float(sims[i]), int(sid[i])))
    return out


def tl_scores(cands, analogs, smiles, fp):
    """Similarity-weighted mean Tanimoto of each candidate to the analog structures (E601's score)."""
    from rdkit import DataStructs
    cfps = [fp(c) for c in cands]
    num = [0.0] * len(cands)
    den = 0.0
    valid = [i for i, f in enumerate(cfps) if f is not None]
    vfps = [cfps[i] for i in valid]
    for sim, sid in analogs:
        afp = fp(smiles[sid])
        if afp is None:
            continue
        den += sim
        if vfps:
            for i, t in zip(valid, DataStructs.BulkTanimotoSimilarity(afp, vfps)):
                num[i] += sim * t
    if den <= 0:
        return None
    return [n / den for n in num]


def tl_fuse(cands, scores, lock=2, w=0.30, k=5.0):
    """Reciprocal-rank fusion of the pipeline order and our order on ranks > lock; ranks 1..lock fixed."""
    n = len(cands)
    if scores is None or n <= lock + 1:
        return list(cands)
    tail = list(range(lock, n))
    ours = sorted(tail, key=lambda i: (-scores[i], i))          # ties keep the pipeline order
    our_rank = {i: r for r, i in enumerate(ours)}
    fused = {i: 1.0 / (k + (i - lock)) + w / (k + our_rank[i]) for i in tail}
    new_tail = sorted(tail, key=lambda i: (-fused[i], i))
    return [cands[i] for i in range(lock)] + [cands[i] for i in new_tail]


def tl_apply(lists, queries, bank, smiles, lock=2, w=0.30, k=5.0, topk=20, max_q=8, min_sim=0.30,
             deadline=None, limit=None):
    """Return ({molecule_id: new list}, stats). Molecules that cannot be scored keep their list."""
    fp = tl_fp_factory()
    out, stats = {}, dict(molecules=0, scored=0, changed=0, weak=0, moved=0, max_move=0)
    for n_done, (mid, cands) in enumerate(lists.items()):
        out[mid] = list(cands)
        stats['molecules'] += 1
        if limit is not None and n_done >= limit:
            continue
        if deadline is not None and _tl_time.monotonic() > deadline:
            stats['timed_out'] = True
            continue
        spectra = queries.get(mid)
        if not spectra or len(cands) <= lock + 1:
            continue
        analogs = tl_analogs(bank, spectra, topk=topk, max_q=max_q)
        if not analogs or max(s for s, _ in analogs) < min_sim:
            stats['weak'] += 1
            continue
        scores = tl_scores(cands, analogs, smiles, fp)
        new = tl_fuse(cands, scores, lock=lock, w=w, k=k)
        # Guard: same candidates, same length, locked head unchanged; otherwise keep the pipeline list.
        if len(new) != len(cands) or sorted(new) != sorted(cands) or new[:lock] != list(cands[:lock]):
            stats['guard_rejected'] = stats.get('guard_rejected', 0) + 1
            continue
        stats['scored'] += 1
        if new != list(cands):
            stats['changed'] += 1
            pos = {c: i for i, c in enumerate(cands)}
            moves = [abs(pos[c] - i) for i, c in enumerate(new)]
            stats['moved'] += sum(1 for m in moves if m)
            stats['max_move'] = max(stats['max_move'], max(moves))
        out[mid] = new
    return out, stats


def tl_queries(test_path):
    """{molecule_id: [(mode, mz, intensity, precursor_mz)]}, strongest spectra first."""
    import pandas as pd
    cols = ['molecule_id', 'ionization_mode', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities',
            'base_peak_intensity']
    df = pd.read_parquet(str(test_path), columns=cols)
    df = df.sort_values('base_peak_intensity', ascending=False, kind='stable')
    out = {}
    for mid, mode, prec, mz, inten in zip(df.molecule_id, df.ionization_mode, df.precursor_mz,
                                          df.ms2_mzs, df.ms2_normalized_intensities):
        out.setdefault(str(mid), []).append((str(mode), mz, inten, prec))
    return out


def tl_run(work, inp, pipeline_done, enabled=True, cap_s=1500.0, write=True, limit=None):
    """Read submission.csv, apply the layer, write it back atomically. Fails closed."""
    import csv, io, json, os
    from pathlib import Path
    started = _tl_time.monotonic()
    audit = dict(version=_TL_VERSION, status='started', w=_TL_W, k=_TL_K, lock=_TL_LOCK, topk=_TL_TOPK,
                 max_per=_TL_MAX_PER, min_sim=_TL_MIN_SIM)
    target = Path(work) / 'submission.csv'
    try:
        if not enabled:
            audit['status'] = 'disabled'
        elif not target.is_file():
            audit['status'] = 'skipped: submission.csv absent'
        else:
            deadline = started + float(cap_s)
            before = target.read_bytes()
            rows = list(csv.reader(io.StringIO(before.decode('utf-8'), newline='')))
            if not rows or rows[0] != ['molecule_id', 'smiles']:
                raise ValueError('invalid submission header')
            lists = {r[0]: [s for s in r[1].split(';') if s] for r in rows[1:]}

            def find(name):
                comp = globals().get('COMP')
                if comp is not None and (Path(comp) / name).is_file():
                    return Path(comp) / name
                hits = sorted((p for p in Path(inp).rglob(name) if 'sample_submission' not in p.parts),
                              key=lambda p: ('mass-spectra' not in str(p).lower(), len(str(p))))
                if not hits:
                    raise FileNotFoundError(name + ' absent')
                return hits[0]

            queries = tl_queries(find('test.parquet'))
            bank, smiles = tl_build_bank(find('train.parquet'), max_per=_TL_MAX_PER, deadline=deadline)
            audit.update(bank_rows={m: int(v[0].shape[0]) for m, v in bank.items()}, structures=len(smiles),
                         build_s=round(_tl_time.monotonic() - started, 1))
            new, stats = tl_apply(lists, queries, bank, smiles, lock=_TL_LOCK, w=_TL_W, k=_TL_K, topk=_TL_TOPK,
                                  max_q=_TL_MAX_Q, min_sim=_TL_MIN_SIM, deadline=deadline, limit=limit)
            audit.update(stats)
            if list(new) != [r[0] for r in rows[1:]]:
                raise ValueError('molecule order changed')
            if not write or not pipeline_done:
                audit['status'] = 'dry run: original bytes kept'
            else:
                buf = io.StringIO(newline='')
                wr = csv.writer(buf, lineterminator='\n')
                wr.writerow(['molecule_id', 'smiles'])
                for mid, cands in new.items():
                    wr.writerow([mid, ';'.join(cands)])
                tmp = target.with_suffix('.csv.team_tmp')
                (Path(work) / 'submission_before_team_layer.csv').write_bytes(before)
                tmp.write_text(buf.getvalue(), encoding='utf-8')
                os.replace(tmp, target)
                audit['status'] = 'applied'
    except Exception as error:
        audit.update(status='failed closed: original bytes kept', exception=repr(error)[:500])
    audit['elapsed_s'] = round(_tl_time.monotonic() - started, 1)
    try:
        (Path(work) / 'team_layer_audit.json').write_text(json.dumps(audit, indent=2, default=str) + '\n',
                                                          encoding='utf-8')
    except Exception:
        pass
    return audit


if globals().get('_TL_NOTEBOOK_RUN', True) and 'ROOT' in globals():
    import json as _tl_json
    _tl_left = _TL_SESSION_S - (_tl_time.time() - float(globals().get('NB_T0', _tl_time.time())))
    _tl_done = bool(globals().get('PIPELINE_DONE'))
    if _tl_done and _tl_left < 600:
        print('[team layer] skipped: session time guard, %.0f s left' % _tl_left, flush=True)
    elif _tl_done:
        _tl_audit = tl_run(str(ROOT), str(INPUT), True, enabled=_TL_ON, cap_s=min(_TL_CAP_S, _tl_left - 240))
        print('[team layer]', _tl_json.dumps(_tl_audit), flush=True)
    else:
        # Commit run on the visible example file: exercise the whole stage on 40 molecules, write nothing.
        _tl_audit = tl_run(str(ROOT), str(INPUT), False, enabled=_TL_ON, cap_s=900.0, write=False, limit=40)
        print('[team layer] commit dry run', _tl_json.dumps(_tl_audit), flush=True)
