"""E114 step 1: PubChem same-mass decoys for every training structure of the autoresearch cache.

For each training structure (TRAIN_CACHE/structures.parquet, row order = the network's structure index), up to
N_POP most documented and N_RAND random PubChem structures within PPM of its exact mass, never a training structure,
a DEV true structure or a holdout molecule. Writes E114/decoys.npz:
    idx  (n_structures, N_POP + N_RAND) int32, row into fp, -1 = none
    fp   (n_unique, 512) uint8, packed 4096-bit Morgan (radius 2, the generator structure_table() uses)

Run from the repo root:  .venv/bin/python -m members.mrcyrilgoud.personal_work.e114_decoys
"""
import json
import multiprocessing as mp
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from members.mrcyrilgoud.personal_work import lb_proxy as P
from members.mrcyrilgoud.personal_work.e112_scorer import Tier

HERE = Path(__file__).resolve().parent
OUT = HERE / 'E114'
TIER = P.REPO / 'data/external/pubchem_tier'
PPM, N_POP, N_RAND, LOOK = 3.0, 2, 2, 12
N_BITS = 4096


def _mass(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
    RDLogger.DisableLog('rdApp.*')
    m = Chem.MolFromSmiles(smiles)
    return CalcExactMolWt(m) if m is not None else -1.0


def _fp(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=N_BITS)
    return np.packbits(gen.GetFingerprintAsNumPy(m).astype(np.uint8)).tobytes()


def main():
    t0 = time.time()
    C = P.load_autoresearch()
    OUT.mkdir(exist_ok=True)
    st = pd.read_parquet(C.TRAIN_CACHE / 'structures.parquet')
    with mp.get_context('spawn').Pool(14) as pool:
        mass = np.array(pool.map(_mass, st.smiles.tolist(), chunksize=500))
    print(f'{len(st)} training structures, masses in {time.time() - t0:.0f}s', flush=True)

    dev = pickle.load(open(C.DEV_PATH, 'rb'))
    holdout = pq.read_table(P.TRAIN_PATH, columns=['inchikey14'],
                            filters=[('ingest_lib', '=', 'enveda-np-examples')]).column(0).unique().to_pylist()
    exclude = set(st.inchikey14) | {m['true_key'] for s in dev.values() for m in s} | set(holdout)
    exclude = {k.encode() for k in exclude}
    tier = Tier(TIER)
    tol = mass * PPM * 1e-6
    lo = np.searchsorted(tier.mass, mass - tol)
    hi = np.searchsorted(tier.mass, mass + tol)
    rng = np.random.default_rng(0)
    idx = np.full((len(st), N_POP + N_RAND), -1, np.int64)       # tier rows for now
    for i in range(len(st)):
        a, b = int(lo[i]), int(hi[i])
        if mass[i] <= 0 or b <= a:
            continue
        pop = np.asarray(tier.lsid[a:b], np.float32) + np.asarray(tier.lpmid[a:b], np.float32)
        top = a + np.argsort(-pop, kind='stable')[:LOOK]
        rand = a + rng.permutation(b - a)[:LOOK]
        picked = []
        for pool_rows, n in ((top, N_POP), (rand, N_RAND)):
            k = 0
            for r in pool_rows:
                if k == n:
                    break
                if int(r) in picked or bytes(tier.ik14[r]) in exclude:
                    continue
                picked.append(int(r))
                k += 1
        idx[i, :len(picked)] = picked
        if (i + 1) % 50_000 == 0:
            print(f'  windows {i + 1}/{len(st)} ({time.time() - t0:.0f}s)', flush=True)
    rows = np.unique(idx[idx >= 0])
    smiles = tier.smiles(rows)
    with mp.get_context('spawn').Pool(14) as pool:
        fps = pool.map(_fp, smiles, chunksize=500)
    ok = np.array([f is not None for f in fps])
    fp = np.frombuffer(b''.join(f for f in fps if f is not None), np.uint8).reshape(-1, N_BITS // 8)
    new_pos = np.full(len(rows), -1, np.int64)
    new_pos[ok] = np.arange(ok.sum())
    pos = np.full(idx.shape, -1, np.int64)
    has = idx >= 0
    pos[has] = new_pos[np.searchsorted(rows, idx[has])]
    np.savez(OUT / 'decoys.npz', idx=pos.astype(np.int32), fp=fp)
    meta = dict(ppm=PPM, n_pop=N_POP, n_rand=N_RAND, structures=len(st), unique_decoys=int(len(fp)),
                structures_with_decoys=int((pos >= 0).any(1).sum()), mean_decoys=float((pos >= 0).sum(1).mean()),
                unparsed=int((~ok).sum()), mb=round((OUT / 'decoys.npz').stat().st_size / 2**20, 1),
                seconds=round(time.time() - t0))
    (OUT / 'decoys.json').write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == '__main__':
    main()
