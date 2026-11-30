"""Build the shared reference format while spooling peaks to disk to reduce peak RAM.

Uses the team's exact cleaning, structure aggregation, mass calculation, and offsets.
The shared src/ implementation is unchanged.
"""
from pathlib import Path
import tempfile
import time
import zipfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.data.build_reference import COLS
from src.data.spectra import clean_peaks, formula_mass


def build(train_path, out_dir, top_n=64, min_rel=0.01, min_peaks=3):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(train_path)
    metas, offset, t0 = [], 0, time.monotonic()
    with tempfile.TemporaryDirectory(prefix='reference_', dir=out_dir) as scratch:
        scratch = Path(scratch)
        with (scratch / 'mz.raw').open('wb') as mz_handle, (scratch / 'intensity.raw').open('wb') as in_handle:
            for rg in range(pf.metadata.num_row_groups):
                tbl = pf.read_row_group(rg, columns=COLS)
                mzs, ints = tbl.column('ms2_mzs').to_pylist(), tbl.column('ms2_normalized_intensities').to_pylist()
                df = tbl.drop(['ms2_mzs', 'ms2_normalized_intensities']).to_pandas()
                starts, lens = np.zeros(len(df), np.int64), np.zeros(len(df), np.int32)
                for i, (mz, intensity, pmz) in enumerate(zip(mzs, ints, df.precursor_mz.values)):
                    m, s = clean_peaks(mz or [], intensity or [], pmz, top_n=top_n, min_rel=min_rel)
                    starts[i], lens[i] = offset, len(m)
                    mz_handle.write(m.tobytes())
                    in_handle.write(s.tobytes())
                    offset += len(m)
                df['peak_start'], df['n_peaks'] = starts, lens
                metas.append(df[df.n_peaks >= min_peaks].copy())
                print(f'reference row group {rg + 1}/{pf.metadata.num_row_groups}; '
                      f'{time.monotonic() - t0:.0f}s', flush=True)
                del tbl, df, mzs, ints
        meta = pd.concat(metas, ignore_index=True)
        del metas
        if meta.empty:
            raise ValueError('No reference spectra survived cleaning')
        structs = (meta.groupby('inchikey14').agg(
            smiles=('normalized_smiles', 'first'), formula=('molecular_formula', 'first'),
            n_spectra=('normalized_smiles', 'size'), n_libs=('ingest_lib', 'nunique')).reset_index())
        structs['mass'] = structs.formula.map(formula_mass)
        structs = structs.dropna(subset=['mass']).sort_values('mass').reset_index(drop=True)
        index = pd.Series(np.arange(len(structs)), index=structs.inchikey14)
        meta['struct_idx'] = meta.inchikey14.map(index)
        meta = meta.dropna(subset=['struct_idx'])
        meta['struct_idx'] = meta.struct_idx.astype(np.int32)
        meta = meta[['struct_idx', 'inchikey14', 'ingest_lib', 'ionization_mode', 'adduct',
                     'precursor_mz', 'peak_start', 'n_peaks']]
        meta.to_parquet(scratch / 'ref_meta.parquet', index=False)
        structs.to_parquet(scratch / 'structures.parquet', index=False)
        del meta, structs
        with zipfile.ZipFile(scratch / 'ref_peaks.npz', 'w', compression=zipfile.ZIP_STORED) as z:
            for name in ('mz', 'intensity'):
                array = np.lib.format.open_memmap(scratch / f'{name}.npy', mode='w+',
                                                 dtype=np.float32, shape=(offset,))
                with (scratch / f'{name}.raw').open('rb') as handle:
                    pos = 0
                    while True:
                        block = np.fromfile(handle, dtype=np.float32, count=4 * 1024 * 1024)
                        if not len(block):
                            break
                        array[pos:pos + len(block)] = block
                        pos += len(block)
                array.flush()
                del array
                z.write(scratch / f'{name}.npy', f'{name}.npy')
        for name in ('ref_meta.parquet', 'structures.parquet', 'ref_peaks.npz'):
            (scratch / name).replace(out_dir / name)
    print(f'Reference written: {offset:,} peaks; {time.monotonic() - t0:.0f}s', flush=True)
