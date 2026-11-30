"""Memory-mapped feature preparation and reproducible E301/E302 training.

Run from repository root: python -m members.prakharsinghpersonal.train_contrastive --help
"""
import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from src.data.dataset import load_training, split_by_structure, validation_keys
from src.features.featurize import morgan_fp
from members.prakharsinghpersonal.model_contrastive import (
    DualEncoder, ModelConfig, contrastive_loss, model_metadata, spectrum_features)

FEATURE_VERSION = 1


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def environment():
    packages = {}
    for name in ('torch', 'numpy', 'pandas', 'pyarrow', 'rdkit'):
        packages[name] = importlib.metadata.version(name)
    return {'packages': packages, 'cuda': torch.version.cuda,
            'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}


def prepare_features(train_path, cache_dir, sample=200000, max_per_structure=3,
                     val_frac=0.05, seed=42):
    train_path, cache_dir = Path(train_path).resolve(), Path(cache_dir)
    stat = train_path.stat()
    digest = hashlib.sha256()
    with train_path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    request = dict(version=FEATURE_VERSION, sha256=digest.hexdigest(), size=stat.st_size,
                   sample=sample, max_per_structure=max_per_structure,
                   val_frac=val_frac, seed=seed)
    manifest = cache_dir / 'manifest.json'
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if previous['request'] != request:
            raise ValueError('Feature cache settings/data changed; choose a new cache directory')
        for name in ('spectra.npy', 'fingerprints.npy', 'structure_ids.npy', 'structures.parquet'):
            if not (cache_dir / name).exists():
                raise ValueError(f'Incomplete feature cache: {name}; choose a new cache directory')
        return previous
    cache_dir.mkdir(parents=True, exist_ok=True)
    df = load_training(train_path=str(train_path), exclude_val=True, sample=sample,
                       max_per_structure=max_per_structure, seed=seed)
    if len(df) == 0:
        raise ValueError('No usable training spectra')
    excluded = validation_keys(str(train_path))
    if set(df.inchikey14) & excluded:
        raise AssertionError('External validation structures leaked into training')
    tr, va = split_by_structure(df, val_frac=val_frac, seed=seed)
    tr_keys, va_keys = set(tr.inchikey14), set(va.inchikey14)
    if len(tr_keys) < 2 or len(va_keys) < 2:
        raise ValueError('Need >=2 structures on each side of the structure split')
    del tr, va
    structures = df[['inchikey14', 'smiles', 'formula']].drop_duplicates('inchikey14')
    structures = structures.sort_values('inchikey14').reset_index(drop=True)
    structures['is_val'] = structures.inchikey14.isin(va_keys)
    key_to_id = pd.Series(np.arange(len(structures)), index=structures.inchikey14)
    df['structure_id'] = df.inchikey14.map(key_to_id)
    df = df.sort_values('structure_id', kind='stable').reset_index(drop=True)
    x = np.lib.format.open_memmap(cache_dir / 'spectra.npy', mode='w+',
                                 dtype=np.float16, shape=(len(df), 1012))
    for i, row in enumerate(tqdm(df.itertuples(index=False), total=len(df), desc='Spectra features')):
        x[i] = spectrum_features(row._asdict())
    x.flush()
    fp = np.lib.format.open_memmap(cache_dir / 'fingerprints.npy', mode='w+',
                                  dtype=np.uint8, shape=(len(structures), 2048))
    for i, smiles in enumerate(tqdm(structures.smiles, desc='Morgan fingerprints')):
        fp[i] = morgan_fp(smiles)
        if not fp[i].any():
            raise ValueError(f'Invalid/empty Morgan fingerprint for structure {i}')
    fp.flush()
    np.save(cache_dir / 'structure_ids.npy', df.structure_id.to_numpy(dtype=np.int64))
    structures.to_parquet(cache_dir / 'structures.parquet', index=False)
    result = dict(request=request, spectra=len(df), structures=len(structures),
                  train_structures=len(tr_keys), val_structures=len(va_keys),
                  external_validation_structures_excluded=len(excluded),
                  split_sha256=hashlib.sha256('\n'.join(sorted(va_keys)).encode()).hexdigest())
    write_json(manifest, result)
    del x, fp, df, structures
    gc.collect()
    return result


class FeatureStore:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.x = np.load(self.directory / 'spectra.npy', mmap_mode='r')
        self.fp = np.load(self.directory / 'fingerprints.npy', mmap_mode='r')
        self.ids = np.load(self.directory / 'structure_ids.npy', mmap_mode='r')
        self.structures = pd.read_parquet(self.directory / 'structures.parquet')
        counts = np.bincount(self.ids, minlength=len(self.structures))
        self.starts = np.r_[0, np.cumsum(counts)[:-1]]
        self.counts = counts
        self.train_ids = np.flatnonzero(~self.structures.is_val.to_numpy())
        self.val_ids = np.flatnonzero(self.structures.is_val.to_numpy())

    def epoch_pairs(self, ids, seed, shuffle=True):
        rng = np.random.default_rng(seed)
        order = np.array(ids, copy=True)
        if shuffle:
            rng.shuffle(order)
        rows = self.starts[order] + (rng.random(len(order)) * self.counts[order]).astype(np.int64)
        return rows, order


class PairDataset(Dataset):
    def __init__(self, store, rows, ids):
        self.store, self.rows, self.ids = store, rows, ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        sid = int(self.ids[i])
        return (np.array(self.store.x[self.rows[i]], dtype=np.float32),
                np.array(self.store.fp[sid], dtype=np.float32), sid)


class HardNegativePool:
    """Only training structures; remove every positive in the batch and deduplicate extras."""
    def __init__(self, structures, allowed_ids):
        self.formulas = structures.formula.fillna('').to_numpy()
        self.groups = {}
        for sid in allowed_ids:
            formula = self.formulas[sid]
            if formula:
                self.groups.setdefault(formula, []).append(int(sid))
        self.groups = {f: np.asarray(ids, dtype=np.int64) for f, ids in self.groups.items()}

    def sample(self, batch_ids, count, rng):
        if count < 1:
            return np.empty(0, dtype=np.int64)
        blocked = set(map(int, batch_ids))
        extra = set()
        for sid in batch_ids:
            group = self.groups.get(self.formulas[sid])
            if group is None or len(group) < 2:
                continue
            # Bounded sampling avoids quadratic work for very large formula groups.
            choices = rng.choice(group, min(len(group), count + len(batch_ids)), replace=False)
            found = 0
            for candidate in choices:
                candidate = int(candidate)
                if candidate in blocked:
                    continue
                extra.add(candidate)
                found += 1
                if found >= count:
                    break
        return np.asarray(sorted(extra), dtype=np.int64)


@dataclass
class TrainConfig:
    epochs: int = 20
    batch_size: int = 512
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    patience: int = 4
    hard_negatives: int = 0
    seed: int = 42
    amp: bool = True


def atomic_save(value, path):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    torch.save(value, tmp)
    tmp.replace(path)


def train(cache_dir, output_dir, experiment, config=None, model_config=None, device=None):
    config, model_config = config or TrainConfig(), model_config or ModelConfig()
    if config.batch_size < 2 or config.epochs < 1 or config.patience < 1 or config.hard_negatives < 0:
        raise ValueError('Invalid batch size, epoch count, patience, or hard negative count')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(config.seed)
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    store = FeatureStore(cache_dir)
    features_manifest = json.loads((Path(cache_dir) / 'manifest.json').read_text())
    implementation_hash = hashlib.sha256(
        Path(__file__).read_bytes() + Path(__file__).with_name('model_contrastive.py').read_bytes()).hexdigest()
    signature = dict(train_config=asdict(config), model_config=asdict(model_config),
                     implementation_sha256=implementation_hash,
                     features_manifest=features_manifest, experiment=experiment)
    model = DualEncoder(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                 weight_decay=config.weight_decay)
    use_amp = config.amp and device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    start_epoch, best, bad_epochs, history = 0, float('inf'), 0, []
    last = output_dir / 'last.pt'
    if last.exists():
        saved = torch.load(last, map_location='cpu', weights_only=True)
        if saved['signature'] != signature:
            raise ValueError('Resume configuration mismatch; use a new output directory')
        model.load_state_dict(saved['model_state'])
        optimizer.load_state_dict(saved['optimizer_state'])
        scaler.load_state_dict(saved['scaler_state'])
        start_epoch, best = saved['epoch'] + 1, saved['best']
        bad_epochs, history = saved['bad_epochs'], saved['history']
        torch.set_rng_state(saved['torch_rng'])
        if use_amp and saved.get('cuda_rng') is not None:
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
    pool = HardNegativePool(store.structures, store.train_ids)
    # Fixed validation rows, ordering, and candidate sets for comparable early stopping.
    val_rows, val_ids = store.epoch_pairs(store.val_ids, config.seed + 100000)
    val_loader = DataLoader(PairDataset(store, val_rows, val_ids), batch_size=config.batch_size,
                            shuffle=False, num_workers=0)
    run_environment = environment()
    elapsed_before = history[-1]['elapsed_seconds'] if history else 0.0
    t0 = time.monotonic()
    for epoch in range(start_epoch, config.epochs):
        if bad_epochs >= config.patience:
            break
        # Epoch-local random state makes data selection/resume independent of interrupted epochs.
        rng = np.random.default_rng(config.seed + epoch)
        rows, ids = store.epoch_pairs(store.train_ids, config.seed + epoch)
        loader = DataLoader(PairDataset(store, rows, ids), batch_size=config.batch_size,
                            shuffle=False, num_workers=0, pin_memory=device.type == 'cuda')
        model.train()
        loss_sum, n_seen, extras_seen = 0.0, 0, 0
        for x, fp, batch_ids in tqdm(loader, desc=f'{experiment} epoch {epoch + 1}'):
            b = len(x)
            if b < 2:
                continue
            if len(set(batch_ids.tolist())) != b:
                raise AssertionError('Repeated structure in contrastive batch')
            extras = pool.sample(batch_ids.numpy(), config.hard_negatives, rng) if config.hard_negatives else []
            if len(extras):
                fp = torch.cat([fp, torch.from_numpy(np.array(store.fp[extras], dtype=np.float32))])
            x, fp = x.to(device), fp.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.float16) if use_amp else nullcontext():
                loss = contrastive_loss(model(x, fp), b)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite loss; reduce learning rate and inspect data')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            with torch.no_grad():
                model.logit_scale.clamp_(0, np.log(100.0))
            loss_sum += loss.item() * b
            n_seen += b
            extras_seen += len(extras)
        model.eval()
        val_sum, val_seen = 0.0, 0
        with torch.inference_mode():
            for x, fp, _ in val_loader:
                if len(x) < 2:
                    continue
                loss = contrastive_loss(model(x.to(device), fp.to(device)), len(x))
                val_sum += loss.item() * len(x)
                val_seen += len(x)
        if not n_seen or not val_seen:
            raise ValueError('Empty train/validation batches')
        val_loss = val_sum / val_seen
        if not np.isfinite(val_loss):
            raise FloatingPointError('Non-finite validation loss')
        improved = val_loss < best - 1e-5
        best, bad_epochs = (val_loss, 0) if improved else (best, bad_epochs + 1)
        record = dict(epoch=epoch + 1, train_loss=loss_sum / n_seen, val_loss=val_loss,
                      temperature=float(model.logit_scale.detach().neg().exp().cpu()),
                      extra_negatives=extras_seen, train_pairs=n_seen, validation_pairs=val_seen,
                      elapsed_seconds=elapsed_before + time.monotonic() - t0)
        history.append(record)
        print(json.dumps(record), flush=True)
        checkpoint = dict(model_state={k: v.detach().cpu() for k, v in model.state_dict().items()},
                          model_config=model_metadata(model), experiment=experiment,
                          epoch=epoch, signature=signature, environment=run_environment)
        if improved:
            atomic_save(checkpoint, output_dir / 'best.pt')
        atomic_save(dict(checkpoint, optimizer_state=optimizer.state_dict(),
                         scaler_state=scaler.state_dict(), best=best, bad_epochs=bad_epochs,
                         history=history, torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state_all() if use_amp else None), last)
        write_json(output_dir / 'history.json', history)
    return output_dir / 'best.pt'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-path', default='data/raw/train.parquet')
    parser.add_argument('--cache-dir', default='members/prakharsinghpersonal/weights/features')
    parser.add_argument('--out', default='members/prakharsinghpersonal/weights/run')
    parser.add_argument('--sample', type=int, default=200000, help='0 = all eligible spectra')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=512)
    args = parser.parse_args()
    prepare_features(args.train_path, args.cache_dir, sample=args.sample or None)
    for experiment, n_hard in [('E301', 0), ('E302', 3)]:
        train(args.cache_dir, Path(args.out) / experiment, experiment,
              TrainConfig(epochs=args.epochs, batch_size=args.batch_size, hard_negatives=n_hard))


if __name__ == '__main__':
    main()
