"""E114 step 2: fine-tune fp-0158's network on a Colab T4, with PubChem decoys and without (control); score both on DEV.

    .venv/bin/python -m members.mrcyrilgoud.personal_work.e114_finetune train    # Colab: session, uploads, two runs
    .venv/bin/python -m members.mrcyrilgoud.personal_work.e114_finetune eval     # Mac CPU: DEV metrics vs fp-0158

Training reuses the autoresearch harness's Colab session handling and training-cache upload (compute.Colab); the
start network (E114/fp-0158_net.pt) and the decoys (E114/decoys.npz) are uploaded beside it. The experiment file is
E114/wt/autoresearch/experiment_fp.py: fp-0158's, plus the E114_* switches. Each run gets a folder under the
harness's runs/ (fp-e114-decoys, fp-e114-control) with the experiment file and the artifact, like a loop run, so
evaluate.eval_fp and the E110 channel scripts can load it. The session is stopped at the end.
"""
import hashlib
import json
import os
import re
import shlex
import shutil
import sys
import tarfile
import time
from pathlib import Path

from members.mrcyrilgoud.personal_work import lb_proxy as P

HERE = Path(__file__).resolve().parent
E114 = HERE / 'E114'
WT = E114 / 'wt'
SESSION = 'e114-ft'
BUDGET = int(os.environ.get('E114_BUDGET', 360))      # 94% training (~4-5 epochs on a T4 from fp-0158's start), rest the fits
EXTRA = {'fp-0158_net.pt': 'E114_INIT', 'decoys.npz': 'E114_DECOYS'}
RUNS = {'fp-e114-decoys': ('E114_INIT', 'E114_DECOYS'), 'fp-e114-control': ('E114_INIT',)}


def upload(col, local, remote):
    """A file to the VM in PART pieces (the CLI sends one base64 request per file), checked by SHA-256."""
    from autoresearch.drive import PART
    size, sha = local.stat().st_size, hashlib.sha256()
    n = (size + PART - 1) // PART
    parts = f'{remote}.parts'
    assert col._mkdir(parts, fresh=True), f'could not create {parts}'
    chunk = col.state / 'e114_upload.part'
    t0 = time.time()
    with open(local, 'rb') as f:
        for i in range(n):
            data = f.read(PART)
            sha.update(data)
            chunk.write_bytes(data)
            for _ in range(3):
                rc, _, err = col._colab('upload', '-s', col.session, str(chunk), f'{parts}/{i:04d}', timeout=1200,
                                        log='e114_upload.log')
                if rc == 0:
                    break
            else:
                raise SystemExit(f'upload of {local.name} part {i + 1}/{n} failed: {err.strip()[-200:]}')
    chunk.unlink()
    rc, out = col._py(f"import hashlib, pathlib, shutil\n"
                      f"parts = sorted(pathlib.Path({parts!r}).iterdir())\nh = hashlib.sha256()\n"
                      f"with open({remote!r}, 'wb') as o:\n    for p in parts:\n        b = p.read_bytes(); h.update(b); o.write(b)\n"
                      f"assert h.hexdigest() == {sha.hexdigest()!r}, 'checksum mismatch'\n"
                      f"shutil.rmtree({parts!r})\nprint('E114_OK')", timeout=900, log='e114_upload.log')
    assert 'E114_OK' in out, f'reassembling {local.name} on the VM failed: {out[-300:]}'
    print(f'[e114] {local.name}: {size / 2**20:.0f} MB in {n} parts ({time.time() - t0:.0f}s)', flush=True)


def train_one(col, run_dir, env_extra, budget, seed=0):
    """compute.Colab.train with extra environment variables (the E114 switches); same launch, poll and download."""
    from autoresearch import config as C
    from autoresearch.compute import REMOTE
    run_id, remote = run_dir.name, f'{REMOTE}/runs/{run_dir.name}'
    code = run_dir / 'code.tar'
    assert col._mkdir(remote, fresh=True, log=f'{run_id}_mkdir.log'), 'Colab session unreachable'
    with tarfile.open(code, 'w') as t:
        for root in ('src', 'autoresearch'):
            for f in sorted((WT / root).rglob('*.py')):
                if '__pycache__' not in f.parts:
                    t.add(f, arcname=f.relative_to(WT).as_posix())
    rc, _, err = col._colab('upload', '-s', col.session, str(code), f'{remote}/code.tar', timeout=300,
                            log=f'{run_id}_upload.log')
    assert rc == 0, f'code upload failed: {err.strip()[-200:]}'
    kill = C.kill_after(budget)
    q = shlex.quote
    argv = ['-m', 'autoresearch.experiment_fp', '--train', '--budget', str(budget), '--out', f'{remote}/artifact',
            '--device', 'cuda']
    train_cmd = ' '.join(q(a) for a in ['timeout', str(kill), '@PY@', *argv])
    script = (f'{train_cmd} > {q(remote)}/train.out 2>&1; rc=$?; '
              f'cd {q(remote)} && tar cf artifact.tar artifact 2>/dev/null; echo $rc > {q(remote)}/exit')
    env = dict(env_extra, AR_TRAIN_CACHE=f'{REMOTE}/cache/train', AR_SEED=str(seed), PYTHONUNBUFFERED='1')
    launch = f"""
import os, shlex, subprocess, sys, tarfile
remote = {remote!r}
with tarfile.open(remote + "/code.tar") as t:
    t.extractall(remote + "/code", filter="data")
env = dict(os.environ, PYTHONPATH=remote + "/code", **{env!r})
subprocess.Popen(["bash", "-c", {script!r}.replace("@PY@", shlex.quote(sys.executable))],
                 cwd=remote + "/code", env=env, start_new_session=True,
                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print("AR_STARTED")
"""
    rc, out = col._py(launch, timeout=120, log=f'{run_id}_launch.log')
    assert 'AR_STARTED' in out, f'could not start training: {out[-300:]}'
    print(f'[e114] {run_id}: training started (budget {budget}s, killed at {kill}s)', flush=True)
    poll = (f"import os; p = {remote + '/exit'!r}\n"
            "print('AR_STATUS', open(p).read().strip() if os.path.exists(p) else 'running')")
    status, deadline, t0 = None, time.time() + kill + 180, time.time()
    while status is None and time.time() < deadline:
        time.sleep(30)
        m = re.search(r'AR_STATUS (-?\d+)', col._py(poll, timeout=120, log=f'{run_id}_poll.log')[1])
        status = int(m.group(1)) if m else None
    log = col._py(f"import pathlib; p = pathlib.Path({remote + '/train.out'!r})\n"
                  "print(p.read_text()[-6000:] if p.exists() else '')", timeout=120, log=f'{run_id}_train.log')[1]
    (run_dir / 'train.log').write_text(log)
    print(f'[e114] {run_id}: exit {status} after {time.time() - t0:.0f}s', flush=True)
    assert status == 0, f'remote training failed (status {status}); tail: {log.strip().splitlines()[-3:]}'
    rc, _, err = col._colab('download', '-s', col.session, f'{remote}/artifact.tar', str(run_dir / 'artifact.tar'),
                            timeout=600, log=f'{run_id}_download.log')
    assert rc == 0, f'artifact download failed: {err.strip()[-200:]}'
    with tarfile.open(run_dir / 'artifact.tar') as t:
        t.extractall(run_dir, filter='data')
    (run_dir / 'artifact.tar').unlink()
    h = json.loads((run_dir / 'artifact' / 'history.json').read_text())
    print(f"[e114] {run_id}: epochs {[(e['epoch'], round(e['val_loss'], 5)) for e in h]} ft {h[-1].get('ft')}", flush=True)


def train():
    C = P.load_autoresearch()
    from autoresearch.compute import REMOTE, Colab
    col = Colab('T4', SESSION, keep=False)
    try:
        col.setup()                                       # session, RDKit, the stamped training cache
        # setup() ignores a failed `colab install rdkit` (its CLI call can time out), so install and import here.
        code = ("import subprocess, sys\n"
                "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'rdkit'], check=False)\n"
                "import rdkit; print('E114_RDKIT', rdkit.__version__)")
        for _ in range(3):
            if 'E114_RDKIT' in col._py(code, timeout=900, log='e114_rdkit.log')[1]:
                break
            time.sleep(15)
        else:
            raise SystemExit('RDKit could not be installed on the VM')
        print('[e114] RDKit importable on the VM', flush=True)
        remote = {}
        for name, var in EXTRA.items():
            remote[var] = f'{REMOTE}/e114/{name}'
            assert col._mkdir(f'{REMOTE}/e114'), 'could not create the E114 folder on the VM'
            upload(col, E114 / name, remote[var])
        for run_id, uses in RUNS.items():
            run_dir = C.RUNS / run_id
            if (run_dir / 'artifact' / 'model.pt').exists():
                print(f'[e114] {run_id}: already trained, skipped', flush=True)
                continue
            run_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(WT / 'autoresearch' / 'experiment_fp.py', run_dir / 'experiment_fp.py')
            train_one(col, run_dir, {v: remote[v] for v in uses}, BUDGET)
    finally:
        col.close()
        os.system(f"{shutil.which('colab') or 'colab'} usage | head -3")


def evaluate():
    C = P.load_autoresearch()
    import pandas as pd
    from autoresearch import evaluate as EV
    base = C.RUNS / 'fp-0158'
    per_base = pd.read_csv(base / 'eval' / 'per_molecule.csv')
    m_base = json.loads((base / 'eval' / 'metrics.json').read_text())
    keys = ('dev1', 'dev2', 'dev3', 'dev4', 'dev3_in_db', 'dev4_in_db', 'dev_mix')
    lines = [f"E114 fine-tunes vs fp-0158 on DEV (CPU scoring); fp-0158: "
             + ', '.join(f'{k} {m_base[k]:.4f}' for k in keys)]
    for run_id in RUNS:
        run_dir = C.RUNS / run_id
        out = run_dir / 'eval'
        out.mkdir(exist_ok=True)
        if not (out / 'metrics.json').exists():
            t0 = time.time()
            per, m = EV.eval_fp(run_dir / 'experiment_fp.py', run_dir / 'artifact', out, 'cpu')
            m |= EV.summarize(per)
            m['metric'] = m['dev3_in_db']
            m['eval_s'] = time.time() - t0
            per.to_csv(out / 'per_molecule.csv', index=False)
            (out / 'metrics.json').write_text(json.dumps(m, indent=2))
        m = json.loads((out / 'metrics.json').read_text())
        per = pd.read_csv(out / 'per_molecule.csv')
        pb = {k: EV.p_better(per, per_base, k) for k in ('dev3_in_db', 'dev_mix')}
        lines.append(f'{run_id}: ' + ', '.join(f'{k} {m[k]:.4f} ({m[k] - m_base[k]:+.4f})' for k in keys)
                     + f"; P(better) dev3_in_db {pb['dev3_in_db']:.2f}, dev_mix {pb['dev_mix']:.2f}")
    text = '\n'.join(lines)
    (E114 / 'dev_eval.txt').write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    {'train': train, 'eval': evaluate}[sys.argv[1]]()
