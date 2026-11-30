import hashlib
import json
import re
import shlex
import subprocess
import tarfile
import time
from pathlib import Path

from autoresearch import config as C
from autoresearch.agent import run_with_timeout
from autoresearch.evaluate import manifest_hash

REMOTE = "/content/ar"
PART = 64 * 2**20
TRANSFER_S = 300
INFRA_RC = 75
DRIVE_DIR = "MyDrive/Data266/EnvedaGroupProject/repo/data/raw"
DRIVE_FILES = ("train.parquet", "test.parquet")


class Local:
    name = "local"

    def setup(self):
        pass

    def train(self, track, wt, run_dir, seed, env, budget=None, init=None):
        budget = budget or C.TRAIN_BUDGET_S
        cmd = [C.PYTHON, "-m", C.module(track), "--train", "--budget", str(budget), "--out", str(run_dir / "artifact")]
        if init:
            cmd += ["--init", str(init)]
        rc, _, err = run_with_timeout(cmd, wt, C.kill_after(budget), run_dir / "train.log", env=env)
        return rc, err

    def close(self):
        pass


class Colab:
    def __init__(self, gpu="T4", session="ar-fp", keep=False):
        self.gpu, self.session, self.keep, self.created = gpu, session, keep, False
        self.name = f"colab-{gpu}"
        self.state = C.RUNS_DIR / "colab"

    def _colab(self, *args, timeout=600, log="colab.log", stdin_text=None):
        return run_with_timeout(["colab", *args], C.REPO_DIR, timeout, self.state / log, stdin_text)

    def _py(self, code, timeout=600, log="colab_exec.log"):
        rc, out, _ = self._colab(
            "exec", "-s", self.session, "--timeout", "0",
            timeout=timeout,
            log=log,
            stdin_text=code,
        )
        return rc, out

    def _json(self, code, timeout=600, log="colab_exec.log"):
        rc, out, err = self._colab(
            "exec", "-s", self.session, "--timeout", "0",
            timeout=timeout,
            log=log,
            stdin_text=code,
        )
        for line in out.splitlines():
            if line.startswith("AR_JSON "):
                return json.loads(line[len("AR_JSON "):])
        raise SystemExit(f"colab exec failed (rc={rc}):\n{(out + err)[-1500:]}")

    def _mkdir(self, path, fresh=False, log="colab_mkdir.log"):
        code = (f"import os, shutil; shutil.rmtree({path!r}, ignore_errors=True)\n" if fresh else "import os\n") + \
               f"os.makedirs({path!r}, exist_ok=True); print('AR_DIR', os.path.isdir({path!r}))"
        # A fresh VM can drop its first exec calls
        for _ in range(3):
            if "AR_DIR True" in self._py(code, timeout=120, log=log)[1]:
                return True
            time.sleep(10)
        return False

    def _alive(self):
        # One call can lose its websocket, so silence is retried, while "not found" is a real answer
        for _ in range(3):
            rc, out, err = self._colab(
                "exec", "-s", self.session, "--timeout", "0",
                timeout=120,
                log="colab_alive.log",
                stdin_text="print('AR_ALIVE')",
            )
            if "AR_ALIVE" in out:
                return True
            if f"session '{self.session}' not found" in (out + err).lower():
                return False
            time.sleep(15)
        return False

    def start(self, *packages):
        self.state.mkdir(parents=True, exist_ok=True)
        if self._alive():
            return
        print(f"[colab] creating session {self.session} ({self.gpu}) ...", flush=True)
        gpu = [] if self.gpu.upper() == "CPU" else ["--gpu", self.gpu]
        rc, _, err = self._colab("new", "-s", self.session, *gpu, timeout=900, log="colab_new.log")
        # A refusal can mean the session exists after all, and then it is used
        if rc != 0 and not self._alive():
            raise SystemExit(f"colab new failed: {err.strip()[-300:]}")
        if rc == 0:
            self.created = True
            for package in packages:
                self._colab("install", "-s", self.session, package, timeout=900, log="colab_install.log")

    def setup(self):
        self.start("rdkit")
        stamp = manifest_hash()
        rc, out = self._py(
            f"import pathlib; p = pathlib.Path('{REMOTE}/cache/STAMP')\n"
            "print('AR_STAMP', p.read_text() if p.exists() else '-')",
            timeout=120,
        )
        if f"AR_STAMP {stamp}" in out:
            return
        tarball = C.CACHE_DIR / f"train_cache_{stamp}.tar.gz"
        if not tarball.exists():
            print(f"[colab] packing {C.TRAIN_CACHE} ...", flush=True)
            with tarfile.open(tarball, "w:gz", compresslevel=1) as t:
                t.add(C.TRAIN_CACHE, arcname="train")
        size, sha = tarball.stat().st_size, hashlib.sha256()
        n = (size + PART - 1) // PART
        print(f"[colab] uploading training cache ({size / 2**20:.0f} MB, {n} parts) ...", flush=True)
        t0 = time.time()
        if not self._mkdir(f"{REMOTE}/parts", fresh=True):
            raise SystemExit(f"could not create {REMOTE}/parts on the VM; see {self.state}")
        chunk = self.state / "upload.part"
        with open(tarball, "rb") as f:
            for i in range(n):
                data = f.read(PART)
                sha.update(data)
                chunk.write_bytes(data)
                for _ in range(3):
                    rc, _, err = self._colab(
                        "upload", "-s", self.session, str(chunk), f"{REMOTE}/parts/{i:04d}",
                        timeout=1200,
                        log="colab_upload.log",
                    )
                    if rc == 0:
                        break
                else:
                    raise SystemExit(f"uploading cache part {i + 1}/{n} failed 3 times: {err.strip()[-200:]}")
                print(f"  cache part {i + 1}/{n} ({time.time() - t0:.0f}s)", flush=True)
        chunk.unlink()
        rc, out = self._py(
            f"import hashlib, pathlib, shutil, tarfile\n"
            f"parts = sorted(pathlib.Path('{REMOTE}/parts').iterdir())\n"
            f"h = hashlib.sha256()\n"
            f"with open('{REMOTE}/cache.tar.gz', 'wb') as out:\n"
            f"    for p in parts:\n"
            f"        b = p.read_bytes(); h.update(b); out.write(b)\n"
            f"assert h.hexdigest() == '{sha.hexdigest()}', 'checksum mismatch'\n"
            f"shutil.rmtree('{REMOTE}/parts')\n"
            f"shutil.rmtree('{REMOTE}/cache', ignore_errors=True)\n"
            f"tarfile.open('{REMOTE}/cache.tar.gz').extractall('{REMOTE}/cache', filter='data')\n"
            f"pathlib.Path('{REMOTE}/cache/STAMP').write_text('{stamp}')\n"
            f"pathlib.Path('{REMOTE}/cache.tar.gz').unlink()\n"
            "print('AR_UNPACKED')",
            timeout=1800,
        )
        if "AR_UNPACKED" not in out:
            raise SystemExit(f"unpacking the cache on the VM failed; see {self.state}")
        print(f"[colab] cache ready on the VM ({time.time() - t0:.0f}s)", flush=True)

    def download(self, remote, dest, size):
        tmp = f"{REMOTE}/fetch"
        info = self._json(f"""
import hashlib, json, os
src, tmp = {remote!r}, {tmp!r}
os.makedirs(tmp, exist_ok=True)
parts, whole = [], hashlib.sha256()
with open(src, 'rb') as f:
    while b := f.read({PART}):
        whole.update(b)
        p = f'{{tmp}}/{dest.name}.{{len(parts):04d}}'
        with open(p, 'wb') as out:
            out.write(b)
        parts.append([p, hashlib.sha256(b).hexdigest()])
print('AR_JSON', json.dumps(dict(parts=parts, sha256=whole.hexdigest())))
""", timeout=3600, log="colab_split.log")
        partial, chunk = dest.with_suffix(dest.suffix + ".partial"), dest.with_suffix(dest.suffix + ".chunk")
        whole = hashlib.sha256()
        with open(partial, "wb") as out:
            for i, (part, sha) in enumerate(info["parts"], 1):
                for _ in range(3):
                    rc, o, err = self._colab(
                        "download", "-s", self.session, part, str(chunk),
                        timeout=900,
                        log="colab_download.log",
                    )
                    data = chunk.read_bytes() if rc == 0 and chunk.exists() else b""
                    if hashlib.sha256(data).hexdigest() == sha:
                        break
                    print(f"  part {i}: retry ({(o + err).strip()[-120:]})", flush=True)
                else:
                    raise SystemExit(f"downloading part {i} of {dest.name} failed 3 times")
                out.write(data)
                whole.update(data)
                done_gb = min(i * PART, size) / 2**30
                print(f"  {dest.name}: {i}/{len(info['parts'])} parts ({done_gb:.2f} GB)", flush=True)
        chunk.unlink(missing_ok=True)
        if whole.hexdigest() != info["sha256"]:
            raise SystemExit(f"{dest.name}: checksum mismatch after joining the parts")
        partial.rename(dest)
        self._json(
            f"import shutil; shutil.rmtree({tmp!r}, ignore_errors=True); print('AR_JSON', 1)",
            log="colab_split.log",
        )

    def train(self, track, wt, run_dir, seed, env, budget=None):
        budget = budget or C.TRAIN_BUDGET_S
        run_id, remote = run_dir.name, f"{REMOTE}/runs/{run_dir.name}"
        code = run_dir / "code.tar"
        if not self._mkdir(remote, log=f"{run_id}_mkdir.log"):
            return INFRA_RC, "Colab session unreachable"
        with tarfile.open(code, "w") as t:
            for root in ("src", C.AR_REL):
                for f in sorted((Path(wt) / root).rglob("*.py")):
                    if "__pycache__" not in f.parts:
                        t.add(f, arcname=f.relative_to(wt).as_posix())
        rc, _, err = self._colab(
            "upload", "-s", self.session, str(code), f"{remote}/code.tar",
            timeout=TRANSFER_S,
            log=f"{run_id}_upload.log",
        )
        if rc != 0:
            return INFRA_RC, f"code upload failed: {err.strip()[-200:]}"
        kill = C.kill_after(budget)
        device = "cpu" if self.gpu.upper() == "CPU" else "cuda"
        argv = [
            "-m", C.module(track), "--train", "--budget", str(budget),
            "--out", f"{remote}/artifact", "--device", device,
        ]
        # Training runs detached on the VM, with `timeout` enforcing the kill limit there, and short exec calls
        # poll for its exit file, because one long silent exec can lose its websocket mid-run
        q = shlex.quote
        train_cmd = " ".join(q(a) for a in ["timeout", str(kill), "@PY@", *argv])
        script = (
            f"{train_cmd} > {q(remote)}/train.out 2>&1; rc=$?; "
            f"cd {q(remote)} && tar cf artifact.tar artifact 2>/dev/null; echo $rc > {q(remote)}/exit"
        )
        launch = f"""
import os, shlex, subprocess, sys, tarfile
remote = {remote!r}
with tarfile.open(remote + "/code.tar") as t:
    t.extractall(remote + "/code", filter="data")
env = dict(os.environ, AR_TRAIN_CACHE={REMOTE + '/cache/train'!r}, AR_SEED={str(seed)!r},
           PYTHONPATH=remote + "/code", PYTHONUNBUFFERED="1")
subprocess.Popen(["bash", "-c", {script!r}.replace("@PY@", shlex.quote(sys.executable))],
                 cwd=remote + "/code", env=env, start_new_session=True,
                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print("AR_STARTED")
"""
        started = f"import os; print('AR_RUNNING', os.path.exists({remote + '/train.out'!r}))"
        # A launch call can lose its websocket after starting the run, so check before starting a second one
        for attempt in range(3):
            rc, out = self._py(launch, timeout=120, log=f"{run_id}_launch.log")
            if "AR_STARTED" in out:
                break
            time.sleep(15)
            if "AR_RUNNING True" in self._py(started, timeout=120, log=f"{run_id}_started.log")[1]:
                break
        else:
            return INFRA_RC, "could not start training on the VM"
        poll = (
            f"import os; p = {remote + '/exit'!r}\n"
            "print('AR_STATUS', open(p).read().strip() if os.path.exists(p) else 'running')"
        )
        status, deadline, silent = None, time.time() + kill + 180, 0
        while status is None and time.time() < deadline:
            time.sleep(20)
            out = self._py(poll, timeout=120, log=f"{run_id}_poll.log")[1]
            m = re.search(r"AR_STATUS (-?\d+)", out)
            status = int(m.group(1)) if m else None
            silent = 0 if "AR_STATUS" in out else silent + 1
            if silent >= 3 and not self._alive():
                return INFRA_RC, "Colab session lost during training"
        if status is None:
            self._py(
                f"import subprocess; subprocess.run(['pkill', '-f', {remote!r}])",
                timeout=120,
                log=f"{run_id}_kill.log",
            )
        out = self._py(
            f"import pathlib; p = pathlib.Path({remote + '/train.out'!r})\n"
            "print(p.read_text()[-4000:] if p.exists() else '')",
            timeout=120,
            log=f"{run_id}_train.log",
        )[1]
        (run_dir / "train.log").write_text(out)
        if status != 0:
            tail = [l for l in out.strip().splitlines() if l.strip()][-2:]
            why = "timed out" if status in (None, 124) else f"failed (rc={status})"
            return 1, f"remote training {why}: {tail}"
        rc, _, err = self._colab(
            "download", "-s", self.session, f"{remote}/artifact.tar", str(run_dir / "artifact.tar"),
            timeout=TRANSFER_S,
            log=f"{run_id}_download.log",
        )
        if rc != 0:
            return INFRA_RC, f"artifact download failed: {err.strip()[-200:]}"
        with tarfile.open(run_dir / "artifact.tar") as t:
            t.extractall(run_dir, filter="data")
        (run_dir / "artifact.tar").unlink()
        self._py(f"import shutil; shutil.rmtree({remote!r}, ignore_errors=True)", timeout=120, log=f"{run_id}_cleanup.log")
        return 0, ""

    def close(self):
        if self.created and not self.keep:
            print(f"[colab] stopping session {self.session}", flush=True)
            self._colab("stop", "-s", self.session, timeout=300, log="colab_stop.log")


def make_compute(spec, session="ar-fp", keep=False):
    kind, _, gpu = spec.partition(":")
    if kind == "local":
        return Local()
    if kind == "colab":
        return Colab(gpu or "T4", session, keep)
    raise SystemExit(f"unknown --compute {spec!r}")


def fetch(drive_dir=DRIVE_DIR, files=DRIVE_FILES, dest_dir=None):
    dest_dir = Path(dest_dir or C.TRAIN_PATH.parent)
    dest_dir.mkdir(parents=True, exist_ok=True)
    vm = Colab("CPU", "ar-fetch")
    vm.start()
    try:
        mounted = "import json, os; print('AR_JSON', json.dumps(os.path.isdir('/content/drive/MyDrive')))"
        # A second try usually works, because the consent has reached the VM by then
        for attempt in range(2):
            if vm._json(mounted):
                break
            print(
                "[drive] mounting Google Drive on the VM. If Google asks for consent in your browser, "
                "allow it and press Enter here within 2 minutes (the mount times out after that) ...",
                flush=True,
            )
            # Not captured, so the CLI can prompt in this terminal
            subprocess.run(["colab", "drivemount", "-s", vm.session], timeout=900)
        else:
            if not vm._json(mounted):
                raise SystemExit(
                    "Google Drive did not mount on the VM; run this again and answer the consent "
                    "page within 2 minutes."
                )
        loc = vm._json(f"""
import glob, json, os
root = '/content/drive/' + {drive_dir!r}
found = {{n: os.path.getsize(os.path.join(root, n)) for n in {list(files)!r} if os.path.isfile(os.path.join(root, n))}}
elsewhere = []
if not found:
    for depth in range(7):
        elsewhere += glob.glob('/content/drive/MyDrive/' + '*/' * depth + 'train.parquet')
print('AR_JSON', json.dumps(dict(root=root, found=found, elsewhere=elsewhere[:10])))
""")
        if "train.parquet" not in loc["found"]:
            hint = "\n  ".join(p.replace("/content/drive/", "") for p in loc["elsewhere"]) or "(none found)"
            raise SystemExit(f"train.parquet is not in {loc['root']}. Pass --drive-dir; candidates:\n  {hint}")
        for name, size in loc["found"].items():
            dest = dest_dir / name
            if dest.exists() and dest.stat().st_size == size:
                print(f"[drive] {name} already here ({size / 2**30:.2f} GB)", flush=True)
                continue
            print(f"[drive] fetching {name} ({size / 2**30:.2f} GB) ...", flush=True)
            vm.download(f"{loc['root']}/{name}", dest, size)
        print(f"[drive] done: {', '.join(loc['found'])} in {dest_dir}", flush=True)
    finally:
        vm.close()
