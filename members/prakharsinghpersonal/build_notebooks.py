"""Regenerate portable Colab training and offline Kaggle inference notebooks."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
MEMBER = ROOT / 'members/prakharsinghpersonal'
# Preserve the preprocessing/reference defaults used by the measured checkpoints.
# Current main uses top-32 peaks and all references; the executed run predates it.
SHARED_SOURCE_REVISION = '4ecc5ffb5f5ad0ed9c93cd7375ffed9dde933938'


def md(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text.strip() + '\n'}


def code(text):
    return {'cell_type': 'code', 'metadata': {}, 'source': text.strip() + '\n',
            'execution_count': None, 'outputs': []}


def notebook(cells, gpu=False):
    for i, cell in enumerate(cells):
        cell['id'] = f'cell-{i:02d}-{hashlib.sha256(cell["source"].encode()).hexdigest()[:8]}'
    result = dict(cells=cells, nbformat=4, nbformat_minor=5,
                  metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                            'language_info': {'name': 'python', 'version': '3.11'},
                            'colab': {'provenance': [], 'name': 'Prakhar CASMI contrastive retrieval'}})
    if gpu:
        result['metadata']['accelerator'] = 'GPU'
        result['metadata']['colab']['gpuType'] = 'T4'
    return result


def write(path, nb):
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n')


def main():
    revision = SHARED_SOURCE_REVISION
    inference = notebook([
        md('''# Prakhar · offline Kaggle submission

Attach the **competition** and the **saved outputs of Prakhar's training notebook (Version 2 or later)**.
Alternatively attach the private dataset made from `casmi-prakhar-kaggle-dataset.zip`.
The notebook accepts either the exported ZIP in the training output or an extracted weights/source dataset.
Set **Internet OFF**. CPU is sufficient for scoring; GPU is optional. No training happens here.

Use `MODEL_CHOICE="E301"` for Model 1, `"E302"` for Model 2, or `"E303"` for the frozen blend.
Save & Run All, then submit the resulting `submission.csv` to the competition.
Confirm you are on **GROUP_PROGRAMMING_01_b** first. The screenshots show five daily slots shared by the team;
coordinate your allocated slot with Cyril. This notebook does not submit automatically or post messages.
The run must recompute predictions for Kaggle's substituted hidden test data; attaching only a precomputed CSV is insufficient.'''),
        code('''from pathlib import Path
import importlib.util
from importlib.metadata import version
import json
import subprocess
import sys
import time
import zipfile

MODEL_CHOICE = "E301"  # Change to E302 for the second model; E303 = selected blend.
if MODEL_CHOICE not in {"E301", "E302", "E303"}:
    raise ValueError("Choose E301, E302, or E303")
started = time.monotonic()
input_root = Path("/kaggle/input")
roots = [p for p in input_root.rglob("casmi_src") if (p / "members/prakharsinghpersonal/model_contrastive.py").is_file()]
if not roots:
    archives = list(input_root.rglob("casmi-prakhar-kaggle-dataset.zip"))
    if len(archives) != 1:
        raise RuntimeError(f"Attach the saved training outputs or one exported weights dataset; found {len(archives)} archives")
    extracted = Path("/kaggle/working/prakhar_model_input")
    extracted.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archives[0]) as archive:
        for name in archive.namelist():
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Unsafe archive member: {name}")
        archive.extractall(extracted)
    roots = [extracted / "casmi_src"]
    print("Restored weights/source from saved training output:", archives[0])
if len(roots) != 1 or not (roots[0] / "members/prakharsinghpersonal/model_contrastive.py").is_file():
    raise RuntimeError(f"Attach exactly one exported Prakhar dataset; found {len(roots)} source roots")
source_root = roots[0]
dataset_root = source_root.parent
sys.path.insert(0, str(source_root))
runtime = json.loads((dataset_root / "runtime.json").read_text())
print("Python:", sys.version.split()[0], "Required RDKit:", runtime["rdkit"])
# Install from attached wheels only if the package is missing. No network fallback.
for package in ("torch", "numpy", "pandas", "pyarrow", "rdkit"):
    missing = importlib.util.find_spec(package) is None
    mismatched = package == "rdkit" and not missing and version("rdkit") != runtime["rdkit"]
    if missing or mismatched:
        wheel_dirs = sorted({str(p.parent) for p in dataset_root.rglob("*.whl")})
        if not wheel_dirs:
            raise RuntimeError(f"Missing {package}: attach compatible offline wheels before running")
        command = [sys.executable, "-m", "pip", "install", "--no-index"]
        for directory in wheel_dirs:
            command.extend(["--find-links", directory])
        requirement = f"rdkit=={runtime['rdkit']}" if package == "rdkit" else package
        subprocess.run(command + [requirement], check=True)
import torch
import rdkit
from packaging.version import Version
assert Version(rdkit.__version__) == Version(runtime["rdkit"])
print("Offline preflight passed. PyTorch:", torch.__version__, "RDKit:", rdkit.__version__)
print("Using packaged inference source:", source_root)
'''),
        code('''from members.prakharsinghpersonal.model_contrastive import ContrastiveScorer
from src.data.build_reference import build
from src.evaluation.validate import make_submission

# Do not silently choose a test file from an unrelated attached dataset.
test_paths = sorted({p.resolve() for p in input_root.rglob("test.parquet") if (p.parent / "train.parquet").is_file()})
if len(test_paths) != 1:
    raise RuntimeError(f"Expected one competition train/test pair; found {len(test_paths)}")
test_path = test_paths[0]
if MODEL_CHOICE == "E303":
    selection = json.loads((dataset_root / "selection.json").read_text())
    experiment, alpha = selection["experiment"], selection["alpha"]
else:
    experiment, alpha = MODEL_CHOICE, 1.0
checkpoint = dataset_root / f"{experiment}.pt"
model = ContrastiveScorer(checkpoint, alpha=alpha)
reference = Path("/kaggle/working/ref")
# Prefer the memory-saving builder when present in the exported dataset.
streaming = source_root / "members/prakharsinghpersonal/build_reference_streaming.py"
if streaming.is_file():
    from members.prakharsinghpersonal.build_reference_streaming import build
build(str(test_path.parent / "train.parquet"), str(reference))
print(f"Model: {experiment}; alpha={alpha}; device={model.device}")
'''),
        code('''import pandas as pd
submission = make_submission(model, str(test_path), str(reference), "/kaggle/working/submission.csv")
expected_ids = pd.read_parquet(test_path, columns=["molecule_id"]).molecule_id.drop_duplicates()
assert set(submission.columns) == {"molecule_id", "smiles"}
assert len(submission) == len(expected_ids)
assert submission.molecule_id.is_unique
assert set(submission.molecule_id) == set(expected_ids)
assert not submission.isna().any().any()
assert submission.smiles.map(lambda s: 1 <= len(s.split(";")) <= 25 and all(s.split(";"))).all()
import shutil
shutil.rmtree(reference)
print(f"Wrote {len(submission)} molecules in {(time.monotonic() - started) / 60:.1f} minutes")
display(submission.head())
'''),
    ])
    write(MEMBER / '02_kaggle_submission.ipynb', inference)
    for experiment in ('E301', 'E302'):
        cells = json.loads(json.dumps(inference['cells']))
        cells[0]['source'] = cells[0]['source'].replace(
            '# Prakhar · offline Kaggle submission', f'# Prakhar {experiment} · offline Kaggle inference')
        for cell in cells:
            if cell['cell_type'] == 'code':
                cell['source'] = cell['source'].replace(
                    'MODEL_CHOICE = "E301"', f'MODEL_CHOICE = "{experiment}"')
        write(MEMBER / f'{experiment}_Offline_Inference.ipynb', notebook(cells))

    shared_paths = subprocess.check_output(
        ['git', 'ls-tree', '-r', '--name-only', revision, '--', 'src'], cwd=ROOT, text=True).splitlines()
    snapshot = {name: subprocess.check_output(['git', 'show', f'{revision}:{name}'], cwd=ROOT, text=True)
                for name in shared_paths if name.endswith('.py')}
    paths = [MEMBER / name for name in ('__init__.py', 'model_contrastive.py', 'train_contrastive.py',
                                         'evaluate_contrastive.py', 'build_reference_streaming.py',
                                         'test_contrastive.py', '02_kaggle_submission.ipynb', 'README.md',
                                         'TEAM_B_NEXT_STEPS.md', 'REPO_ANALYSIS.md', 'KAGGLE_RUN_GUIDE.md')]
    snapshot.update({str(p.relative_to(ROOT)): p.read_text() for p in paths})
    snapshot['members/__init__.py'] = ''
    snapshot_hash = hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()
    colab = notebook([
        md(f'''# Prakhar · contrastive spectrum–molecule retrieval (E301–E303)

**Run in Google Colab:** upload this `.ipynb`, choose **Runtime → Change runtime type → T4 GPU**, then run cells in order.
This notebook carries the model, trainer, tests, and shared source. **No unpublished Git branch or companion file is required.**

- **E301:** dual MLP encoders, symmetric InfoNCE, one spectrum per structure per epoch.
- **E302:** same setup plus up to three distinct same-formula training negatives per anchor.
- **E303:** choose the model/blend on a tuning half; report the untouched confirmation half separately.
- Full run defaults: up to 3 spectra per structure, 20 epochs, batch 512, 256-dimensional embeddings.
  Set `SAMPLE=200_000` for a smaller preliminary experiment. GPU training is not executed in the delivered notebook.
- You need a Kaggle account that has accepted the competition rules and either an API token or an existing data folder.
- Keep `USE_DRIVE=True` to retain epoch checkpoints when Colab disconnects. Reopen this same notebook and rerun the cells to resume.
- End products: measured metrics, curves, report-ready hand-off, proposed experiment-log rows, both best weights,
  an offline Kaggle notebook, and two ZIP exports. Kaggle scores/screenshots must come from your actual submissions.

Shared source snapshot: `{revision}`. Notebook payload SHA-256: `{snapshot_hash}`.
The team's documentation quotes both 0.877 and 0.8789; this run remeasures the baseline.
The repository's internal Nov 25 hand-off date has passed; this preparation does not change team deadlines.
'''),
        code('''import subprocess
import sys
# Keep Colab's CUDA-enabled PyTorch. Install only the packages this workflow uses.
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "torch>=2.4,<3", "numpy>=1.26,<3", "pandas>=2,<4", "pyarrow>=14",
                "rdkit==2026.3.3", "matplotlib>=3.8", "tqdm", "pytest", "kaggle>=1.8"], check=True)
'''),
        md('''## 1. Restore the source snapshot

This cell contains the actual source files as text. It writes them under `/content/casmi_prakhar`.
All new implementation files are in `members/prakharsinghpersonal/`; shared team source is copied without modification.'''),
        code('''from pathlib import Path
import hashlib
import json
import os
import sys

REPO = Path("/content/casmi_prakhar")
REPO.mkdir(parents=True, exist_ok=True)
''' + 'SOURCE_FILES = ' + repr(snapshot) + '\n' + f'EXPECTED_PAYLOAD_SHA256 = {snapshot_hash!r}\n' + '''assert hashlib.sha256(json.dumps(SOURCE_FILES, sort_keys=True).encode()).hexdigest() == EXPECTED_PAYLOAD_SHA256
for relative_path, contents in SOURCE_FILES.items():
    destination = REPO / relative_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(contents)
sys.path.insert(0, str(REPO))
os.chdir(REPO)
print(f"Restored {len(SOURCE_FILES)} source files to {REPO}")
'''),
        md('''## 2. Settings and persistent checkpoints

Start with defaults for the full assignment. A 200,000-spectrum sample is useful for a shorter preliminary run.
Use a new `RUN_NAME` whenever settings change; incompatible checkpoints are rejected rather than mixed.
Feature arrays and the large reference remain on Colab's local disk; weights and results go to Drive.
'''),
        code('''from google.colab import drive
import torch

USE_DRIVE = True
SAMPLE = None             # None = full eligible data, capped at 3 spectra per structure; or 200_000
EPOCHS = 20
BATCH_SIZE = 512
SEED = 42
RUN_NAME = "contrastive_full_seed42_v1"  # Rename for a sampled/different run.
DATA_SOURCE = "kaggle"    # "existing" to use already-downloaded data
EXISTING_DATA_DIR = ""    # Folder containing train.parquet and test.parquet
AUTH_METHOD = "token"     # "token" (Kaggle API token) or "kaggle_json" (legacy username/key)

if not torch.cuda.is_available():
    raise RuntimeError("Enable a GPU under Runtime > Change runtime type, then rerun")
if USE_DRIVE:
    drive.mount("/content/drive")
BASE = (Path("/content/drive/MyDrive/CASMI_Prakhar") if USE_DRIVE else Path("/content/casmi_outputs")) / RUN_NAME
BASE.mkdir(parents=True, exist_ok=True)
RUN_DIR = BASE / "run"
EXPORT_DIR = BASE / "export"
CACHE_DIR = Path("/content") / f"casmi_features_{RUN_NAME}"
REF_DIR = Path("/content") / f"casmi_reference_{RUN_NAME}"
print("GPU:", torch.cuda.get_device_name(0))
print("Persistent results:", BASE)
'''),
        md('''## 3. Run CPU correctness checks first

These tests use tiny synthetic spectra. Their metrics are not experimental results.
They cover structure exclusion, false negatives, scorer ordering, checkpoint recovery, and the shared validator.'''),
        code('''subprocess.run([sys.executable, "-m", "pytest", "members/prakharsinghpersonal/test_contrastive.py", "-q"], check=True)
'''),
        md('''## 4. Competition data

For an API token, add `KAGGLE_API_TOKEN` in Colab's Secrets panel (key icon), or enter it in the hidden prompt.
For a legacy `kaggle.json`, choose `AUTH_METHOD="kaggle_json"`; upload is requested below.
Accept the competition rules on Kaggle first. Credentials stay in runtime memory and are not exported.
Alternatively set `DATA_SOURCE="existing"` and point `EXISTING_DATA_DIR` at your data folder.'''),
        code('''import getpass
import shutil
import zipfile

COMPETITION = "enveda-CASMI26-molecule-id-mass-spectra"
if DATA_SOURCE == "existing":
    RAW = Path(EXISTING_DATA_DIR)
    if not EXISTING_DATA_DIR or not RAW.is_dir():
        raise ValueError("Set EXISTING_DATA_DIR to a folder containing train.parquet and test.parquet")
elif DATA_SOURCE == "kaggle":
    RAW = REPO / "data/raw"
    RAW.mkdir(parents=True, exist_ok=True)
    if not all((RAW / name).is_file() for name in ("train.parquet", "test.parquet")):
        if AUTH_METHOD == "token":
            if not os.environ.get("KAGGLE_API_TOKEN"):
                try:
                    from google.colab import userdata
                    os.environ["KAGGLE_API_TOKEN"] = userdata.get("KAGGLE_API_TOKEN")
                except Exception:
                    os.environ["KAGGLE_API_TOKEN"] = getpass.getpass("Kaggle API token (hidden): ")
            if not os.environ.get("KAGGLE_API_TOKEN"):
                raise ValueError("An API token is required for the download")
        elif AUTH_METHOD == "kaggle_json":
            from google.colab import files
            uploaded = files.upload()
            if len(uploaded) != 1:
                raise ValueError("Upload only your kaggle.json file")
            credentials = json.loads(next(iter(uploaded.values())))
            os.environ["KAGGLE_USERNAME"] = credentials["username"]
            os.environ["KAGGLE_KEY"] = credentials["key"]
            # files.upload also writes the file into the current directory; remove that copy.
            for filename in uploaded:
                credential_file = Path(filename)
                if credential_file.is_file():
                    credential_file.unlink()
            del uploaded, credentials
        else:
            raise ValueError("AUTH_METHOD must be token or kaggle_json")
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        api.competition_download_files(COMPETITION, path=str(RAW), quiet=False)
        archives = list(RAW.glob("*.zip"))
        for archive in archives:
            with zipfile.ZipFile(archive) as z:
                for member in z.namelist():
                    if Path(member).name in {"train.parquet", "test.parquet"}:
                        with z.open(member) as source, (RAW / Path(member).name).open("wb") as destination:
                            shutil.copyfileobj(source, destination, length=8 * 1024 * 1024)
        for name in ("train.parquet", "test.parquet"):
            if not (RAW / name).is_file():
                raise FileNotFoundError(f"Missing {name} after extraction; check the competition download")
        for archive in archives:
            archive.unlink()
        for key in ("KAGGLE_API_TOKEN", "KAGGLE_KEY", "KAGGLE_USERNAME"):
            os.environ.pop(key, None)
        del api
else:
    raise ValueError("DATA_SOURCE must be kaggle or existing")
TRAIN_PATH = RAW / "train.parquet"
assert TRAIN_PATH.is_file() and (RAW / "test.parquet").is_file()
# Shared validation uses a fixed relative path. Link existing data into that expected location.
for name in ("train.parquet", "test.parquet"):
    expected = REPO / "data/raw" / name
    expected.parent.mkdir(parents=True, exist_ok=True)
    actual = (RAW / name).resolve()
    if expected.resolve() != actual:
        if expected.exists() or expected.is_symlink():
            raise FileExistsError(f"{expected} already refers to other data; restart with a clean runtime")
        expected.symlink_to(actual)
print("Data ready. Train size (GB):", round(TRAIN_PATH.stat().st_size / 1e9, 2))
'''),
        md('''## 5. Prepare leak-free features

All identities occurring in `enveda-np-examples` are excluded across every training library.
The remaining identities are split 95/5 for training/early stopping. Features use disk-backed arrays;
the fingerprint table stores one row per structure. Data hashes prevent accidental checkpoint reuse.'''),
        code('''from members.prakharsinghpersonal.train_contrastive import prepare_features, TrainConfig, train, environment

feature_manifest = prepare_features(str(TRAIN_PATH), CACHE_DIR, sample=SAMPLE,
                                    max_per_structure=3, val_frac=0.05, seed=SEED)
print(json.dumps(feature_manifest, indent=2))
print(json.dumps(environment(), indent=2))
'''),
        md('''## 6. E301 · dual MLP + symmetric InfoNCE

Spectrum MLP: 1012→1024→256, ReLU, dropout 0.2. Molecule MLP: 2048→1024→256, ReLU.
Both outputs are normalized. Learnable temperature starts at 0.07; AdamW uses lr 0.001 and weight decay 0.01.
Each epoch samples one spectrum for each unique training structure. Early stopping uses fixed structure-held-out batches.
Epoch checkpoints persist to Drive; rerunning this cell resumes compatible work.'''),
        code('''E301_PATH = train(CACHE_DIR, RUN_DIR / "E301", "E301",
                  TrainConfig(epochs=EPOCHS, batch_size=BATCH_SIZE, seed=SEED, hard_negatives=0))
torch.cuda.empty_cache()
print("Best E301 checkpoint:", E301_PATH)
'''),
        md('''## 7. E302 · same-formula hard negatives

Train from the same initial seed/configuration, adding up to three distinct training isomers per anchor.
The negative pool is restricted to training identities; it excludes early-stopping and external-validation identities.
All positives in a batch are removed from extra columns, which are deduplicated. Hard negatives enter the forward loss;
the reverse loss uses paired molecules with known positive spectra.'''),
        code('''E302_PATH = train(CACHE_DIR, RUN_DIR / "E302", "E302",
                  TrainConfig(epochs=EPOCHS, batch_size=BATCH_SIZE, seed=SEED, hard_negatives=3))
torch.cuda.empty_cache()
print("Best E302 checkpoint:", E302_PATH)
'''),
        md('''## 8. Reference library and shared validation

The member-local streaming builder uses the shared cleaning/aggregation policy and writes the shared file format.
The source snapshot includes a parity test against the original builder. Peak data is spooled to disk to reduce RAM.
The reference includes all allowed libraries; the shared validator excludes `enveda-np-examples` at evaluation time.'''),
        code('''from members.prakharsinghpersonal.build_reference_streaming import build
from members.prakharsinghpersonal.train_contrastive import write_json
import gc

reference_tag = REF_DIR / "source.json"
expected_reference = {"train_sha256": feature_manifest["request"]["sha256"], "builder_version": 1}
ready = (reference_tag.is_file() and json.loads(reference_tag.read_text()) == expected_reference
         and all((REF_DIR / n).is_file() for n in ("ref_meta.parquet", "ref_peaks.npz", "structures.parquet")))
if not ready:
    build(str(TRAIN_PATH), str(REF_DIR))
    write_json(reference_tag, expected_reference)
gc.collect()
'''),
        md('''## 9. E303 · blend selection and measured hand-off

Standalone E301/E302 and the rerun baseline use every shared validation molecule, as the team requests.
For E303, only the tuning half chooses model and alpha. The frozen choice is checked on the confirmation half.
The full blended score includes tuning examples and is labeled exploratory.
No additional model or alpha changes should be chosen from the confirmation result.'''),
        code('''from members.prakharsinghpersonal.evaluate_contrastive import evaluate_run, package_run

results, selection = evaluate_run(RUN_DIR, ref_dir=str(REF_DIR), seed=SEED)
from IPython.display import Markdown, display, Image
display(Markdown((RUN_DIR / "results/README.md").read_text()))
display(Image(filename=str(RUN_DIR / "results/figure.png")))
'''),
        md('''## 10. Export weights, offline submission notebook, and report evidence

`casmi-prakhar-kaggle-dataset.zip`: both best checkpoints, frozen blend, inference source, and offline
RDKit wheels plus dependencies for Linux x86_64 Python 3.11/3.12/3.13. Downloading these happens here on Colab,
where internet is allowed. Kaggle installs only from the attached files if needed.
Upload its extracted contents as a **private Kaggle dataset** named `casmi-prakhar-weights`.

`casmi-prakhar-handoff.zip`: hand-off README, figure, per-molecule metrics, configuration/provenance,
training histories, proposed experiment-log rows, and member source. Copy the measured log rows into
`experiments/experiment_log.md` once, and the README/figure into your member folder.

Import `02_kaggle_submission.ipynb` on Kaggle; attach the competition and your private weights dataset;
run with **internet off**. Submit E301 and E302 in your team's available slots, then record the actual scores
and screenshots. A GPU training run does not count as a Kaggle submission. Do not commit weights or raw data.'''),
        code('''from members.prakharsinghpersonal.evaluate_contrastive import prepare_offline_wheels
wheel_dir = prepare_offline_wheels(EXPORT_DIR / "offline_wheels")
exports = package_run(REPO, RUN_DIR, EXPORT_DIR, wheel_dir=wheel_dir)
shutil.copy2(REPO / "members/prakharsinghpersonal/02_kaggle_submission.ipynb", EXPORT_DIR / "02_kaggle_submission.ipynb")
# Save one notebook per model so Cyril can run the intended variant without editing code.
template = json.loads((REPO / "members/prakharsinghpersonal/02_kaggle_submission.ipynb").read_text())
for experiment in ("E301", "E302", "E303"):
    variant = json.loads(json.dumps(template))
    for cell in variant["cells"]:
        if cell["cell_type"] == "code":
            cell["source"] = cell["source"].replace('MODEL_CHOICE = "E301"', f'MODEL_CHOICE = "{experiment}"')
    write_json(EXPORT_DIR / f"{experiment}_submission.ipynb", variant)
write_json(EXPORT_DIR / "source_provenance.json", {"shared_revision": ''' + repr(revision) + ''',
    "notebook_payload_sha256": EXPECTED_PAYLOAD_SHA256, "environment": environment()})
for exported in [*exports, EXPORT_DIR / "02_kaggle_submission.ipynb"]:
    print(exported, f"({exported.stat().st_size / 1e6:.1f} MB)")
print("All files remain in:", EXPORT_DIR)
print("Also prepared: E301_submission.ipynb, E302_submission.ipynb, E303_submission.ipynb")
'''),
        code('''# Download the small hand-off first. Large weights ZIP remains on Drive if browser download fails.
from google.colab import files
files.download(str(EXPORT_DIR / "casmi-prakhar-handoff.zip"))
files.download(str(EXPORT_DIR / "02_kaggle_submission.ipynb"))
# Uncomment to download the weights dataset ZIP directly:
# files.download(str(EXPORT_DIR / "casmi-prakhar-kaggle-dataset.zip"))
'''),
    ], gpu=True)
    write(MEMBER / '01_colab_contrastive.ipynb', colab)
    kaggle = kaggle_training_notebook(colab)
    write(MEMBER / '03_kaggle_training.ipynb', kaggle)
    print('Wrote Colab training, Kaggle training, and offline Kaggle inference notebooks.')


def kaggle_training_notebook(colab):
    """Reuse tested training cells; replace all Colab I/O with mounted Kaggle data/output."""
    nb = json.loads(json.dumps(colab))
    cells = nb['cells']
    cells[0] = md('''# Prakhar · Kaggle GPU training (E301/E302 + E303 evaluation)

**This is the training notebook.** Keep it private. Import it on Kaggle, attach the CASMI competition,
enable **Internet ON** for dependency preparation, and choose an available **GPU accelerator**.
No Kaggle API token, Colab package, Google Drive mount, or repository login is needed.
Use **Save Version → Save & Run All** to run and save the outputs. This does not submit predictions.

- Defaults train both assigned models on all eligible data, at most three spectra per structure, up to 20 epochs each.
- For the first short check, change `STAGE="smoke"`: 20,000 spectra, two epochs; those are preliminary results.
- The two encoders train sequentially on CUDA device 0. A two-GPU runtime does not automatically split this model.
- Epoch checkpoints and final evidence live under `/kaggle/working`. Feature/reference caches live under
  `/kaggle/temp` and are disposable. Saved notebook outputs must be retained to resume in a future session.
- To resume, attach your prior notebook outputs and set `RESUME_INPUT_DIR` to their `run/` directory.
  The trainer rejects changed settings, source, or data identities rather than mixing incompatible runs.
- Final exports contain both weights, offline dependencies, source and separate inference notebooks.
  The inference notebooks must run with **Internet OFF** before competition submission.

Your screenshot showed 30 GPU hours available. This run consumes GPU quota; stop unused sessions.
Neither this training run nor a local validation result uses a team leaderboard submission slot.
''')
    cells[1]['source'] = cells[1]['source'].replace(', "kaggle>=1.8"', '').replace("Keep Colab's", "Keep Kaggle's")
    cells[12]['source'] = cells[12]['source'].replace(
        'Epoch checkpoints persist to Drive;', 'Epoch checkpoints are saved under /kaggle/working;')
    cells[2] = md('''## 1. Restore the bundled source

The notebook carries its shared-source snapshot and member implementation; no unpublished branch is required.
Source is restored under `/kaggle/working/casmi_prakhar_src`.''')
    cells[3]['source'] = cells[3]['source'].replace('/content/casmi_prakhar', '/kaggle/working/casmi_prakhar_src')
    cells[4] = md('''## 2. GPU, run settings and saved checkpoints

Use `STAGE="final"` for reportable training, or `"smoke"` for a quick preliminary check.
Change `RUN_NAME` for different settings. Re-running in the same live session resumes its existing checkpoints.
After a runtime reset, attach the previous saved outputs and explicitly set `RESUME_INPUT_DIR`.
Competition data is selected in the next cell from mounted inputs.''')
    cells[5] = code('''import torch
import shutil

STAGE = "final"           # "smoke" = 20,000 spectra and two epochs; preliminary only
SEED = 42
BATCH_SIZE = 512
DATA_DIR = ""             # Optional explicit folder containing train.parquet and test.parquet
RESUME_INPUT_DIR = ""     # Optional attached prior run/ folder containing E301/ and E302/
if STAGE not in {"final", "smoke"}:
    raise ValueError("STAGE must be final or smoke")
SAMPLE = None if STAGE == "final" else 20_000
EPOCHS = 20 if STAGE == "final" else 2
RUN_NAME = f"contrastive_{STAGE}_seed{SEED}_v1"
if not torch.cuda.is_available():
    raise RuntimeError("Choose a GPU in Kaggle notebook Settings > Accelerator before training")
BASE = Path("/kaggle/working/casmi_prakhar_outputs") / RUN_NAME
RUN_DIR = BASE / "run"
EXPORT_DIR = Path("/kaggle/working/exports")
CACHE_DIR = Path("/kaggle/temp") / f"casmi_features_{RUN_NAME}"
REF_DIR = Path("/kaggle/temp") / f"casmi_reference_{RUN_NAME}"
BASE.mkdir(parents=True, exist_ok=True)
for directory in (EXPORT_DIR, CACHE_DIR, REF_DIR):
    directory.mkdir(parents=True, exist_ok=True)
if RESUME_INPUT_DIR:
    previous = Path(RESUME_INPUT_DIR)
    if not previous.is_dir():
        raise FileNotFoundError("Attach the saved prior output and set its actual run/ directory")
    for experiment in ("E301", "E302"):
        source = previous / experiment
        destination = RUN_DIR / experiment
        if (source / "last.pt").is_file() and not (destination / "last.pt").exists():
            shutil.copytree(source, destination, dirs_exist_ok=True)
properties = torch.cuda.get_device_properties(0)
print("GPU:", properties.name, "VRAM GiB:", round(properties.total_memory / 2**30, 1))
print("Run:", RUN_NAME, "Sample:", SAMPLE, "Epochs per model:", EPOCHS)
print("Saved checkpoints/results:", RUN_DIR)
print("Exports:", EXPORT_DIR)
''')
    cells[8] = md('''## 4. Attached competition data

Add **Enveda CASMI26 molecule-id-mass-spectra** using the notebook's Add Input controls.
This cell reads the mounted parquet files directly; it does not download data or request credentials.
If several attached datasets contain a train/test pair, set `DATA_DIR` explicitly above.''')
    cells[9] = code('''import shutil

input_root = Path("/kaggle/input")
if DATA_DIR:
    RAW = Path(DATA_DIR)
else:
    pairs = [p.parent for p in input_root.rglob("train.parquet") if (p.parent / "test.parquet").is_file()]
    if len(pairs) != 1:
        raise RuntimeError(f"Attach exactly one competition train/test pair, or set DATA_DIR; found {len(pairs)}")
    RAW = pairs[0]
TRAIN_PATH = RAW / "train.parquet"
assert TRAIN_PATH.is_file() and (RAW / "test.parquet").is_file()
# Shared validation uses a relative data path; link the mounted files into that location.
for name in ("train.parquet", "test.parquet"):
    expected = REPO / "data/raw" / name
    expected.parent.mkdir(parents=True, exist_ok=True)
    actual = (RAW / name).resolve()
    if expected.resolve() != actual:
        if expected.exists() or expected.is_symlink():
            raise FileExistsError(f"{expected} already refers to another dataset")
        expected.symlink_to(actual)
print("Mounted competition data:", RAW)
print("Train size (GB):", round(TRAIN_PATH.stat().st_size / 1e9, 2))
''')
    cells[20] = md('''## 10. Export saved evidence and offline submission inputs

Internet is used here only to prepare Linux offline dependency wheels. Final competition inference uses
the attached wheel files with `--no-index`, internet **OFF**, and the mounted hidden-test parquet.

The following files appear in saved notebook outputs under `exports/`:

- `casmi-prakhar-kaggle-dataset.zip`: private weights/source/wheels dataset, ready to extract and upload.
- `casmi-prakhar-handoff.zip`: measured report, figure, per-molecule ranks, histories, code and experiment rows.
- `E301_submission.ipynb`, `E302_submission.ipynb`, `E303_submission.ipynb`: distinct offline inference notebooks.

Only a separate submission from a completed inference notebook version consumes a team submission slot.
Coordinate that step with Cyril. Public scores are pending until actual submissions finish.''')
    cells[22] = code('''from IPython.display import Markdown, display

output_summary = """# Training outputs ready

Open the notebook's **Output** tab and download the files under **exports/**.
Retain **casmi_prakhar_outputs/** as saved outputs if you want to resume training later.
Temporary feature/reference arrays are not required in the exported private weights dataset.
Import the intended per-model submission notebook, attach the exported private dataset and competition,
and run its saved version with Internet OFF before making a leaderboard submission.
"""
Path("/kaggle/working/README_RESULTS.md").write_text(output_summary)
display(Markdown(output_summary))
for path in sorted(EXPORT_DIR.iterdir()):
    if path.is_file():
        print(path.name, f"{path.stat().st_size / 1e6:.1f} MB")
''')
    for i, cell in enumerate(cells):
        cell['id'] = f'cell-{i:02d}-{hashlib.sha256(cell["source"].encode()).hexdigest()[:8]}'
    nb['metadata'].pop('colab', None)
    nb['metadata']['kaggle'] = {'accelerator': 'gpu', 'isInternetEnabled': True,
                               'language': 'python', 'sourceType': 'notebook'}
    return nb


if __name__ == '__main__':
    main()
