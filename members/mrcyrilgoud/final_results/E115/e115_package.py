import argparse
import ast
import base64
import copy
import hashlib
import json
import re
from pathlib import Path

from members.mrcyrilgoud.personal_work import e115_stage as S

HERE_DIR = Path(__file__).resolve().parent
REPO_DIR = HERE_DIR.parents[2]
OUT_DIR = REPO_DIR / "kaggle_upload"
SOURCE_DIR = OUT_DIR / "e115-source"
STAGE_PATH = HERE_DIR / "e115_stage.py"
SOURCE_NOTEBOOK = "casmi26-lb-0-512-parent-spectrum-evidence.ipynb"
SOURCE_SHA256 = "3d2bac049f8087705f44f307518954173e4e9498fdd81a59b73518878f6eed2b"  # version 1, pulled 2026-11-30
OWNER = "mrcyrilgoud"
MODEL_DATASET = {
    "e112core": f"{OWNER}/casmi-cyril-e112-model",
    "e106": f"{OWNER}/casmi-cyril-ar-model",
}
TEAM_SRC = f"{OWNER}/casmiteamsrc"
ANCHOR_LINE = "    tbl = test.copy()\n"
ANCHOR_EDIT = "    tbl = e115_alias(test.copy())\n"
SETTINGS_HEADING = "## E115 Settings"
STAGE_HEADING = "## E115 Scorer Stage"

SETTINGS = '''import json
import os
from pathlib import Path

E115_ADDUCT_ALIAS = __ADDUCT__  # molecules with neither [M+H]+ nor [M-H]- reach the anchor stage through other adducts
E115_ENABLED = True  # run our scorer on the finished lists
E115_START_MAX_S = 28800  # 8.0 h; the scoring rerun skips the stage past this session age
E115_END_S = 30960  # 8.6 h; the stage's process is stopped at this session age
E115_BUDGET_S = 3600  # most seconds the stage may use
E115_SMOKE_N = 12  # molecules scored in a commit run, the same 12 the pipeline ranks
E115_INPUT_DIR = Path(os.environ.get("CASMI_INPUT", "/kaggle/input"))
E115_WORK_DIR = Path(os.environ.get("CASMI_WORKING", "/kaggle/working"))
E115_CFG = __CFG__

__ALIAS_SOURCE__


def e115_alias(tbl):
    if not E115_ADDUCT_ALIAS:
        return tbl
    try:
        out = alias_adducts(tbl, on=True)
        changed = out["adduct"].astype(str).to_numpy() != tbl["adduct"].astype(str).to_numpy()
        info = {
            "rows": int(changed.sum()),
            "molecules": int(tbl.loc[changed, "molecule_id"].nunique()),
            "by_adduct": tbl.loc[changed, "adduct"].astype(str).value_counts().to_dict(),
        }
        (E115_WORK_DIR / "e115_adduct_audit.json").write_text(json.dumps(info))
        print("adduct switch relabelled:", info, flush=True)
        return out
    except Exception as exc:
        print("adduct switch failed, table unchanged:", repr(exc), flush=True)
        return tbl


print("adduct switch:", E115_ADDUCT_ALIAS)
print("scorer:", E115_CFG["scorer"])
'''

FINAL = '''import base64
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

E115_STAGE_B64 = "__STAGE_B64__"


def e115_find(pattern, reject=None):
    hits = sorted(glob.glob(str(E115_INPUT_DIR / "**" / pattern), recursive=True), key=len)
    hits = [h for h in hits if not (reject and reject(h))]
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


def e115_overlay(is_rerun):
    t0 = time.time()
    stage_dir = E115_WORK_DIR / "e115"
    stage_dir.mkdir(parents=True, exist_ok=True)
    stage_path = stage_dir / "e115_stage.py"
    stage_path.write_bytes(base64.b64decode(E115_STAGE_B64))
    age = time.time() - float(globals().get("NB_T0", t0))
    print(f"session hours: {age / 3600:.2f}")
    if is_rerun and age > E115_START_MAX_S:
        print("e115 stage: skipped, pipeline submission kept")
        return
    budget = min(float(E115_BUDGET_S), float(E115_END_S) - age)
    assert budget > 600, f"only {budget:.0f} s left"
    if E115_CFG["scorer"] == "e106":
        selection_path = e115_find(
            "ar_selection.json",
            lambda h: os.path.exists(os.path.join(os.path.dirname(h), "e112_scorer.py")),
        )
        model_dir = os.path.dirname(selection_path)
    else:
        model_dir = os.path.dirname(e115_find("e112_scorer.py"))
    if "COMP" in globals():
        comp_dir = str(globals()["COMP"])
    else:
        comp_dir = os.path.dirname(e115_find("sample_submission.csv"))
    sub_path = E115_WORK_DIR / "submission.csv"
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ["molecule_id", "smiles"], list(sub.columns)
    conf = {
        "model": model_dir,
        "source": e115_find("casmi_src"),
        "train": os.path.join(comp_dir, "train.parquet"),
        "test": os.path.join(comp_dir, "test.parquet"),
        "sub": str(sub_path),
        "out": str(stage_dir / "submission_e115.csv"),
        "audit": str(E115_WORK_DIR / "e115_audit.json"),
        "work": str(stage_dir / "work"),
        "deadline_s": budget - 180,
        "only": None if is_rerun else sorted(sub.molecule_id)[:E115_SMOKE_N],
        "evidence": str(E115_WORK_DIR / "frozen_candidate_evidence.parquet"),
        "pre_extlib": str(E115_WORK_DIR / "submission_pre_apex_extlib.csv"),
        "cfg": E115_CFG,
    }
    for key in ("train", "test"):
        assert os.path.isfile(conf[key]), conf[key]
    for stale in (conf["out"], conf["audit"]):
        if os.path.exists(stale):
            os.remove(stale)
    conf_path = stage_dir / "config.json"
    conf_path.write_text(json.dumps(conf))
    print(f"stage budget seconds: {budget:.0f}")
    print("model:", model_dir)
    # The notebook's kernel may still hold the GPU
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    try:
        done = subprocess.run(
            [sys.executable, str(stage_path), str(conf_path)],
            cwd=stage_dir,
            env=env,
            timeout=budget,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        log, code = done.stdout, done.returncode
    except subprocess.TimeoutExpired as exc:
        log = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        code = "timeout"
    for line in (log or "").splitlines()[-40:]:
        print(line, flush=True)
    assert code == 0, f"e115_stage exit {code}"
    new = pd.read_csv(conf["out"], dtype=str, keep_default_na=False)
    assert list(new.columns) == ["molecule_id", "smiles"] and len(new) == len(sub)
    assert (new.molecule_id == sub.molecule_id).all()
    assert new.smiles.map(lambda s: 1 <= len(s.split(";")) <= 25 and all(s.split(";"))).all()
    audit = json.loads(Path(conf["audit"]).read_text())
    assert audit.get("status") == "done", audit.get("status")
    sub.to_csv(E115_WORK_DIR / "submission_before_e115.csv", index=False)
    os.replace(conf["out"], sub_path)
    shutil.rmtree(conf["work"], ignore_errors=True)
    print("counts:", audit["counts"])
    print("reference seconds:", audit.get("reference_s"))
    print("scoring seconds:", audit.get("scoring_s"))
    print("seconds per molecule:", audit.get("s_per_molecule"))
    print("versions:", audit.get("versions"))
    print(f"stage seconds: {time.time() - t0:.0f}")
    print("saved submission:", sub_path.resolve())


e115_rerun = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(globals().get("IS_RERUN", False))
if E115_ENABLED:
    try:
        e115_overlay(e115_rerun)
    except Exception:
        traceback.print_exc()
        if not e115_rerun:
            raise
        print("e115 stage: failed in the scoring rerun, pipeline submission kept", flush=True)
'''


def cell(kind, text):
    c = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        c |= {"execution_count": None, "outputs": []}
    return c


def text_of(c):
    return "".join(c["source"])


def load_source(source_dir):
    path = Path(source_dir) / SOURCE_NOTEBOOK
    raw = path.read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != SOURCE_SHA256:
        raise ValueError(f"Expected {path} at {SOURCE_SHA256[:12]}; got {got[:12]}")
    meta = json.loads((Path(source_dir) / "kernel-metadata.json").read_text())
    return json.loads(raw), meta


def first_heading(text):
    fenced = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            fenced = not fenced
        elif not fenced and re.match(r"#{1,6} \S", line):
            return line.rstrip()
    return None


def headings_only(nb):
    nb = copy.deepcopy(nb)
    kept = []
    for c in nb["cells"]:
        if c["cell_type"] != "markdown":
            kept.append(c)
            continue
        heading = first_heading(text_of(c))
        if heading:
            kept.append(cell("markdown", heading))
    nb["cells"] = kept
    return nb


def literal(d):
    lines = [f'    "{k}": {json.dumps(v) if isinstance(v, str) else repr(v)},' for k, v in d.items()]
    return "{\n" + "\n".join(lines) + "\n}"


def stage_segment(name):
    source = STAGE_PATH.read_text()
    for node in ast.parse(source).body:
        targets = [t.id for t in getattr(node, "targets", []) if isinstance(t, ast.Name)]
        if getattr(node, "name", None) == name or name in targets:
            return ast.get_source_segment(source, node)
    raise ValueError(f"Expected {name} in {STAGE_PATH.name}")


def settings_cell(adduct, cfg):
    alias_source = stage_segment("ADDUCT_ALIAS") + "\n\n\n" + stage_segment("alias_adducts")
    return (
        SETTINGS.replace("__ADDUCT__", repr(bool(adduct)))
        .replace("__CFG__", literal(cfg))
        .replace("__ALIAS_SOURCE__", alias_source)
    )


def final_cell():
    stage_b64 = base64.b64encode(STAGE_PATH.read_bytes()).decode()
    return FINAL.replace("__STAGE_B64__", stage_b64)


def is_code(c, marker):
    return c["cell_type"] == "code" and marker in text_of(c)


def build_notebook(nb, adduct, cfg):
    nb = copy.deepcopy(nb)
    cells = nb["cells"]
    config = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and text_of(c).startswith("# ── Configuration")]
    anchor = [i for i, c in enumerate(cells) if is_code(c, "def _dl1_build_spectra")]
    assert len(config) == 1 and len(anchor) == 1 and config[0] < anchor[0], (config, anchor)
    src = text_of(cells[anchor[0]])
    assert src.count(ANCHOR_LINE) == 1, "the training-anchor cell changed"
    assert src.index("def _dl1_build_spectra") < src.index(ANCHOR_LINE) < src.index("def _dl1_mcos")
    edited = cell("code", src.replace(ANCHOR_LINE, ANCHOR_EDIT))
    cells[anchor[0]] = edited
    added = [cell("markdown", SETTINGS_HEADING), cell("code", settings_cell(adduct, cfg))]
    cells[config[0] + 1 : config[0] + 1] = added
    tail = [cell("markdown", STAGE_HEADING), cell("code", final_cell())]
    cells.extend(tail)
    for c in (added[1], tail[1], edited):
        ast.parse(text_of(c))
    return nb


def metadata(meta, name, extra_datasets):
    kept = (
        "language",
        "kernel_type",
        "enable_gpu",
        "enable_tpu",
        "enable_internet",
        "keywords",
        "kernel_sources",
        "competition_sources",
        "model_sources",
        "docker_image",
        "machine_shape",
    )
    return {
        "id": f"{OWNER}/{name}",
        "title": name,
        "code_file": "notebook.ipynb",
        "is_private": True,
        "dataset_sources": list(meta["dataset_sources"]) + list(extra_datasets),
        **{k: meta[k] for k in kept if k in meta},
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(SOURCE_DIR))
    ap.add_argument("--scorer", default="e112core", choices=sorted(MODEL_DATASET))
    ap.add_argument("--adduct", action="store_true")
    ap.add_argument("--challenge", action="store_true")
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--name")
    a = ap.parse_args(argv)
    nb, meta = load_source(a.source)
    nb = headings_only(nb)
    if a.control:
        name, extra = a.name or "casmi-cyril-e115-control", []
    else:
        cfg = {**S.DEFAULTS, "scorer": a.scorer, "challenge": bool(a.challenge)}
        name = a.name or (
            "casmi-cyril-e115"
            + ("" if a.adduct else "-stage")
            + ("-challenge" if a.challenge else "")
            + ("-e106" if a.scorer == "e106" else "")
        )
        nb, extra = build_notebook(nb, a.adduct, cfg), [TEAM_SRC, MODEL_DATASET[a.scorer]]
    out_dir = OUT_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    notebook_path = out_dir / "notebook.ipynb"
    notebook_path.write_text(json.dumps(nb, indent=1))
    (out_dir / "kernel-metadata.json").write_text(json.dumps(metadata(meta, name, extra), indent=1))
    n_markdown = sum(c["cell_type"] == "markdown" for c in nb["cells"])
    print("saved notebook:", notebook_path.resolve())
    print("cells:", len(nb["cells"]), "markdown:", n_markdown)
    print("datasets:", len(meta["dataset_sources"]) + len(extra))
    return out_dir


if __name__ == "__main__":
    main()
