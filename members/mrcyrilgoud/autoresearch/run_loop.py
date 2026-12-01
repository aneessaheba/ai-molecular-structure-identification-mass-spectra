import argparse
import ast
import csv
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd

from autoresearch import config as C
from autoresearch.agent import (
    changed_files,
    check_edit,
    exclude_from_git,
    git,
    kill_active,
    make_backends,
    pick,
    reset,
    run_with_timeout,
    write_cursor_permissions,
)
from autoresearch.compute import INFRA_RC, Local, make_compute
from autoresearch.evaluate import inputs_stamp, load_dev, manifest_hash, p_better, subset

COLS = [
    "id", "time", "track", "backend", "commit", "parent", "dev1", "dev2", "dev3", "dev4", "dev_mix", "metric",
    "delta", "p_better", "status", "agent_s", "train_s", "description",
]
SCORE_COLS = ("dev1", "dev2", "dev3", "dev4", "dev_mix", "metric")
BEST_STATUSES = {"baseline", "keep", "rebase", "merge"}
NOTES_TEMPLATE = "# Track {track} notes\n\nWhat we know so far (condense older entries here):\n\n## Log\n"
EXPLORE_RE = re.compile(r"^\s*EXPLORE:\s*(.+?)\s*$", re.M)
ABANDON_RE = re.compile(r"^\s*ABANDON:\s*(.+?)\s*$", re.M)
SEED_RE = re.compile(r"\bseed (\d+) of\b")
GROUPS = {
    "candidates in the list": ("n_cands", [1, 3, 10, 25, 100]),
    "candidates sharing the true formula": ("n_isomers", [1, 3, 10, 30]),
    "query spectra": ("n_spectra", [1, 3]),
}
COMPUTE = Local()


class ComputeDown(SystemExit):
    pass


class Results:
    def __init__(self, track):
        self.track = track
        self.path = C.RESULTS_DIR / f"results_{track}.tsv"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("\t".join(COLS) + "\n")

    def rows(self):
        with self.path.open() as f:
            return list(csv.DictReader(f, delimiter="\t"))

    def append(self, **fields):
        old = self.rows()
        # A ledger from before a column was added is rewritten with the current header first
        if self.path.read_text().split("\n", 1)[0].split("\t") != COLS:
            shutil.copy(self.path, self.path.with_suffix(".tsv.bak"))
            with self.path.open("w") as f:
                w = csv.DictWriter(f, COLS, delimiter="\t", restval="")
                w.writeheader()
                w.writerows(old)
        row = {k: fields.get(k, "") for k in COLS} | {"track": self.track, "time": time.strftime("%Y-%m-%d %H:%M")}
        for k, v in row.items():
            if isinstance(v, float):
                row[k] = f"{v:.0f}" if k.endswith("_s") else f"{v:.4f}"
        row["description"] = str(row["description"]).replace("\t", " ").replace("\n", " ")
        with self.path.open("a") as f:
            csv.DictWriter(f, COLS, delimiter="\t").writerow(row)
        print(f"[{row['id']}] {row['status']:<12} {row['metric']:>7} {row['delta']:>8}  {row['description']}", flush=True)

    def best(self):
        rows = [r for r in self.rows() if r["status"] in BEST_STATUSES]
        return rows[-1] if rows else None

    def next_id(self, ahead=0):
        return f"{self.track}-{len(self.rows()) + ahead:04d}"


def gpu_lock():
    # Held until the file is closed, so only one harness process trains at a time
    C.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    f = open(C.RUNS_DIR / "gpu.lock", "w")
    fcntl.flock(f, fcntl.LOCK_EX)
    return f


def agent_env(seed=0):
    # Code the agent can influence gets the training cache only, no DEV or results paths
    env = {k: v for k, v in os.environ.items() if not k.startswith("AR_")}
    return env | {"AR_TRAIN_CACHE": str(C.TRAIN_CACHE), "AR_SEED": str(seed), "PYTHONUNBUFFERED": "1"}


def head(wt):
    return git(wt, "rev-parse", "HEAD").strip()[:10]


def scores(m):
    return {k: m.get(k, "") for k in SCORE_COLS}


def run_metrics(run_id):
    return json.loads((C.RUNS_DIR / run_id / "eval" / "metrics.json").read_text())


def per_molecule(run_id):
    return pd.read_csv(C.RUNS_DIR / run_id / "eval" / "per_molecule.csv")


def read_json(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def mean_rr(frames):
    return pd.concat(frames).groupby(["set", "id"], as_index=False).agg(rr=("rr", "mean"), in_db=("in_db", "first"))


def seed_of(row):
    # Second seeds are described as "seed N of ...", every other run is seed 0
    m = SEED_RE.search(row.get("description", ""))
    return int(m.group(1)) if m else 0


def best_reference(res, best):
    stamp = run_metrics(best["id"]).get("inputs")
    seeds = [best] + [
        r for r in res.rows()
        if r["status"] == "calib" and r["parent"] == best["commit"] and run_metrics(r["id"]).get("inputs") == stamp
    ]
    per = mean_rr(per_molecule(r["id"]) for r in seeds)
    return statistics.mean(float(r["metric"]) for r in seeds), per, seeds


def fp_best_run():
    best = Results("fp").best()
    return best["id"] if best else None


def noise_file(track):
    name = f"noise_{track}_{COMPUTE.name}.json" if C.TRACKS[track]["trains"] else f"noise_{track}.json"
    return C.RUNS_DIR / name


def noise_floor(track, n=1, n_ref=1):
    d = read_json(noise_file(track)) or {}
    # A file from before the metric was recorded counts as another metric
    if d and d.get("metric") != C.metric_id(track):
        raise SystemExit(
            f"{noise_file(track).name} was measured on {d.get('metric', 'an older metric')}, not on "
            f"{C.metric_id(track)}: move it aside and run --calibrate"
        )
    return max(C.KEEP_MIN_DELTA, 2 * d.get("std", 0.0) * (1 / n + 1 / n_ref) ** 0.5)


def train_key(path):
    try:
        tree = ast.parse(Path(path).read_text())
    except (OSError, SyntaxError, ValueError):
        return None
    defs, always = {}, []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defs.setdefault(node.name, []).append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for name in {n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)}:
                defs.setdefault(name, []).append(node)
        elif not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
            always.append(node)
    train = [n for n in defs.get("train", []) if isinstance(n, ast.FunctionDef)]
    init_arg = train and "init" in {a.arg for a in train[-1].args.args + train[-1].args.kwonlyargs}
    if not train or "fit_scorer" not in defs or not init_arg:
        return None
    # Everything train() reaches without going through fit_scorer, so a scorer-only edit keeps the key
    seen, stack = set(), ["train"]
    while stack:
        name = stack.pop()
        if name in seen or name == "fit_scorer":
            continue
        seen.add(name)
        stack += [n.id for node in defs[name] for n in ast.walk(node) if isinstance(n, ast.Name) and n.id in defs]
    parts = [ast.dump(n) for n in always] + [ast.dump(n) for name in sorted(seen) for n in defs[name]]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


def append_note(wt, track, line):
    notes = Path(wt) / C.notes_path(track)
    lines = notes.read_text().splitlines() + [line]
    if len(lines) > 300:
        lines = lines[:15] + ["", "... (older notes trimmed by the harness) ..."] + lines[-200:]
    notes.write_text("\n".join(lines) + "\n")


def train_summary(run_id):
    try:
        h = json.loads((C.RUNS_DIR / run_id / "artifact" / "history.json").read_text())[-1]
        if h.get("init"):
            return "network reused (scorer-only change)"
        return f"steps={h['step']} epochs={h['epoch']} val_loss={h['val_loss']:.4f}"
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return ""


def over_budget(run_dir, budget):
    try:
        s = float(json.loads((Path(run_dir) / "artifact" / "history.json").read_text())[-1]["seconds"])
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return "history.json does not report the training time"
    return f"trained {s:.0f}s on a {budget:.0f}s budget" if s > budget + C.BUDGET_SLACK_S else ""


_DEV_FACTS = None


def dev_facts():
    # Only aggregates of these reach the agent
    global _DEV_FACTS
    if _DEV_FACTS is None:
        rows = []
        for s, mols in load_dev().items():
            for mol in mols:
                c = mol["cands"]
                is_true = (c.inchikey14 == mol["true_key"]).values
                true = c.formula[is_true]
                cos = np.where(c.masked.values.astype(bool), 0.0, c.cosine.values) if "masked" in c else c.cosine.values
                rows.append(dict(
                    set=s,
                    id=mol["id"],
                    n_cands=len(c),
                    n_spectra=len(mol["spectra"]),
                    cosine_first=bool(is_true.any() and cos[is_true].max() > 0 and cos[is_true].max() >= cos.max()),
                    n_isomers=int((c.formula == true.iloc[0]).sum()) if len(true) else 0,
                    library="enveda-180" if mol["lib"] == "enveda-180" else "public libraries",
                    mode=mol["spectra"][0]["ionization_mode"],
                ))
        _DEV_FACTS = pd.DataFrame(rows)
    return _DEV_FACTS


def _labels(edges):
    lo = [1] + [e + 1 for e in edges]
    return [str(a) if a == b else f"{a} to {b}" for a, b in zip(lo, edges)] + [f">{edges[-1]}"]


def breakdown(track, run_id):
    metric = C.TRACKS[track]["metric"]
    per = per_molecule(run_id).merge(dev_facts(), on=["set", "id"])
    out = []
    for part in (list(C.DEV_MIX_WEIGHTS) if metric == "dev_mix" else [metric]):
        p = subset(per, part)
        if p.empty:
            continue
        r = p["rank"]
        title = part.removesuffix("_in_db")
        if part.endswith("_in_db"):
            title += " (molecules whose true structure the candidate database holds)"
        out.append(
            f"{title}, {len(p)} molecules, MRR {p.rr.mean():.3f}. True structure at rank 1: {(r == 1).mean():.0%}, "
            f"2 to 3: {r.between(2, 3).mean():.0%}, 4 to 10: {r.between(4, 10).mean():.0%}, "
            f"11 to 25: {r.between(11, 25).mean():.0%}, not in the top 25: {r.isna().mean():.0%}"
        )
        keys = {
            name: pd.cut(p[col], [0] + edges + [10 ** 9], labels=_labels(edges))
            for name, (col, edges) in GROUPS.items()
        }
        keys |= {"library": p.library, "ionisation mode": p["mode"]}
        if p.cosine_first.nunique() > 1:
            keys["whether plain cosine already ranks the true structure first"] = p.cosine_first.map(
                {True: "yes", False: "no"}
            )
        if "in_db" in p and p.in_db.dropna().nunique() > 1:
            keys["whether the candidate database holds the true structure"] = p.in_db.map({True: "yes", False: "no"})
        for name, key in keys.items():
            g = p.groupby(key, observed=True).rr.agg(["mean", "size"])
            groups = ", ".join(f"{k}: {v['mean']:.2f} (n={int(v['size'])})" for k, v in g.iterrows())
            out.append(f"  MRR by {name}: {groups}")
    return "\n".join(out)


def smoke(track, wt, run_dir):
    rc, out, _ = run_with_timeout(
        [C.PYTHON, "-m", C.module(track), "--smoke"],
        wt,
        C.SMOKE_TIMEOUT_S,
        run_dir / "smoke.log",
        env=agent_env(),
    )
    return rc == 0 and "SMOKE OK" in out


def run_training(track, wt, run_dir, seed, budget, init=None):
    # A reused network runs locally whatever --compute is, because the cache and the artifact are both here
    if init:
        return Local().train(track, wt, run_dir, seed, agent_env(seed), budget, init=init)
    for wait in (*C.INFRA_WAITS_S, None):
        rc, err = COMPUTE.train(track, wt, run_dir, seed, agent_env(seed), budget)
        if rc != INFRA_RC:
            return rc, err
        if wait is not None:
            print(f"[compute] {err}, training the same edit again in {wait / 60:.0f} min", flush=True)
            time.sleep(wait)
            # Recreates a lost session and its cache
            try:
                COMPUTE.setup()
            except SystemExit as e:
                print(f"[compute] setup failed: {e}", flush=True)
    raise ComputeDown(f"compute unavailable after {len(C.INFRA_WAITS_S)} retries: {err}")


def train_and_eval(track, wt, run_dir, fp_run, seed=0, budget=None, init=None):
    t = C.TRACKS[track]
    budget = budget or C.TRAIN_BUDGET_S
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(wt) / C.exp_path(track), run_dir / t["file"])
    train_s = 0.0
    with gpu_lock() if t["trains"] else nullcontext():
        if t["trains"]:
            t0 = time.time()
            rc, err = run_training(track, wt, run_dir, seed, budget, init)
            train_s = time.time() - t0
            if rc != 0:
                return None, train_s, f"train failed (rc={rc}): {err.strip().splitlines()[-1:]}"
        cmd = [
            C.PYTHON, "-m", f"{C.PKG}.evaluate", "--track", track, "--run-dir", str(run_dir),
            "--compute", COMPUTE.name,
        ]
        if fp_run:
            cmd += ["--fp-run", fp_run]
        rc, _, err = run_with_timeout(cmd, C.REPO_DIR, t["eval_kill_s"], run_dir / "eval.log")
    if rc != 0:
        return None, train_s, f"eval failed (rc={rc}): {err.strip().splitlines()[-1:]}"
    m = run_metrics(run_dir.name)
    if t["trains"]:
        m["infeasible"] = "; ".join(filter(None, [m["infeasible"], over_budget(run_dir, budget)]))
    return m, train_s, ""


def faster(new_s, ref_s):
    new_s, ref_s = [s for s in new_s if s], [s for s in ref_s if s]
    return bool(new_s and ref_s and statistics.mean(new_s) <= C.SPEED_KEEP_FRAC * statistics.mean(ref_s))


def decide(track, wt, run_id, second_id, m, ref, ref_per, n_ref, fp_run, paired=None, ref_eval_s=None):
    metric = C.TRACKS[track]["metric"]
    vals, per, second, second_seed = [m["metric"]], per_molecule(run_id), None, 1
    # A retrained network's score has seed noise, a reused one's does not
    exact = bool(paired) or not C.TRACKS[track]["trains"]
    new_s, ref_s = [m.get("eval_s")], list(ref_eval_s or []) if exact else []
    if paired:
        floor, ref, ref_per = C.KEEP_MIN_DELTA, float(paired[0]["metric"]), per_molecule(paired[0]["id"])
        more = len(paired) > 1
    else:
        floor, more = noise_floor(track, 1, n_ref), C.TRACKS[track]["trains"]
    delta = m["metric"] - ref
    speed = not m["infeasible"] and delta >= -C.SPEED_KEEP_TOL and faster(new_s, ref_s[:1])
    if more and not m["infeasible"] and (delta > C.RESEED_FRAC * floor or speed):
        if paired:
            second_seed = seed_of(paired[1])
            second = train_and_eval(
                track, wt, C.RUNS_DIR / second_id, fp_run,
                seed=second_seed,
                init=C.RUNS_DIR / paired[1]["id"] / "artifact",
            )
        else:
            second = train_and_eval(track, wt, C.RUNS_DIR / second_id, fp_run, seed=1)
        if second[0] is not None and not second[0]["infeasible"]:
            vals.append(second[0]["metric"])
            per = mean_rr([per, per_molecule(second_id)])
            if paired:
                ref = statistics.mean(float(r["metric"]) for r in paired[:2])
                ref_per = mean_rr(per_molecule(r["id"]) for r in paired[:2])
            else:
                floor = noise_floor(track, 2, n_ref)
            delta = statistics.mean(vals) - ref
            new_s.append(second[0].get("eval_s"))
            speed = speed and delta >= -C.SPEED_KEEP_TOL and faster(new_s, ref_s[:2])
        else:
            # Like any keep, a speed-up needs both networks
            speed = False
    gain = delta > floor
    return dict(
        delta=delta,
        floor=floor,
        keep=gain or speed,
        speedup=speed and not gain,
        p_better=p_better(per, ref_per, metric),
        seeds=vals,
        eval_s=new_s,
        ref_eval_s=ref_s[:len(new_s)],
        second=second,
        second_seed=second_seed,
    )


def near_misses(track, res, best, ref, n_ref):
    stamp, floor, out = run_metrics(best["id"]).get("inputs"), noise_floor(track, 2, n_ref), []
    for r in res.rows():
        run = C.RUNS_DIR / r["id"]
        if r["status"] != "discard" or r["parent"] != best["commit"] or not (run / "diff.patch").exists():
            continue
        d = read_json(run / "decision.json", {})
        # Not a combine step itself, and scored on the same inputs
        if d.get("combine") or run_metrics(r["id"]).get("inputs") != stamp:
            continue
        delta = d.get("delta", float(r["metric"]) - ref)
        if delta > C.NEAR_FRAC * floor:
            out.append((delta, r))
    return [r | {"delta": f"{d:+.4f}"} for d, r in sorted(out, key=lambda x: -x[0])[:4]]


def combine_set(track, wt, res, best, ref, n_ref):
    near = near_misses(track, res, best, ref, n_ref)
    ids = sorted(r["id"] for r in near)
    if len(near) < 2 or read_json(C.RUNS_DIR / f"combine_{track}.json") == ids:
        return []
    d = Path(wt) / C.AR_REL / "near_misses"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    for r in near:
        shutil.copy(C.RUNS_DIR / r["id"] / "diff.patch", d / f"{r['id']}.patch")
    return near


def explore_file(track):
    return C.RUNS_DIR / f"explore_{track}.json"


def load_explore(track, wt, best):
    x = read_json(explore_file(track))
    if x and (x["base"] != best["commit"] or x["inputs"] != run_metrics(best["id"]).get("inputs")):
        append_note(wt, track, f"- exploration '{x['name']}' dropped: the best commit or its inputs changed under it")
        explore_file(track).unlink()
        return None
    return x


def long_score(track, wt, res, commit, fp_run, budget, what):
    cache = C.RUNS_DIR / f"long_{track}.json"
    known = read_json(cache, {})
    key = f"{commit}|{budget}|{json.dumps(inputs_stamp(track, fp_run, COMPUTE.name), sort_keys=True)}"
    if key not in known:
        reset(wt, commit)
        m = evaluate_commit(
            track, wt, res, "long", f"{budget:.0f}s budget: {what}", fp_run,
            parent=commit,
            budget=budget,
        )
        if m is None or m["infeasible"]:
            return None
        known[key] = m["metric"]
        cache.write_text(json.dumps(known, indent=1))
    return known[key]


def end_exploration(track, wt, res, x, best, ref, fp_run, long_budget, why):
    outcome = f"dropped ({why}) at {x['metric']:.4f} vs best {ref:.4f}"
    if long_budget and why != "abandoned" and x["metric"] >= ref - C.LONG_GAP:
        a = long_score(track, wt, res, x["head"], fp_run, long_budget, f"exploration {x['name']}")
        b = long_score(track, wt, res, best["commit"], fp_run, long_budget, "current best")
        if a is not None and b is not None:
            outcome = f"dropped ({why}): {a:.4f} vs best {b:.4f} on the {long_budget:.0f}s budget"
            if a - b > noise_floor(track, 1, 1):
                run_id = res.next_id()
                # The new best row needs a run directory of its own
                shutil.copytree(C.RUNS_DIR / x["run"], C.RUNS_DIR / run_id)
                res.append(
                    id=run_id,
                    commit=x["head"],
                    parent=best["commit"],
                    status="merge",
                    delta=a - b,
                    agent_s=0.0,
                    train_s=0.0,
                    **scores(run_metrics(run_id)),
                    description=f"exploration {x['name']} merged: {a:.4f} vs {b:.4f} on the {long_budget:.0f}s budget",
                )
                outcome = f"MERGED as the new best: {a:.4f} vs {b:.4f} on the {long_budget:.0f}s budget"
    explore_file(track).unlink(missing_ok=True)
    append_note(wt, track, f"- exploration '{x['name']}' ({x['steps']} steps, branch {x['branch']}) {outcome}")
    print(f"[explore] {x['name']}: {outcome}", flush=True)


def build_prompt(track, res, best, ref, n_seeds, x, near, a):
    t = C.TRACKS[track]
    seeds = f" (mean of {n_seeds} seeds)" if n_seeds > 1 else ""
    program = (C.AR_DIR / "program.md").read_text()
    rows = [r for r in res.rows() if r["status"] not in ("rate_limited", "agent_error")][-30:]
    table = "\n".join(
        "\t".join(filter(None, [
            r["id"],
            r["status"],
            f"{t['metric']}={r['metric']}",
            f"Δ={r['delta']}",
            train_summary(r["id"]) if t["trains"] else "",
            r["description"],
        ]))
        for r in rows
    ) or "(none yet)"
    f1, f2 = noise_floor(track, 1, n_seeds), noise_floor(track, 2, n_seeds)
    if t["trains"]:
        rules = [
            f"A change is kept if it beats that by more than {f2:.4f} on the mean of two seeds. The harness trains "
            f"the second seed itself when the first one beats it by more than {C.RESEED_FRAC * f1:.4f}.",
            "A change that leaves everything `train()` runs outside `fit_scorer` untouched trains nothing. It is "
            f"scored on the best commit's own networks and kept if it gains more than {C.KEEP_MIN_DELTA:.4f}, "
            "with no seed noise.",
        ]
    else:
        rules = [f"A change is kept if it beats that by more than {f1:.4f}."]
    best_s = run_metrics(best["id"]).get("eval_s")
    speed = (
        f"A change that scores the same (at most {C.SPEED_KEEP_TOL:.4f} lower) is also kept when its evaluation "
        f"takes at most {C.SPEED_KEEP_FRAC:.0%} of the best's time"
    )
    if best_s:
        speed += f" (the best's took {best_s:.0f} s, and an evaluation is stopped after {t['eval_kill_s']} s)"
    speed += "."
    if t["trains"]:
        speed += " This holds for changes that reuse the network, not for retrained ones."
    rules.append(speed)
    mode = []
    if x:
        steps = " | ".join(f"{i} {m:.4f} {d}" for i, m, d in x["log"])
        closing = (
            f"It is closed after {a.explore_steps} steps or {C.EXPLORE_PATIENCE} steps without a gain"
            + (
                f", and if it then is within {C.LONG_GAP} of the best, both are retrained on "
                f"{a.long_budget:.0f} s and it is merged if it wins there"
                if a.long_budget else ""
            )
            + "."
        )
        mode.append(
            f"- Exploration \"{x['name']}\" is open, step {x['steps'] + 1} of {a.explore_steps}. The experiment file "
            f"is its latest version. It scores {x['metric']:.4f}, the best commit {ref:.4f}. Kept steps so far "
            f"{steps}.\n"
            "  Make its next step. Fix or tune what holds this idea back (its rows below show how far training "
            f"got). A step stays if it beats {x['metric']:.4f}, and the exploration becomes the best as soon as a "
            f"step passes the keep rule. {closing} If you conclude the idea cannot work, change nothing and end "
            "your reply with `ABANDON: <reason>`."
        )
    elif near:
        listed = " | ".join(f"{r['id']} (Δ {r['delta']}) {r['description']}" for r in near)
        mode.append(
            f"- Combine step. These discarded changes each beat the reference but not the threshold. {listed}.\n"
            f"  Their diffs against the current file are in `{C.AR_REL}/near_misses/<id>.patch`. Re-apply the ones "
            "that fit together as ONE change (leave out any that conflict), and name them in your DESCRIPTION."
        )
    elif a.explore_steps > 1:
        mode.append(
            "- A structural change rarely beats a tuned model at its first try. If yours is one, add a line "
            f"`EXPLORE: <short name>` before the DESCRIPTION line. If it runs and scores within {C.EXPLORE_GAP} of "
            f"the best, it is not discarded but stays open on its own branch for up to {a.explore_steps - 1} "
            "follow-up steps."
        )
    return f"""{program}

# This iteration
- Track {track}. Edit ONLY `{C.exp_path(track)}`, and append 2 to 4 lines to `{C.notes_path(track)}`.
- Metric to raise is {t['metric']}. Current best {ref:.4f}{seeds}. {' '.join(rules)}
{chr(10).join(mode + [''])}- Smoke test, which must pass before you finish: `{C.PYTHON} -m {C.module(track)} --smoke`
  Run it exactly as written, since AR_TRAIN_CACHE is already set in your environment. Other shell commands
  are denied.
- Do NOT run full training or evaluation, edit other files, install packages, or use git.

# Where the current best loses (aggregates over DEV molecules)
{breakdown(track, best['id'])}

# Recent results (newest last)
{table}

End your reply with exactly one line:  DESCRIPTION: <what you changed, max 80 chars>
"""


def evaluate_commit(track, wt, res, status, desc, fp_run, parent="", seed=0, budget=None):
    run_id = res.next_id()
    m, train_s, err = train_and_eval(track, wt, C.RUNS_DIR / run_id, fp_run, seed, budget)
    if m is None:
        res.append(
            id=run_id,
            commit=head(wt),
            parent=parent,
            status="crash",
            train_s=train_s,
            description=f"{desc} | {err}",
        )
        return None
    res.append(
        id=run_id,
        commit=head(wt),
        parent=parent,
        status=status,
        agent_s=0.0,
        train_s=train_s,
        description=desc + (f" | {m['infeasible']}" if m["infeasible"] else ""),
        **scores(m),
    )
    return m


def ensure_baseline(track, wt, res):
    fp_run = fp_best_run() if track == "rank" else None
    if track == "rank" and fp_run is None:
        raise SystemExit("Track B needs Track A's scores first: run the fp track's baseline.")
    best, m = res.best(), True
    if best is None:
        print("no results yet, scoring the starting point as the baseline", flush=True)
        reset(wt, "HEAD")
        m = evaluate_commit(track, wt, res, "baseline", "starting point", fp_run)
    elif run_metrics(best["id"]).get("inputs") != inputs_stamp(track, fp_run, COMPUTE.name):
        reset(wt, best["commit"])
        stamp = inputs_stamp(track, fp_run, COMPUTE.name)
        m = evaluate_commit(track, wt, res, "rebase", f"re-scored on new inputs ({stamp})", fp_run, parent=best["commit"])
    if m is None:
        raise SystemExit(f"Scoring the best commit failed; see the logs in {C.RUNS_DIR}")
    return res.best(), fp_run


def calibrate(track, wt, res, n):
    best, fp_run = ensure_baseline(track, wt, res)
    reset(wt, best["commit"])
    vals = [float(best["metric"])]
    for seed in range(1, n):
        m = evaluate_commit(
            track, wt, res, "calib", f"seed {seed} of the best commit", fp_run,
            parent=best["commit"],
            seed=seed,
        )
        if m:
            vals.append(m["metric"])
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    noise_file(track).write_text(json.dumps(dict(values=vals, std=std, metric=C.metric_id(track))))
    print(f"seed std: {std:.4f}")
    print(f"keep threshold: {noise_floor(track, 2, len(vals)):.4f} (two seeds against the best commit's {len(vals)})")


def iteration(track, wt, res, backends, a):
    if track == "rank" and fp_best_run() and run_metrics(fp_best_run()).get("inputs", {}).get("dev") != manifest_hash():
        print("waiting: Track A has not re-scored its best on the current DEV build yet", flush=True)
        return "wait"
    best, fp_run = ensure_baseline(track, wt, res)
    # The best commit gets its second seed before anything is judged against it
    if C.TRACKS[track]["trains"] and len(best_reference(res, best)[2]) < 2:
        reset(wt, best["commit"])
        evaluate_commit(track, wt, res, "calib", "seed 1 of the best commit", fp_run, parent=best["commit"], seed=1)
    x = load_explore(track, wt, best)
    reset(wt, x["head"] if x else best["commit"])
    backend = pick(backends)
    if backend is None:
        wait = min(b.cooldown_until for b in backends) - time.time()
        print(f"all backends cooling down, sleeping {wait / 60:.0f} min", flush=True)
        time.sleep(max(60, min(wait, 1800)))
        return
    run_id, second_id, metric = res.next_id(), res.next_id(1), C.TRACKS[track]["metric"]
    ref, ref_per, seeds = best_reference(res, best)
    n_seeds = len(seeds)
    near = combine_set(track, wt, res, best, ref, n_seeds) if a.combine and not x else []
    run_dir = C.RUNS_DIR / run_id
    prompt = build_prompt(track, res, best, ref, n_seeds, x, near, a)
    ag = backend.run(wt, prompt, run_dir, C.AGENT_TIMEOUT_S, agent_env())
    desc = ag.description
    tag = f"[{x['name']} {x['steps'] + 1}/{a.explore_steps}] " if x else "[combine] " if near else ""

    def finish(status, description, note=None, **extra):
        res.append(
            id=run_id,
            backend=f"{backend.name}:{backend.model or 'default'}",
            parent=best["commit"],
            agent_s=ag.seconds,
            status=status,
            description=tag + description,
            **extra,
        )
        if note:
            append_note(wt, track, f"- [{run_id}] {status}: {tag}{desc} {note}")

    def step(gained=False, commit=None, score=None):
        if not x:
            return
        x["steps"] += 1
        x["stale"] = 0 if gained else x["stale"] + 1
        if gained:
            x.update(head=commit, run=run_id, metric=score)
            x["log"].append([run_id, score, desc])
            git(wt, "branch", "-f", x["branch"], commit)
        why = "out of steps" if x["steps"] >= a.explore_steps else f"no gain in {x['stale']} steps"
        if x["steps"] >= a.explore_steps or x["stale"] >= C.EXPLORE_PATIENCE:
            end_exploration(track, wt, res, x, best, ref, fp_run, a.long_budget, why)
        else:
            explore_file(track).write_text(json.dumps(x, indent=1))

    if ag.rate_limited:
        backend.penalize()
        return finish("rate_limited", f"cooldown {backend.name}")
    backend.reward()
    if not ag.ok:
        return finish("agent_error", f"rc={ag.returncode}")
    # Tried once, and not again until the set of near-misses changes
    if near:
        (C.RUNS_DIR / f"combine_{track}.json").write_text(json.dumps(sorted(r["id"] for r in near)))
    (run_dir / "diff.patch").write_text(git(wt, "diff"))
    gave_up = ABANDON_RE.search(ag.text)
    if x and gave_up and C.exp_path(track) not in changed_files(wt):
        finish("x_abandon", gave_up.group(1)[:100], f"({gave_up.group(1)[:200]})")
        return end_exploration(track, wt, res, x, best, ref, fp_run, a.long_budget, "abandoned")
    status, reason = "reject", check_edit(wt, track)
    if reason is None and not smoke(track, wt, run_dir):
        status, reason = "crash", "smoke test failed"
    if reason:
        finish(status, f"{desc} | {reason}", f"({reason})")
        return step()

    # A change that leaves training untouched is scored on its parent's networks, the open exploration's latest
    # run or the best commit's seeds, and then the comparison is paired
    parents = [dict(id=x["run"], metric=x["metric"], description="")] if x else seeds[:2]
    key = train_key(Path(wt) / C.exp_path(track)) if C.TRACKS[track]["trains"] else None
    reuse = (
        key is not None
        and key == train_key(C.RUNS_DIR / parents[0]["id"] / C.TRACKS[track]["file"])
        and all((C.RUNS_DIR / p["id"] / "artifact" / "model.pt").exists() for p in parents)
    )
    if reuse:
        desc += " | network reused"
    try:
        m, train_s, err = train_and_eval(
            track, wt, run_dir, fp_run,
            seed=seed_of(parents[0]) if reuse else 0,
            init=C.RUNS_DIR / parents[0]["id"] / "artifact" if reuse else None,
        )
        if m is None:
            finish("crash", f"{desc} | {err}", f"({err[:100]})", train_s=train_s)
            return step()
        if reuse and not x:
            ref_eval_s = [run_metrics(p["id"]).get("eval_s") for p in parents]
        elif not C.TRACKS[track]["trains"]:
            ref_eval_s = [run_metrics(best["id"]).get("eval_s")]
        else:
            ref_eval_s = None
        d = decide(
            track, wt, run_id, second_id, m, ref, ref_per, n_seeds, fp_run,
            paired=parents if reuse and not x else None,
            ref_eval_s=ref_eval_s,
        )
    except ComputeDown as e:
        finish("crash", f"{desc} | {e}", f"({e})")
        raise
    name = EXPLORE_RE.search(ag.text)
    if m["infeasible"]:
        status = "infeasible"
    elif d["keep"]:
        status = "keep"
    elif x:
        status = "x_keep" if m["metric"] - x["metric"] > C.KEEP_MIN_DELTA else "x_discard"
    elif name and a.explore_steps > 1 and d["delta"] > -C.EXPLORE_GAP:
        status = "x_open"
    else:
        status = "discard"
    if status == "keep" and d["speedup"]:
        ref_mean = statistics.mean(s for s in d["ref_eval_s"] if s)
        new_mean = statistics.mean(s for s in d["eval_s"] if s)
        desc += f" | speed-up: evaluation {ref_mean:.0f} s -> {new_mean:.0f} s"
    commit = ""
    if status in ("keep", "x_keep", "x_open"):
        git(wt, "add", "--", C.exp_path(track))
        git(wt, "commit", "-q", "-m", f"AR {run_id}: {tag}{desc} ({metric} {m['metric']:.4f})")
        commit = head(wt)
    decision = dict(
        status=status,
        delta=d["delta"],
        floor=d["floor"],
        seeds=d["seeds"],
        combine=bool(near),
        reused=reuse,
        speedup=d["speedup"],
        eval_s=d["eval_s"],
        ref_eval_s=d["ref_eval_s"],
    )
    (run_dir / "decision.json").write_text(json.dumps(decision))
    two = f" | 2 seeds: {d['seeds'][0]:.4f}, {d['seeds'][1]:.4f}" if len(d["seeds"]) > 1 else ""
    if status == "x_open":
        slug = re.sub(r"[^a-z0-9]+", "-", name.group(1).lower()).strip("-")[:30] or "idea"
        tag = f"[{slug} 1/{a.explore_steps}] "
    outcome = (
        f"→ {metric} {m['metric']:.4f}{two} (Δ {d['delta']:+.4f} vs threshold {d['floor']:.4f}, "
        f"P(better) {d['p_better']:.2f}, {train_summary(run_id)})"
    )
    finish(
        status,
        desc + two + (f" | {m['infeasible']}" if m["infeasible"] else ""),
        outcome,
        commit=commit,
        delta=d["delta"],
        p_better=d["p_better"],
        train_s=train_s,
        **scores(m),
    )
    if d["second"]:
        m2, s2, err2 = d["second"]
        kept = status == "keep" and m2 is not None and not m2["infeasible"]
        res.append(
            id=second_id,
            commit=commit if kept else "",
            parent=commit if kept else best["commit"],
            status="crash" if m2 is None else "calib" if kept else "reseed",
            agent_s=0.0,
            train_s=s2,
            description=f"seed {d['second_seed']} of {run_id}"
                        + (" | network reused" if reuse and not x else "")
                        + (f" | {err2}" if m2 is None else ""),
            **(scores(m2) if m2 else {}),
        )
    if status == "x_open":
        x = dict(
            name=slug,
            branch=f"ar-x/{run_id}-{slug}",
            base=best["commit"],
            head=commit,
            run=run_id,
            inputs=run_metrics(best["id"]).get("inputs"),
            metric=m["metric"],
            steps=1,
            stale=0,
            log=[[run_id, m["metric"], desc]],
        )
        git(wt, "branch", "-f", x["branch"], commit)
        explore_file(track).write_text(json.dumps(x, indent=1))
    elif status == "keep" and x:
        explore_file(track).unlink(missing_ok=True)
        append_note(wt, track, f"- exploration '{x['name']}' became the best commit at step {x['steps'] + 1}")
    else:
        step(status == "x_keep", commit, m["metric"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=list(C.TRACKS), required=True)
    ap.add_argument("--worktree", required=True)
    ap.add_argument(
        "--backends",
        default="claude,cursor",
        help="agent CLIs in order of preference: claude, codex, cursor, fake, each with an optional :<model>",
    )
    ap.add_argument("--compute", default="local", help="where Track A trains: local, colab (T4), colab:L4, ...")
    ap.add_argument("--colab-session", default="ar-fp", help="Colab session name to create or reuse")
    ap.add_argument("--colab-keep", action="store_true", help="don't stop the Colab session at exit")
    ap.add_argument("--hours", type=float, default=10)
    ap.add_argument("--max-iters", type=int, default=10_000)
    ap.add_argument("--every", type=float, default=0, help="start iterations at most every N minutes")
    ap.add_argument("--calibrate", type=int, default=0, help="train the best commit with N seeds, then exit")
    ap.add_argument(
        "--adopt",
        action="store_true",
        help="score the worktree's HEAD as is and make it the best commit, then exit (after a manual commit to "
             "the experiment file, with a clean worktree)",
    )
    ap.add_argument(
        "--explore-steps",
        type=int,
        default=0,
        help="steps a change marked EXPLORE gets on its own branch (0 makes every change keep or discard)",
    )
    ap.add_argument(
        "--long-budget",
        type=float,
        default=0,
        help="seconds of training for the comparison that decides a close exploration (0 turns it off)",
    )
    ap.add_argument("--combine", action="store_true", help="re-apply near-miss discards together when there are two or more")
    a = ap.parse_args()
    wt = Path(a.worktree).resolve()
    assert wt != C.REPO_DIR.resolve(), "Use a separate git worktree, not the main checkout"
    if git(wt, "ls-files", "--", C.notes_path(a.track)).strip():
        raise SystemExit(f"{C.notes_path(a.track)} is tracked by git; untrack it (git rm --cached) first")
    exclude_from_git(wt, ".cursor/", f"/{C.AR_REL}/notes_*.md", f"/{C.AR_REL}/near_misses/")
    notes = wt / C.notes_path(a.track)
    if not notes.exists():
        notes.write_text(NOTES_TEMPLATE.format(track=a.track))
    res = Results(a.track)
    if a.adopt and changed_files(wt):
        raise SystemExit(
            "--adopt scores the commit at HEAD, but the worktree has uncommitted changes: "
            f"{sorted(changed_files(wt))[:5]}"
        )
    backends = [] if a.calibrate or a.adopt else make_backends(a.backends)
    if any(b.name == "cursor" for b in backends):
        write_cursor_permissions(wt)
    global COMPUTE
    if C.TRACKS[a.track]["trains"]:
        COMPUTE = make_compute(a.compute, a.colab_session, a.colab_keep)
    stop, deadline = C.RUNS_DIR / f"STOP_{a.track}", time.time() + 3600 * a.hours

    # `kill` stops the agent and training children first, then the cleanup below runs
    def on_term(*_):
        kill_active()
        sys.exit(143)

    signal.signal(signal.SIGTERM, on_term)
    try:
        COMPUTE.setup()
        if a.adopt:
            if a.track == "rank" and fp_best_run() is None:
                raise SystemExit("Track B needs Track A's scores first: run the fp track's baseline.")
            old = res.best()
            m = evaluate_commit(
                a.track, wt, res, "rebase", f"adopted the worktree's HEAD ({head(wt)})",
                fp_best_run() if a.track == "rank" else None,
                parent=old["commit"] if old else "",
            )
            if m is None:
                raise SystemExit(f"Scoring HEAD failed; the best commit is unchanged. See the logs in {C.RUNS_DIR}")
            return
        if a.calibrate:
            return calibrate(a.track, wt, res, a.calibrate)
        for _ in range(a.max_iters):
            if time.time() > deadline or stop.exists():
                break
            next_start = time.time() + 60 * a.every
            if iteration(a.track, wt, res, backends, a) == "wait":
                time.sleep(60)
                continue
            while time.time() < min(next_start, deadline) and not stop.exists():
                time.sleep(max(0.0, min(30, next_start - time.time())))
    finally:
        COMPUTE.close()
        best = res.best()
        # After --adopt HEAD stays where the manual commit put it, and an open exploration resumes from its branch
        if best and not a.adopt:
            reset(wt, best["commit"])
        stop.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
