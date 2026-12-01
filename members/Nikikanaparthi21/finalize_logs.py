from pathlib import Path
import re
ROOT = Path(__file__).resolve().parents[2]
metrics = {"E201": ("0.301448", "0.144", "0.672", "0.832", "0.063"), "E202": ("0.315193", "0.164", "0.672", "0.804", "0.073")}
models = {"E201": "Peak-set Transformer with Fourier m/z encoding", "E202": "Transformer + neutral-loss encoding and metadata tokens"}
member = "Nikikanaparthi21"
for path, kind in [(ROOT / "experiments/experiment_log.md", "exp"), (ROOT / "submissions/submission_log.md", "sub")]:
    lines = path.read_text().splitlines()
    # Replace only our own rows, keeping all teammates' rows and prose intact.
    def ours(line):
        cells = [s.strip() for s in line.strip().strip("|").split("|")]
        if kind == "exp": return len(cells) >= 3 and cells[0] in metrics and cells[2].lower() == member.lower()
        return len(cells) >= 5 and cells[3].lower() in (member.lower(), "nikhil", "nikhil kanaparthi") and bool(re.search(r"\bE20[12]\b", cells[4]))
    lines = [l for l in lines if not (l.startswith("|") and ours(l))]
    start = next(i for i,l in enumerate(lines) if l.startswith("|") and ("Local Val Score" in l if kind == "exp" else "Public LB Score" in l))
    end = start + 1
    while end < len(lines) and lines[end].startswith("|"): end += 1
    nums = [int(m.group(1)) for l in lines if (m := re.match(r"^\|\s*(\d+)\s*\|", l))]
    num = max(nums, default=0)
    rows = []
    for e,(m,t1,t10,t25,lb) in metrics.items():
        link = f"[Notebook](../members/{member}/{e}_kaggle_submission.ipynb)"
        if kind == "exp":
            hypothesis = "Exact fragment relationships predict fingerprints" if e == "E201" else "Neutral losses and metadata add useful signals"
            note = "69,780 train spectra; 5 epochs; seed 42; top-64 queries/top-32 reference; below reported baseline; original top-32 MRR " + ("0.295745" if e == "E201" else "0.311189")
            cells = [e,"2026-11-30",member,models[e],hypothesis,f"{m} (250 mol; top-1 {t1}, top-10 {t10}, top-25 {t25})",lb,note,link+f", [metrics](../members/{member}/results/top64_validation_results.json)"]
        else:
            num += 1
            cells = [str(num),"2026-11-30","_a",member,e+": "+models[e],lb,"Not shown",f"CASMI26-Nikhil-{e}-Submission v2; succeeded; top-64 queries/top-32 reference; local MRR {m}; numeric submission ref not recorded", "[Screenshot](../results/leaderboard_evidence/nikhil_E201_E202_scores.png)"]
        rows.append("| " + " | ".join(cells) + " |")
    lines[end:end] = rows
    path.write_text("\n".join(lines)+"\n")
    print("Updated", path.relative_to(ROOT))
