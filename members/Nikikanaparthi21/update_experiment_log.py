from pathlib import Path
import re
p = Path("experiments/experiment_log.md")
rows = Path("members/Nikikanaparthi21/experiment_rows.md").read_text().splitlines()
s = p.read_text().splitlines(keepends=True)
for row in rows:
    eid = row.split("|")[1].strip()
    if any(re.match(r"^\|\s*" + eid + r"\s*\|", line) for line in s):
        raise SystemExit(f"{eid} already exists; inspect and update its row manually. No changes written.")
start = next(i for i, line in enumerate(s) if line.startswith("| ID |"))
end = start + 1
while end < len(s) and s[end].lstrip().startswith("|"):
    end += 1
s[end:end] = [row + "\n" for row in rows]
p.write_text("".join(s))
print("Inserted E201/E202 into experiment log.")
