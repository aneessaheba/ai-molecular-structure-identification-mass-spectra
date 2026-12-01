import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple

# Run as the fake agent's script, so the repo root is not on the path yet
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autoresearch import config as C  # noqa: E402

RATE_LIMIT_RE = re.compile(
    r"rate.?limit|usage.?limit|quota|too many requests|\b429\b|limit (?:reached|exceeded)|try again (?:in|later)"
    r"|hit your (?:usage )?limit|limit (?:will )?resets?",
    re.I,
)
DESCRIPTION_RE = re.compile(r"^\s*DESCRIPTION:\s*(.+?)\s*$", re.M)

_ACTIVE = set()


def kill_active():
    for pid in list(_ACTIVE):
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def run_with_timeout(cmd, cwd, timeout, log_path, stdin_text=None, env=None):
    # Own process group, so a timeout also kills everything the command started
    p = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        text=True,
        start_new_session=True,
        stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    _ACTIVE.add(p.pid)
    try:
        out, err = p.communicate(stdin_text, timeout=timeout)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out, err = p.communicate()
        rc, err = None, (err or "") + f"\n[harness] killed after {timeout}s"
    finally:
        _ACTIVE.discard(p.pid)
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    Path(log_path).write_text(f"$ {' '.join(map(str, cmd))}\n--- stdout\n{out}\n--- stderr\n{err}\n")
    return rc, out or "", err or ""


class AgentResult(NamedTuple):
    returncode: int | None
    rate_limited: bool
    description: str
    seconds: float
    text: str = ""

    @property
    def ok(self):
        return self.returncode == 0


class Backend:
    name = "base"
    cli = None

    def __init__(self, model=None):
        self.model, self.strikes, self.cooldown_until = model, 0, 0.0

    def penalize(self):
        self.strikes += 1
        self.cooldown_until = time.time() + 60 * min(30 * 2 ** (self.strikes - 1), 240)

    def reward(self):
        self.strikes = 0

    def command(self, wt, prompt, run_dir):
        raise NotImplementedError

    def final_text(self, stdout, run_dir):
        return stdout

    def is_error(self, stdout):
        return False

    def env(self, env):
        return env

    def run(self, wt, prompt, run_dir, timeout, env=None):
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "prompt.md").write_text(prompt)
        cmd, stdin_text = self.command(wt, prompt, run_dir)
        t0 = time.time()
        rc, out, err = run_with_timeout(
            cmd,
            wt,
            timeout,
            run_dir / "agent.log",
            stdin_text,
            self.env(dict(env if env is not None else os.environ)),
        )
        if rc == 0 and self.is_error(out):
            rc = 1
        limited = rc != 0 and bool(RATE_LIMIT_RE.search(out[-4000:] + err[-4000:]))
        text = self.final_text(out, run_dir) if rc == 0 else ""
        found = DESCRIPTION_RE.findall(text)
        desc = (found[-1] if found else "(no description)").replace("\t", " ")[:100]
        return AgentResult(rc, limited, desc, time.time() - t0, text)


class JsonResult:
    # Claude Code and Cursor end with one JSON line: {"type": "result", "is_error": ..., "result": "<text>"}
    @staticmethod
    def _result(stdout):
        try:
            return json.loads(stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return {}

    def final_text(self, stdout, run_dir):
        return self._result(stdout).get("result", stdout)

    def is_error(self, stdout):
        return bool(self._result(stdout).get("is_error"))


class Claude(JsonResult, Backend):
    name, cli = "claude", "claude"
    effort = "high"
    MODELS = {"opus": "claude-opus-5-5", "sonnet": "claude-sonnet-5-5"}
    DEFAULT_MODEL = "claude-opus-5-5"

    def __init__(self, model=None):
        super().__init__(self.MODELS.get(model, model) or self.DEFAULT_MODEL)

    def command(self, wt, prompt, run_dir):
        cmd = [
            "claude", "-p", "--output-format", "json", "--no-session-persistence",
            "--permission-mode", "acceptEdits", "--permission-prompts", "none", "--effort", self.effort,
            "--allowedTools", "Read", "Edit", "Write", "Glob", "Grep", f"Bash({C.PYTHON} -m {C.PKG}.*)",
            "--disallowedTools", "WebFetch", "WebSearch", "Bash(git *)", "Bash(curl *)", "Bash(pip *)",
            "Bash(uv *)",
        ]
        return cmd + ["--model", self.model], prompt

    def env(self, env):
        # Drop what a parent Claude Code session exports, so the child runs on the user's own CLI login
        nested = "CLAUDECODE" in env
        return {
            k: v for k, v in env.items()
            if not (k == "CLAUDECODE" or k.startswith(("CLAUDE_CODE_", "CLAUDE_AGENT_SDK_"))
                    or k in ("CLAUDE_PID", "CLAUDE_EFFORT") or (nested and k == "ANTHROPIC_BASE_URL"))
        }


class Codex(Backend):
    name, cli = "codex", "codex"
    effort = "medium"

    def command(self, wt, prompt, run_dir):
        cmd = [
            "codex", "exec", "--sandbox", "workspace-write", "-C", str(wt), "--json",
            "-o", str(run_dir / "agent_last.txt"), "-c", f"model_reasoning_effort={self.effort}",
        ]
        if self.model:
            cmd += ["-m", self.model]
        return cmd + ["-"], prompt

    def final_text(self, stdout, run_dir):
        p = Path(run_dir) / "agent_last.txt"
        return p.read_text() if p.exists() else stdout


class Cursor(JsonResult, Backend):
    name, cli = "cursor", "cursor-agent"

    def command(self, wt, prompt, run_dir):
        cmd = ["cursor-agent", "-p", "--force", "--output-format", "json", "--workspace", str(wt)]
        if self.model:
            cmd += ["--model", self.model]
        return cmd + [prompt], None


class Fake(Backend):
    name = "fake"

    def command(self, wt, prompt, run_dir):
        script = str(Path(__file__).resolve())
        return [sys.executable, script, "--fake", str(wt), str(Path(run_dir) / "prompt.md")], None


BACKENDS = {b.name: b for b in (Claude, Codex, Cursor, Fake)}


def make_backends(spec):
    out = []
    for item in spec.split(","):
        name, _, model = item.strip().partition(":")
        b = BACKENDS[name](model or None)
        if b.cli and not shutil.which(b.cli):
            raise SystemExit(f"{b.cli} is not on PATH (backend {name!r})")
        out.append(b)
    return out


def pick(backends):
    now = time.time()
    return next((b for b in backends if now >= b.cooldown_until), None)


def write_cursor_permissions(wt):
    p = Path(wt) / ".cursor" / "cli.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    permissions = {
        "allow": [
            "Read(**)", f"Write({C.AR_REL}/**)", "Shell(python)", "Shell(ls)", "Shell(cat)",
            "Shell(grep)", "Shell(git diff)", "Shell(git status)",
        ],
        "deny": [
            "Shell(git push)", "Shell(git commit)", "Shell(git reset)", "Shell(kaggle)",
            "Shell(curl)", "Shell(wget)", "Shell(pip)", "Shell(uv)", "Shell(rm)",
            "Write(src/**)", "Write(data/**)",
        ],
    }
    p.write_text(json.dumps({"permissions": permissions}, indent=2))


def git(wt, *args):
    out = subprocess.run(["git", "-C", str(wt), *args], capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {out.stderr.strip()}")
    return out.stdout


def exclude_from_git(wt, *patterns):
    # info/exclude sits in the common git dir, so every worktree shares it and it is never committed
    exclude = (Path(wt) / git(wt, "rev-parse", "--git-common-dir").strip()).resolve() / "info" / "exclude"
    exclude.parent.mkdir(parents=True, exist_ok=True)
    have = exclude.read_text().splitlines() if exclude.exists() else []
    missing = [p for p in patterns if p not in have]
    if missing:
        with exclude.open("a") as f:
            f.write("\n" + "\n".join(missing) + "\n")


def changed_files(wt):
    files = set()
    for line in git(wt, "status", "--porcelain", "--untracked-files=all").splitlines():
        # A rename lists both paths
        files.update(p.strip().strip('"') for p in line[3:].split(" -> "))
    return files


def check_edit(wt, track):
    exp = C.exp_path(track)
    changed = changed_files(wt)
    outside = sorted(changed - {exp})
    if outside:
        return f"edited files outside the allowlist: {outside[:5]}"
    if exp not in changed:
        return "experiment file unchanged"
    diff = git(wt, "diff", "--unified=0", "--", exp)
    for line in diff.splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            # Code only, so a comment may still name a forbidden pattern
            code = line[1:].split("#", 1)[0]
            for pat in C.FORBIDDEN_PATTERNS:
                if re.search(pat, code):
                    return f"forbidden pattern {pat!r} in added line: {code.strip()[:80]}"
    return None


def reset(wt, commit):
    git(wt, "reset", "--hard", commit)
    # No -x, so the git-excluded notes files survive
    git(wt, "clean", "-fd")


def fake_step(wt, prompt):
    wt = Path(wt)
    exp = re.search(r"Edit ONLY `([^`]+)`", prompt).group(1)
    notes = re.search(r"append 2 to 4 lines to `([^`]+)`", prompt).group(1)
    calls = (wt / notes).read_text().count("\n- fake call")
    actions = os.environ.get("FAKE_ACTIONS", "edit").split(",")
    action = actions[min(calls, len(actions) - 1)].strip()
    with (wt / notes).open("a") as f:
        f.write(f"- fake call {calls}: {action}\n")
    if action == "abandon":
        return print("Nothing changed.\nABANDON: the fake idea cannot work\nDESCRIPTION: abandon")
    if action == "same":
        return print("Nothing changed.\nDESCRIPTION: no edit")
    path = wt / exp
    src = path.read_text()
    rng = random.Random()
    if "experiment_fp" in exp and action == "score":
        choice = ("LOGIT_CLIP", [7.0, 7.5, 8.5, 9.0])
    elif "experiment_fp" in exp:
        choice = rng.choice([
            ("hidden", [256, 512, 1024, 2048]),
            ("lr", [3e-4, 1e-3, 3e-3]),
            ("batch", [256, 512, 1024]),
        ])
    else:
        choice = ("ALPHA", [0.1, 0.2, 0.3, 0.5])
    name, values = choice
    value = rng.choice([v for v in values if f"{name}={v}" not in src and f"{name} = {v}" not in src])
    if name in ("ALPHA", "LOGIT_CLIP"):
        src = re.sub(rf"^{name} = [^ #\n]+", f"{name} = {value}", src, flags=re.M)
    else:
        src = re.sub(rf"{name}=[^,)]+", f"{name}={value}", src, count=1)
    path.write_text(src)
    explore = "EXPLORE: fake idea\n" if action == "explore" else ""
    print(f"Edited the file.\n{explore}DESCRIPTION: set {name}={value}")


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--fake":
        raise SystemExit("usage: python autoresearch/agent.py --fake <worktree> <prompt.md>")
    fake_step(sys.argv[2], Path(sys.argv[3]).read_text())
