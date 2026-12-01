import json
import os
from pathlib import Path

AR_DIR = Path(__file__).resolve().parent
REPO_DIR = AR_DIR.parent
AR_REL = AR_DIR.relative_to(REPO_DIR).as_posix()  # same relative path inside every worktree
PKG = AR_REL.replace("/", ".")
CACHE_DIR = Path(os.environ.get("AR_CACHE", REPO_DIR / "data" / "processed" / "autoresearch"))
TRAIN_CACHE = Path(os.environ.get("AR_TRAIN_CACHE", CACHE_DIR / "train"))  # name kept, experiment files import it
DEV_PATH = CACHE_DIR / "dev.pkl"  # DEV queries and candidate tables, with labels
MANIFEST_PATH = CACHE_DIR / "manifest.json"
_STATE = os.environ.get("AR_STATE")  # moves the run state, so dry runs leave the real results alone
RUNS_DIR = Path(_STATE) / "runs" if _STATE else CACHE_DIR / "runs"
RESULTS_DIR = Path(_STATE) / "results" if _STATE else AR_DIR / "results"
TRAIN_PATH = REPO_DIR / "data" / "raw" / "train.parquet"
REF_DIR = REPO_DIR / "data" / "processed"
PYTHON = os.environ.get("AR_PYTHON", str(REPO_DIR / ".venv" / "bin" / "python"))

PPM = 15  # candidate mass window
K = 25  # MRR@K
SEED = 0
DEV_SIZE = {"dev1": 1000, "dev2": 1000}
DEV_LIB_SHARE = {"enveda-180": 0.4}  # the rest is spread over the public libraries
MAX_SPECTRA_PER_MOL = 6  # test molecules have 1 to 16 spectra, median 3
DEV2_DECOY_MASK_RATE = 0.8  # share of DEV2 decoys shown without spectra


def _dev_sets():
    try:
        m = json.loads(MANIFEST_PATH.read_text())
    except (OSError, ValueError):
        m = {}
    return ("dev4" if "dev4" in m else "dev1"), ("dev3" if "dev3" in m else "dev2")


CLASS1, CLASS2 = _dev_sets()  # DEV4 and DEV3 once prepare.py has built them, DEV1 and DEV2 before
MIX_SETS = (CLASS1, CLASS2)  # the DEV sets Track B is fitted on
SUBSET = "_in_db" if CLASS2 == "dev3" else ""  # count only molecules whose true structure the database holds
DEV_MIX_WEIGHTS = (
    {CLASS1 + SUBSET: 0.38, CLASS2 + SUBSET: 0.62}  # shares of lb_proxy's fit, 0.157 x Class 1 + 0.256 x Class 2
    if SUBSET else {CLASS1: 0.5, CLASS2: 0.5}
)

TRAIN_BUDGET_S = int(os.environ.get("AR_TRAIN_BUDGET_S", 300))  # override only for dry runs
TRAIN_SETUP_S = 420  # loading and building tables before training, outside the budget
TRAIN_GRACE_S = 120  # training is killed at setup + budget + grace
BUDGET_SLACK_S = 30  # history.json may report at most budget + this of training
TRACKS = {
    "fp": dict(file="experiment_fp.py", notes="notes_fp.md", metric=CLASS2 + SUBSET, trains=True, eval_kill_s=600),
    "rank": dict(file="experiment_rank.py", notes="notes_rank.md", metric="dev_mix", trains=False, eval_kill_s=1500),
}
AGENT_TIMEOUT_S = 15 * 60
SMOKE_TIMEOUT_S = 180
INFRA_WAITS_S = (120, 600)  # waits before training the same edit again after a compute failure

KEEP_MIN_DELTA = 0.002  # smallest gain kept, and the whole threshold when the network is reused
RESEED_FRAC = 0.5  # a first seed above this x the one-seed threshold gets a second seed
SPEED_KEEP_TOL = 0.0005  # a speed-up may score at most this below the reference
SPEED_KEEP_FRAC = 0.75  # and its evaluation may take at most this share of the reference's time
NEAR_FRAC = 0.3  # a discard above this x the two-seed threshold is a near-miss for --combine
EXPLORE_GAP = 0.10  # an exploration may open if its first version scores within this of the best
EXPLORE_PATIENCE = 3  # steps without a gain before an exploration is closed early
LONG_GAP = 0.03  # an exploration ending within this of the best gets the long-budget comparison

MAX_CPU_SEC_PER_MOL = 2.0  # Kaggle feasibility, checked on every evaluated run
MAX_ARTIFACT_MB = 500
FORBIDDEN_PATTERNS = [  # added code (not comments) in the experiment file must not match these
    r"train\.parquet", r"data/raw", r"enveda-np-examples", r"holdout", r"HOLDOUT",
    r"dev\.pkl", r"DEV_PATH", r"AR_CACHE", r"RUNS_DIR", r"results_\w+\.tsv", r"subprocess", r"os\.system",
    r"urllib", r"requests\b", r"socket",
    r"struct_idx",  # -1 marks a database candidate, so in DEV3 it gives the answer away
]


def metric_id(track):
    m = TRACKS[track]["metric"]
    return "+".join(f"{w:g}*{k}" for k, w in DEV_MIX_WEIGHTS.items()) if m == "dev_mix" else m


def exp_path(track):
    return f"{AR_REL}/{TRACKS[track]['file']}"


def notes_path(track):
    return f"{AR_REL}/{TRACKS[track]['notes']}"


def module(track):
    return f"{PKG}.{TRACKS[track]['file'][:-3]}"


def kill_after(budget):
    return TRAIN_SETUP_S + budget + TRAIN_GRACE_S
