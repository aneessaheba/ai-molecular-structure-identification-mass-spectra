# CASMI autoresearch

An automated research loop for the CASMI 2026 / Enveda molecule-identification task. Coding agents (Claude Code, Codex, Cursor) each make one change per step to an experiment file. The harness trains the change for a fixed budget, scores it on hidden DEV sets and keeps it only if it beats the noise level.

This repo is a standalone copy of `members/mrcyrilgoud/autoresearch/` from the team repo (`ai-molecular-structure-identification-mass-spectra`), taken on 2026-11-28.

## Layout

| Path | What it is |
|---|---|
| `autoresearch/run_loop.py` | The harness: one agent step per iteration, the keep rule, explorations, the results ledger |
| `autoresearch/agent.py` | Agent backends (Claude Code, Codex, Cursor, and a fake one for dry runs) and the guards run on every edit |
| `autoresearch/evaluate.py` | Scores a run on the hidden DEV sets |
| `autoresearch/compute.py` | Where Track A trains (local MPS or a Colab GPU), and the Google Drive download |
| `autoresearch/prepare.py` | Builds the DEV sets, the training cache and the external candidate table (COCONUT) |
| `autoresearch/export.py` | The best Track A + Track B pair as one scorer: holdout check and the offline Kaggle package |
| `autoresearch/config.py` | Settings and thresholds |
| `autoresearch/program.md` | The agent prompt |
| `autoresearch/experiment_fp.py` | Track A (spectra → fingerprint evidence), copied from the best commit on the team repo's `cyril/ar-fp` (fp-0158, `db7db1c`) |
| `autoresearch/experiment_rank.py` | Track B (ranker that combines the evidence), copied from the best commit on `cyril/ar-rank` (rank-0131, `055baa3`) |
| `autoresearch/overnight.sh` | One command for a night: calibrate Track A, then run both tracks |
| `src/` | The team's shared `src` package (spectra, featurisation, library search, metric), copied because the harness imports it |
| `tests/test_autoresearch.py` | Synthetic tests of the keep rule, metric subsets, network-reuse key, compute retries, and the fake agent through the guards, with no data needed |
| `.claude/skills/autoresearch/SKILL.md` | The operator reference for setup, overnight runs, dry runs, monitoring and Kaggle packaging |
| `docs/AUTORESEARCH_PLAN.md` | The design document and its dated changes |
| `history/` | Read-only record from the team repo: the results ledgers (`results_*.tsv`) and the agents' notes (`notes_*.md`). Commit hashes in the ledgers point at the team repo's `cyril/ar-*` branches, not at this repo |

The import path is `autoresearch.*` (it was `members.mrcyrilgoud.autoresearch.*` in the team repo).

The harness, tests and docs follow the style guide from my DATA 266 repo (`data266-3043/STYLE_GUIDE.md`), as described in §19 of the plan. The experiment files and `src/` keep their own style.

## Setup and running

Follow `.claude/skills/autoresearch/SKILL.md` for the environment, data, worktrees and calibration, then run a night with `autoresearch/overnight.sh`.

## Tests

`python -m unittest tests.test_autoresearch -v`

## Not copied

`lb_proxy.py` (leaderboard proxy that sets `config.DEV_MIX_WEIGHTS`), `e105_gate.py` and the E10x notebooks stay in the team repo.
