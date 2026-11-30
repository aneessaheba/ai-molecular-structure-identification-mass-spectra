#!/usr/bin/env bash
# The body is one function, so bash reads the whole file before running it and an edit mid-run can't change it
main() {
set -euo pipefail
HOURS=${1:-10}
PY=${AR_PYTHON:-.venv/bin/python}
COMPUTE=${FP_COMPUTE:-colab:T4}
M=autoresearch
RUNS_DIR=data/processed/autoresearch/runs
LOGS_DIR=$RUNS_DIR/logs
mkdir -p "$LOGS_DIR"
if [[ $COMPUTE == colab* ]]; then
  trap 'echo "[overnight] stopping Colab session ar-fp"; colab stop -s ar-fp || true' EXIT
fi
echo "[overnight] $(date '+%F %T') start, $HOURS h, Track A on $COMPUTE"
NOISE_PATH="$RUNS_DIR/noise_fp_${COMPUTE/:/-}.json"
if [ -f "$NOISE_PATH" ] && ! "$PY" -c "import json, sys; from $M import config as C
sys.exit(json.load(open(sys.argv[1])).get('metric') != C.metric_id('fp'))" "$NOISE_PATH"; then
  mv "$NOISE_PATH" "${NOISE_PATH%.json}.stale-$(date +%Y%m%d-%H%M).json"
  echo "[overnight] $NOISE_PATH was measured on another metric, moved aside"
fi
if [ ! -f "$NOISE_PATH" ]; then
  echo "[overnight] calibrating Track A on $COMPUTE (${CALIB_SEEDS:-3} seeds)"
  "$PY" -m $M.run_loop --track fp --worktree ../casmi-autoresearch-fp --compute "$COMPUTE" --colab-keep \
    --calibrate "${CALIB_SEEDS:-3}"
fi
"$PY" -m $M.run_loop --track fp --worktree ../casmi-autoresearch-fp --compute "$COMPUTE" --colab-keep \
  --backends "${FP_BACKENDS:-claude:opus,claude:sonnet}" --hours "$HOURS" \
  --explore-steps "${FP_EXPLORE:-5}" --long-budget "${FP_LONG:-0}" --combine > "$LOGS_DIR/fp.log" 2>&1 &
if [ "${RUN_RANK:-1}" = 1 ]; then
  "$PY" -m $M.run_loop --track rank --worktree ../casmi-autoresearch-rank \
    --backends "${RANK_BACKENDS:-claude:sonnet,claude:opus}" --every "${RANK_EVERY:-10}" --hours "$HOURS" \
    > "$LOGS_DIR/rank.log" 2>&1 &
fi
echo "[overnight] tracks started, logs in $LOGS_DIR/fp.log and $LOGS_DIR/rank.log"
wait
echo "[overnight] $(date '+%F %T') done"
}
main "$@"; exit
