#!/usr/bin/env bash
# Run in the simulator environment, with the policy server already listening.
set -euo pipefail
: "${HUMANO_ROOT:?Set HUMANO_ROOT to the simulator checkout}"
: "${TASK:?Set TASK to the task directory name}"
: "${SUITE:?Set SUITE to a benchmark suite}"
: "${OUT:?Set OUT to a new output directory}"
out=$(realpath -m "$OUT")
if [[ -e "$out" ]]; then echo "Output exists: $out" >&2; exit 1; fi
cd "$HUMANO_ROOT"
test -f src/humano/cli/eval_task.py || { echo "Missing HUMANO evaluation CLI" >&2; exit 1; }
export PYTHONPATH="$PWD/src"
export HUMANO_EVAL_INSTRUCTION_SOURCE=data HUMANO_SONIC_MODE=native
args=()
if [[ $SUITE == movement ]]; then args+=(--movement); fi
"${SIM_PYTHON:-python}" -m humano.cli.eval_task "humano/$TASK-v0" remote \
    --host "${HOST:-127.0.0.1}" --port "${PORT:-22085}" \
    --data-format lerobot --sim-mode mujoco_isaac --wbc-controller sonic --hand-type dex3 \
    --data-dir "data/eval/${COND:-id}/$SUITE/$TASK" --eval-dir "$out" \
    --num-episodes "${EPISODES:-25}" --episode-start 0 --num-workers 1 --seed 42 \
    --success-criteria 0.9 --headless --no-save-video --fast "${args[@]}"
