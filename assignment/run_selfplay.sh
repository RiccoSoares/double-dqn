#!/usr/bin/env bash
# Exploratory self-play fine-tune (assignment/SELFPLAY.md).
#   Phase 1: each final 2 M checkpoint keeps training for TRANSITIONS against a pool of frozen snapshots of itself;
#            the final checkpoints are evaluated (also against their own pool) and summarised.
#   Phase 2 (CONTROL=1, default): the same fine-tune against seq_random, the training opponent of the main runs.
#            It separates the effect of self-play from the effect of TRANSITIONS more training.
# Phase 1 is complete (trained, evaluated, summarised) before phase 2 starts, so phase 2 can be stopped if time runs out.
# Run from the repository root:   bash assignment/run_selfplay.sh [PARALLEL=4]
#   env: SEEDS="1 2 3", TRANSITIONS=500000, POOL_EVERY=100000, CONTROL=1, EVAL_WORKERS, EVAL_GAMES, EVAL_MC, PYTHON
set -euo pipefail
PARALLEL=${1:-4}
SEEDS=${SEEDS:-"1 2 3"}
TRANSITIONS=${TRANSITIONS:-500000}
POOL_EVERY=${POOL_EVERY:-100000}
CONTROL=${CONTROL:-1}
EVAL_WORKERS=${EVAL_WORKERS:-6}
EVAL_GAMES=${EVAL_GAMES:-100}
EVAL_MC=${EVAL_MC:-64}
PY=${PYTHON:-python}
export PYTHONPATH=. PYTHONUTF8=1

stamp() { echo "[$(date +%H:%M:%S)] $*"; }

# train ROOT EXTRA_ARGS...: one fine-tune per (seed, algo), at most PARALLEL at a time; finished runs are skipped
train() {
    local root=$1; shift
    local running=0
    for s in $SEEDS; do for a in dqn ddqn; do
        local o="$root/${a}_s${s}"
        if [ -f "$o/results.json" ]; then stamp "skip $o (done)"; continue; fi
        mkdir -p "$o"
        stamp "start $o"
        "$PY" -m assignment.train_q --algo "$a" --seed "$s" --out-dir "$o" --transitions "$TRANSITIONS" \
            --init-ckpt "assignment/results/models/q/${a}_s${s}.pt" --eps-start 0.05 --eps-end 0.05 \
            "$@" > "$o/stdout.txt" 2> "$o/stderr.txt" &
        running=$((running + 1))
        if [ "$running" -ge "$PARALLEL" ]; then wait -n || true; running=$((running - 1)); fi
    done; done
    wait || true
    for s in $SEEDS; do for a in dqn ddqn; do
        [ -f "$root/${a}_s${s}/results.json" ] || stamp "WARNING: $root/${a}_s${s} did not finish (see stderr.txt)"
    done; done
}

runs_of() { local r=(); for s in $SEEDS; do for a in dqn ddqn; do r+=("$1/${a}_s${s}"); done; done; echo "${r[@]}"; }

SP=assignment/runs/selfplay
stamp "phase 1: self-play fine-tunes in $SP"
train "$SP" --opponent pool --pool-every "$POOL_EVERY" --pool-eps 0.05
stamp "phase 1: evaluating"
# shellcheck disable=SC2046
"$PY" -m assignment.eval_runs --runs $(runs_of "$SP") --only-final --vs-pool --workers "$EVAL_WORKERS" --games "$EVAL_GAMES" --mc "$EVAL_MC"
# shellcheck disable=SC2046
"$PY" -m assignment.analysis.selfplay_summary --runs $(runs_of "$SP") --out "$SP/summary.json" | tee "$SP/summary.txt"
stamp "phase 1 done: $SP/summary.txt"

if [ "$CONTROL" = "1" ]; then
    CT=assignment/runs/selfplay_ctrl
    stamp "phase 2: control fine-tunes against seq_random in $CT"
    train "$CT" --opponent seq_random
    stamp "phase 2: evaluating"
    # shellcheck disable=SC2046
    "$PY" -m assignment.eval_runs --runs $(runs_of "$CT") --only-final --workers "$EVAL_WORKERS" --games "$EVAL_GAMES" --mc "$EVAL_MC"
    # shellcheck disable=SC2046
    "$PY" -m assignment.analysis.selfplay_summary --runs $(runs_of "$CT") --out "$CT/summary.json" | tee "$CT/summary.txt"
    stamp "phase 2 done: $CT/summary.txt"
fi
