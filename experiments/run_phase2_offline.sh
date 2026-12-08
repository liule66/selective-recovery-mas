#!/usr/bin/env bash
# Everything in Phase 2 that needs no model call: it replays the Claude responses committed in
# Phase 1. No API key, no cost. About half an hour on a laptop, most of it the randomized check
# (FUZZ_SEEDS=0:25 checks a tenth of the random tasks in about three minutes).
#
#     bash experiments/run_phase2_offline.sh /absolute/output/dir
#
#   deterministic   every method on the development matrix; a re-executed call returns the
#                   response recorded for its prompt (the model is treated as repeating itself)
#   borrowed        the same, but a re-executed call returns what an independent Phase 1 sample
#                   of the matrix recorded for that prompt: real re-sampling, nothing sampled anew
#   drift           recovery after outside actors have written: snapshot against write log
#   restore_bench   write-log restore against whole-database snapshot, by database size
#   tracking_bench  what the journal and the fingerprints add to the time of a run
#   fuzz            randomized differential check of recovery on generated plans (mock model)
#
# The patch method asks the planner for a patch, a prompt Phase 1 never issued, so its rows are
# recorded as cache_miss here, and so are the recoveries that re-execute a pinned step with new
# facts; they come from the live runs (run_phase2_live.sh).
# Keep the output directory outside the repository so each run records a clean working tree.
set -u
cd "$(dirname "$0")/.."
OUT=${1:?usage: run_phase2_offline.sh /absolute/output/dir}
FIRST=results/phase1_haiku_revised/response_cache
METHODS=restart,suffix,stage,message,fact,fact-unit,memo,delta,patch,restart+reconcile,message+reconcile,fact+reconcile
failed=0

step() {  # name, then the command
    local name=$1
    shift
    echo "=== $name ==="
    "$@" || { echo "*** $name FAILED"; failed=1; }
}

mkdir -p "$OUT"
# The stored-value faults were recorded in their own cache; the matrix and they replay together.
rm -rf "$OUT/dev_cache" && cp -R "$FIRST" "$OUT/dev_cache"
cp results/phase1_haiku_shared_state/response_cache/* "$OUT/dev_cache/"

step deterministic python experiments/run_phase2.py --llm haiku --cache-only --cache-dir "$OUT/dev_cache" \
    --deterministic --shared-state --methods "$METHODS" --workers 8 --out "$OUT/deterministic"
step borrowed python experiments/run_phase2.py --llm haiku --cache-only --cache-dir "$OUT/dev_cache" \
    --resample-from results/phase1_haiku_repeat1/response_cache,results/phase1_haiku_repeat2/response_cache \
    --methods restart,suffix,message,fact,memo,delta --workers 8 --out "$OUT/borrowed"
step drift python experiments/run_drift.py --llm haiku --cache-only --cache-dir "$OUT/dev_cache" --timeouts \
    --out "$OUT/drift"
step restore_bench python experiments/bench_restore.py --sizes 100,1000,10000,100000,1000000 --out "$OUT/restore_bench"
step tracking_bench python experiments/bench_tracking.py --out "$OUT/tracking_bench"
step fuzz python experiments/fuzz_recovery.py --seeds "${FUZZ_SEEDS:-0:250}" --out "$OUT/fuzz"
for d in deterministic borrowed; do
    step "analysis:$d" python experiments/phase2_analysis.py "$OUT/$d" > /dev/null
done
rm -rf "$OUT/dev_cache"
echo "=== finished, failed=$failed ==="
exit "$failed"
