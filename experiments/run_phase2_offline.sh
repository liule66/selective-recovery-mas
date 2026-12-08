#!/usr/bin/env bash
# Every Phase 2 measurement, without a model call: it replays recorded Claude responses.
# No API key, no cost. About forty minutes on a laptop, most of it the randomized check
# (FUZZ_SEEDS=0:25 checks a tenth of the random tasks in about three minutes). WORKERS (default 8)
# sets the worker threads of the four run_phase2.py replays (deterministic, borrowed, dev, heldout).
#
#     bash experiments/run_phase2_offline.sh /absolute/output/dir
#
# From the responses committed in Phase 1:
#   deterministic   every method on the development matrix; a re-executed call returns the
#                   response recorded for its prompt (the model is treated as repeating itself)
#   borrowed        the same, but a re-executed call returns what an independent Phase 1 sample
#                   of the matrix recorded for that prompt: real re-sampling, nothing sampled anew
# With no model at all:
#   restore_bench   write-log restore against whole-database snapshot, by database size
#   tracking_bench  what the journal and the fingerprints add to the time of a run
#   cold_bench      a recovery started on its own (python -m srmas.recovery) against one in a
#                   running process, on stored runs of the dev step (after it)
#   fuzz            randomized differential check of recovery on generated plans (mock model)
# From the responses the live runs recorded (run_phase2_live.sh; committed under
# results/phase2_dev and results/phase2_heldout, or DEV_CACHE / HELD_CACHE):
#   dev             the development run: every method and always-verify, three samples
#   drift           recovery after outside actors have written: snapshot against write log
#   heldout         the held-out run (task seeds 2-3)
# A step whose responses are not there is named and fails the run.
#
# The first two steps leave out the methods that pin a plan or patch it: they issue prompts
# Phase 1 never did, and a method that cannot finish a case takes the case out of every table.
# They are measured in the dev step.
# Keep the output directory outside the repository so each run records a clean working tree.
set -u
cd "$(dirname "$0")/.."
OUT=${1:?usage: run_phase2_offline.sh /absolute/output/dir}
FIRST=results/phase1_haiku_revised/response_cache
DEV_CACHE=${DEV_CACHE:-results/phase2_dev/response_cache}
HELD_CACHE=${HELD_CACHE:-results/phase2_heldout/response_cache}
WORKERS=${WORKERS:-8}
METHODS=restart,suffix,stage,message,fact,fact-unit,memo,restart+reconcile,message+reconcile,fact+reconcile
LIVE_METHODS=restart,suffix,message,fact,fact-unit,memo,delta,patch,patch-unchecked,delta-naive,restart+reconcile
FAULTS="--shared-state --timeouts --source-faults"
analyse=(deterministic borrowed)
failed=0

step() {  # name, then the command
    local name=$1
    shift
    echo "=== $name ==="
    "$@" || { echo "*** $name FAILED"; failed=1; }
}
quietly() { "$@" > /dev/null; }  # the analysis prints its tables; the step lines stay in the log

mkdir -p "$OUT"
# The stored-value faults were recorded in their own cache; the matrix and they replay together.
# A cache that could not be built would turn every later step into missing responses: stop instead.
# A directory is copied as `dir/.`, not as a list of its files, which can be longer than a command may be.
rm -rf "$OUT/dev_cache" && cp -R "$FIRST" "$OUT/dev_cache" || { echo "*** copying $FIRST FAILED"; exit 1; }
cp -R results/phase1_haiku_shared_state/response_cache/. "$OUT/dev_cache/" || { echo "*** copying the shared-state cache FAILED"; exit 1; }

step deterministic python experiments/run_phase2.py --llm haiku --cache-only --cache-dir "$OUT/dev_cache" \
    --deterministic --shared-state --methods "$METHODS" --workers "$WORKERS" --out "$OUT/deterministic"
step borrowed python experiments/run_phase2.py --llm haiku --cache-only --cache-dir "$OUT/dev_cache" \
    --resample-from results/phase1_haiku_repeat1/response_cache,results/phase1_haiku_repeat2/response_cache \
    --methods restart,suffix,message,fact,memo --workers "$WORKERS" --out "$OUT/borrowed"
# The two timings run one at a time, before anything that uses several cores.
step restore_bench python experiments/bench_restore.py --sizes 100,1000,10000,100000,1000000 --out "$OUT/restore_bench"
step tracking_bench python experiments/bench_tracking.py --out "$OUT/tracking_bench"

# The Phase 2 responses join the cache only now: the two replays above are of Phase 1's alone.
if [ -d "$DEV_CACHE" ]; then
    cp -R "$DEV_CACHE"/. "$OUT/dev_cache/" || { echo "*** copying $DEV_CACHE FAILED"; exit 1; }
    step dev python experiments/run_phase2.py --llm haiku --cache-only --cache-dir "$OUT/dev_cache" $FAULTS \
        --verify --methods "$LIVE_METHODS" --samples 3 --workers "$WORKERS" --out "$OUT/dev"
    # A timing, so on its own: a recovery started as a new process against one in a running process.
    step cold_bench python experiments/bench_cold.py --run-dir "$OUT/dev" --cache-dir "$OUT/dev_cache" \
        --out "$OUT/cold_bench"
    step drift python experiments/run_drift.py --llm haiku --cache-only --cache-dir "$OUT/dev_cache" \
        --method delta --timeouts --out "$OUT/drift"
    analyse+=(dev)
else
    echo "*** dev, cold_bench, drift FAILED: no responses at $DEV_CACHE"
    failed=1
fi
if [ -d "$HELD_CACHE" ]; then
    # An imported run leaves out the responses the committed caches already hold, so the held-out
    # responses go on top of the others; where a prompt was answered twice, the held-out answer wins.
    rm -rf "$OUT/held_cache" && cp -R "$OUT/dev_cache" "$OUT/held_cache" || { echo "*** copying the dev cache FAILED"; exit 1; }
    cp -R "$HELD_CACHE"/. "$OUT/held_cache/" || { echo "*** copying $HELD_CACHE FAILED"; exit 1; }
    step heldout python experiments/run_phase2.py --llm haiku --cache-only --cache-dir "$OUT/held_cache" \
        --task-seeds 2,3 $FAULTS --verify --methods "$LIVE_METHODS" --samples 3 --workers "$WORKERS" --out "$OUT/heldout"
    analyse+=(heldout)
else
    echo "*** heldout FAILED: no responses at $HELD_CACHE"
    failed=1
fi
step fuzz python experiments/fuzz_recovery.py --seeds "${FUZZ_SEEDS:-0:250}" --out "$OUT/fuzz"
for d in "${analyse[@]}"; do
    step "analysis:$d" quietly python experiments/phase2_analysis.py "$OUT/$d"
done
rm -rf "$OUT/dev_cache" "$OUT/held_cache"
echo "=== finished, failed=$failed ==="
exit "$failed"
