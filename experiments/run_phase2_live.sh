#!/usr/bin/env bash
# The Phase 2 measurements that need the model (Claude Haiku 5.5).
#
#     ANTHROPIC_API_KEY=... bash experiments/run_phase2_live.sh /absolute/output/dir
#
#   dev       development seeds 0-1: the Phase 1 matrix, stored-value faults, timeouts and source
#             faults; every method and always-verify; three recorded samples of every re-executed
#             call. Clean and matrix runs replay the Phase 1 responses.
#   drift     recovery after outside actors have written, on the development seeds, with delta
#             recovery choosing the units; it issues a handful of prompts the dev step did not
#   heldout   task seeds 2-3, which no earlier experiment has run: everything is sampled
#
# Every call is recorded in the run's response cache, so each result directory replays later with
# --cache-only and no key (run_phase2_offline.sh does it). CAP_USD stops a step's model calls at
# that many dollars at list prices (default 4); a recovery cut off by the cap is recorded as such,
# never dropped. What our runs cost is in each directory's tasks.json and in the README. LLM=mock
# runs the same steps offline. Keep the output directory outside the repository so each run
# records a clean working tree.
set -u
cd "$(dirname "$0")/.."
OUT=${1:?usage: run_phase2_live.sh /absolute/output/dir}
LLM=${LLM:-haiku}
CAP_USD=${CAP_USD:-4}
WORKERS=${WORKERS:-8}
METHODS=${METHODS:-restart,suffix,message,fact,fact-unit,memo,delta,patch,patch-unchecked,delta-naive,restart+reconcile}
FAULTS="--shared-state --timeouts --source-faults"
CAP=()
[ "$LLM" = haiku ] && CAP=(--cap-usd "$CAP_USD")
failed=0

step() {  # name, then the command
    local name=$1
    shift
    echo "=== $name ==="
    "$@" || { echo "*** $name FAILED"; failed=1; }
}
quietly() { "$@" > /dev/null; }  # the analysis prints its tables; the step lines stay in the log

mkdir -p "$OUT"
if [ "$LLM" = haiku ] && [ ! -d "$OUT/dev_cache" ]; then
    cp -R results/phase1_haiku_revised/response_cache "$OUT/dev_cache"
    cp results/phase1_haiku_shared_state/response_cache/* "$OUT/dev_cache/"
fi

step dev python experiments/run_phase2.py --llm "$LLM" --cache-dir "$OUT/dev_cache" $FAULTS --verify \
    --methods "$METHODS" --samples 3 --workers "$WORKERS" ${CAP[@]+"${CAP[@]}"} --out "$OUT/dev"
step drift python experiments/run_drift.py --llm "$LLM" --cache-dir "$OUT/dev_cache" --method delta \
    --timeouts ${CAP[@]+"${CAP[@]}"} --out "$OUT/drift"
step heldout python experiments/run_phase2.py --llm "$LLM" --cache-dir "$OUT/heldout_cache" --task-seeds 2,3 \
    $FAULTS --verify --methods "$METHODS" --samples 3 --workers "$WORKERS" ${CAP[@]+"${CAP[@]}"} --out "$OUT/heldout"
for d in dev heldout; do
    step "analysis:$d" quietly python experiments/phase2_analysis.py "$OUT/$d"
done
echo "=== finished, failed=$failed ==="
exit "$failed"
