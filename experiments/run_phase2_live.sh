#!/usr/bin/env bash
# The Phase 2 measurements that need the model: Claude Haiku 5.5, about $6 at list prices.
#
#     ANTHROPIC_API_KEY=... bash experiments/run_phase2_live.sh /absolute/output/dir
#
#   dev             development seeds 0-1: the Phase 1 matrix, stored-value faults, timeouts and
#                   source faults; every method and always-verify; three recorded samples of
#                   every re-executed call. Clean and matrix runs replay the Phase 1 responses.
#   dev_repeats     the same recoveries when a re-executed call returns the response recorded for
#                   its prompt; only the plan patch, a prompt Phase 1 never issued, is sampled
#   heldout         task seeds 2-3, which no earlier experiment has run: everything is sampled
#   drift_delta     recovery after outside writes, with delta recovery choosing the units
#
# Every call is recorded in the run's response cache, so each result directory replays later with
# --cache-only and no key. CAP_USD stops a step's model calls at that many dollars (default 4);
# a recovery cut off by the cap is recorded as such, never dropped. LLM=mock runs the same steps
# offline. Keep the output directory outside the repository so each run records a clean tree.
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

mkdir -p "$OUT"
if [ "$LLM" = haiku ] && [ ! -d "$OUT/dev_cache" ]; then
    cp -R results/phase1_haiku_revised/response_cache "$OUT/dev_cache"
    cp results/phase1_haiku_shared_state/response_cache/* "$OUT/dev_cache/"
fi

step dev python experiments/run_phase2.py --llm "$LLM" --cache-dir "$OUT/dev_cache" $FAULTS --verify \
    --methods "$METHODS" --samples 3 --workers "$WORKERS" ${CAP[@]+"${CAP[@]}"} --out "$OUT/dev"
step dev_repeats python experiments/run_phase2.py --llm "$LLM" --cache-dir "$OUT/dev_cache" $FAULTS \
    --methods "$METHODS" --deterministic --workers "$WORKERS" ${CAP[@]+"${CAP[@]}"} --out "$OUT/dev_repeats"
step heldout python experiments/run_phase2.py --llm "$LLM" --cache-dir "$OUT/heldout_cache" --task-seeds 2,3 \
    $FAULTS --verify --methods "$METHODS" --samples 3 --workers "$WORKERS" ${CAP[@]+"${CAP[@]}"} --out "$OUT/heldout"
step drift_delta python experiments/run_drift.py --llm "$LLM" --cache-dir "$OUT/dev_cache" --method delta \
    --timeouts --out "$OUT/drift_delta"
for d in dev dev_repeats heldout; do
    step "analysis:$d" python experiments/phase2_analysis.py "$OUT/$d" > /dev/null
done
echo "=== finished, failed=$failed ==="
exit "$failed"
