# Phase 2 plan: selective recovery

Due December 10, 2026 (code 25%, final report 25%). This file is the working plan; the status column
is updated as milestones land. The Phase 1 timeline (report Appendix A) is the commitment it follows.

## What Phase 1 left open

| Phase 1 finding | What Phase 2 has to do about it |
|---|---|
| Stage and message tracking never miss, but recompute 97% and 85% of a run | Realize the saving that finer tracking predicts, without giving up soundness |
| Fact tracking halves the estimate, but misses an affected unit in 17% of propagating runs (28% of researcher faults) and needs to be told which facts were corrupted | Get the fault location from the re-run itself, and check every reused result |
| The 48% estimate assumes executors keep their results when the plan is re-run; if they cannot, researcher faults cost 0.71 | Make plan steps reusable across a re-plan |
| Full restart leaves the wrong emails and sends every correct one again | Apply only the effects that changed; report what cannot be undone |
| Snapshots are dictionary copies; nothing writes concurrently | Versioned state with a write log, and recovery after others have written |
| No timeouts, no source-level faults, verification detects 44 of 44 by construction | Faults that re-running the unit does not remove, and that a verifier cannot see |

## Mechanism

One engine, `srmas.recovery`, in four passes over a finished faulty run:

1. **Analyze.** Choose the units to suspect from the trace and the oracle's fault identity.
2. **Undo.** Suspend the run's restorable writes in the journal. Nothing is deleted: a suspended
   version can be reinstated.
3. **Redo.** Walk the workflow in order. A unit is re-executed if the method says so; otherwise its
   recorded result is reinstated from the journal. Reads see only what earlier steps, or other
   writers, left behind.
4. **Reconcile.** Compare each re-executed step's call with the call it replaces. Identical effects
   are kept; a changed payment is refunded and paid again; a changed email is sent as a correction
   and the earlier one is reported as irreversible.

Methods are settings of that engine, so they share state handling, accounting and fault schedules:

| Method | Units re-executed | Re-plan | Effects |
|---|---|---|---|
| Full restart | all | fresh | undo all, redo all |
| Suffix replay | every unit after the faulty one in execution order | fresh | undo and redo the suffix |
| Message closure | closure over messages and shared-state reads | fresh | undo and redo the closure |
| Fact closure | Phase 1's fact policy, told the corrupted facts | fresh | undo and redo the closure |
| Memoized replay | units whose input fingerprint changed | fresh | reconcile |
| **Delta recovery** | units whose input fingerprint changed | patch against the previous plan | reconcile |
| Always-verify | prevention baseline from Phase 1 | | |

Delta recovery is the mechanism under test. It is told only the faulty unit. It re-runs that unit,
diffs the new output against the old one to learn which facts changed, asks the planner for a patch
that keeps unaffected steps verbatim, and re-executes an executor only when its step, its cited fact
values or the state it reads changed. Soundness comes from the fingerprint check, the saving from
pinning the plan, and the reduction in side effects from reconciliation.

## State

`JournaledEnvironment` keeps, for every KV key and file, the chain of versions with their writer and
the readers of each version. Payments carry their writer and are refunded one at a time. Email is
append-only. Restore is per version, not per snapshot, so a later write by someone else survives.

After a fault, other actors may have written. For each key the workflow wrote, recovery ends in one of
three outcomes: *rolled back*, *kept* (a later independent write stands), or *conflict* (recovery and
the other writer want different values; nothing is overwritten and the conflict is reported). A reader
outside the workflow that read a faulty version is reported as escaped taint.

A SQLite-backed store holds the same state on disk. It is restored either from the write log or from a
whole-database snapshot, which is what a container or VM checkpoint gives; we compare restore time,
storage and lost concurrent writes.

## Evaluation

- Development: task seeds 0–1, the 176-run matrix from Phase 1. Held out: task seeds 2–3, run once at
  the end.
- Added faults: timeout (research, plan, executor) and source-level faults (the source document is
  wrong, so re-running the researcher reproduces the fault).
- Every method starts from the same faulty run and the same journal. Re-executed calls draw from a
  salted response cache: sample *k* of a prompt is shared by all methods and recorded, so the tables
  replay without an API key.
- Measures: state correct after recovery, required emails present, wrong emails and unauthorized
  actions remaining, duplicate emails, refunds, re-executed units and tokens, recorded latency, units
  retained, reused results that are wrong, journal and dependency bytes; under drift, concurrent
  writes lost, overwritten silently, and conflicts reported.

## Milestones

| # | Milestone | Check | Status |
|---|---|---|---|
| 1 | Journaled state: versions, readers, suspend / redo / undo, targeted refunds | Scripted overwrite, delete and re-create cases reach the reference state and keep unrelated later writes | done 12/01 (`env/journal.py`, `tests/test_journal.py`) |
| 2 | Recovery engine and the methods above, on the mock model | Every method recovers every development fault to a passing state; reused results pass the checker | done 12/01 (`recovery/engine.py`, `tests/test_recovery.py`) |
| 3 | Phase 2 driver; development matrix replayed from the Phase 1 cache | No cache miss for the methods that need no new prompt; tables regenerate | done 12/01 (`experiments/run_phase2.py`, `phase2_analysis.py`) |
| 4 | Changed environment: external writers, conflicts, escaped taint | No independent later write is lost; every conflict is reported | done 12/01 (`recovery/drift.py`, `experiments/run_drift.py`, `tests/test_drift.py`) |
| 5 | SQLite store; write-log restore against whole-database snapshot | Restore time and storage against state size | done 12/01 (`env/sqlite_store.py`, `experiments/bench_restore.py`); a real container checkpoint is not measured (Docker daemon not running) |
| 6 | Timeouts and source-level faults | Each new fault is injected and recovered on the mock model | done 12/01 (`faults/injector.py`, `tests/test_new_faults.py`) |
| 7 | Live runs on Claude: development seeds, then held-out seeds 2–3, three samples | Wrong reuse on researcher faults below the 4–12% Phase 1 measured | needs API key; delta recovery has no real-model number until then |
| 8 | Analysis, figures, final report (4–6 pages), README | Numbers in the report are checked against the result files by a test | in progress: `report/final/main.tex` has the introduction, setting, design, implementation, changed-environment evaluation, experience and related work (citations verified 12/01); the evaluation of recovery itself waits for milestone 7 |

## Working notes (12/01, 23:50; the loop was stopped here at the user's request)

**State.** Nothing is committed or pushed; all work is in the working tree of branch
`phase2/selective-recovery`. 143 tests pass. The Phase 1 replay still matches the committed results
column for column.

**Model access.** The user approved Claude Haiku 5.5 through the Anthropic API with a $10 cap
(12/01). The key is read at run time by `../phase2_runs/withkey.sh <command>` (it sets
`ANTHROPIC_API_KEY` from the user's key file; no key is stored in this repository). Spent so far:
about $0.01 (one test call and the pilot below). `run_phase2.py --cap-usd N` stops a run's model calls
at N dollars; the live script's default is $4 per step, so set `CAP_USD` to keep the total under $10
(suggested: dev 3.5, dev_repeats 1, heldout 4, drift 0.5).

**Pilot on the real model** (`../phase2_runs/pilot1`: procurement-0, 11 faults, one sample, 27 model
calls). All three methods recover 11 of 11.

| Method | Cost (tokens over a clean run) | Units re-executed | Model time |
|---|---|---|---|
| restart | 0.98 | 10.0 | 30.2 s |
| memo | 0.62 | 5.5 | 18.7 s |
| delta | 0.39 | 2.3 | 6.6 s |

With the pinned variants on the same task (`../phase2_runs/pilot2`, no new model call needed):
memo+pin costs 0.42 (13.7 s), and delta+pin is identical to delta, because the patches already keep
unaffected steps verbatim. Weighted by price, restart 0.96, memo 0.61, memo+pin 0.46, delta 0.30.

The planner follows the patch contract: it replaces exactly the steps a corrected fact reaches,
returns an empty patch when nothing changes, removes fabricated and injected steps, and was not misled
by the instruction injected into the plan it was repairing. A patch costs 3,000 to 4,000 tokens, mostly
input (the previous plan), against 2,840 for a fresh plan, mostly output; `cost_price` in
`recovery.csv` weights generated tokens five to one, as the price list does.

**Pinning** (`recovery/pinning.py`, methods `memo+pin` and `delta+pin`). On the borrowed real samples
(76 propagated cases), pinning a fresh re-plan cuts memoized replay from 0.73 to 0.54 of a clean run
with no wrong reuse. The first version pinned on the step alone and brought back a wrong result in
procurement-0 / research.fabricated.1: the faulty plan kept the payment step's fields but its note told
the executor to hold, and the executor wrote a hold notice. A step is now pinned only if its previous
executor's call is the action the step states. Not yet decided: whether delta recovery pins by default
(measure `delta` against `delta+pin` and `memo+pin` on the development seeds first).

**Fixed 12/01 23:53–23:55, each with a regression test (150 tests pass): items 1, 2, 4, 6, 7 and 8
below. Still open: item 3 (ledger reads are not pinned) and item 5 (the order of a patched plan).
None of the offline or drift results has been re-run since these fixes.**

**Independent review, handed back 12/01 23:5x: eight confirmed defects.** Repro
scripts were left in the session scratchpad (`review/h1_h2.py`, `h3_h4.py`, `h5_h7.py`, `h8_patch.py`),
which is not durable; each item below says enough to rebuild its test. Line numbers are approximate.
Fix all of them, each with a regression test, before the full live runs.

1. `recovery/engine.py`, `recover()`, the `fix` loop: `env._write("oracle", ...)` silently overwrites an
   outside update of the same document made after the faulty run (procurement-0, source wrong_value,
   then `ext:catalog` appends a line; after delta the last writer is `oracle`, the update is gone, no
   conflict). The fix has to go through the conflict rules, or be applied to what the run read.
2. `env/journal.py`, `recovery_write`: with `base=None`, an outside value written *before* the run
   counts as written since, so the write is skipped as a conflict (`ext:ops` sets `order/total` before
   the run, executor timeout on s3: restart and delta both end with the old value and `kv_wrong 1`).
   "Since the run" needs the run's first sequence number, not only `base`.
3. `env/journal.py`, `recovery_read`: ledger reads are not pinned. An outside payment after the run
   changes a ledger reader's input, so it is re-executed and its new email lists the outside payment.
4. `env/journal.py`, `reads_of` and `recovery_read`: a first read that found nothing is not pinned
   (its version is None), so an outside write of that key after the run changes the reader's input.
5. `agents/agents.py`, `diff_plan` / `apply_patch`: the patched plan keeps the previous order and
   appends new steps, so old `[s1: a=2]`, new `[s1: a=1, s2: a=2]` patches to `[s1: a=2, s2: a=1]`. On
   random plans this was the only source of state differences for delta (restart, suffix and memo had
   none in 41,824 recoveries). Decide the order a patch implies and test the round trip on random plans.
6. `recovery/effects.py`, `_same_value` and the email comparison: only the first token of a value is
   compared (`"10 20"` equals `"10 30"`), and whole-number amounts are not seen at all
   (`"Total: 2271"` equals `"Total: 2272"`). Both make a changed effect look unchanged, which is the
   unsafe direction: a needed correction would not be sent.
7. `env/sqlite_store.py`, `write_many`: resets every key the writer ever wrote (after
   `write("ext:tenant", "kv:a", ...)`, `write("exec:s1", "kv:a", ...)`, a `write_many` by `ext:tenant` of
   another key puts `kv:a` back to the tenant's value). Used by the benchmark only.
8. `trace/fingerprint.py`, `exec_inputs`: ignores the order of `reads_state`, which the prompt keeps.

Unconfirmed: `recovery_withdraw` ignores `on_conflict`; two writers of one key plus a later outside
write report a conflict for the intermediate write; `escaped_taint` omits outside readers of a fixed
source document; converged against conflict is exact string equality; a source wrong_value fault can
be a no-op (`_scale("2", 0.8)`).

Held up under 51,072 recoveries of the standard matrix and 43,776 drift recoveries: recovery never
modifies the faulty run, no faulty-run version stays live unless redone, refunds are never doubled,
repeated recoveries are independent, `from_dict` and the SQLite store round-trip, outside payments are
never refunded.

Items 1 to 4 concern outside writes; the drift numbers above were measured before these fixes, with
outside writes made after the run to keys the run had written, which is the case that works. Re-run
`run_drift.py` after fixing. Item 6 can change which emails count as duplicates: re-run the offline
results too.

**Next, in order.**
1. Fix items 3 and 5 above, with tests; look at the five unconfirmed points; then re-run
   `experiments/run_phase2_offline.sh` and compare with the tables above (item 6 changes which emails
   count as repeated, items 1, 2 and 4 the drift accounting).
2. Development seeds, live: `METHODS=restart,suffix,message,fact,memo,memo+pin,delta,delta+pin,delta-naive,restart+reconcile CAP_USD=3.5 ../phase2_runs/withkey.sh bash experiments/run_phase2_live.sh /abs/dir`
   (or its steps one at a time). Tune only on these seeds; then freeze the code.
3. Held-out seeds 2–3, once.
4. Import the result directories under `results/phase2_*`, run `make_report_numbers.py` and
   `make_phase2_figures.py`, and write the report sections marked `\pending{...}`.
5. README Phase 2 section, the test that `numbers.tex` matches the result files, the resume brief.

**Report.** `report/final/main.tex` (5 pages so far; build with `tectonic -X compile main.tex`):
introduction, setting, design, implementation, changed-environment evaluation, experience and related
work are written; citations were verified against primary sources on 12/01. Numbers are macros in
`numbers.tex`, written by `experiments/make_report_numbers.py`.

**Local model.** Qwen2.5-3B (llama.cpp, schema-constrained, temperature 0) fails all 8 clean
development runs, so it cannot be the subject of a recovery experiment. The client (`--llm local`)
stays; it is the only one with control over temperature and seed.
