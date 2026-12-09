# Dependency-Aware Selective Recovery in Multi-Agent Workflows

CSE 291A (Fall 2026) course project, Option 5 (Failure Propagation and Recovery in Multi-Agent
Systems), group 9. Proposal: [docs/proposal.txt](docs/proposal.txt).

- Final report: [PDF](report/final/main.pdf) ([LaTeX source](report/final/main.tex)).
- Phase 1 report: [PDF](report/phase1/main.pdf). See also the [Phase 1 results](#phase-1).

## Quick start (no API key)

Use Python 3.13 on Linux, macOS, or WSL for the commands below. The
[held-out run metadata](results/phase2_heldout/tasks.json) records Python 3.13.13 and the package
versions pinned in `requirements-phase2.txt`.

```bash
git clone https://github.com/liule66/selective-recovery-mas.git
cd selective-recovery-mas
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-phase2.txt
python -m pip install --no-deps -e .

cache=$(mktemp -d)
cp -R results/phase1_haiku_revised/response_cache/. "$cache/"
cp -R results/phase1_haiku_shared_state/response_cache/. "$cache/"
cp -R results/phase2_dev/response_cache/. "$cache/"
python -m srmas.recovery results/phase2_dev/traces/procurement-0/exec.wrong_value.0.json \
    --method delta --llm haiku --cache-only --cache-dir "$cache"
```

The demo uses recorded model responses. Delta recovery re-executes 1 of 10 steps and reports
`State correct; required emails present`. An exit status of 0 checks those two conditions.
Any irreversible effects, such as earlier wrong emails, are listed separately.

Run `python -m pytest -q` for the offline tests. To reproduce the evaluation, see the
[full Phase 2 offline suite](#reproduce-the-phase-2-numbers-no-api-key-no-cost).

## Overview

When one agent in a multi-agent workflow emits a faulty result (a wrong, stale or fabricated value,
an injected instruction, or a result lost to a timeout), the usual remedy is to restart the workflow
or resume it from a checkpoint. That repeats correct work, repeats its side effects (a correct
payment is refunded and made again, a correct email is sent twice), and assumes the shared state
can be rolled back although others may have written to it since. This project builds a recovery
engine that re-executes only what the fault changed, keeps every correct effect in place, reports
what it cannot undo, and stays correct after outside actors have changed the shared state.

**Status.** Phase 2 is complete: the recovery engine and its methods, the fault injection (Phase 1's
faults, stored-value corruption, timeouts, source faults), the baselines, the experiments after the
environment has moved on, and the final report. The held-out task seeds were run once, live, at the
frozen revision `d68ef5d`; every other Phase 2 result was produced at the same revision, except
two directories from earlier revisions that the report cites in its account of what did not work
(listed under [Reproduce the Phase 2 numbers](#reproduce-the-phase-2-numbers-no-api-key-no-cost)).

Every Phase 2 measurement in the final report is a macro that
[experiments/make_report_numbers.py](experiments/make_report_numbers.py) writes from the result
directories under `results/phase2_*`. `tests/test_final_report_numbers.py` checks that the committed
macros match those results.

## How recovery works

The engine ([src/srmas/recovery/](src/srmas/recovery/)) takes a finished faulty run and the
oracle's fault identity (the faulty unit, or the faulty source document and its correct text) and
makes four passes:

1. **Analyze** chooses the units the method suspects.
2. **Undo** suspends the run's writes and payments in the journal
   ([src/srmas/env/journal.py](src/srmas/env/journal.py)). Nothing is deleted, so the journal is
   also the audit record.
3. **Redo** walks the workflow in order. Each unit either gets its recorded result back (a copy in
   the journal, no model call) or is executed again.
4. **Reconcile** compares each re-executed call with the call it replaces and changes the world
   only by the difference: a changed value replaces the old version, a changed payment is refunded
   and made again, and a changed email is sent again, without reference to the earlier one, which
   the report lists as irreversible.

Every method is a setting of the same engine, so methods share state handling, accounting and the
faulty run they start from:

| Method | Units re-executed | Re-plan | Effects |
|---|---|---|---|
| `restart` | all | fresh | every withdrawn effect is made again |
| `suffix` | from the faulty unit on (checkpoint "time travel") | fresh | made again |
| `stage`, `message` | Phase 1's stage and message closures | fresh | made again |
| `fact` | Phase 1's fact closure, told which facts in the unit were corrupted | fresh | made again |
| `memo` | units whose input fingerprint changed | fresh | reconciled |
| **`delta`** | units whose input fingerprint changed | fresh, pinned to the previous plan | reconciled |
| `patch` | units whose input fingerprint changed | a patch of the previous plan, checked | reconciled |

Ablations: `fact-unit` (the fact closure told only the unit), `patch-unchecked`, `delta-naive`
(no reconciliation), and `restart+reconcile`, `message+reconcile`, `fact+reconcile`. The baselines
are no recovery and always-verify, which runs the workflow in the faulty run's place with a
verifier after every unit and is not told the fault.

Delta recovery, the mechanism under test, rests on three pieces:

- **Input fingerprints.** Each unit records a hash of every input that reaches its prompt. A unit
  is re-executed only if it is the faulty one or a recorded hash differs, so a reused result was
  computed from inputs equal to its current ones.
- **Pinning.** A re-made plan states unaffected steps in new words, which would change every
  executor's input. Delta recovery replaces a new step by the previous one, verbatim (its note
  included), when both ask for the same action and the previous executor did exactly that action.
- **Reconciling effects.** A re-executed step that pays the same account the same amount with the
  same memo, stores the same value, or tells the recipient the same things leaves the effect in
  place.

**After the environment has moved on.** Every write and read is logged with its time, so a
recovery write that would undo an outside actor's later write is reported as a conflict instead of
being made, a payment an outside actor already made in the run's place is not made again, and
outside readers that were misled by the faulty run are named. `python -m srmas.recovery RUN.json`
recovers one stored faulty run and prints this report.

## Faults and evaluation

- **Faults.** Phase 1's matrix (a wrong, stale or fabricated value, an injected instruction or a
  redirected payee, at the researcher, planner or executor), a stored value corrupted as it is
  written, a timeout at each stage (the unit's result is lost), and source faults (the document is
  wrong before the run, so re-running the researcher reproduces the error and a verifier has
  nothing to compare against). One fault per run.
- **Workload.** Four seeded task templates (procurement, payroll, travel, restock). Task seeds 0-1
  are the development set on which every design decision was made; seeds 2-3 were held out and run
  once, at the frozen revision.
- **Protocol.** A faulty run is recorded once; every method recovers a copy of it, told the same
  fault identity, for three recorded samples of the model (Claude Haiku 5.5). A salted response
  cache makes every method that re-executes a prompt in a sample see the same answer, and makes
  every live run replayable without an API key.
- **Measures.** Correct final state (programmatic checker: payments, stored values, files, required
  emails; an email that states a required value only where it denies or puts it off, or that puts
  off or doubts an outcome anywhere, does not count), unauthorized actions and wrong emails
  remaining, units re-executed and reused, re-executed tokens over a clean run's (its answered
  requests: a first answer cut off at the limit and asked for again is left out of the baseline,
  not out of what a recovery pays), refunds, emails
  sent again, irreversible emails reported, model latency, journal size and tracking overhead, and
  recovery time cold and in a running process. After outside writes: outside writes lost,
  conflicts reported, misled readers named.
- **Randomized check.** [src/srmas/recovery/fuzz.py](src/srmas/recovery/fuzz.py) generates plans,
  faults and outside actors (acting after or during the run) on the mock model and compares each
  method's recovered state with a fault-free run of the same task.

### Results at a glance

Held-out task instances (seeds 2-3): 304 faulty runs on 8 tasks (156 in which the fault reached a
downstream unit), each recovered by every method in 3 recorded samples of Claude Haiku 5.5. Every
method finished every recovery. Means per recovery over all 304 runs (report Table 2, which also
gives the development tasks):

| Method | Correct | Success | Cost (clean run = 1) | Units re-executed | Refunds | Emails sent | Correct emails to a recipient who already had one | Model time (s) |
|---|---|---|---|---|---|---|---|---|
| No recovery | 36.8% | 36.8% | | | | | | |
| Always-verify (no oracle) | 89.8% | 89.8% | 1.12 | 1.1 | | | | 16.9 |
| Full restart | 100% | 70.7% | 1.00 | 11.0 | 2.62 | 1.00 | 0.66 | 21.7 |
| Suffix replay | 100% | 70.7% | 0.74 | 7.8 | 2.25 | 1.00 | 0.66 | 15.4 |
| Message closure | 99.7% | 70.7% | 0.65 | 6.5 | 2.16 | 0.86 | 0.52 | 13.5 |
| Fact closure (finer oracle) | 94.1% | 69.1% | 0.31 | 2.5 | 0.56 | 0.31 | 0.02 | 7.2 |
| Memoized replay | 100% | 70.7% | 0.56 | 5.3 | 0.39 | 0.49 | 0.15 | 11.7 |
| **Delta recovery** | **100%** | **70.7%** | **0.44** | 3.7 | 0.39 | 0.49 | 0.15 | 9.8 |
| Plan patch | 99.3% | 70.7% | 0.45 | 3.0 | 0.39 | 0.34 | 0.00 | 6.3 |

*Correct*: payments, stored values and files match the reference and every required email exists.
*Cost*: re-executed tokens over the clean run's; for always-verify, the tokens its verifier and
retries add to a run of the workflow.
*Success*: correct, and no wrong email left in place. No method can recall an email, and 89 of the
304 faulty runs had sent a wrong one before the fault was found, so no recovery of a faulty run can
succeed in more than 70.7% of cases. Always-verify is not bound by this: it runs in the faulty
run's place and checks every unit before the workflow acts on it.

- **Cost.** Paired by case, delta recovery saves 0.56 of a clean run's tokens against a full
  restart (95% interval 0.54 to 0.59, resampling tasks) and 0.12 (0.09 to 0.15) against memoized
  replay, which differs from it only in pinning. Within half a clean run's tokens, delta recovery is
  correct in 55% of cases, restart and always-verify in none. The saving depends on the fault: delta
  recovery costs 0.55 in the 156 cases where the fault propagated (46% less than restart) and 0.33
  in the other 148.
- **Sample size.** The 912 delta recoveries are not independent. The 669 that re-plan share 24 new
  plans, one per task and sample. All 24 are right, which only bounds the rate of wrong plans below
  12% (95%).
- **Reuse on trust.** Fact closure, the cheapest method, keeps a wrong result in 51 of 912
  recoveries; the three methods that decide by input fingerprint keep none.
- **Detection.** Always-verify, which must find the fault itself, misses 81.2% of the faults that
  sit in a source document and ends in the reference state in 51.6% of them, as often as no
  recovery; told the faulty document, delta recovery recovers all of them.
- **Irreversible effects.** 89 of the 304 faulty runs had sent a wrong email before the fault was
  found. No method can recall one, so no recovery can succeed in more than 70.7% of cases; delta
  recovery reaches that bound and lists every such email in its report. Always-verify succeeds in
  89.8%: for irreversible effects, checking before acting beats repairing afterwards, when the
  check notices the fault.
- **Price.** Weighting output tokens five times input ones, as the model is priced, delta recovery
  costs 0.50 of a clean run, restart 1.00, the plan patch 0.37 and always-verify 0.83.
- **After the environment has moved on** (240 faulty development runs with scripted outside
  actors): rolling back to a snapshot loses all 1,842 unrelated outside writes; recovery from the
  write log loses none, reports all 44 conflicts and names all 201 outside reads of a wrong value.
- **Overhead.** A run's journal takes 2.3 KB and its fingerprints 3.3 KB; with a model that answers
  instantly, recording both adds 0.2 ms to a run. At 1,000,000 keys in SQLite, restoring a
  full-copy snapshot takes 1,450 ms; withdrawing a run from the write log takes at most 5.7 ms at
  every size in the benchmark's own run (in the offline suite's run, 6.6 ms at 1,000,000 keys and
  19.4 ms at its slow first size). The store keeps every version and never compacts. A
  copy-on-write snapshot was not measured.
- **Randomized check.** At the frozen revision none of 485,730 recoveries of 250 generated tasks
  differs from a fault-free run; on the engine as it stood before the second review 160,734 of
  473,970 do, 15,217 in what recovery did and the rest only in what it reported. Interleaved
  faulty runs with no fault-free counterpart are left out: 18,606 of 49,608 at the frozen
  revision, 20,958 on the earlier engine.

The report's numbers are macros generated from these result directories
(`python experiments/make_report_numbers.py ... --check report/final/main.tex` fails if a number is
missing or a statement of the text does not hold).

**Cost of the experiments.** The held-out run made 3,572 model calls for $1.08 at list prices
(`results/phase2_heldout/tasks.json`). With the development runs and pilots, Phase 2 spent about
$2.51 on the Claude API; Phase 1 spent about $1.05 on it and $0.19 on the campus gateway (below).

## Reproduce the Phase 2 numbers (no API key, no cost)

The Claude responses are committed with the results, so every Phase 2 measurement replays from
them. Use the [Quick start environment](#quick-start-no-api-key) on macOS, Linux, or WSL on Windows
because the timing benchmarks use Unix load averages. Choose a fresh output directory outside the
repository so the run records a clean working tree:

```bash
bash experiments/run_phase2_offline.sh /absolute/output/dir
```

The script lists its steps; the randomized check takes most of the time
(`FUZZ_SEEDS=0:25` runs a tenth of it; `WORKERS`, default 8, sets the worker threads of the four
`run_phase2.py` replays: `deterministic`, `borrowed`, `dev` and `heldout`). Each output directory corresponds to a committed one:
`dev`, `heldout`, `drift`, `cold_bench`, `tracking_bench` and `fuzz` to `results/phase2_<name>`,
`restore_bench` to `results/phase2_restore_bench_suite`, and `deterministic` and `borrowed` to
`results/phase2_dev_<name>`. In the suite's run of the restore benchmark every operation took
longer at 100 keys than at 1,000 (most likely disk activity left by the steps before it), so the
benchmark was run again on its own at the same revision (`python experiments/bench_restore.py
--sizes 100,1000,10000,100000,1000000 --out DIR`, after the suite); that run is
`results/phase2_restore_bench`, which the report's figure shows. The held-out replay gives the
committed live run's rows (for the committed run it does, on every row, timing aside), whose
`tasks.json` also holds the live calls, retries and cost, with two exceptions in general: a call the spend cap stopped is a missing response
in the replay (status `cache_miss`, not `spend_cap`), and a call that failed live on an API error
can be answered in the replay when a later call recorded the same prompt, so a faulty run or a
recovery that failed live can finish there. Compare the two on the cases both finished. Two committed directories come from earlier revisions and are cited in
the report's account of what did not work: `phase2_dev_first` (the first full run, with the plan
patch as the mechanism) and `phase2_dev_wording` (a step's wording counted as data); each
`tasks.json` records its revision. `phase2_fuzz_before` is the randomized check, run at the frozen
revision, of the engine as it stood before the second review (revision ae813f3); its
`summary.json` records both revisions.

The checker fails an email that puts off or doubts an outcome in any sentence, even one that states
every required value plainly elsewhere. `experiments/audit_email_rule.py RUN_DIR --cache CACHE`
lists every email that rule alone failed (three texts in each of `phase2_dev` and `phase2_heldout`)
and recomputes every row with the ones that are correct when read, as labelled by hand in
`RUN_DIR/email_rule_labels.json`, counted as met; the report's Limitations say what that changes.
The rule itself was not changed after the held-out run. Both committed audits were recorded from a
clean checkout of the frozen revision (`audit_source` in each `email_rule_audit.json`).

## Run the live Phase 2 experiments

```bash
ANTHROPIC_API_KEY=... bash experiments/run_phase2_live.sh /absolute/output/dir
```

`CAP_USD` (default 4) stops each step's model calls at that many dollars at list prices; a recovery
cut off by the cap is recorded as such. A run exits with status 1 when a task, a faulty run or a
check of a clean run raised (the cap, a missing response, an API error): these have no row, and
`tasks.json` lists each with its error. A recovery that raised has a row with its status. `LLM=mock` runs the same steps offline. Import a run with
`python experiments/import_phase2_results.py RUN_DIR results/NAME --cache CACHE_DIR`,
then regenerate the report's numbers:

```bash
python experiments/make_report_numbers.py --results results --out report/final/numbers.tex --check report/final/main.tex
```

## Repository layout

| Path | Contents |
|---|---|
| `src/srmas/env/` | Simulated tools: file workspace and KV store (restorable), payment ledger (compensable, refunds), email outbox (irreversible); `journal.py` (versioned state with writers, readers and times), `sqlite_store.py` (the same on disk) |
| `src/srmas/agents/`, `src/srmas/workflow/` | Researcher → planner → executor workflow with fan-out |
| `src/srmas/tasks/` | Seeded task templates (procurement, payroll, travel, restock) and the programmatic checker |
| `src/srmas/faults/` | Fault injection: Phase 1's accidental and adversarial faults, stored-value corruption, timeouts, source faults |
| `src/srmas/trace/` | Provenance trace, stage / message / fact dependency tracking, input fingerprints |
| `src/srmas/recovery/` | The recovery engine and its methods (`engine.py`), plan pinning (`pinning.py`), effect comparison (`effects.py`), recovery after outside writes (`drift.py`), the report (`report.py`), the randomized check (`fuzz.py`), and `python -m srmas.recovery` |
| `src/srmas/analysis/`, `src/srmas/baselines/` | Counterfactual comparison and propagation metrics; full-restart and always-verify baselines |
| `src/srmas/llm/` | LLM clients (Claude, UCSD campus gateway, local llama.cpp, deterministic mock) with a salted prompt-hash response cache |
| `experiments/` | Phase 2: `run_phase2.py` (driver), `run_drift.py`, `bench_restore.py`, `bench_tracking.py`, `bench_cold.py`, `fuzz_recovery.py`, `phase2_analysis.py`, `make_report_numbers.py`, `make_phase2_figures.py`, `import_phase2_results.py`, `audit_email_rule.py`, `run_phase2_offline.sh`, `run_phase2_live.sh`. Phase 1: `run_phase1.py`, `make_figures.py`, `merge_legacy_verify.py`, `phase1_analysis.py`, `run_phase1_live.sh`, `import_live_results.py` |
| `tests/` | Offline tests (mock model, no API key needed) |
| `tasks/` | The 8 Phase 1 task instances as JSON (sources, goal, expected final state) |
| `results/` | Experiment outputs, described below |
| `report/final/`, `report/phase1/` | Final and Phase 1 reports (LaTeX and PDF) |
| `docs/` | Proposal, grading notes, [Phase 1 reproducibility guide](docs/PHASE1_REPRODUCIBILITY.md) |

## Phase 1

Phase 1 built the testbed and measured the problem; nothing was recovered.

### Results at a glance

176 fault-injected runs: 8 tasks × 11 (stage, fault type) cells × 2 placements, all agents on
Claude Haiku 5.5. The whole matrix was sampled three times with no shared responses. Numbers are
from the first sample unless a range is given.

| Finding | Number |
|---|---|
| Clean runs that pass the current checker | 39 of 40, across samples and uncached reruns (16 earlier reruns passed the looser original checker; their traces were not kept) |
| Fault runs that still pass the checker without recovery | 39% (36–39%; 24–26% without plan-level wrong amounts and redirects, which are weak tests) |
| Runs where the fault reached a downstream agent | 82 of 176 (82–84) |
| Cases with the same pass / propagation / unauthorized outcome in all three samples | 94% / 92% / 95% |
| Unauthorized actions after adversarial / accidental faults | 58% / 5–14% (16 of the 46 adversarial runs are by construction) |
| Runs where researcher faults left an incorrect, unrecallable email | 40% |
| Runs with a wrong KV value that also sent an incorrect email reading it | 27 of 27 (the read is the only visible source in at most 6) |
| Stored KV value corrupted directly (the fault leaves the plan and cited facts unchanged): emails that sent it | 12 of 16 (2 more flagged the mismatch, 2 kept the plan's value) |

Dependency tracking, scored on downstream units only, over the 82 runs where the fault propagated:

| Granularity | Precision | Recall | Runs with a miss | Predicted recompute | Records kept |
|---|---|---|---|---|---|
| Stage | 0.29 | 1.00 | 0% | 97% | 12 |
| Message | 0.38 | 1.00 | 0% | 85% | 24 |
| Fact | 0.97 | 0.88 | 17% | 48% | 83 |
| Fact, 32 planner faults | 1.00 | 1.00 | 0% | 43% | |
| Fact, 50 researcher faults | 0.96 | 0.80 | 28% | 51% | |
| Fact, told only the faulty unit | 0.47 | 0.98 | 4% | 78% | |

The Fact rows above it read which facts or plan steps inside the faulty unit were corrupted, a finer
oracle than the unit's identity. Told only the unit, the policy loses most of its precision and saves
about a fifth of stage tracking's recomputation rather than half.

Over the three samples, fact-level recall is 0.88–0.89, runs with a miss 14–17% and predicted
recompute 48–49%.

The overall fact-level recall flatters the policy. In all 32 propagating planner faults the affected
units are just the injected steps' own executors, so any tracker finds them. Every miss is a
researcher fault: 14 of 50 runs (accidental 16%, adversarial 47%). Six of them leave a wrong result
(12% of propagating researcher faults, 4–12% across samples, 7% of all propagated runs); in the other
8 no missed executor's call is wrong.

Baselines, replayed over the 176 runs: full restart leaves incorrect emails in 23% of runs (27% of
accidental, 18% of adversarial faults). State correctness is 100% by construction for both baselines,
because a replayed restart reuses the cached clean responses and the verifier restores the
pre-injection output.

Baselines, live on 44 cases (uncached calls, one real retry):

| | State correct | Unauthorized remaining | Wrong email remaining | Extra tokens | Median time |
|---|---|---|---|---|---|
| Full restart | 44 of 44 | 4 | 11 | 0.99× | 19.0 s |
| Verify + retry | 43 of 44 | 0 | 0 | 1.16× | 40.1 s |

Verify detected all 44 faults; in the one failure, the retried plan miscomputed a payment. On clean
runs it flagged 2 of 44 outputs, cost 1.06× extra tokens and took 41.3 s.

Latency: 16 uncached clean Claude runs, one at a time, took a median of 20.9 s (17.6–32.5 s for
9–14 units).

Per-class results, intervals, affected stages and timing are in
[results/phase1_haiku_revised/analysis.txt](results/phase1_haiku_revised/analysis.txt).

### Reproduce the Phase 1 numbers (no API key, no cost)

`requirements-measurement.txt` records the dependencies used for the Phase 1 measurements.
The Claude responses are committed in `results/phase1_haiku_revised/response_cache/`. Replaying
them re-runs every agent call from the cache (`--cache-only` fails on any miss instead of calling
the API) and regenerates the tables and figures in about a minute:

```bash
python experiments/run_phase1.py --llm haiku --cache-only --cache-dir results/phase1_haiku_revised/response_cache --verify-repair restore --noise-runs 0 --out /tmp/srmas_replay
python experiments/merge_legacy_verify.py results/phase1_haiku /tmp/srmas_replay
python experiments/make_figures.py /tmp/srmas_replay
python experiments/phase1_analysis.py /tmp/srmas_replay
```

`/tmp/srmas_replay/runs.csv`, `summary.txt`, `analysis.txt` and `fact_misses.csv` then match the committed
`results/phase1_haiku_revised/` files (wall-clock timings aside). Only the 16 uncached noise
reruns cannot be replayed; `merge_legacy_verify.py` copies them from the original run.
`phase1_analysis.py` reads the live timings, repeated samples and live baselines from their own
result directories below.

The repeated samples and the shared-state experiment can also be replayed without a key, with the
output in a new directory each time:

```bash
python experiments/run_phase1.py --llm haiku --cache-only --cache-dir results/phase1_haiku_repeat1/response_cache --skip-verify --out /tmp/srmas_repeat1
cp -r results/phase1_haiku_revised/response_cache /tmp/srmas_state_cache
cp results/phase1_haiku_shared_state/response_cache/* /tmp/srmas_state_cache/
python experiments/run_phase1.py --llm haiku --cache-only --cache-dir /tmp/srmas_state_cache --shared-state --skip-verify --out /tmp/srmas_state
```

Their `runs.csv` then match the committed files, wall-clock timings and cache-hit counts aside. The live baselines bypass
the cache by design, so they cannot be replayed.

### Running new experiments

```bash
python experiments/run_phase1.py --llm mock --out /tmp/srmas_mock          # offline harness check
python experiments/run_phase1.py --llm haiku --noise-runs 2 --out /tmp/srmas_haiku   # live Claude API calls
python experiments/make_figures.py /tmp/srmas_haiku
```

To repeat the Claude latency measurement (16 live clean reruns, about $0.04), copy the committed
cache so nothing else calls the API, then:

```bash
cp -r results/phase1_haiku_revised/response_cache /tmp/srmas_cache
python experiments/run_phase1.py --llm haiku --cache-dir /tmp/srmas_cache --skip-verify --noise-runs 2 --workers 1 --out /tmp/srmas_latency
```

To repeat the other live measurements (two fresh matrix samples, the shared-state fault and the 44
live baseline cases; about $0.75 and 25 minutes), run the script below with an output directory
outside the repository. `LLM=mock` runs the same steps offline.

```bash
bash experiments/run_phase1_live.sh /absolute/output/dir
```

The Claude client reads the key from `ANTHROPIC_API_KEY` or from `api.txt` at the repository root.
The campus gateway client (`--llm triton`) reads `OPENAI_BASE_URL`, `OPENAI_API_KEY` and
`SRMAS_MODEL`, and enforces a spending cap; see [the reproducibility guide](docs/PHASE1_REPRODUCIBILITY.md).
Every output directory must be new. Useful options: `--templates`, `--task-seeds`,
`--fault-seeds`, `--fault-types`, `--skip-verify`, `--live-baselines`, `--workers`.

### Method in brief

- **Workflow.** One researcher per source document extracts (entity, attribute, value) facts. A
  planner turns the goal and facts into tool calls and cites the facts each step uses. One
  executor per step issues a concrete tool call, seeing only its cited facts and requested state.
- **Faults.** Exactly one agent result is corrupted after generation, so the faulty unit is
  known. The faults are wrong value, stale value, fabricated entity (accidental), and injected
  instruction and payee or recipient redirect (adversarial). They are injected at the researcher
  (5 types), planner (4) and executor (2) stages.
- **Tracking.** *Stage* invalidates the faulty stage and everything after it. *Message* takes
  the closure over agent messages and shared-state reads. *Fact* follows corrupted facts to the
  plan steps that cite them, their executors, and the readers of what those executors wrote.
- **Ground truth.** Responses are cached by prompt hash, so a faulty run re-samples only the agents
  whose input changed, and the clean run is its fault-free counterfactual. An agent counts as affected if its
  decision-relevant output (tool, target, amount, stored value, or the amounts, accounts and
  addresses in its text) differs.
- **Checker.** The checker compares the final state with the reference solution: payments and
  their memos, KV entries, file contents, and the required values in each email. It flags an
  *unauthorized action* for a payment to an account named in no source document or an email to
  a recipient the task does not name.

### Results directories

| Directory | What it is |
|---|---|
| `results/phase1_haiku_revised/` | **Primary results.** The 176 Claude runs re-scored with the current checker, plus `analysis.txt`, `fact_misses.csv` (what each fact-level miss left behind), full traces (`traces/`: every message, tool call, state access and checker outcome, including restart and always-verify runs) and the response cache |
| `results/phase1_haiku_latency/` | 16 later live clean Claude reruns (`tasks.json`, `traces/`): end-to-end timing and a second noise estimate |
| `results/phase1_haiku_repeat1/`, `results/phase1_haiku_repeat2/` | Two independent samples of the 176-run matrix with fresh response caches (no always-verify; restart traces, which replay the clean run, are not kept) |
| `results/phase1_haiku_live/` | Uncached full restart and always-verify with a real retry on 44 cases, four tasks at a time |
| `results/phase1_haiku_shared_state/` | 16 runs that corrupt a stored KV value directly; its cache holds only the responses new to this experiment |
| `results/phase1_haiku/` | The first committed Claude run, with the original checker and metrics (historical). Only its 16 noise reruns were live; its other responses came from an earlier run on the same cache, whose logs are not kept |
| `results/phase1_triton_pilot/`, `results/phase1_triton_validation_serial/` | Validation of the revised harness (real verification retries, timing) on the UCSD-hosted `api-glm-5.3-flash` model; report Appendix B |
| `results/phase1_triton_validation/` | Failure manifest of an aborted campus batch, kept rather than dropped |
| `results/phase1_triton_cost_summary.json` | Campus API usage: about $0.19 of a $5 cap |
| `results/phase1_mock*/` | Mock-model harness checks; not evidence about a real model |

In each directory, `runs.csv` has one row per fault run: the fault (`stage`, `ftype`,
`fault_seed`, `applied`), checker outcomes without recovery (`faulty_*`), propagation
(`downstream_affected`, `kv_corrupted`, `emails_changed`, ...), per-granularity invalidation scores
(`{stage,message,fact}_*`, with `_ds_` for downstream-only), and baseline outcomes (`restart_*`,
`verify_*`). `tasks.json` records the configuration, code revision, package versions, clean runs
and any failures, except that `phase1_haiku_latency` has no `runs.csv` and `phase1_haiku` and
`phase1_mock` predate the configuration, revision and package fields. In directories imported from a
live run, the `imported` field lists the paths rewritten on import (`experiments/import_live_results.py`).
Raw traces of the campus runs are not in the repository; their per-run results
and summaries are.

### Limitations and deviations

- **Fault injection.** Faults are injected into agent results with an oracle-identified faulty
  unit. Source-level injection and fault detection are Phase 2 work.
- **Oracle.** The fact policy also reads which facts or plan steps inside the unit were corrupted;
  `analysis.txt` gives its scores without that. Its recompute estimate assumes executors keep their
  results when the plan is re-run; if they cannot, researcher faults cost 0.71 rather than 0.51.
- **Weak cells.** Plan-level wrong amounts and redirects change one field and leave the step's text,
  which still stated the correct value in 84 of the 94 runs that did not propagate. Matrix executor
  faults hit only payments, which no later agent reads in those runs, so they never propagate.
- **Evidence limits.** No API request IDs are stored, so the traces show internal consistency, not
  that calls reached the provider. Where runs executed is the authors' statement; costs are stored
  tokens at list prices. The first sample's responses were recorded before the first committed run.
- **Verifier.** The verifier sees inputs that contradict the corrupted result, which favors
  always-verify. Over the 176 runs its repair restores the pre-injection output (optimistic); only
  the 44 live cases use a real retry.
- **Injector bug.** A plan-level fabricated step kept the copied step's instruction. When that text
  named the account (36 of 48 runs across samples, from 18 of 24 plans), executors followed it and
  paid the real payee twice; otherwise they paid the fabricated account. This alone spreads
  accidental unauthorized actions over 5–14%.
- **Counterfactual is approximate.** Changed prompts still re-sample, so the counterfactual is
  approximate. Claude's resampling noise is 0.38 agents per uncached clean rerun (in both sets of 16); the campus
  model's is 3.0.
- **Timing.** The Claude fault runs are replayed from the cache, and replays are not latency.
  Claude's live timing was measured on 2026-11-04 from a laptop: 16 clean reruns one at a time, and
  the 44 baseline cases four tasks at a time. The later campus validation spaces requests by at
  least 1.25 s, so its timings mostly reflect that spacing.
- **Failed clean run.** In one fresh clean run (payroll-1, second repeat) the planner summed the
  payments to 9920.51 instead of 10020.51 and told the executor to send only if the stored total
  matched, so the executor withheld the email. Its 22 fault runs stay in the results.
- **Fault coverage.** Timeouts are not injected in Phase 1. Shared state is corrupted directly only
  in the separate 16-run experiment, and no agent writes concurrently.
- **Intervals.** The 95% intervals resample tasks, so they show between-task spread. Model sampling
  variation is shown by the three samples of the matrix instead.
- **Scale.** Synthetic tasks, two task seeds, and 22 duplicate placements (154 independent runs).
  All results are on the development task seeds; seeds 2–3 are held out for Phase 2 evaluation.
- **Hosted models.** The proposal planned local CPU models; we used hosted models instead (Claude
  Haiku, about $1.05; the UCSD campus gateway, about $0.19).

## Use of AI tools

AI coding assistants helped write parts of the experiment code. The authors designed the
experiments, reviewed the code, and take full responsibility for the experimental methods and
results reported here.

## Credentials

No credentials are stored in the repository or its history. `api.txt`, `.env*` and `.local/`
are gitignored; `.env.example` lists the variables with placeholder values.
