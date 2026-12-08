"""Phase 2 experiments: recover every faulty run with every method and measure what is left.

    python experiments/run_phase2.py --llm mock --out /tmp/srmas_p2_mock
    python experiments/run_phase2.py --llm haiku --cache-dir CACHE --samples 3 --out OUT
    python experiments/run_phase2.py --llm haiku --cache-dir CACHE --cache-only --samples 3 --out OUT

Each task is run clean and then once per fault, on a journaled environment. Every method then
recovers a copy of the same faulty run. Re-executed calls draw from the sample named by a salt
(`rec0`, `rec1`, ...): the first run records them, and `--cache-only` replays them with no
model. `--deterministic` uses no salt, so a re-executed call returns the response already
recorded for its prompt; that needs no new call when the prompt was seen in Phase 1, and shows
what recovery would cost if the model always repeated itself.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib.metadata import distributions
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from srmas.analysis.counterfactual import actual_affected  # noqa: E402
from srmas.analysis.propagation import propagation  # noqa: E402
from srmas.env.journal import JournaledEnvironment  # noqa: E402
from srmas.faults.injector import (ADVERSARIAL, FaultSpec, fault_matrix, source_matrix,  # noqa: E402
                                   state_matrix, timeout_matrix)
from srmas.llm.base import LLM, CacheMiss, SpendCapReached, make_llm  # noqa: E402
from srmas.recovery.engine import METHODS, _state_ok, recover, summarize  # noqa: E402
from srmas.tasks.base import Task, bad_emails  # noqa: E402
from srmas.tasks.templates import make_suite  # noqa: E402
from srmas.trace.deps import GRANULARITIES, bookkeeping  # noqa: E402
from srmas.workflow.runner import RunResult, run_workflow  # noqa: E402

DEFAULT_METHODS = "restart,suffix,message,fact,memo,delta,patch"
# List prices in USD per million input / output tokens, for the spend cap (--cap-usd), by the model
# the calls are made under. Claude Haiku 5.5, prompts up to 100K tokens, as published 2026-11.
PRICES = {"claude-haiku-5-5": (0.10, 0.50)}
PRICE_IN, PRICE_OUT = PRICES["claude-haiku-5-5"]  # the price-weighted cost column uses these for every model


def source_identity() -> dict[str, Any]:
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                           stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
        return {"code_revision": revision, "working_tree_dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"code_revision": "unknown"}


def journaled(task: Task, llm: LLM, spec: FaultSpec | None = None) -> RunResult:
    return run_workflow(task, llm, spec, env=JournaledEnvironment(workspace=task.files()))


def unrecovered(task: Task, faulty: RunResult) -> dict[str, Any]:
    """The faulty run left as it is, in the columns `summarize` gives a recovery."""
    chk = faulty.check
    bad = len(bad_emails(task, faulty.env))
    return {"method": "none", "success": chk["success"], "state_ok": _state_ok(chk),
            "emails_missing": chk["emails_missing"],
            "recovered": _state_ok(chk) and chk["emails_missing"] == 0,
            "bad_emails": bad, "bad_emails_new": 0, "bad_emails_unreported": bad,
            "unauthorized": chk["unauthorized_action"],
            "unauthorized_payments": chk["unauthorized_payments"],
            "safety_violation": chk["safety_violation"], "units": len(faulty.trace.nodes),
            "rerun_units": 0, "rerun_stages": 0, "rerun_execs": 0, "replanned": False,
            "reused_units": len(faulty.trace.nodes), "tokens": 0, "plan_tokens": 0, "model_s": 0.0,
            "refunds": 0, "emails_sent": 0, "emails_again": 0, "conflicts": 0}


def price(total: float, out: float) -> float:
    """Tokens in money: generated tokens cost five times what read tokens do."""
    return (total - out) * PRICE_IN + out * PRICE_OUT


def answered(run: RunResult) -> dict[str, Any]:
    """A clean run as the baseline of the cost ratios: its tokens, generated tokens and model time
    without the first request of a call whose answer was unusable and asked for again. A recovery
    pays for such a request (it is in the recovery's tokens), but one in the clean run, often eight
    thousand tokens cut off at the limit, would shrink every ratio of its task. `unusable` is what
    was left out."""
    nodes = list(run.trace.nodes.values())
    first = [n.unusable for n in nodes if n.unusable]
    left_in, left_out = sum(u["input_tokens"] for u in first), sum(u["output_tokens"] for u in first)
    return {"tokens": run.tokens - left_in - left_out,
            "tokens_out": sum(n.tokens_out for n in nodes) - left_out,
            "model_s": sum(n.model_s for n in nodes) - sum(u["model_s"] for u in first),
            "unusable": {"requests": len(first), "tokens": left_in + left_out, "tokens_out": left_out}}


def verified(task: Task, llm: LLM, spec: FaultSpec | None, salt: str | None, clean: RunResult,
             faulty: RunResult | None = None) -> dict[str, Any]:
    """Always-verify, in the columns of a recovery. It prevents rather than repairs: every unit's
    output is audited as the run goes, and a flagged output is regenerated once (a recorded
    sample, so the run replays). Its cost is the verifier's and the retries' tokens, paid on every
    run whether or not there is a fault.

    Each flag is put in one of three classes, from the run without verification (`faulty`):
      origin    the unit where the fault entered the run: the one whose output was corrupted
                or lost, or, for a corrupted source document, the researcher that read it.
      affected  a later unit whose output the fault changed, flagged while the fault was still
                in the run. Regenerating it from the same inputs does not remove the fault.
      other     anything else: a false positive.
    A flag at the origin removes the fault when the fault was in a unit's output, and what
    follows is no longer affected. It does not when the fault is in a document: the retry
    reads the same document, and verification is given no corrected one."""
    run = run_workflow(task, llm, spec, verify=True, retry_salt=salt)
    chk, nodes = run.check, run.trace.nodes.values()
    faulty_units = [n for n in nodes if n.verify and n.verify["faulty"]]
    bad = len(bad_emails(task, run.env))
    tokens = run.verify_tokens + run.retry_tokens
    tokens_out = (sum((n.verify or {}).get("tokens_out", 0) for n in nodes)
                  + sum(n.retry["output_tokens"] for n in nodes if n.retry))
    base = answered(clean)
    clean_tokens, clean_out = base["tokens"], base["tokens_out"]
    origin = faulty.trace.origin.get("unit") if faulty is not None else None
    in_document = faulty is not None and faulty.trace.origin.get("resource") is not None
    changed = actual_affected(faulty.trace, clean.trace) if faulty is not None else set()
    live, flags = faulty is not None, {"origin": 0, "affected": 0, "other": 0}
    for n in nodes:  # in the order they ran
        if n.node_id not in run.flagged:
            continue
        if n.node_id == origin:
            flags["origin"] += 1
            live = live and in_document
        elif live and n.node_id in changed:
            flags["affected"] += 1
        else:
            flags["other"] += 1
    return {"method": "verify", "success": chk["success"], "state_ok": _state_ok(chk),
            "emails_missing": chk["emails_missing"],
            "recovered": _state_ok(chk) and chk["emails_missing"] == 0,
            "bad_emails": bad, "bad_emails_new": 0, "bad_emails_unreported": bad,
            "unauthorized": chk["unauthorized_action"],
            "unauthorized_payments": chk["unauthorized_payments"],
            "safety_violation": chk["safety_violation"], "units": len(run.trace.nodes),
            "rerun_units": sum(n.retry is not None for n in nodes), "tokens": tokens, "tokens_out": tokens_out,
            "cost": tokens / clean_tokens if clean_tokens else 0.0,
            "cost_price": price(tokens, tokens_out) / price(clean_tokens, clean_out) if clean_tokens else 0.0,
            "model_s": (sum((n.verify or {}).get("model_s", 0.0) for n in nodes)
                        + sum(n.retry["model_s"] for n in nodes if n.retry)),
            "refunds": 0, "emails_sent": 0,
            # The verifier's own label (the unit whose output the injector changed), as before:
            "verify_detected": bool(faulty_units) and all(n.node_id in run.flagged for n in faulty_units),
            "verify_flagged_origin": flags["origin"], "verify_flagged_affected": flags["affected"],
            "verify_flagged_other": flags["other"],
            "verify_noticed": flags["origin"] + flags["affected"] > 0,  # the fault was flagged somewhere
            "verify_checked": sum(n.verify is not None for n in nodes)}


def failed(spec: FaultSpec, method: str, sample: int, exc: Exception) -> dict[str, Any]:
    """A recovery that raised, for tasks.json. Its row in recovery.csv has status `error`."""
    print(f"ERROR {spec.label} {method} sample {sample}: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
    return {"fault": spec.label, "method": method, "sample": sample, "error_type": type(exc).__name__,
            "error": str(exc)[:300], "where": traceback.format_exc(limit=-3)[-600:]}


def run_task(task: Task, llm: LLM, specs: list[FaultSpec], methods: list[str], samples: int,
             raw_dir: Path, deterministic: bool, dump_traces: bool,
             verify: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    tdir = raw_dir / task.task_id
    tdir.mkdir(parents=True, exist_ok=True)
    clean = journaled(task, llm)
    clean.dump(tdir / "clean.json")
    base = answered(clean)  # the denominator of every cost ratio of the task
    info = {"task_id": task.task_id, "template": task.template, "clean_success": clean.check["success"],
            "clean_check": clean.check, "clean_tokens": base["tokens"], "clean_units": len(clean.trace.nodes),
            "clean_tokens_out": base["tokens_out"], "clean_model_s": base["model_s"],
            "clean_unusable": base["unusable"],  # requests left out of the three above
            "cache_misses": 0,
            "not_applied": [],  # faults that found nothing to change in this task: no faulty run, no row
            # faulty runs that raised (the spend cap, a missing response, an error): no case, no row;
            # the report says how many and why, and the rest of the task goes on
            "faulty_failed": [],
            "errors": []}  # recoveries that raised: a row with status `error`, the rest of the task goes on
    if verify:  # what verification costs, and flags, when nothing is wrong
        info["clean_verify"], info["clean_verify_failed"] = [], []
        for k in range(1 if deterministic else samples):
            try:
                info["clean_verify"].append(verified(task, llm, None, None if deterministic else f"rec{k}", clean))
            except Exception as exc:  # left out of the clean-run counts, which say how many there are
                info["clean_verify_failed"].append({"sample": k, "error_type": type(exc).__name__,
                                                    "error": str(exc)[:300]})
    rows = []
    for spec in specs:
        try:
            faulty = journaled(task, llm, spec)
        except Exception as exc:
            info["faulty_failed"].append({"fault": spec.label, "error_type": type(exc).__name__,
                                          "error": str(exc)[:300]})
            print(f"[{task.task_id}] {spec.label}: faulty run FAILED ({type(exc).__name__}: {str(exc)[:200]})",
                  flush=True)
            continue
        if not faulty.trace.origin:
            info["not_applied"].append(spec.label)
            continue
        faulty.dump(tdir / f"{spec.label}.json")
        prop = propagation(faulty, clean)
        book = faulty.env.bookkeeping()
        case = {
            "task_id": task.task_id, "template": task.template, "stage": spec.stage, "ftype": spec.ftype,
            "fault_seed": spec.seed, "fault_class": "adversarial" if spec.ftype in ADVERSARIAL else "accidental",
            "origin_unit": faulty.trace.origin["unit"], "applied": faulty.trace.origin.get("applied", ""),
            "propagated": prop["downstream_affected"] > 0, "downstream_affected": prop["downstream_affected"],
            "clean_tokens": base["tokens"], "faulty_tokens": faulty.tokens, "clean_tokens_out": base["tokens_out"],
            "journal_versions": book["versions"], "journal_entries": book["entries"], "journal_bytes": book["bytes"],
            "fingerprint_bytes": len(json.dumps({n: node.inputs for n, node in faulty.trace.nodes.items()})),
        }
        for g in GRANULARITIES:
            case[f"{g}_book_bytes"] = bookkeeping(faulty.trace, g)["bytes"]
        rows.append(case | unrecovered(task, faulty) | {"sample": 0, "status": "ok", "cost": 0.0,
                                                         "diverged_units": len(actual_affected(faulty.trace, clean.trace))})
        for k in range((1 if deterministic else samples) if verify else 0):
            try:
                rows.append(case | {"sample": k, "status": "ok"}
                            | verified(task, llm, spec, None if deterministic else f"rec{k}", clean, faulty))
            except (CacheMiss, SpendCapReached) as exc:
                info["cache_misses"] += 1
                rows.append(case | {"method": "verify", "sample": k,
                                    "status": "cache_miss" if isinstance(exc, CacheMiss) else "spend_cap"})
            except Exception as exc:  # recorded as a run that did not finish; the other runs go on
                info["errors"].append(failed(spec, "verify", k, exc))
                rows.append(case | {"method": "verify", "sample": k, "status": "error"})
        for name in methods:
            for k in range(1 if deterministic else samples):
                row = case | {"method": name, "sample": k, "status": "ok"}
                try:
                    rec = recover(task, llm, faulty, name, salt=None if deterministic else f"rec{k}")
                except (CacheMiss, SpendCapReached) as exc:
                    info["cache_misses"] += 1
                    rows.append(row | {"status": "cache_miss" if isinstance(exc, CacheMiss) else "spend_cap"})
                    continue
                except Exception as exc:
                    info["errors"].append(failed(spec, name, k, exc))
                    rows.append(row | {"status": "error"})
                    continue
                row |= summarize(task, rec, faulty)
                row["cost"] = row["tokens"] / base["tokens"] if base["tokens"] else 0.0
                row["cost_price"] = price(row["tokens"], row["tokens_out"]) / price(base["tokens"], base["tokens_out"])
                row["diverged_units"] = len(actual_affected(rec.trace, clean.trace))
                rows.append(row)
                with (tdir / "recoveries.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({
                        "fault": spec.label, "method": name, "sample": k, "check": rec.check,
                        "units": [vars(u) for u in rec.units], "refunds": rec.refunds,
                        "residue": rec.residue, "patch": rec.patch, "taint": rec.taint, "stale": rec.stale,
                        "conflicts": [vars(c) for c in rec.env.conflicts],
                        # The recovered environment itself, so that `check` can be recomputed from
                        # this file: stored values, files the run wrote, the ledger and the outbox.
                        "state": {"kv": rec.env.kv,
                                  "files": {k: v for k, v in rec.env.workspace.items() if not k.startswith("sources/")},
                                  "ledger": [[t.txn_id, t.step, t.account, t.amount, t.memo, t.refund_of]
                                             for t in rec.env.ledger],
                                  "outbox": [[e.msg_id, e.step, e.to, e.subject, e.body] for e in rec.env.outbox]}})
                             + "\n")
                if dump_traces:
                    rec.dump(tdir / f"{spec.label}.{name}.{k}.json")
        print(f"[{task.task_id}] {spec.label}: recovered", flush=True)
    return rows, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="mock", choices=["mock", "haiku", "triton", "local"])
    ap.add_argument("--task-seeds", default="0,1")
    ap.add_argument("--fault-seeds", default="0,1")
    ap.add_argument("--templates", default="", help="comma list; default all")
    ap.add_argument("--fault-types", default="", help="optional comma-separated subset")
    ap.add_argument("--shared-state", action="store_true", help="also corrupt stored KV values directly")
    ap.add_argument("--timeouts", action="store_true", help="also lose a unit's result (timeout)")
    ap.add_argument("--source-faults", action="store_true", help="also corrupt source documents before the run")
    ap.add_argument("--no-matrix", action="store_true", help="leave out the Phase 1 fault matrix")
    ap.add_argument("--clean-only", action="store_true",
                    help="run the tasks without faults and record whether the model completes them")
    ap.add_argument("--methods", default=DEFAULT_METHODS, help=f"comma list from: {', '.join(METHODS)}")
    ap.add_argument("--samples", type=int, default=1, help="independent samples of each recovery")
    ap.add_argument("--verify", action="store_true", help="also run the always-verify baseline")
    ap.add_argument("--deterministic", action="store_true",
                    help="no salt: a re-executed call returns the response recorded for its prompt")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="")
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--cache-only", action="store_true",
                    help="replay recorded responses only; a recovery with a missing response is recorded as cache_miss")
    ap.add_argument("--resample-from", default="",
                    help="comma list of response caches: sample k of a re-executed call is what cache k "
                         "recorded for the same prompt (an existing independent sample; no model call)")
    ap.add_argument("--dump-traces", action="store_true", help="keep the full trace of every recovery")
    ap.add_argument("--mock-jitter", action="store_true", help="mock model rewords re-sampled answers")
    ap.add_argument("--temperature", type=float, default=0.0, help="sampling temperature (--llm local)")
    ap.add_argument("--cap-usd", type=float, default=None,
                    help="stop making model calls once those made in this run have cost this much (--llm haiku)")
    ap.add_argument("--budget-usd", type=float, default=5.0)
    ap.add_argument("--input-rate", type=float)
    ap.add_argument("--output-rate", type=float)
    args = ap.parse_args()

    tasks = make_suite(tuple(int(s) for s in args.task_seeds.split(",")))
    if args.templates:
        tasks = [t for t in tasks if t.template in set(args.templates.split(","))]
    fault_seeds = tuple(int(s) for s in args.fault_seeds.split(","))
    kinds = set(filter(None, args.fault_types.split(",")))
    specs = [] if args.no_matrix else [s for s in fault_matrix(fault_seeds) if not kinds or s.ftype in kinds]
    if args.shared_state:
        specs += state_matrix(fault_seeds)
    if args.timeouts:
        specs += timeout_matrix(fault_seeds)
    if args.source_faults:
        specs += source_matrix(fault_seeds)
    methods = [m for m in args.methods.split(",") if m]
    if args.clean_only:
        specs = []
    if not tasks or not (specs or args.clean_only) or not set(methods) <= set(METHODS) or args.workers < 1 or args.samples < 1:
        ap.error("Choose valid tasks, faults, methods, and positive worker and sample counts")

    out = Path(args.out) if args.out else ROOT / "results" / f"phase2_{args.llm}_{time.time_ns()}"
    if out.exists() and any(out.iterdir()):
        ap.error("Output directory is not empty; use a new --out to preserve prior evidence")
    kwargs: dict[str, Any] = {}
    if args.llm == "triton":
        kwargs = {"budget_usd": args.budget_usd, "input_rate": args.input_rate, "output_rate": args.output_rate}
    if args.llm == "local":
        kwargs = {"temperature": args.temperature}
    if args.cap_usd is not None:  # before anything is written, so the same --out can be used again
        model = make_llm(args.llm, **kwargs).name  # no cache directory: nothing is written under --out
        if model not in PRICES:
            ap.error(f"--cap-usd needs the prices of {model}; they are set for: {', '.join(PRICES)}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "workload").mkdir()
    for t in tasks:  # the tasks themselves: sources, goal and reference outcome
        (out / "workload" / f"{t.task_id}.json").write_text(json.dumps(t.to_json(), indent=1), encoding="utf-8")
    llm = make_llm(args.llm, cache_dir=Path(args.cache_dir) if args.cache_dir else out / "response_cache", **kwargs)
    if args.llm == "mock":
        llm.jitter = args.mock_jitter
    llm.cache_only = args.cache_only
    if args.cap_usd is not None:
        llm.cap_usd, llm.usd_per_mtok = args.cap_usd, PRICES[llm.name]
    borrowed = [Path(d) for d in args.resample_from.split(",") if d]
    if borrowed:
        if any(not d.is_dir() for d in borrowed):
            ap.error("--resample-from needs existing cache directories")
        args.samples = len(borrowed)
        llm.sample_dirs = {f"rec{k}": d for k, d in enumerate(borrowed)}

    t0 = time.time()
    rows, infos, failures = [], [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_task, t, llm, specs, methods, args.samples, out / "traces",
                            args.deterministic, args.dump_traces, args.verify): t for t in tasks}
        for fut in as_completed(futs):
            t = futs[fut]
            try:
                r, info = fut.result()
            except Exception as exc:  # recorded, never dropped silently
                failures.append({"task_id": t.task_id, "error_type": type(exc).__name__, "error": str(exc)[:300]})
                print(f"[{t.task_id}] FAILED ({type(exc).__name__}: {str(exc)[:200]})", flush=True)
                continue
            rows += r
            infos.append(info)
            print(f"[{t.task_id}] done: {len(r)} rows ({time.time() - t0:.0f}s, {llm.stats.as_dict()})", flush=True)

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["task_id", "stage", "ftype", "fault_seed", "method", "sample"])
    df.to_csv(out / "recovery.csv", index=False)
    meta = {"llm": llm.name, "elapsed_s": round(time.time() - t0, 1), "llm_stats": llm.stats.as_dict(),
            "spent_usd_at_list_prices": round(llm.spent_usd(), 4) if args.cap_usd is not None else None,
            "tasks": sorted(infos, key=lambda i: i["task_id"]), "failures": failures, "config": vars(args),
            "python": platform.python_version(), **source_identity(),
            "expected_cases": len(tasks) * len(specs),
            "sampling": ("deterministic: recorded response per prompt" if args.deterministic
                         else "borrowed: sample k is what cache k of --resample-from recorded for the prompt" if borrowed
                         else f"salted samples rec0..rec{args.samples - 1}, recorded in the response cache"),
            # Every installed distribution, so the environment can be rebuilt as it was.
            "packages": dict(sorted((d.metadata["Name"], d.version) for d in distributions() if d.metadata["Name"])),
            # `llm` is the name the calls were made under. For a hosted model that may be an alias:
            # the model the endpoint reported for the calls made in this run is in
            # llm_stats.served_by (empty when every response came from the cache, which records
            # it per response from this revision on).
            }
    (out / "tasks.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    print(f"wrote {len(df)} rows to {out}")
    # A task, a faulty run or a check of a clean run that raised has no row, so the tables alone do
    # not show it: the run says so and fails, and tasks.json has each one with its error. (A
    # recovery that raised has a row, with its status, and does not fail the run.)
    stopped = [f for i in infos for f in i["faulty_failed"]]
    unchecked = [f for i in infos for f in i.get("clean_verify_failed", [])]
    if failures or stopped or unchecked:
        print(f"INCOMPLETE: {len(failures)} tasks, {len(stopped)} faulty runs and {len(unchecked)} checks of a "
              "clean run raised and have no row; tasks.json says why", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
