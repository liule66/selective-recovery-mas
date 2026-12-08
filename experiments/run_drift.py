"""Recovery after the environment has moved on.

    python experiments/run_drift.py --llm haiku --cache-only \
        --cache-dir results/phase1_haiku_revised/response_cache --out OUT

After each faulty run, scripted outside actors write unrelated keys and a file, overwrite a share
of the keys the workflow wrote, read the workflow's keys and the ledger, make a payment and update
a source document (`srmas.recovery.drift`). Three ways of restoring state then recover a copy of
the same drifted environment:

  snapshot            roll the whole state back to the checkpoint taken before the run, re-run
  journal-overwrite   withdraw the run's writes version by version; a recovered value replaces
                      whatever is there
  journal             the same, but a value an outside actor wrote since is kept and the
                      difference is reported

The journal strategies re-execute the units whose inputs changed (memoized replay) with the
responses recorded for their prompts, so the experiment needs no model call when it runs on a
cache that already holds the fault matrix.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from srmas.env.journal import JournaledEnvironment  # noqa: E402
from srmas.faults.injector import ADVERSARIAL, fault_matrix, state_matrix, timeout_matrix  # noqa: E402
from srmas.llm.base import make_llm  # noqa: E402
from srmas.recovery.drift import Drift, apply_drift, drift_outcome, snapshot_restart  # noqa: E402
from srmas.recovery.engine import recover  # noqa: E402
from run_phase2 import PRICES, source_identity  # noqa: E402  (the script's directory is on the path)
from srmas.tasks.templates import make_suite  # noqa: E402
from srmas.workflow.runner import RunResult, run_workflow  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default="mock", choices=["mock", "haiku", "triton", "local"])
    ap.add_argument("--task-seeds", default="0,1")
    ap.add_argument("--fault-seeds", default="0,1")
    ap.add_argument("--overlaps", default="0,0.25,0.5,1")
    ap.add_argument("--method", default="memo", help="unit selection for the journal strategies")
    ap.add_argument("--timeouts", action="store_true",
                    help="also lose a unit's result: a lost payment is one the ledger's reader did not see")
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--cap-usd", type=float, default=None,
                    help="stop when the model calls made here reach this cost at list prices")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        ap.error("Output directory is not empty; use a new --out to preserve prior evidence")
    if args.cap_usd is not None and (model := make_llm(args.llm).name) not in PRICES:  # before writing anything
        ap.error(f"--cap-usd needs the prices of {model}; they are set for: {', '.join(PRICES)}")
    out.mkdir(parents=True, exist_ok=True)
    llm = make_llm(args.llm, cache_dir=Path(args.cache_dir) if args.cache_dir else out / "response_cache")
    llm.cache_only = args.cache_only
    if args.cap_usd is not None:
        llm.cap_usd, llm.usd_per_mtok = args.cap_usd, PRICES[llm.name]
    fault_seeds = tuple(int(s) for s in args.fault_seeds.split(","))
    specs = fault_matrix(fault_seeds) + state_matrix(fault_seeds) + (timeout_matrix(fault_seeds) if args.timeouts else [])
    overlaps = [float(x) for x in args.overlaps.split(",")]

    t0 = time.time()
    rows: list[dict[str, Any]] = []
    for task in make_suite(tuple(int(s) for s in args.task_seeds.split(","))):
        snap = JournaledEnvironment(workspace=task.files()).snapshot()
        for spec in specs:
            faulty = run_workflow(task, llm, spec, env=JournaledEnvironment(workspace=task.files()))
            if not faulty.trace.origin:
                continue
            for overlap in overlaps:
                env = faulty.env.clone()
                truth = apply_drift(env, task, Drift(overlap=overlap), seed=spec.seed)
                case = {"task_id": task.task_id, "stage": spec.stage, "ftype": spec.ftype,
                        "fault_seed": spec.seed, "overlap": overlap,
                        "fault_class": "adversarial" if spec.ftype in ADVERSARIAL else "accidental"}
                started = time.perf_counter()
                rerun, _ = snapshot_restart(task, llm, env, snap)
                rows.append(case | {"strategy": "snapshot", "restore_s": time.perf_counter() - started,
                                    "rerun_units": len(rerun.trace.nodes)}
                            | drift_outcome(task, rerun.env, truth, faulty))
                drifted = RunResult(faulty.trace, env, faulty.check)
                for name, mode in (("journal-overwrite", "overwrite"), ("journal", "keep")):
                    rec = recover(task, llm, drifted, args.method, salt=None, on_conflict=mode)
                    ran = sum(u.action in ("rerun", "new") for u in rec.units)
                    rows.append(case | {"strategy": name, "restore_s": rec.elapsed_s, "rerun_units": ran}
                                | drift_outcome(task, rec.env, truth, faulty, rec))
        print(f"[{task.task_id}] done ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "drift.csv", index=False)
    (out / "tasks.json").write_text(json.dumps({
        "llm": llm.name, "config": vars(args), "llm_stats": llm.stats.as_dict(),
        "spent_usd_at_list_prices": round(llm.spent_usd(), 4) if args.cap_usd is not None else None,
        "python": platform.python_version(), **source_identity(),
        "elapsed_s": round(time.time() - t0, 1), "cases": len(df) // 3}, indent=1), encoding="utf-8")
    counts = ["outside_writes", "independent_lost", "source_edit_lost", "source_edit_listed", "overlap_writes",
              "overlap_overwritten",
              "conflicts_true", "conflicts_reported", "conflicts_missed", "conflicts_spurious",
              "taint_true", "taint_reported", "taint_missed", "taint_spurious", "reports_outside_reference",
              "ledger_taint_true", "ledger_taint_reported", "ledger_taint_missed", "ledger_taint_spurious",
              "kv_wrong_own", "emails_missing"]
    table = df.groupby(["overlap", "strategy"])[counts].sum()
    table.insert(0, "runs", df.groupby(["overlap", "strategy"]).size())
    table["workflow_ok"] = df.assign(ok=df.payments_ok & df.files_ok & (df.kv_wrong_own == 0)
                                     & (df.emails_missing == 0)).groupby(["overlap", "strategy"]).ok.sum()
    text = table.to_string()
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
