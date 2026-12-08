"""What the tracking costs in time while a run is going on.

    python experiments/bench_tracking.py --out OUT

Recovery needs two things recorded during every run, faulty or not: the fingerprint of each
unit's inputs, and the journal of the state (versions, readers, the access log). This times a
fault-free run of each development task three ways, with the mock model so that nothing but the
workflow's own work is on the clock:

  plain        the base environment, fingerprints switched off
  fingerprint  the base environment, fingerprints on
  tracked      the journaled environment, fingerprints on (what every experiment runs)

The difference is the tracking's time per run. A model call takes seconds, so the number to
hold it against is the model time of a run, which `tasks.json` of a result directory records.
No model is involved here.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from run_phase2 import source_identity  # noqa: E402  (the script's directory is on the path)

from srmas.env.environment import Environment  # noqa: E402
from srmas.env.journal import JournaledEnvironment  # noqa: E402
from srmas.llm.mock import MockLLM  # noqa: E402
from srmas.tasks.templates import make_suite  # noqa: E402
from srmas.trace import fingerprint  # noqa: E402
from srmas.workflow.runner import run_workflow  # noqa: E402

FINGERPRINTS = ("research_inputs", "plan_inputs", "exec_inputs")
REAL = {name: getattr(fingerprint, name) for name in FINGERPRINTS}
CONFIGS = {"plain": (Environment, False), "fingerprint": (Environment, True), "tracked": (JournaledEnvironment, True)}


def once(task, llm, env_class, prints: bool) -> float:
    for name in FINGERPRINTS:
        setattr(fingerprint, name, REAL[name] if prints else (lambda *a, **k: {}))
    try:
        env = env_class(workspace=task.files())
        t = time.perf_counter()
        run = run_workflow(task, llm, None, env=env)
        took = time.perf_counter() - t
    finally:
        for name in FINGERPRINTS:
            setattr(fingerprint, name, REAL[name])
    assert run.check["success"], (task.task_id, run.check)
    return took


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-seeds", default="0,1")
    ap.add_argument("--repeats", type=int, default=200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    # Other work on the machine slows every timing here; what it was is recorded with the result.
    load_at_start = os.getloadavg()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    llm = MockLLM()  # no cache directory: every call is computed, in all three configurations
    rows = []
    for task in make_suite(tuple(int(s) for s in args.task_seeds.split(","))):
        took: dict[str, list[float]] = {name: [] for name in CONFIGS}
        names = list(CONFIGS)
        for k in range(20 + args.repeats):  # the three take turns, so a slow moment falls on all of them
            for name in names[k % 3:] + names[:k % 3]:
                t = once(task, llm, *CONFIGS[name])
                if k >= 20:  # the first rounds warm up
                    took[name].append(t)
        plain, prints, tracked = took["plain"], took["fingerprint"], took["tracked"]
        run = run_workflow(task, llm, None, env=JournaledEnvironment(workspace=task.files()))
        ms = lambda xs: 1000 * statistics.median(xs)  # noqa: E731
        rows.append({"task_id": task.task_id, "units": len(run.trace.nodes), "repeats": args.repeats,
                     "plain_ms": ms(plain), "fingerprint_ms": ms(prints), "tracked_ms": ms(tracked),
                     "fingerprint_added_ms": ms(prints) - ms(plain), "journal_added_ms": ms(tracked) - ms(prints),
                     "tracking_added_ms": ms(tracked) - ms(plain),
                     "journal_entries": len(run.env.journal), "journal_bytes": run.env.bookkeeping()["bytes"]})
        print(f"{task.task_id:16s} {rows[-1]['units']:2d} units: plain {rows[-1]['plain_ms']:.3f} ms, tracked "
              f"{rows[-1]['tracked_ms']:.3f} ms, added {rows[-1]['tracking_added_ms']:.3f} ms "
              f"({rows[-1]['tracking_added_ms'] / rows[-1]['units'] * 1000:.0f} us per unit)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "tracking_bench.csv", index=False)
    (out / "bench.json").write_text(json.dumps({
        "config": vars(args), "python": platform.python_version(), "machine": platform.machine(),
        "system": platform.platform(), **source_identity(),
        "load_average": {"start": load_at_start, "end": os.getloadavg(), "cpus": os.cpu_count()},
        "median_added_ms_per_run": float(df.tracking_added_ms.median()),
        "max_added_ms_per_run": float(df.tracking_added_ms.max()),
        "median_added_us_per_unit": float((1000 * df.tracking_added_ms / df.units).median())}, indent=1),
        encoding="utf-8")


if __name__ == "__main__":
    main()
