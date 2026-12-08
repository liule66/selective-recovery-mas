"""What a recovery costs started on its own, against one in a process that is already running.

    python experiments/bench_cold.py --run-dir RUN --cache-dir CACHE --out OUT

Every experiment recovers in a running process: the engine is imported and the faulty run is in
memory, and with every model call answered from the cache its time is `engine_s` in
recovery.csv. Recovering a stored run on its own (`python -m srmas.recovery RUN.json`) first
starts Python, imports the engine and reads the run from disk. This times the two on stored
faulty runs of a result directory (`run_phase2.py`, `traces/<task>/<fault>.json`), with the
responses that run recorded, so no model is called:

  cold      `python -m srmas.recovery RUN.json --cache-only`, a new process each time (wall clock)
  startup   a new process that only imports the engine and makes the model client: the part
            of `cold` before the stored run is read (most of it importing the client's library)
  steady    the same recovery in this process, after one warm-up recovery of the same run

It also checks that the recovery started on its own reaches what the experiment recorded for
the same run, method and first sample (`recoveries.jsonl`): the same action for every unit and
the same checker outcome. No model is involved.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from run_phase2 import source_identity  # noqa: E402  (the script's directory is on the path)

from srmas.llm.base import make_llm  # noqa: E402
from srmas.recovery.__main__ import load_run  # noqa: E402
from srmas.recovery.engine import recover  # noqa: E402
from srmas.tasks.templates import TEMPLATES  # noqa: E402

SALT = "rec0"  # the first recorded sample, as run_phase2.py names it


def recorded(run_dir: Path, method: str) -> dict[tuple[str, str], dict]:
    """(task, fault) -> what the experiment recorded for the first sample of `method`."""
    out = {}
    for path in sorted((run_dir / "traces").glob("*/recoveries.jsonl*")):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r["method"] == method and r["sample"] == 0:
                    out[(path.parent.name, r["fault"])] = r
    return out


def wall(cmd: list[str]) -> tuple[float, int]:
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    t = time.perf_counter()
    done = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    took = time.perf_counter() - t
    if done.returncode not in (0, 1):  # 1: the recovered state is not the reference; still a recovery
        raise RuntimeError(f"{' '.join(cmd)} failed: {done.stderr[-400:]}")
    return took, done.returncode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="a run_phase2.py output with traces/ and recoveries")
    ap.add_argument("--cache-dir", required=True, help="the responses that run recorded")
    ap.add_argument("--method", default="delta")
    ap.add_argument("--runs", type=int, default=24, help="stored faulty runs to time, spread over the tasks")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    # Other work on the machine slows every timing here; what it was is recorded with the result.
    load_at_start = os.getloadavg()
    run_dir, out = Path(args.run_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seen = recorded(run_dir, args.method)
    stored = sorted(p for p in (run_dir / "traces").glob("*/*.json")
                    if p.name != "clean.json" and (p.parent.name, p.stem) in seen)
    if not stored:
        raise SystemExit(f"no stored faulty run with a recorded {args.method} recovery under {run_dir}/traces")
    picked = stored[::max(1, len(stored) // args.runs)][:args.runs]
    llm = make_llm("haiku", cache_dir=args.cache_dir)
    llm.cache_only = True
    startup_cmd = [sys.executable, "-c", "import srmas.recovery.__main__\nfrom srmas.llm.base import make_llm\n"
                   "make_llm('haiku')"]
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for path in picked:
            task_id, fault = path.parent.name, path.stem
            dumped = Path(tmp) / "recovered.json"
            cold_cmd = [sys.executable, "-m", "srmas.recovery", str(path), "--method", args.method,
                        "--llm", "haiku", "--cache-only", "--cache-dir", str(Path(args.cache_dir).resolve()),
                        "--salt", SALT, "--out", str(dumped)]
            cold, startup, steady = [], [], []
            faulty = load_run(path)
            template, _, seed = faulty.trace.task_id.rpartition("-")
            task = TEMPLATES[template](int(seed))
            recover(task, llm, faulty, args.method, salt=SALT)  # warm-up
            for _ in range(args.repeats):  # the three take turns, so a slow moment falls on all of them
                cold.append(wall(cold_cmd)[0])
                startup.append(wall(startup_cmd)[0])
                t = time.perf_counter()
                recover(task, llm, faulty, args.method, salt=SALT)
                steady.append(time.perf_counter() - t)
            got = json.loads(dumped.read_text(encoding="utf-8"))
            want = seen[(task_id, fault)]
            same = ([(u["unit"], u["old"], u["action"]) for u in got["units"]]
                    == [(u["unit"], u["old"], u["action"]) for u in want["units"]] and got["check"] == want["check"])
            ms = lambda xs: 1000 * statistics.median(xs)  # noqa: E731
            rows.append({"task_id": task_id, "fault": fault, "cold_ms": ms(cold), "startup_ms": ms(startup),
                         "steady_ms": ms(steady), "same_as_recorded": same})
            print(f"{task_id:14s} {fault:30s} cold {rows[-1]['cold_ms']:7.1f} ms (startup {rows[-1]['startup_ms']:6.1f}), "
                  f"steady {rows[-1]['steady_ms']:6.1f} ms, same as recorded: {same}", flush=True)
    med = lambda key: statistics.median(r[key] for r in rows)  # noqa: E731
    (out / "cold_bench.json").write_text(json.dumps({
        "config": vars(args), "python": platform.python_version(), "machine": platform.machine(),
        "system": platform.platform(), **source_identity(), "runs": rows,
        "load_average": {"start": load_at_start, "end": os.getloadavg(), "cpus": os.cpu_count()},
        "median_cold_ms": med("cold_ms"), "median_startup_ms": med("startup_ms"), "median_steady_ms": med("steady_ms"),
        "same_as_recorded": sum(r["same_as_recorded"] for r in rows)}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
