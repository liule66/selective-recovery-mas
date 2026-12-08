"""Restore from the write log against restore from a whole-database snapshot.

    python experiments/bench_restore.py --out OUT

A SQLite database holds the state of other clients (`--sizes` keys). A workflow run then writes
a few keys, an outside client writes after it, and the run is found to be faulty. Two ways back
are timed on copies of the same database:

  write log   withdraw the run's versions (`SqliteStore.undo`)
  snapshot    copy the database back from the snapshot taken before the run

The snapshot is what a container or VM checkpoint of the database does, without the cost of
stopping or copying anything else. Storage is the snapshot file against the log rows the run
added. No model is involved.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sqlite3
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from run_phase2 import source_identity  # noqa: E402  (the script's directory is on the path)

from srmas.env.sqlite_store import SqliteStore  # noqa: E402

RUN_WRITERS = [f"exec:s{i}" for i in range(1, 11)]


def one_trial(work: Path, n_keys: int, outside_writes: int) -> dict[str, float]:
    base = work / "shared.db"
    store = SqliteStore(base)
    store.write_many("ext:tenant", ((f"kv:tenant/{i}", f"value-{i:08d}-" + "x" * 48) for i in range(n_keys)))
    store.commit()

    t = time.perf_counter()
    snap_bytes = store.snapshot(work / "snap.db")  # taken before every run, faulty or not
    snapshot_s = time.perf_counter() - t

    for i, writer in enumerate(RUN_WRITERS):  # the run: ten steps, one write each, two of them read first
        if i in (4, 9):
            store.read(writer, f"kv:run/{i - 1}")
        store.write(writer, f"kv:run/{i}", f"result-{i}")
    for i in range(outside_writes):  # then other clients carry on
        key = f"kv:tenant/{i}" if i % 2 == 0 and i < n_keys else f"kv:ops/{i}"
        store.write("ext:ops", key, f"later-{i}")
    store.commit()
    log_bytes = store.log_bytes(RUN_WRITERS)
    db_bytes = store.size_bytes()
    expected = {k: v for k, v in store.state().items() if not k.startswith("kv:run/")}
    store.close()

    shutil.copy(base, work / "a.db")
    a = SqliteStore(work / "a.db")
    t = time.perf_counter()
    undone = a.undo(RUN_WRITERS)
    log_restore_s = time.perf_counter() - t
    state = a.state()
    a.close()
    assert undone == len(RUN_WRITERS) and state == expected  # the run is gone, nothing else changed

    shutil.copy(base, work / "b.db")
    b = SqliteStore(work / "b.db")
    t = time.perf_counter()
    b.restore_snapshot(work / "snap.db")
    snap_restore_s = time.perf_counter() - t
    state = b.state()
    b.close()
    lost = sum(state.get(k) != v for k, v in expected.items())
    assert len(state) == n_keys and lost == outside_writes  # every later write went with it
    return {"db_bytes": db_bytes, "snapshot_bytes": snap_bytes, "log_bytes": log_bytes,
            "snapshot_s": snapshot_s, "snapshot_restore_s": snap_restore_s, "log_restore_s": log_restore_s,
            "outside_writes_lost_snapshot": lost, "outside_writes_lost_log": 0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="100,1000,10000,100000")
    ap.add_argument("--outside-writes", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    # Other work on the machine slows every timing here; what it was is recorded with the result.
    load_at_start = os.getloadavg()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for n in (int(x) for x in args.sizes.split(",")):
        trials = []
        for _ in range(args.repeats):
            with tempfile.TemporaryDirectory() as tmp:
                trials.append(one_trial(Path(tmp), n, args.outside_writes))
        row = {"keys": n, "repeats": args.repeats}
        for k in trials[0]:
            vals = [t[k] for t in trials]
            row[k] = statistics.median(vals)
            if k.endswith("_s"):
                row[k + "_min"], row[k + "_max"] = min(vals), max(vals)
        rows.append(row)
        print(f"{n:>7} keys: snapshot {row['snapshot_bytes'] / 1e6:8.2f} MB, take {row['snapshot_s'] * 1e3:8.2f} ms, "
              f"restore {row['snapshot_restore_s'] * 1e3:8.2f} ms | log {row['log_bytes']:5.0f} B, "
              f"restore {row['log_restore_s'] * 1e3:6.2f} ms | later writes lost {row['outside_writes_lost_snapshot']:.0f} vs 0",
              flush=True)
    pd.DataFrame(rows).to_csv(out / "restore_bench.csv", index=False)
    (out / "bench.json").write_text(json.dumps({
        "config": vars(args), "python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
        "machine": platform.machine(), "system": platform.platform(), **source_identity(),
        "load_average": {"start": load_at_start, "end": os.getloadavg(), "cpus": os.cpu_count()},
        "run_writes": len(RUN_WRITERS)}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
