"""Copy a Phase 2 result directory into the repository.

    python experiments/import_phase2_results.py RUN_DIR results/NAME [--cache CACHE_DIR]

Runs are made outside the repository so that each records a clean working tree. Importing
changes no measured value. It

  - copies `recovery.csv`, `tasks.json`, `analysis.txt`, `method_table.csv`, `drift.csv`,
    `summary.txt`, `restore_bench.csv`, `tracking_bench.csv`, `bench.json`, `summary.json` (the
    randomized check), `cold_bench.json` and `workload/` as they are;
  - copies `traces/` with each `recoveries.jsonl` gzipped (one line per recovery: the units
    re-executed and why, the plan patch, refunds, emails that cannot be withdrawn, conflicts);
  - with `--cache`, copies the responses the run recorded except those that the two caches every
    replay starts from (`results/phase1_haiku_revised` and `phase1_haiku_shared_state`, see
    run_phase2_offline.sh) hold byte for byte, so a replay needs those two and this directory;
  - rewrites the absolute output and cache paths in `tasks.json` to names relative to the
    repository, and lists what it rewrote under `imported`.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_CACHES = ("phase1_haiku_revised", "phase1_haiku_shared_state")
PLAIN = ("recovery.csv", "tasks.json", "analysis.txt", "method_table.csv", "drift.csv", "summary.txt",
         "restore_bench.csv", "tracking_bench.csv", "bench.json", "summary.json", "cold_bench.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("dest")
    ap.add_argument("--cache", default="", help="the response cache the run used")
    args = ap.parse_args()
    run, dest = Path(args.run), Path(args.dest)
    if dest.exists() and any(dest.iterdir()):
        ap.error("the destination is not empty")
    dest.mkdir(parents=True, exist_ok=True)
    for name in PLAIN:
        if (run / name).exists():
            shutil.copy(run / name, dest / name)
    if (run / "workload").exists():
        shutil.copytree(run / "workload", dest / "workload")
    n_traces = 0
    for path in sorted((run / "traces").rglob("*")) if (run / "traces").exists() else []:
        if path.is_dir():
            continue
        out = dest / "traces" / path.relative_to(run / "traces")
        out.parent.mkdir(parents=True, exist_ok=True)
        if path.name == "recoveries.jsonl":
            # No name and no time in the gzip header, so importing twice gives the same bytes.
            with path.open("rb") as src, open(str(out) + ".gz", "wb") as raw, \
                    gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as dst:
                shutil.copyfileobj(src, dst)
        else:
            shutil.copy(path, out)
        n_traces += 1
    n_new = 0
    if args.cache:
        # Left out only if a cache that every replay merges holds the same file, byte for byte: a
        # prompt two runs share may have been answered differently by each, and other caches (the
        # Phase 1 repeats) are not merged into a replay.
        held: dict[str, list[Path]] = {}
        for base in BASE_CACHES:
            for path in (ROOT / "results" / base / "response_cache").glob("*.json"):
                held.setdefault(path.name, []).append(path)
        (dest / "response_cache").mkdir()
        for path in sorted(Path(args.cache).glob("*.json")):
            data = path.read_bytes()
            if not any(other.read_bytes() == data for other in held.get(path.name, [])):
                shutil.copy(path, dest / "response_cache" / path.name)
                n_new += 1
    meta_path = dest / "tasks.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        rewritten = {}
        for key in ("out", "cache_dir", "resample_from"):
            value = (meta.get("config") or {}).get(key)
            if value and str(value).startswith("/"):
                rewritten[f"config.{key}"] = "an absolute path outside the repository"
                meta["config"][key] = f"<run directory>/{Path(str(value)).name}"
        meta["imported"] = {"into": str(dest), "rewritten": rewritten,
                            "recoveries": "traces/*/recoveries.jsonl gzipped",
                            "response_cache": (f"{n_new} responses new to the repository; replay with the Phase 1 "
                                               "caches copied into the same directory") if args.cache else "not copied"}
        meta_path.write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    # The benchmarks and the randomized check record their arguments too: an absolute path among
    # them names the machine the run was made on, and is rewritten as in tasks.json.
    for name in ("bench.json", "cold_bench.json", "summary.json"):
        path = dest / name
        if not path.exists():
            continue
        rec = json.loads(path.read_text(encoding="utf-8"))
        config = rec.get("config") if isinstance(rec.get("config"), dict) else {}
        rewritten = {}
        for key, value in config.items():
            if isinstance(value, str) and value.startswith("/"):
                rewritten[f"config.{key}"] = "an absolute path outside the repository"
                config[key] = f"<run directory>/{Path(value).name}"
        if rewritten:
            rec["imported"] = {"into": str(dest), "rewritten": rewritten}
            path.write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    print(f"imported {run} into {dest}: {n_traces} trace files, {n_new} new responses")


if __name__ == "__main__":
    main()
