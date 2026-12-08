"""Randomized differential check of recovery (see `srmas.recovery.fuzz`).

    python experiments/fuzz_recovery.py --seeds 0:250 --out results/phase2_fuzz

Writes summary.json: per mode, the number of recoveries compared with the fault-free run and
every kind of difference found, with one example each, and the revision of the code checked.
A difference is either in what recovery did (the final state, a payment, an email) or only in
what it reported (a conflict, a misled reader, a changed input); the two are counted apart.
No model is called.

    --src DIR   check the package in DIR/srmas instead of this checkout's (an earlier revision,
                checked out elsewhere), with this checkout's version of the check.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def revision(tree: Path) -> dict[str, object]:
    git = lambda *a: subprocess.run(["git", "-C", str(tree), *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    return {"code_revision": git("rev-parse", "HEAD"), "working_tree_dirty": bool(git("status", "--porcelain"))}


def load(src: Path):
    """The check of this checkout, run against the package found in `src`."""
    sys.path.insert(0, str(src))
    if src == HERE / "src":
        from srmas.recovery import fuzz
        return fuzz
    import srmas.recovery  # the package under test
    spec = importlib.util.spec_from_file_location("srmas.recovery.fuzz", HERE / "src/srmas/recovery/fuzz.py")
    fuzz = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = fuzz
    spec.loader.exec_module(fuzz)
    return fuzz


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0:250", help="LO:HI, the random tasks to make")
    ap.add_argument("--modes", default="plain,after,during")
    ap.add_argument("--methods", default=None)
    ap.add_argument("--src", default=str(HERE / "src"), help="the source tree to check")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    src = Path(args.src).resolve()
    fuzz = load(src)
    args.methods = args.methods or ",".join(fuzz.SOUND)
    lo, hi = (int(x) for x in args.seeds.split(":"))
    summary = {"seeds": [lo, hi], "methods": args.methods.split(","), "checked": revision(src.parent),
               "check": revision(HERE), "modes": {}}
    for mode in args.modes.split(","):
        started = time.perf_counter()
        report = fuzz.MODES[mode](range(lo, hi), args.methods.split(","))
        summary["modes"][mode] = {"recoveries": report.recoveries, "problems": dict(report.problems),
                                  "differing": report.differing, "differing_in_what_was_done": report.acted,
                                  "cases": dict(report.cases),
                                  "skipped": report.skipped,
                                  "examples": {k: repr(v)[:400] for k, v in report.examples.items()}}
        print(f"{mode:7s} {report.recoveries:7d} recoveries, {report.differing} of them differ, {report.acted} in what "
              f"recovery did ({time.perf_counter() - started:.0f} s)")
        for kind, n in report.problems.most_common():
            print(f"    {n:6d}  {kind}   e.g. {report.examples[kind]!r}"[:300])
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    sys.exit(1 if any(m["problems"] for m in summary["modes"].values()) else 0)


if __name__ == "__main__":
    main()
