"""Randomized differential check of recovery (see `srmas.recovery.fuzz`).

    python experiments/fuzz_recovery.py --seeds 0:250 --out results/phase2_fuzz

Writes summary.json: per mode, the number of recoveries compared with the fault-free run and
every kind of difference found, with one example each. No model is called.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from srmas.recovery import fuzz  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0:250", help="LO:HI, the random tasks to make")
    ap.add_argument("--modes", default="plain,after,during")
    ap.add_argument("--methods", default=",".join(fuzz.SOUND))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    lo, hi = (int(x) for x in args.seeds.split(":"))
    summary = {"seeds": [lo, hi], "methods": args.methods.split(","), "modes": {}}
    for mode in args.modes.split(","):
        started = time.perf_counter()
        report = fuzz.MODES[mode](range(lo, hi), args.methods.split(","))
        summary["modes"][mode] = {"recoveries": report.recoveries, "problems": dict(report.problems),
                                  "examples": {k: repr(v)[:400] for k, v in report.examples.items()}}
        print(f"{mode:7s} {report.recoveries:7d} recoveries, {sum(report.problems.values())} differences "
              f"({time.perf_counter() - started:.0f} s)")
        for kind, n in report.problems.most_common():
            print(f"    {n:6d}  {kind}   e.g. {report.examples[kind]!r}"[:300])
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    sys.exit(1 if any(m["problems"] for m in summary["modes"].values()) else 0)


if __name__ == "__main__":
    main()
