"""Recover a stored run.

    python -m srmas.recovery RUN.json --method delta --llm haiku --cache-dir CACHE

RUN.json is a faulty run as `experiments/run_phase2.py` stores it (`traces/<task>/<fault>.json`):
the trace, the journaled environment and where the fault entered. Recovery works on a copy; the
recovered trace and environment go to `--out` if given. `--cache-only` replays recorded
responses and fails rather than calling a model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..env.journal import JournaledEnvironment
from ..llm.base import make_llm
from ..tasks.templates import TEMPLATES
from ..trace.trace import Trace
from ..workflow.runner import RunResult
from .engine import METHODS, recover
from .report import format_report


def load_run(path: str | Path) -> RunResult:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "versions" not in data["environment"]:
        raise SystemExit("this run was not made on a journaled environment; there is no write log to recover from")
    return RunResult(Trace.from_dict(data), JournaledEnvironment.from_dict(data["environment"]), data["check"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m srmas.recovery", description=__doc__.split("\n")[0])
    ap.add_argument("run", help="a stored faulty run (JSON)")
    ap.add_argument("--method", default="delta", choices=sorted(METHODS))
    ap.add_argument("--llm", default="mock", choices=["mock", "haiku", "triton", "local"])
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--salt", default="rec0", help="the recorded sample re-executed calls draw from; '' for none")
    ap.add_argument("--on-conflict", default="keep", choices=["keep", "overwrite"])
    ap.add_argument("--out", default="", help="write the recovered trace and environment here")
    args = ap.parse_args(argv)

    faulty = load_run(args.run)
    template, _, seed = faulty.trace.task_id.rpartition("-")
    task = TEMPLATES[template](int(seed))
    llm = make_llm(args.llm, cache_dir=args.cache_dir or None)
    llm.cache_only = args.cache_only
    rec = recover(task, llm, faulty, args.method, salt=args.salt or None, on_conflict=args.on_conflict)
    print(format_report(task, rec, faulty))
    if args.out:
        rec.dump(args.out)
    return 0 if rec.check["missing_payments"] + rec.check["extra_payments"] + rec.check["kv_wrong"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
