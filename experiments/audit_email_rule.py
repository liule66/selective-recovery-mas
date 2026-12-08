"""What the checker's email-wide rule decided in one run, and what reading those emails changes.

    python experiments/audit_email_rule.py RUN_DIR --cache CACHE_DIR [--llm haiku] [--labels FILE]

The checker (`srmas.tasks.base.email_meets`) fails an email that has, anywhere in it, a sentence
leaving an outcome unsettled (`UNSETTLED`: on hold, pending, could not be confirmed, refunded ...),
even when every required value is stated plainly in another sentence. That is how it fails "the
order is on hold pending the audit"; it also fails a correct email that holds back something else
("Nimbus Partners (963.12 USD) is held for review and is not included"). The rule was fixed before
the held-out run and is not changed after it: this script measures what it decided.

An email the rule decides states every required value in a sentence that neither denies nor puts
it off (`HOLD_BACK`), and fails only because of a sentence elsewhere. Each distinct text of those
needs a label, written by reading it, in LABELS (default RUN_DIR/email_rule_labels.json):

    {"<key>": {"task": "...", "to": "...", "settled": true, "why": "..."}}

`settled: true` means the email reports the required outcome as done and its unsettling sentence
concerns something else, so the checker's verdict on it is a false failure. A text without a label
is listed in the output with `"label": null`, so it can be read and labelled.

The emails are those of the stored runs: each faulty run's outbox (traces/TASK/FAULT.json) and each
recovery's final outbox (traces/TASK/recoveries.jsonl, gzipped in an imported run). Always-verify's runs are not stored; they
are run again from the response cache, which makes no model call and gives the run that was
recorded. The script writes RUN_DIR/email_rule_audit.json (the decided texts with their labels,
and how many rows the labels change) and RUN_DIR/email_rule_rows.csv (every finished row of
recovery.csv, recomputed: its missing and wrong emails as the checker counts them, which must equal
the recorded ones, and as they are with the labelled false failures counted as met).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

from run_phase2 import source_identity  # noqa: E402
from srmas.faults.injector import FaultSpec  # noqa: E402
from srmas.llm.base import make_llm  # noqa: E402
from srmas.tasks.base import HOLD_BACK, _contains, email_meets, sentences  # noqa: E402
from srmas.tasks.templates import make_suite  # noqa: E402
from srmas.workflow.runner import run_workflow  # noqa: E402

ROW = ["task_id", "stage", "ftype", "fault_seed", "method", "sample"]
Email = tuple[str, str]  # recipient (lower case), subject and body as the checker reads them


def key_of(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def plainly_meets(text: str, subs: list[str]) -> bool:
    """`email_meets` without its email-wide rule: each required value stated in a sentence that
    neither denies nor puts it off."""
    plain = [p for p in sentences(text) if not re.search(HOLD_BACK, p, flags=re.IGNORECASE)]
    return all(any(_contains(p, s) for p in plain) for s in subs)


def truth(v: Any) -> bool:
    """A recorded boolean, as pandas reads it back from a CSV."""
    return str(v) in ("True", "true", "1", "1.0")


def spec_of(label: str) -> FaultSpec:
    stage, ftype, seed = label.rsplit(".", 2)
    return FaultSpec(stage, ftype, int(seed))


def stored_outboxes(run: Path) -> dict[tuple, list[Email]]:
    """The final outbox of every faulty run and recovery the run stored, by row."""
    boxes: dict[tuple, list[Email]] = {}
    for tdir in sorted(p for p in (run / "traces").iterdir() if p.is_dir()):
        for f in sorted(tdir.glob("*.json")):
            if f.name == "clean.json":
                continue
            s = spec_of(f.stem)
            env = json.loads(f.read_text(encoding="utf-8"))["environment"]
            boxes[(tdir.name, s.stage, s.ftype, s.seed, "none", 0)] = [
                (e["to"].lower(), e["subject"] + "\n" + e["body"]) for e in env["outbox"]]
        log, packed = tdir / "recoveries.jsonl", tdir / "recoveries.jsonl.gz"  # gzipped once imported
        if log.exists() or packed.exists():
            for line in (log.open(encoding="utf-8") if log.exists() else gzip.open(packed, "rt", encoding="utf-8")):
                r = json.loads(line)
                s = spec_of(r["fault"])
                boxes[(tdir.name, s.stage, s.ftype, s.seed, r["method"], int(r["sample"]))] = [
                    (to.lower(), subject + "\n" + body) for _, _, to, subject, body in r["state"]["outbox"]]
    return boxes


def verify_outboxes(rows: pd.DataFrame, tasks: dict[str, Any], llm: Any, deterministic: bool) -> dict[tuple, list[Email]]:
    """Always-verify's runs, run again from the response cache as `run_phase2.verified` ran them."""
    boxes = {}
    for r in rows[rows.method == "verify"].itertuples():
        spec = FaultSpec(r.stage, r.ftype, int(r.fault_seed))
        run = run_workflow(tasks[r.task_id], llm, spec, verify=True,
                           retry_salt=None if deterministic else f"rec{int(r.sample)}")
        boxes[(r.task_id, r.stage, r.ftype, int(r.fault_seed), "verify", int(r.sample))] = [
            (e.to.lower(), e.subject + "\n" + e.body) for e in run.env.outbox]
    return boxes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--cache", type=Path, required=True, help="the response cache always-verify is run again from")
    ap.add_argument("--llm", default="haiku")
    ap.add_argument("--labels", type=Path)
    args = ap.parse_args()
    run = args.run
    labels_path = args.labels or run / "email_rule_labels.json"
    labels: dict[str, dict] = json.loads(labels_path.read_text(encoding="utf-8")) if labels_path.exists() else {}
    meta = json.loads((run / "tasks.json").read_text(encoding="utf-8"))
    config = meta["config"]
    rows = pd.read_csv(run / "recovery.csv", low_memory=False)
    rows = rows[rows.status == "ok"].astype({"fault_seed": int, "sample": int})
    tasks = {t.task_id: t for t in make_suite(tuple(int(s) for s in config["task_seeds"].split(",")))}

    llm = make_llm(args.llm, cache_dir=args.cache)
    llm.cache_only = True
    if config.get("mock_jitter"):
        llm.jitter = True
    boxes = stored_outboxes(run) | verify_outboxes(rows, tasks, llm, bool(config.get("deterministic")))

    def settled(text: str) -> bool:
        return (labels.get(key_of(text)) or {}).get("settled") is True

    decided: dict[str, dict[str, Any]] = {}
    out, unstored = [], []
    for r in rows.itertuples():
        k = (r.task_id, r.stage, r.ftype, int(r.fault_seed), r.method, int(r.sample))
        box = boxes.get(k)
        if box is None:
            unstored.append(list(k))
            continue
        required: dict[str, list[list[str]]] = {}
        for to, subs in tasks[r.task_id].expected.emails:
            required.setdefault(to.lower(), []).append(subs)
        for to, text in box:
            if any(plainly_meets(text, subs) and not email_meets(text, subs) for subs in required.get(to, [])):
                d = decided.setdefault(key_of(text), {"key": key_of(text), "task": r.task_id, "to": to,
                                                      "text": text, "rows": 0, "methods": {}})
                d["rows"] += 1
                d["methods"][r.method] = d["methods"].get(r.method, 0) + 1

        def counts(fixed: bool) -> tuple[int, int]:
            def meets(text: str, subs: list[str]) -> bool:
                return email_meets(text, subs) or (fixed and plainly_meets(text, subs) and settled(text))
            missing = sum(not any(to == want and meets(text, subs) for to, text in box)
                          for want, subs_list in required.items() for subs in subs_list)
            wrong = sum(not any(meets(text, subs) for subs in required.get(to, [])) for to, text in box)
            return missing, wrong

        (missing, wrong), (missing_fixed, wrong_fixed) = counts(False), counts(True)
        state_ok = truth(r.state_ok)
        out.append({"state_ok": state_ok, "task_id": r.task_id, "stage": r.stage, "ftype": r.ftype, "fault_seed": int(r.fault_seed),
                    "method": r.method, "sample": int(r.sample),
                    "emails_missing": int(r.emails_missing), "emails_missing_now": missing,
                    "emails_missing_fixed": missing_fixed, "bad_emails": int(r.bad_emails),
                    "bad_emails_now": wrong, "bad_emails_fixed": wrong_fixed,
                    "recovered": truth(r.recovered), "recovered_fixed": state_ok and missing_fixed == 0})
    table = pd.DataFrame(out)
    if table.empty:
        raise SystemExit(f"{run}: no finished row has a stored outbox")
    # The checker's verdicts, recomputed from the stored outboxes, must be the recorded ones.
    agree = ((table.emails_missing == table.emails_missing_now) & (table.bad_emails == table.bad_emails_now)
             & (table.recovered == (table.state_ok & (table.emails_missing_now == 0))))
    table.to_csv(run / "email_rule_rows.csv", index=False)
    summary = {
        "run": run.name, "labels": labels_path.name if labels_path.exists() else None,
        "audit_source": source_identity(),
        "rows": len(table), "rows_unstored": unstored, "rows_disagreeing": int((~agree).sum()),
        "emails": int(sum(len(boxes[tuple(k)]) for k in table[ROW].values.tolist())),
        "decided": sorted(({**d, "label": labels.get(d["key"])} for d in decided.values()),
                          key=lambda d: (-d["rows"], d["key"])),
        "unlabelled": sum(d["key"] not in labels for d in decided.values()),
        "settled": sum((labels.get(d["key"]) or {}).get("settled") is True for d in decided.values()),
        "rows_changed": int((table.recovered != table.recovered_fixed).sum()),
    }
    (run / "email_rule_audit.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"{summary['rows']} rows, {summary['emails']} emails; the email-wide rule decided "
          f"{len(decided)} distinct texts, {summary['unlabelled']} unlabelled, {summary['settled']} labelled settled; "
          f"{summary['rows_changed']} rows change; {summary['rows_disagreeing']} rows disagree with the record; "
          f"{len(unstored)} rows have no stored outbox")
    for d in summary["decided"]:
        print(f"\n[{d['key']}] {d['task']} -> {d['to']} ({d['rows']} rows: {d['methods']}) label={d['label']}")
        print("   " + d["text"].replace("\n", " | ")[:500])


if __name__ == "__main__":
    main()
