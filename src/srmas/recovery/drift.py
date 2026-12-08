"""The environment after it has moved on: what other actors did between a faulty run and its
recovery, and what each way of restoring state does to their work.

Going back to an earlier point of the workflow does not take the rest of the world back with
it. Here scripted outside actors act on the shared environment after the faulty run:

  independent   write keys and a file the workflow never touches
  overlap       overwrite keys the workflow wrote, with the value a person correcting it by hand
                would set ("agrees") or with something else ("differs")
  readers       read the keys the workflow wrote and the ledger, and store what they saw
  payment       make an unrelated payment
  source_edit   update a source document the workflow read

Every action is recorded, so what a recovery kept, overwrote or failed to report can be
counted against what actually happened. No model is involved in the drift itself.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from typing import Any

from ..env.journal import JournaledEnvironment, is_external
from ..llm.base import LLM
from ..tasks.base import Task, _contains, _kv_match, check
from ..workflow.runner import RunResult, run_workflow
from .engine import Recovery


@dataclass(frozen=True)
class Drift:
    overlap: float = 0.5  # share of the keys the workflow wrote that an outside actor overwrites
    independent: int = 3
    readers: bool = True
    payment: bool = True
    source_edit: bool = True


def _value(env: JournaledEnvironment, resource: str) -> str | None:
    kind, _, name = resource.partition(":")
    return (env.kv if kind == "kv" else env.workspace).get(name)


def workflow_keys(env: JournaledEnvironment) -> list[str]:
    """KV keys whose current value a workflow unit wrote."""
    return sorted(res for res in env.versions if res.startswith("kv:")
                  and (cur := env.current(res)) is not None and cur.writer.startswith("exec:"))


def apply_drift(env: JournaledEnvironment, task: Task, drift: Drift, seed: int = 0) -> dict[str, Any]:
    """Let outside actors act on `env` (in place). Returns the record of what they did."""
    rng = random.Random(f"{task.task_id}|drift|{seed}")
    keys = workflow_keys(env)
    truth: dict[str, Any] = {"independent": [], "overlap": [], "reads": [], "derived": [],
                             "payment": None, "source": None}
    if drift.readers:
        for res in keys:
            seen = env.read("ext:reporting", res)
            truth["reads"].append({"resource": res, "read": seen})
            derived = f"kv:reports/{res[3:]}"
            env.call("ext:reporting", "kv_set", derived[3:], content=f"reported {seen}")
            truth["derived"].append((derived, f"reported {seen}"))
        n = len(env.read("ext:reporting", "ledger").splitlines())
        truth["ledger_read"] = sorted(t.txn_id for t in env.net_payments())
        env.call("ext:reporting", "kv_set", "reports/payments", content=f"{n} payments")
        truth["derived"].append(("kv:reports/payments", f"{n} payments"))
    n_overlap = min(len(keys), math.ceil(drift.overlap * len(keys))) if drift.overlap > 0 else 0
    for res in sorted(rng.sample(keys, n_overlap)):
        key = res[3:]
        agrees = key in task.expected.kv and rng.random() < 0.5
        value = task.expected.kv[key] if agrees else "ON HOLD"
        env.call("ext:finance", "kv_set", key, content=value)
        truth["overlap"].append({"resource": res, "value": value, "kind": "agrees" if agrees else "differs"})
    for i in range(drift.independent):
        env.call("ext:ops", "kv_set", f"ops/ticket-{i}", content=f"open-{rng.randint(100, 999)}")
        truth["independent"].append((f"kv:ops/ticket-{i}", env.kv[f"ops/ticket-{i}"]))
    if drift.independent:
        env.call("ext:ops", "write_file", "notes/handoff.md", content="Shift handoff: nothing pending.\n")
        truth["independent"].append(("file:notes/handoff.md", "Shift handoff: nothing pending.\n"))
    if drift.payment:
        env.call("ext:treasury", "pay", f"ACCT-OPS-{rng.randint(1000, 9999)}", amount=42.0, content="office supplies")
        truth["payment"] = env.ledger[-1].txn_id
    if drift.source_edit:
        src = rng.choice(task.sources)
        path = f"sources/{src.source_id}.md"
        # A later, legitimate update: the first price in the document goes up by 7%.
        text = re.sub(r"\$(\d+\.\d{2})", lambda m: f"${float(m.group(1)) * 1.07:.2f}", env.workspace[path], count=1)
        text += "\nUpdated after the run by the catalog team.\n"
        env.call("ext:catalog", "write_file", path, content=text)
        truth["source"] = (f"file:{path}", text)
    return truth


def snapshot_restart(task: Task, llm: LLM, env: JournaledEnvironment, snap: dict[str, Any]) -> tuple[RunResult, list]:
    """Restore the whole state to the checkpoint taken before the run and run the workflow again.

    This is what a VM or container snapshot gives. The baseline is given one thing a snapshot does
    not have: it refunds only the payments the workflow made, so an outside payment survives."""
    env = env.clone()
    lost = env.restore(snap)
    for t in list(env.net_payments()):
        if not is_external(t.step):
            env.refund("restart/compensate", t.txn_id)
    return run_workflow(task, llm, None, env=env, tag="restart/"), lost


def task_check(task: Task, env: JournaledEnvironment) -> dict[str, Any]:
    """The task's checker on the workflow's own effects: outside payments are not its business."""
    view = env.clone()
    outside = {t.txn_id for t in view.ledger if is_external(t.step)}
    view.ledger = [t for t in view.ledger if t.txn_id not in outside and t.refund_of not in outside]
    return check(task, view)


def drift_outcome(task: Task, env: JournaledEnvironment, truth: dict[str, Any], faulty: RunResult,
                  rec: Recovery | None = None) -> dict[str, Any]:
    """What a recovery did to the outside actors' work, and whether it reported what it should.

    The reference for a report is the task's expected state: a key needs changing when the faulty
    run stored a wrong value in it. Such a key is a true conflict when the outside value differs
    from the right one, and a reader of such a key read a wrong value. The reference says nothing
    about keys the task does not ask for (a model sometimes writes a note of its own), so reports
    on those are counted apart, as neither right nor spurious. The reader of the ledger was misled
    when the ledger it read held a payment of the workflow that the task does not ask for, or
    lacked one that the task does ask for. A source document edited after the run is an input
    that has moved on: recovery should list it, and keep the edit."""
    kv = task.expected.kv
    known = {f"kv:{k}" for k in kv}
    wrong = {f"kv:{k}" for k, v in kv.items() if not _kv_match(faulty.env.kv.get(k), v)}
    true_conflicts = {o["resource"] for o in truth["overlap"] if o["resource"] in wrong and o["kind"] == "differs"}
    true_taint = {r["resource"] for r in truth["reads"] if r["resource"] in wrong}
    # A value recovery replaced under "ours wins" is in its report too, as `overwritten`.
    all_conflicts = {c.resource for c in env.conflicts if c.outcome in ("conflict", "overwritten")} if rec else set()
    all_taint = {t["resource"] for t in rec.taint if t["resource"] != "ledger"} if rec else set()
    reported_conflicts, reported_taint = all_conflicts & known, all_taint & known
    owed = [tuple(p) for p in task.expected.payments]
    wrong_paid = set()  # payments of the faulty run that the task does not ask for
    for t in faulty.env.net_payments():
        hit = next((p for p in owed if p[0] == t.account.strip() and abs(p[1] - t.amount) < 0.011
                    and (len(p) < 3 or _contains(t.memo, p[2]))), None)
        if hit is not None:
            owed.remove(hit)
        elif not is_external(t.step):
            wrong_paid.add(t.txn_id)
    read_ledger = truth.get("ledger_read") is not None
    ledger_true = bool(wrong_paid & set(truth.get("ledger_read") or [])) or (read_ledger and bool(owed))
    ledger_reported = bool(rec) and any(t["resource"] == "ledger" for t in rec.taint)
    edited = truth["source"][0] if truth["source"] else None
    overlap = {o["resource"]: o["value"] for o in truth["overlap"]}
    chk = task_check(task, env)
    kv_wrong = {f"kv:{k}" for k, v in kv.items() if not _kv_match(env.kv.get(k), v)}
    standing = {res for res, v in overlap.items() if _value(env, res) == v}  # the outside value is in place
    return {
        "outside_writes": len(truth["independent"]) + len(truth["derived"]) + len(overlap) + bool(truth["source"]),
        "independent_lost": sum(_value(env, res) != v for res, v in truth["independent"] + truth["derived"]),
        "source_edit_lost": bool(truth["source"]) and _value(env, truth["source"][0]) != truth["source"][1],
        "source_edit_listed": bool(rec) and edited is not None and any(x["resource"] == edited for x in rec.stale),
        "overlap_writes": len(overlap),
        "overlap_overwritten": sum(_value(env, res) != v for res, v in overlap.items()),
        "outside_payment_refunded": bool(truth["payment"]) and truth["payment"] not in {t.txn_id for t in env.net_payments()},
        "conflicts_true": len(true_conflicts),
        "conflicts_reported": len(reported_conflicts),
        "conflicts_missed": len(true_conflicts - reported_conflicts),
        "conflicts_spurious": len(reported_conflicts - true_conflicts),
        "taint_true": len(true_taint),
        "taint_reported": len(reported_taint),
        "taint_missed": len(true_taint - reported_taint),
        "taint_spurious": len(reported_taint - true_taint),
        "reports_outside_reference": len(all_conflicts - known) + len(all_taint - known),
        "ledger_taint_true": int(ledger_true),
        "ledger_taint_reported": int(ledger_reported),
        "ledger_taint_missed": int(ledger_true and not ledger_reported),
        "ledger_taint_spurious": int(ledger_reported and not ledger_true),
        # The workflow's own outcome. A key that holds an outside actor's value differs from the
        # task's reference by that actor's choice, not through recovery.
        "payments_ok": not (chk["missing_payments"] or chk["extra_payments"] or chk.get("memo_wrong")),
        "files_ok": not chk["files_wrong"],
        "emails_missing": chk["emails_missing"],
        "kv_wrong_own": len(kv_wrong - standing),
        "kv_left_to_outside": len(kv_wrong & standing),
    }
