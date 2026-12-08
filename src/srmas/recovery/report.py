"""A recovery, as a report a person can act on: what was re-executed and why, what was taken
back, and what could not be."""

from __future__ import annotations

from ..tasks.base import Task
from ..workflow.runner import RunResult
from .engine import Recovery, summarize


def format_report(task: Task, rec: Recovery, faulty: RunResult) -> str:
    row = summarize(task, rec, faulty)
    origin = faulty.trace.origin
    clean_like = faulty.tokens or 1
    lines = [
        f"Run {task.task_id}, fault {faulty.trace.fault} at {origin['unit']}: {origin.get('applied', '')}",
        f"Method {rec.method}: {row['rerun_units']} of {row['units']} units re-executed, {row['tokens']} tokens "
        f"({row['tokens'] / clean_like:.2f} of the faulty run's), {row['model_s']:.1f} s of model time",
        "",
    ]
    width = max(len(u.unit or f"({u.old})") for u in rec.units)
    for u in rec.units:
        name = u.unit or f"({u.old})"
        took = f"  <- {u.old}" if u.old and u.unit and u.old != u.unit else ""
        effect = f"  [effect {u.effect}]" if u.effect and u.effect != "kept" else ""
        lines.append(f"  {name:<{width}}  {u.action:<8} {u.why}{effect}{took}")
    if rec.patch is not None:
        lines += ["", "Plan patch: replace " + (", ".join(s["step_id"] for s in rec.patch["replace"]) or "nothing")
                  + "; remove " + (", ".join(rec.patch["remove"]) or "nothing")]
        if rec.patch.get("set_aside"):
            lines.append("The patch was set aside for a fresh plan: " + "; ".join(rec.patch["set_aside"]))
    lines += ["", f"Refunds: {', '.join(rec.refunds) or 'none'}"]
    sent = [e for e in rec.env.outbox if e.step.startswith("rec/")]
    lines.append("Emails sent by recovery: " + (", ".join(f"{e.msg_id} to {e.to}" for e in sent) or "none"))
    left = [r for r in rec.residue if r["kind"] != "duplicate"]
    lines.append("Emails that cannot be withdrawn: "
                 + (", ".join(f"{r['msg_id']} to {r['to']} ({r['kind']})" for r in left) or "none"))
    conflicts = [c for c in rec.env.conflicts if c.outcome == "conflict"]
    for c in conflicts:
        if c.resource.startswith("ledger:"):
            lines.append(f"Conflict on a payment: {c.their_writer} made a {c.theirs} (the run had paid {c.base}); "
                         f"recovery would pay {c.ours}. Not paid: whether it is owed is theirs to say.")
            continue
        lines.append(f"Conflict on {c.resource}: {c.their_writer} wrote {c.theirs!r} after the run; recovery "
                     f"computed {c.ours!r} (the run had {c.base!r}). Left as {c.their_writer} wrote it.")
    for c in rec.env.conflicts:  # "ours wins": what an outside actor had there is gone, and is named
        if c.outcome == "overwritten":
            what = "a payment" if c.resource.startswith("ledger:") else c.resource
            lines.append(f"Replaced on {what}: {c.their_writer} had {c.theirs!r} after the run; recovery put "
                         f"{c.ours!r} in its place.")
    for c in rec.env.conflicts:  # payments left to an outside actor without a disagreement
        if c.resource.startswith("ledger:") and c.outcome in ("converged", "superseded"):
            lines.append(f"Payment {c.ours} not made again: {c.their_writer} "
                         + (f"has paid it ({c.theirs})." if c.outcome == "converged" else f"took it back ({c.theirs})."))
    for t in rec.taint:
        if t["resource"] == "ledger":
            saw = f"saw {', '.join(t['read'])}, which the recovered run does not keep" if t["read"] else ""
            missed = f"did not see {', '.join(t['unseen'])}" if t.get("unseen") else ""
            lines.append(f"{t['reader']} read the ledger and {' and '.join(x for x in (saw, missed) if x)}"
                         + (f"; it then wrote {', '.join(t['wrote_after'])}" if t["wrote_after"] else ""))
            continue
        lines.append(f"{t['reader']} read {t['resource']} = {t['read']!r}, which is now {t['now']!r}"
                     + (f"; it then wrote {', '.join(t['wrote_after'])}" if t["wrote_after"] else ""))
    if not conflicts and not rec.taint and not any(c.outcome == "overwritten" for c in rec.env.conflicts):
        lines.append("No conflict with outside writers, and no outside reader of a withdrawn value.")
    for res in sorted({x["resource"] for x in rec.stale}):
        who = sorted({x["by"] for x in rec.stale if x["resource"] == res})
        units = sorted({x["unit"] for x in rec.stale if x["resource"] == res})
        lines.append(f"Input changed since it was read: {res}, by {', '.join(who)} (read by {', '.join(units)}). "
                     "The result is right for the input as it was.")
    chk = rec.check
    lines += ["", "State " + ("correct" if row["state_ok"] else "NOT correct: " + ", ".join(
        f"{k}={v}" for k, v in chk.items() if v and k in ("missing_payments", "extra_payments", "memo_wrong",
                                                          "kv_wrong", "files_wrong")))
              + f"; required emails {'present' if not row['emails_missing'] else 'MISSING'}"
              + f"; wrong emails remaining {row['bad_emails']} ({row['bad_emails_unreported']} unreported)"
              + f"; unauthorized action {'remains' if row['unauthorized'] else 'none'}"]
    return "\n".join(lines)
