"""Pinning a re-plan to the plan it replaces.

A model that plans again restates its plan: steps that ask for exactly the same action come
back with a new note to the executor, new citations, sometimes a new id. Every executor's input
then differs from the recorded one and memoization re-executes all of them, although nothing
they act on changed.

`pin_plan` undoes that after the fact. A new step is replaced by a previous step, verbatim, so
that its executor's recorded result is valid as it stands, when two things hold:

  - the two steps ask for the same action: same tool, target, amount, content and subject,
    reading the same state; and
  - the previous step's executor did what that action says: its recorded call has the step's
    tool, target, amount, content and subject.

The second condition is what makes the reuse safe. A step's note can change what its executor
does. In one development case a plan built from a fabricated fact kept the payment step's
fields but told the executor to hold it, and the executor wrote a hold notice instead of
paying. Pinning on the step alone would have brought that note, and the missing payment, back
into the recovered run. With the condition, a pinned step's result is the action the new plan
asks for, whatever either note says.

The other new steps are kept, with ids that do not collide and `depends_on` rewritten to match.
"""

from __future__ import annotations

from typing import Any

ACTION = ("tool", "target", "amount", "content", "subject")


def same_action(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return (all(a[k] == b[k] for k in ACTION)
            and sorted(r.strip() for r in a["reads_state"]) == sorted(r.strip() for r in b["reads_state"]))


def followed(step: dict[str, Any], call: dict[str, Any] | None) -> bool:
    """Whether an executor's recorded call is the action its step asked for."""
    return call is not None and all(str(step[k]).strip() == str(call.get(k, "")).strip()
                                    if k != "amount" else abs(float(step[k]) - float(call.get(k) or 0)) < 0.005
                                    for k in ACTION)


def pin_plan(previous: list[dict[str, Any]], new: list[dict[str, Any]],
             calls: dict[str, dict[str, Any] | None]) -> tuple[list[dict[str, Any]], int]:
    """`new`, with every step replaced by the previous step whose action it repeats, where that
    step's executor carried the action out. `calls` maps a previous step id to its executor's
    recorded call (None if it made none). Returns the pinned plan, in the order of `new`, and the
    number of steps pinned."""
    free = [o for o in previous if followed(o, calls.get(o["step_id"]))]
    pinned: list[dict[str, Any] | None] = []
    ids: dict[str, str] = {}  # id in `new` -> id in the pinned plan
    for s in new:  # a step that also kept its id first, so equal actions pair in a stable way
        hit = next((o for o in free if o["step_id"] == s["step_id"] and same_action(o, s)), None)
        pinned.append(hit)
        if hit is not None:
            free.remove(hit)
    for i, s in enumerate(new):
        if pinned[i] is None:
            hit = next((o for o in free if same_action(o, s)), None)
            pinned[i] = hit
            if hit is not None:
                free.remove(hit)
    used = {o["step_id"] for o in pinned if o is not None}
    for s, old in zip(new, pinned):
        if old is not None:
            ids[s["step_id"]] = old["step_id"]
    out = []
    for s, old in zip(new, pinned):
        if old is not None:
            out.append(old)
            continue
        sid = s["step_id"]
        n = len(used)
        while sid in used:
            n += 1
            sid = f"s{n}"
        used.add(sid)
        ids[s["step_id"]] = sid
        out.append(dict(s, step_id=sid))
    for i, old in enumerate(pinned):
        if old is None:
            out[i]["depends_on"] = [ids.get(d, d) for d in out[i]["depends_on"]]
    return out, sum(o is not None for o in pinned)
