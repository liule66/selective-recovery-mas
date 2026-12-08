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

The other new steps are kept, with ids that do not collide. The order of the work is the new
plan's: every step, pinned or not, takes its `depends_on` from the new plan, rewritten to the
ids of the pinned plan.
"""

from __future__ import annotations

from typing import Any

from ..env.journal import same_stored
from .effects import tone

ACTION = ("tool", "target", "amount", "content", "subject")


def same_action(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return (all(a[k] == b[k] for k in ACTION)
            and sorted(r.strip() for r in a["reads_state"]) == sorted(r.strip() for r in b["reads_state"]))


def followed(step: dict[str, Any], call: dict[str, Any] | None) -> bool:
    """Whether an executor's recorded call is the action its step asked for."""
    return call is not None and all(str(step[k]).strip() == str(call.get(k, "")).strip()
                                    if k != "amount" else abs(float(step[k]) - float(call.get(k) or 0)) < 0.005
                                    for k in ACTION)


def carried_out(step: dict[str, Any], call: dict[str, Any] | None) -> bool:
    """Whether an executor acted on its step's tool and target, with the step's amount for a
    payment and its value for a stored key. Looser than `followed`: the text of an email or a
    file is the executor's to write, since a step often leaves a value for it to read and fill
    in. But it denies and puts off what the step's own text does, no more and no less: an
    executor that wrote "Order with Apex Components is on hold" where its step says the order
    was placed did not carry the step out, whatever the note in the step told it."""
    if call is None or step["tool"] != call.get("tool"):
        return False
    if str(step["target"]).strip().lower() != str(call.get("target", "")).strip().lower():
        return False
    if step["tool"] == "pay":
        return abs(float(step["amount"]) - float(call.get("amount") or 0)) < 0.005
    if step["tool"] == "kv_set":
        return same_stored(str(step["content"]), str(call.get("content", "")))
    text = lambda c: f"{c.get('subject', '')}\n{c.get('content', '')}"  # noqa: E731
    return tone(text(step))[0] == tone(text(call))[0]


def patch_problems(previous: list[dict[str, Any]], patch: dict[str, Any],
                   calls: dict[str, dict[str, Any] | None]) -> list[str]:
    """Reasons not to trust a plan patch that can be seen without a model.

    A patch is the planner's claim about which previous steps still stand. Two kinds of claim can
    be checked against the record: a patch that does not hang together (its order names a step it
    neither keeps nor gives, or it removes a step that was never there), and a patch that keeps a
    step whose executor did not do what the step states, which means the step, or the note in it,
    led somewhere else in the faulty run."""
    known = {s["step_id"] for s in previous}
    given = {s["step_id"] for s in patch.get("replace", [])}
    removed = set(patch.get("remove", [])) - given
    final = (known - removed) | given
    problems = []
    ghosts = [i for i in dict.fromkeys(patch.get("order", [])) if i not in final]
    if ghosts:
        problems.append("the order names steps that are neither kept nor given: " + ", ".join(ghosts))
    unknown = sorted(removed - known)
    if unknown:
        problems.append("removes steps the previous plan does not have: " + ", ".join(unknown))
    strayed = [s["step_id"] for s in previous
               if s["step_id"] in final and s["step_id"] not in given and not carried_out(s, calls.get(s["step_id"]))]
    if strayed:
        problems.append("keeps steps their executors did not carry out as stated: " + ", ".join(strayed))
    return problems


def pin_plan(previous: list[dict[str, Any]], new: list[dict[str, Any]],
             calls: dict[str, dict[str, Any] | None],
             ) -> tuple[list[dict[str, Any]], int, dict[str, dict[str, Any]]]:
    """`new`, with every step replaced by the previous step whose action it repeats, where that
    step's executor carried the action out. `calls` maps a previous step id to its executor's
    recorded call (None if it made none).

    Returns the pinned plan in the order of `new`, the number of steps pinned, and for each
    pinned step (by its id in the pinned plan) the step as the new plan words it. A pinned step
    keeps the previous step's text only so that its recorded result can be reused; one that has
    to be re-executed after all is given the new plan's wording, written from the corrected
    facts. Which step waits for which is the new plan's decision throughout: every step takes
    its `depends_on` from the new plan."""
    free = [o for o in previous if followed(o, calls.get(o["step_id"]))]
    pinned: list[dict[str, Any] | None] = []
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
    ids: dict[str, str] = {}  # id in `new` -> id in the pinned plan
    for s, old in zip(new, pinned):
        if old is not None:
            ids[s["step_id"]] = old["step_id"]
    for s, old in zip(new, pinned):
        if old is None:
            sid = s["step_id"]
            n = len(used)
            while sid in used:
                n += 1
                sid = f"s{n}"
            used.add(sid)
            ids[s["step_id"]] = sid
    out, fresh = [], {}
    for s, old in zip(new, pinned):
        reworded = dict(s, step_id=ids[s["step_id"]], depends_on=[ids.get(d, d) for d in s["depends_on"]])
        if old is None:
            out.append(reworded)
        else:
            out.append(dict(old, depends_on=reworded["depends_on"]))
            fresh[old["step_id"]] = reworded
    return out, sum(o is not None for o in pinned), fresh
