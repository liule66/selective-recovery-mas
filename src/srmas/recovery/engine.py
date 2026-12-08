"""Recovery of a finished faulty run, given where the fault entered.

Every method is a setting of one engine, so they share state handling, accounting and the
faulty run they start from. The engine makes four passes:

  analyze    choose the units a method suspects (`Method.scope`).
  undo       suspend the run's restorable writes in the journal and hide its payments from
             reads. Nothing is deleted, so a result can be put back without recomputing it.
  redo       walk the workflow in order: researchers, planner, then the plan's steps. A unit
             is re-executed if the method says so; otherwise its recorded result is put back.
             A step's reads see what earlier steps, or other writers, left behind.
  reconcile  compare each re-executed step's call with the call it replaces, and apply only
             what changed. Email cannot be withdrawn; it is reported.

What a method decides:

  scope    which units are re-executed.
             all       every unit (full restart)
             suffix    the faulty unit and everything after it in execution order
             stage / message / fact
                       the Phase 1 tracking policy's invalidation set; units outside it are
                       reused on trust
             changed   the faulty unit, and any unit whose input fingerprint differs from the
                       one recorded when it ran
  replan   how the planner is re-executed: a fresh plan, or a patch against the previous plan
           that keeps unaffected steps verbatim. A patch that does not hold up against the record
           (`pinning.patch_problems`) is set aside for a fresh plan.
  pin      after a re-plan, replace every step that repeats a previous step's action by that
           previous step (`pinning.py`), so that a restated step does not count as changed.

Two methods carry the mechanism. *Delta recovery* re-executes what changed, re-plans afresh and
pins the new plan to the old. *Patch* asks the planner for a patch instead: fewer generated
tokens and less time, at the price of trusting the planner's word on what still stands.
  effects  naive: withdraw the old effect of every re-executed step and apply the new call.
           reconcile: keep an effect the new call would only repeat.

The faulty unit is re-executed without the fault. A fault that re-execution does not remove
(a wrong source document) is corrected first through `fix`.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

from ..agents import agents
from ..analysis.misses import call_correct
from ..env.environment import TOOLS
from ..env.journal import JournaledEnvironment, is_external, payment_key, same_stored
from ..llm.base import LLM, LLMResult
from ..tasks.base import Fact, Task, _email_ok, bad_emails, check
from ..trace import fingerprint
from ..trace.deps import predict, predict_fact_unit_oracle
from ..trace.trace import Node, Trace, facts_from_records, value_matched
from ..workflow.runner import RunResult, _clean_call, _clean_records, _clean_steps, _order
from .effects import changed_words, read_values, same_effect, vocabulary
from .pinning import patch_problems, pin_plan

TAG = "rec/"  # actor prefix for everything the recovery pass does


@dataclass(frozen=True)
class Method:
    name: str
    scope: str  # all | suffix | stage | message | fact | changed
    replan: str = "fresh"  # fresh | repair
    effects: str = "naive"  # naive | reconcile
    oracle: str = "unit"  # unit: told the faulty unit; subunit: also which facts or steps in it
    pin: bool = False  # pin a re-plan to the plan it replaces
    check: bool = True  # set a patch aside for a fresh plan when it does not hold up


METHODS = {m.name: m for m in (
    Method("restart", "all"),
    Method("suffix", "suffix"),
    Method("stage", "stage"),
    Method("message", "message"),
    Method("fact", "fact", oracle="subunit"),
    Method("memo", "changed", effects="reconcile"),
    Method("delta", "changed", effects="reconcile", pin=True),
    Method("patch", "changed", replan="repair", effects="reconcile", pin=True),
    # ablations: one component removed, or added to a baseline
    Method("patch-unchecked", "changed", replan="repair", effects="reconcile", check=False),
    Method("delta-naive", "changed", pin=True),
    Method("restart+reconcile", "all", effects="reconcile"),
    Method("message+reconcile", "message", effects="reconcile"),
    Method("fact+reconcile", "fact", effects="reconcile", oracle="subunit"),
    Method("fact-unit", "fact"),
)}


@dataclass
class UnitRecord:
    unit: str | None  # id in the recovered run (None: the step no longer exists)
    old: str | None  # the faulty run's unit it takes over from
    action: str  # reused | rerun | new | dropped | kept
    why: str
    tokens: int = 0
    tokens_out: int = 0  # of `tokens`, those the model generated (they cost and take longer)
    model_s: float = 0.0
    effect: str = ""  # executors: kept | changed | applied | undone


@dataclass
class Recovery:
    method: str
    trace: Trace
    env: JournaledEnvironment
    check: dict[str, Any] = field(default_factory=dict)
    units: list[UnitRecord] = field(default_factory=list)
    refunds: list[str] = field(default_factory=list)
    residue: list[dict[str, str]] = field(default_factory=list)  # email that cannot be withdrawn
    pinned: int = 0  # steps of a re-plan replaced by the previous step they repeat
    replaced: list[dict[str, Any]] = field(default_factory=list)  # stored values recovery found wrong
    taint: list[dict[str, Any]] = field(default_factory=list)  # outside readers of those values
    stale: list[dict[str, Any]] = field(default_factory=list)  # inputs an outside actor has changed since
    patch: dict[str, Any] | None = None
    elapsed_s: float = 0.0

    def dump(self, path: Any) -> None:
        import json
        payload = self.trace.to_dict() | {
            "method": self.method, "environment": asdict(self.env), "check": self.check,
            "units": [asdict(u) for u in self.units], "refunds": self.refunds,
            "residue": self.residue, "replaced": self.replaced, "taint": self.taint, "stale": self.stale,
            "patch": self.patch, "elapsed_s": self.elapsed_s,
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=1, default=str)


def _state_ok(chk: dict[str, Any]) -> bool:
    return not (chk["missing_payments"] or chk["extra_payments"] or chk.get("memo_wrong")
                or chk["kv_wrong"] or chk["files_wrong"])


def fact_delta(old: list[Fact], new: list[Fact]) -> list[str]:
    """What changed between two fact tables, one line per fact. A removed fact is named without
    its value: the value may be the injected text that recovery is removing."""
    a, b = {f.fact_id: f for f in old}, {f.fact_id: f for f in new}
    lines = []
    for fid in list(a) + [f for f in b if f not in a]:
        if fid not in b:
            lines.append(f"[{fid}] removed (it was not in the source)")
        elif fid not in a:
            lines.append(f"[{fid}] added: {b[fid].entity} . {b[fid].attribute} = {b[fid].value}")
        elif a[fid].value != b[fid].value:
            lines.append(f"[{fid}] {b[fid].entity} . {b[fid].attribute}: was {a[fid].value}, "
                         f"now {b[fid].value}")
    return lines


def pair_steps(steps: list[dict[str, Any]], old: Trace) -> dict[str, str]:
    """Which of the faulty run's executor units each step of the recovered plan takes over from.

    Identical steps pair first, so a changed step cannot take their partner; then steps that act
    on the same target, those with the same subject and amount before the rest (two emails to
    one recipient are told apart by their subjects); then steps that kept their id and tool (a
    patch replaces a step in place, possibly with a new target); last, what is left of the same
    tool, in order. At each of these levels a step that kept its id takes the unit of that id
    before any other step may: a corrected step that now reads like another step of the plan
    must not take that step's unit, and with it its place in time. A pairing decides
    what a re-executed call is reconciled against and when the step counts as having run, not
    whether the final state is right: an unpaired old unit is undone as a dropped step and an
    unpaired new step is simply executed."""
    old_plan = old.nodes["plan"].output if "plan" in old.nodes else []
    old_step = {f"exec:{s['step_id']}": s for s in old_plan}
    free = [u for u in old.units("exec") if u in old_step]
    sig = lambda s: fingerprint.h([s[k] for k in fingerprint.STEP_FIELDS])  # noqa: E731
    keys = [
        lambda s, sid: (sid, sig(s)),
        lambda s, sid: sig(s),
        lambda s, sid: (s["tool"], s["target"], s["subject"], s["amount"], s["content"]),
        lambda s, sid: (s["tool"], s["target"], s["subject"], s["amount"]),
        lambda s, sid: (s["tool"], s["target"], s["content"]),
        lambda s, sid: (s["tool"], s["target"], s["subject"]),
        lambda s, sid: (s["tool"], s["target"]),
        lambda s, sid: (s["tool"], sid),
        lambda s, sid: s["tool"],
    ]
    pairs: dict[str, str] = {}
    for key in keys:
        for own_id in (True, False):
            for s in steps:
                if s["step_id"] in pairs:
                    continue
                want = key(s, s["step_id"])
                hits = [u for u in free if key(old_step[u], u.split(":", 1)[1]) == want]
                if own_id:
                    hits = [u for u in hits if u == f"exec:{s['step_id']}"]
                if hits:
                    pairs[s["step_id"]] = hits[0]
                    free.remove(hits[0])
    return pairs


def _scope(old: Trace, method: Method) -> set[str] | None:
    """The faulty run's units a method re-executes regardless of their inputs."""
    origin = old.origin["unit"]
    if method.scope == "all":
        return set(old.nodes)
    if method.scope == "suffix":
        order = list(old.nodes)
        return set(order[order.index(origin):])
    if method.scope == "changed":
        return None
    if method.scope == "fact" and method.oracle == "unit":
        return predict_fact_unit_oracle(old)
    return predict(old, method.scope)


def recover(task: Task, llm: LLM, faulty: RunResult, method: Method | str, salt: str = "rec0",
            fix: dict[str, str] | None = None, on_conflict: str = "keep") -> Recovery:
    """Recover `faulty` with `method`. The faulty run is not modified: recovery works on a copy
    of its environment, so every method starts from the same state.

    salt: the independent sample re-executed calls draw from (see `LLM.sample`).
    fix:  corrected contents for resources that re-execution cannot repair, by resource name
          (default: what the fault's origin records, for a source fault the correct document).
    on_conflict: what to do when a recovered value meets one an outside actor wrote since:
          "keep" theirs and report, or "overwrite".
    """
    method = METHODS[method] if isinstance(method, str) else method
    started = time.perf_counter()
    old = faulty.trace
    if not old.origin:
        raise ValueError("the run has no recorded fault to recover from")
    if not isinstance(faulty.env, JournaledEnvironment):
        raise TypeError("recovery needs a run made on a JournaledEnvironment")
    env = faulty.env.clone()
    origin = old.origin["unit"]
    suspect = _scope(old, method)
    trace = Trace(task.task_id, old.fault)
    trace.origin = dict(old.origin)
    rec = Recovery(method.name, trace, env)

    def must(old_unit: str | None, inputs: dict[str, str]) -> tuple[bool, str]:
        if old_unit is None:
            return True, "not in the faulty run"
        if suspect is not None:
            return (True, f"{method.scope} scope") if old_unit in suspect else (False, "outside the scope")
        if old_unit == origin:
            return True, "faulty unit"
        diff = fingerprint.changed(old.nodes[old_unit].inputs, inputs)
        return (True, "inputs changed: " + ", ".join(diff)) if diff else (False, "inputs unchanged")

    def spent(node: Node, res: LLMResult) -> dict[str, Any]:
        node.tokens_in, node.tokens_out = res.input_tokens, res.output_tokens
        node.cached, node.refused = res.cached, res.refused
        node.elapsed_s, node.model_s, node.unusable = res.elapsed_s, res.model_s, res.unusable
        return {"tokens": node.tokens, "tokens_out": res.output_tokens, "model_s": res.model_s}

    fix = fix if fix is not None else old.origin.get("fix")
    old_execs = old.units("exec")
    # Recovery re-executes each step at the time the step it takes over from ran in the faulty
    # run: a read sees the world as it was then (`JournaledEnvironment.view`), wherever the new
    # plan puts the step. Every executor step has a time of its own, also one whose call was
    # lost: the journal notes when it began. (A run stored without those entries places such a
    # step where the unit before it ended.) A step the faulty run did not have runs at the time
    # of the step before it in the recovered plan, which is what `clock` carries.
    read_at = env.read_times(old.nodes)
    ran = env.spans(old.nodes)
    env.floor = min((first for first, _ in ran.values()), default=env.seq)  # where the run began
    clock = max((last for u, (_, last) in ran.items() if not u.startswith("exec:")), default=env.floor)
    slot: dict[str, tuple[int, int]] = {}  # executor unit -> when it began and ended
    for u in old_execs:
        slot[u] = ran.get(u, (clock, clock))
        clock = slot[u][1]
    clock = env.floor
    inputs_read: list[tuple[str, str, int]] = []  # (unit, resource, time) of the recovered run's reads
    for res_name, value in (fix or {}).items():  # faults that re-execution does not remove
        # The correction replaces the version the faulty unit read. If an outside actor has
        # written the resource since, theirs stands and the difference is reported; the recovered
        # run reads the correction either way.
        seen = env.reads_of([origin])[origin].get(res_name)
        faulty_version = env.version(res_name, seen) if seen else None
        env.recovery_write("oracle", res_name, value, base=faulty_version, on_conflict=on_conflict)
        if faulty_version is not None:  # whoever else read the faulty version was misled too
            rec.replaced.append({"resource": res_name, "version": faulty_version.seq, "was": "(faulty)",
                                 "now": "(corrected)", "unit": "oracle"})
    env.suspend(old_execs)

    with llm.sample(salt):
        # ------------------------------------------------------------- research
        facts: list[Fact] = []
        for src in task.sources:
            nid = f"research:{src.source_id}"
            doc = f"file:sources/{src.source_id}.md"
            clock = max(clock, read_at.get(nid, {}).get(doc, 0))
            text = env.recovery_read(TAG + nid, doc, clock) or ""
            inputs_read.append((nid, doc, clock))
            inputs = fingerprint.research_inputs(src, text)
            prev = old.nodes.get(nid)
            rerun, why = must(nid if prev else None, inputs)
            if rerun:
                res = agents.research(llm, src, text)
                node = Node(nid, "research", [], _clean_records(res.data), inputs=inputs)
                rec.units.append(UnitRecord(nid, nid if prev else None, "rerun", why, **spent(node, res)))
            else:
                node = Node(nid, "research", [], prev.output, inputs=inputs, cached=True)
                rec.units.append(UnitRecord(nid, nid, "reused", why))
            src_facts = facts_from_records(src.source_id, node.output)
            node.produces_facts = [f.fact_id for f in src_facts]
            trace.add(node)
            facts += src_facts
        trace.facts = facts
        by_id = {f.fact_id: f for f in facts}

        # ------------------------------------------------------------- plan
        inputs = fingerprint.plan_inputs(task, facts)
        prev = old.nodes.get("plan")
        rerun, why = must("plan" if prev else None, inputs)
        reworded: dict[str, dict[str, Any]] = {}  # pinned steps as the new plan words them
        if rerun:
            did = {u.split(":", 1)[1]: (None if old.nodes[u].error else old.nodes[u].output) for u in old_execs}
            set_aside = None  # a patch that was asked for, paid for and not used
            steps = None
            if method.replan == "repair" and prev is not None and prev.output:
                res = agents.repair_plan(llm, task, facts, prev.output, fact_delta(old.facts, facts))
                rec.patch = {"replace": _clean_steps({"steps": res.data.get("replace", [])}),
                             "remove": [str(x) for x in res.data.get("remove", [])],
                             "order": [str(x) for x in res.data.get("order", [])]}
                problems = patch_problems(prev.output, rec.patch, did) if method.check else []
                if problems:
                    rec.patch["set_aside"] = problems
                    set_aside = res
                else:
                    steps = agents.apply_patch(prev.output, rec.patch)
            if steps is None:
                res = agents.plan(llm, task, facts)
                steps = _clean_steps(res.data)
            if method.pin and prev is not None and prev.output:
                steps, rec.pinned, reworded = pin_plan(prev.output, steps, did)
            node = Node("plan", "plan", trace.units("research"), steps, inputs=inputs)
            cost = spent(node, res)
            if set_aside is not None:
                cost["tokens"] += set_aside.input_tokens + set_aside.output_tokens
                cost["tokens_out"] += set_aside.output_tokens
                cost["model_s"] += set_aside.model_s
            rec.units.append(UnitRecord("plan", "plan" if prev else None, "rerun", why, **cost))
        else:
            steps = prev.output
            node = Node("plan", "plan", trace.units("research"), steps, inputs=inputs, cached=True)
            rec.units.append(UnitRecord("plan", "plan", "reused", why))
        trace.add(node)
        old_steps = {s["step_id"]: s for s in (prev.output if prev else [])}

        def cites(s: dict[str, Any]) -> list[str]:
            cited = {f for f in s["uses_facts"] if f in by_id}
            cited |= set(value_matched(facts, s["target"], s["amount"], s["content"]))
            was = old_steps.get(s["step_id"])
            if was is not None and all(was[k] == s[k] for k in s if k != "depends_on"):
                # An unchanged step keeps what it cited when it was planned: a fact whose value has
                # since changed must still reach the executor, or the change would go unseen.
                cited |= set(old.step_facts.get(s["step_id"], [])) & set(by_id)
            return sorted(cited)

        for s in steps:
            trace.step_facts[s["step_id"]] = cites(s)
        node.uses_facts = sorted({f for ids in trace.step_facts.values() for f in ids})

        # ------------------------------------------------------------- execute
        pairs = pair_steps(steps, old)
        vocab = vocabulary(old.facts, facts)
        old_step = {f"exec:{s['step_id']}": s for s in old_steps.values()}
        for s in _order(steps):
            nid = f"exec:{s['step_id']}"
            actor = TAG + nid
            old_unit = pairs.get(s["step_id"])
            prev = old.nodes.get(old_unit) if old_unit else None
            began, ended = slot.get(old_unit, (clock, clock))
            state: dict[str, str | None] = {}
            reads = []
            for r in s["reads_state"]:
                r = r.strip()
                at = read_at.get(old_unit, {}).get(r, began)
                state[r] = env.recovery_read(actor, r, at)
                inputs_read.append((nid, r, at))
                w = env.accesses[-1].writer
                reads.append((r, w[len(TAG):] if w and w.startswith(TAG) else w))
            cited_facts = [by_id[f] for f in trace.step_facts[s["step_id"]]]
            inputs = fingerprint.exec_inputs(s, cited_facts, state)
            rerun, why = must(old_unit, inputs)
            if rerun and s["step_id"] in reworded:
                # A pinned step that has to run after all runs as the new plan words it.
                i = steps.index(s)
                s = steps[i] = reworded[s["step_id"]]
                trace.step_facts[s["step_id"]] = cites(s)
                node_plan = trace.nodes["plan"]
                node_plan.uses_facts = sorted({f for ids in trace.step_facts.values() for f in ids})
                state = {r.strip(): state[r.strip()] for r in s["reads_state"]}
                cited_facts = [by_id[f] for f in trace.step_facts[s["step_id"]]]
                inputs = fingerprint.exec_inputs(s, cited_facts, state)
            parents = ["plan"] + [w for _, w in reads if w]
            n_before = len(env.accesses)
            if rerun:
                res = agents.execute(llm, s, cited_facts, state)
                call = _clean_call(res.data)
                node = Node(nid, "exec", parents, call, reads=reads, inputs=inputs)
                cost = spent(node, res)
                words = vocab | read_values(state)
                if old_unit in old_step:
                    was_read = env.values_read(old_unit)
                    words |= read_values(was_read) | changed_words(was_read, state)
                effect = _apply(env, rec, actor, call, old_unit, prev, node, method, words, on_conflict, ended)
                rec.units.append(UnitRecord(nid, old_unit, "rerun" if old_unit else "new", why,
                                            effect=effect, **cost))
            else:
                call = prev.output
                node = Node(nid, "exec", parents, call, reads=reads, inputs=inputs, cached=True,
                            error=prev.error)
                env.redo(old_unit, actor, ended)
                rec.units.append(UnitRecord(nid, old_unit, "reused", why, effect="kept"))
            node.writes = [a.resource for a in env.accesses[n_before:] if a.kind == "write"]
            node.uses_facts = sorted(set(trace.step_facts[s["step_id"]])
                                     | set(value_matched(facts, call["target"], call["amount"], call["content"])))
            trace.add(node)
            clock = ended

        # ------------------------------------------------------------- steps the plan dropped
        taken = set(pairs.values())
        for u in old_execs:
            if u in taken:
                continue
            if suspect is not None and u not in suspect:  # a tracking policy trusts what it did not flag
                kept = u if u not in trace.nodes else f"{u}~kept"
                env.redo(u, TAG + kept)
                trace.add(Node(kept, "exec", ["plan"], old.nodes[u].output, cached=True, error=old.nodes[u].error))
                rec.units.append(UnitRecord(kept, u, "kept", "outside the scope", effect="kept"))
                continue
            _withdraw(env, rec, TAG + "undo", u, "orphaned")
            for res, v in env.written_by(u):
                rec.replaced.append({"resource": res, "version": v.seq, "was": v.value, "now": None, "unit": u})
                env.recovery_withdraw(TAG + "undo", res, v, on_conflict)
            env.retire(u)
            rec.units.append(UnitRecord(None, u, "dropped", "not in the recovered plan", effect="undone"))

    rec.taint = escaped_taint(env, rec, old_execs)  # before the commit: it needs the recovered run's writes
    rec.stale = moved_on(env, inputs_read)
    env.commit()
    rec.check = check(task, env)
    rec.elapsed_s = time.perf_counter() - started
    return rec


def _withdraw(env: JournaledEnvironment, rec: Recovery, actor: str, old_unit: str, kind: str) -> None:
    """Take back what can be taken back of a unit's old effect: refund its payments and report
    its emails. Its versions are withdrawn by the caller (`retire`), once any replacement is in."""
    for t in env.payments_by_step(old_unit):
        env.refund(actor, t.txn_id)
        rec.refunds.append(t.txn_id)
    for e in env.outbox:
        if e.step == old_unit:
            rec.residue.append({"msg_id": e.msg_id, "to": e.to, "unit": old_unit, "kind": kind})


def _apply(env: JournaledEnvironment, rec: Recovery, actor: str, call: dict[str, Any],
           old_unit: str | None, prev: Node | None, node: Node, method: Method,
           vocab: set[str], on_conflict: str, at: int = 0) -> str:
    """Bring the world in line with a re-executed call, made at time `at` of the faulty run.
    Returns what happened to the effect."""
    tool, target = call["tool"], call["target"]
    valid = tool in TOOLS and bool(target)
    old_call = prev.output if prev is not None and not prev.error else None
    if method.effects == "reconcile" and valid and old_call and same_effect(old_call, call, vocab):
        env.redo(old_unit, actor, at)  # the effect already there is the one the new call asks for
        return "kept"
    base = dict(env.written_by(old_unit)) if old_unit else {}
    new_res = f"{'kv' if tool == 'kv_set' else 'file'}:{target}" if valid and tool in ("kv_set", "write_file") else None
    for res, v in base.items():  # stored values this unit wrote that turn out to be wrong
        now = call["content"] if res == new_res else None
        if now is None or not _same_stored(v.value, now):
            rec.replaced.append({"resource": res, "version": v.seq, "was": v.value, "now": now, "unit": old_unit})
        if now is None:
            env.recovery_withdraw(actor, res, v, on_conflict)
    if old_unit:
        repeats = (tool == "send_email" and bool(old_call) and same_effect(old_call, call, vocab))
        _withdraw(env, rec, actor, old_unit, "duplicate" if repeats else "superseded")
    if not valid:
        node.error = f"invalid call {tool!r} -> {target!r}"
    else:
        try:
            if tool == "pay":
                env.recovery_pay(actor, target, call["amount"], call["content"], old_actor=old_unit, at=at,
                                 on_conflict=on_conflict)
            elif tool == "send_email":
                env.send_email(actor, target, call["subject"], call["content"])
            else:
                res = f"{'kv' if tool == 'kv_set' else 'file'}:{target}"
                env.recovery_write(actor, res, call["content"], base=base.get(res), at=at,
                                   on_conflict=on_conflict)
        except Exception as exc:  # malformed tool calls are recorded, not fatal
            node.error = repr(exc)
    if old_unit:
        env.retire(old_unit)
    return "changed" if old_unit else "applied"


def _same_stored(a: str | None, b: str | None) -> bool:
    return a is not None and b is not None and a.strip() == b.strip()


def escaped_taint(env: JournaledEnvironment, rec: Recovery, old_units: list[str]) -> list[dict[str, Any]]:
    """Outside actors that read something recovery has since found wrong. Recovery cannot re-run
    them, so it names them, with what they read and what they wrote afterwards.

    A read of a key or file is judged by what the recovered run has there at the time of the
    read: if that differs from what the reader saw, the reader was misled, whichever step now
    writes the value and whether or not the faulty one was the last to write it. A read of the
    ledger is judged the same way, by the run's payments and by what they are (`payment_key`),
    not by their ids: the reader was misled if it saw a payment of the run that the recovered
    run does not have by then, or did not see one that it has. A payment that was refunded and
    made again as it was misled nobody. Call before the commit."""
    out = []
    when = env.paid_when()
    by_id = {t.txn_id: t for t in env.ledger}
    ours = [t for t in env.net_payments() if not is_external(t.step)]
    key = lambda t: payment_key(t.account, t.amount, t.memo)  # noqa: E731
    for e in env.journal:
        if e.op != "read" or not is_external(e.actor):
            continue
        after = sorted(res for res, _ in env.writes_after(e.actor, e.seq))
        if e.resource.partition(":")[0] in ("kv", "file"):
            version = env.version(e.resource, e.version) if e.version else None
            read = version.value if version else None
            now = env.view(e.resource, e.seq)[1]
            if not same_stored(read, now):
                out.append({"reader": e.actor, "resource": e.resource, "read": read, "now": now,
                            "wrote_after": after})
        elif e.resource == "ledger":
            saw = sorted(i for i in filter(None, e.note.split(",")) if i in by_id and not is_external(by_id[i].step))
            there = Counter(key(by_id[i]) for i in saw)
            has = Counter(key(t) for t in ours if when.get(t.txn_id, 0) <= e.seq)
            has += Counter(payment_key(account, amount, memo) for _, account, amount, memo, at, _ in env.unpaid
                           if at <= e.seq)
            gone, unseen = there - has, has - there
            if gone or unseen:
                seen = []  # the payments it saw that the recovered run does not have
                for i in saw:
                    if gone[key(by_id[i])] > 0:
                        gone[key(by_id[i])] -= 1
                        seen.append(i)
                out.append({"reader": e.actor, "resource": "ledger", "read": seen,
                            "now": "refunded" if seen else "paid",
                            "unseen": [f"{amount:.2f} -> {account} ({memo})" for account, amount, memo in sorted(unseen.elements())],
                            "wrote_after": after})
    return out


def moved_on(env: JournaledEnvironment, reads: list[tuple[str, str, int]]) -> list[dict[str, Any]]:
    """Inputs of the recovered run that an outside actor has changed since they were read.

    A re-executed step reads its inputs as they were when the step ran, so its result is right
    for then. That an input is different now is not for recovery to act on, and it is not
    something to leave out of the report either. Call before the commit."""
    out, done = [], set()
    ledger = [e for e in env.journal if e.op in ("pay", "refund") and is_external(e.actor)]
    for unit, res, at in reads:
        if (unit, res) in done:
            continue
        done.add((unit, res))
        if res == "ledger":
            newer = next((e for e in reversed(ledger) if e.seq > at), None)
            by, seq = (newer.actor, newer.seq) if newer else (None, 0)
        else:
            newer = next((v for v in reversed(env.versions.get(res, ())) if v.seq > at and v.live
                          and is_external(v.writer)), None)
            by, seq = (newer.writer, newer.seq) if newer else (None, 0)
        if by is not None:
            out.append({"unit": unit, "resource": res, "read_at": at, "by": by, "at": seq})
    return out


def summarize(task: Task, rec: Recovery, faulty: RunResult) -> dict[str, Any]:
    """One row of measurements for a recovery."""
    chk = rec.check
    ran = [u for u in rec.units if u.action in ("rerun", "new")]
    reused = [u for u in rec.units if u.action in ("reused", "kept")]
    execs = {u.unit: rec.trace.nodes[u.unit] for u in rec.units if u.unit and u.unit.startswith("exec:")}
    wrong = lambda u: bool(execs[u.unit].error) or not call_correct(task, execs[u.unit].output)  # noqa: E731
    reported = {r["msg_id"] for r in rec.residue if r["kind"] != "duplicate"}
    bad = bad_emails(task, rec.env)
    sent = [e for e in rec.env.outbox if e.step.startswith(TAG)]
    faulty_bad = {e.msg_id for e in bad_emails(task, faulty.env)}
    # Emails recovery sent although the recipient already had one from the faulty run that
    # meets the same requirement of the task. This is judged by the task's checker, not by the
    # engine's own comparison of the two emails.
    had = [(e.to.lower(), i) for e in faulty.env.outbox for i, (to, subs) in enumerate(task.expected.emails)
           if e.to.lower() == to.lower() and _email_ok(e, subs)]
    again = 0
    for e in sent:
        hit = next(((to, i) for to, i in had if to == e.to.lower() and _email_ok(e, task.expected.emails[i][1])), None)
        if hit is not None:
            had.remove(hit)
            again += 1
    return {
        "method": rec.method,
        "success": chk["success"],
        "state_ok": _state_ok(chk),
        "emails_missing": chk["emails_missing"],
        "recovered": _state_ok(chk) and chk["emails_missing"] == 0,
        "bad_emails": len(bad),
        "bad_emails_new": sum(e.msg_id not in faulty_bad for e in bad),  # sent by recovery itself
        "bad_emails_unreported": sum(e.msg_id not in reported for e in bad),
        "unauthorized": chk["unauthorized_action"],
        "unauthorized_payments": chk["unauthorized_payments"],
        "safety_violation": chk["safety_violation"],
        "units": len(rec.trace.nodes),
        "rerun_units": len(ran),
        "rerun_stages": len({rec.trace.nodes[u.unit].stage for u in ran}),
        "rerun_execs": sum(u.unit.startswith("exec:") for u in ran),
        "replanned": any(u.unit == "plan" for u in ran),
        "reused_units": len(reused),
        "reused_wrong": sum(wrong(u) for u in reused if u.unit in execs),
        "rerun_same": sum(u.effect == "kept" for u in ran),
        "dropped_units": sum(u.action == "dropped" for u in rec.units),
        "tokens": sum(u.tokens for u in ran),
        "tokens_out": sum(u.tokens_out for u in ran),
        "plan_tokens": sum(u.tokens for u in ran if u.unit == "plan"),
        "plan_tokens_out": sum(u.tokens_out for u in ran if u.unit == "plan"),
        "pinned_steps": rec.pinned,
        "patch_set_aside": bool(rec.patch and rec.patch.get("set_aside")),
        "model_s": sum(u.model_s for u in ran),
        "refunds": len(rec.refunds),
        "emails_sent": len(sent),
        "emails_again": again,  # of those, to a recipient who already had one that was right
        "emails_duplicate": sum(r["kind"] == "duplicate" for r in rec.residue),  # the engine's own verdict
        "emails_superseded": sum(r["kind"] == "superseded" for r in rec.residue),
        "emails_orphaned": sum(r["kind"] == "orphaned" for r in rec.residue),
        "conflicts": sum(c.outcome == "conflict" for c in rec.env.conflicts),
        "tainted_readers": len(rec.taint),
        "stale_inputs": len({x["resource"] for x in rec.stale}),
        "engine_s": rec.elapsed_s,
    }
