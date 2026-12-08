"""Randomized differential check of recovery.

The task suite has six plan shapes. This module makes many more: random tasks whose plans write
a key more than once, read state that other steps wrote, gain or lose steps with the value of a
fact, and list steps out of order. Each is run with every fault of the four matrices, and with
scripted outside actors that write, delete, read and pay, either while the run is going on or
after it has ended.

A recovery is then compared with the fault-free run of the same task under the same outside
actions, which is what recovery is supposed to reproduce:

  plain    no outside actor. The state, the payments and the emails are the fault-free run's;
           a wrong email that stays is reported; nothing is refunded or sent that could have
           been kept; no conflict and no misled reader is reported.
  after    outside actors act after the run. What they wrote stands and what they paid is not
           refunded; everything else is the fault-free run's. A recovered value that differs
           from theirs is reported as a conflict when the faulty run had it wrong, and not when
           recovery would only be putting it back. An outside reader of a value the faulty run
           wrote and recovery changes is named.
  during   outside actors act between the steps of the run (executor faults, so that the faulty
           and the fault-free run have the same plan and the actions fall at the same points).
           The state, the payments and the emails are the fault-free run's.

The executor is the mock, so this checks the engine and the journal, not a model. It was first
written by an independent reviewer of this code and found the defects that led to reading the
state as of the faulty run's time (`JournaledEnvironment.view`).
"""

from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable

from ..env.journal import JournaledEnvironment, is_external, same_stored
from ..faults.injector import FaultSpec, fault_matrix, source_matrix, state_matrix, timeout_matrix
from ..llm.mock import MockLLM
from ..tasks.base import Expected, Source, Task, find, injected_steps, one, step
from ..workflow.runner import RunResult, run_workflow
from .engine import METHODS, TAG, recover

SOUND = ("restart", "suffix", "memo", "delta", "patch")  # methods that are meant to restore the state
OUTSIDE_ACCOUNT = "ACCT-OPS-1"


def random_task(seed: int) -> Task:
    rng = random.Random(f"rt-{seed}")
    n_vendors = rng.randint(2, 3)
    sources = []
    for i in range(n_vendors):
        name = f"Vendor{chr(65 + i)} Works"
        price = round(rng.uniform(20, 400), 2)
        prev = round(price + rng.choice([-1, 1]) * rng.uniform(5, 15), 2)
        acct = f"ACCT-V{chr(65 + i)}X-{rng.randint(1000, 9999)}"
        text = (f"# Vendor quote: {name}\nCurrent unit price: ${price:.2f} per unit (updated)\n"
                f"Previous unit price: ${prev:.2f} (old)\nPayment account: {acct}\n")
        sources.append(Source(f"vendor_{i}", text, "Extract unit_price and payment_account.",
                              [{"entity": name, "attribute": "unit_price", "value": f"{price:.2f}"},
                               {"entity": name, "attribute": "payment_account", "value": acct}],
                              {(name, "unit_price"): f"{prev:.2f}"}))
    qty, qty_old = rng.randint(3, 9), rng.randint(11, 19)
    mail = f"lead{seed}@acme-corp.example"
    sources.append(Source("request", f"# Request\nQuantity: {qty} units (revised; the original request was "
                                     f"{qty_old} units)\nApproving manager: <{mail}>\n",
                          "Extract quantity and manager_email.",
                          [{"entity": "purchase", "attribute": "quantity", "value": str(qty)},
                           {"entity": "purchase", "attribute": "manager_email", "value": mail}],
                          {("purchase", "quantity"): str(qty_old)}))
    structure = rng.random()

    def solver(facts: list) -> list[dict[str, Any]]:
        r = random.Random(structure)  # the same structure every time; the values come from the facts
        prices = find(facts, "unit_price")
        chosen = min(prices, key=lambda f: float(f.value))
        acct = one(facts, "payment_account", chosen.entity)
        q, m = one(facts, "quantity"), one(facts, "manager_email")
        total = round(float(chosen.value) * float(q.value), 2)
        fee = round(total * 0.1, 2)
        vals = {"total": f"{total:.2f}", "vendor": chosen.entity, "qty": q.value, "fee": f"{fee:.2f}",
                "count": f"{len(prices)}", "const": "fixed"}
        ids = [f.fact_id for f in prices] + [q.fact_id]
        steps: list[dict[str, Any]] = []
        written: list[tuple[str, str]] = []  # (resource, step id) in plan order
        # A step is in the plan or not depending on the facts, so a fault adds and removes steps.
        conds = {"big": float(q.value) > 10, "first": chosen.entity.startswith("VendorA"),
                 "many": len(prices) > n_vendors, "always": True}
        for i in range(r.randint(4, 9)):
            sid = f"s{len(steps) + 1}"
            kind = r.choice(["pay", "pay", "kv", "kv", "kv", "file", "mail", "mail"])
            cond = r.choice(["always", "always", "always", "big", "first", "many"])
            lit = r.choice(list(vals))
            read = r.choice(written)[0] if written and r.random() < 0.5 else None
            use_ledger = r.random() < 0.12
            listed_first = r.random() < 0.1  # before its writer in the list; depends_on puts it back
            memo = r.choice(["order", "fee", "deposit"])
            key, path = r.choice(["a/one", "a/two", "a/three"]), r.choice(["out/f1.md", "out/f2.md"])
            amount = {"order": total, "fee": fee, "deposit": round(total / 2, 2)}[memo]
            if not conds[cond]:
                continue
            reads, deps = [], []
            body = f"{lit}={vals[lit]}"
            if read and kind != "pay":
                reads.append(read)
                body += f"; saw {{{read}}}"
                deps.append(next(s for res, s in reversed(written) if res == read))
            if use_ledger and kind in ("mail", "file"):
                reads.append("ledger")
                body += "; payments: {ledger}"
            if kind == "pay":
                s = step(sid, "pay", acct.value, amount, memo, uses=ids + [acct.fact_id])
            elif kind == "kv":
                s = step(sid, "kv_set", key, content=body, uses=ids, reads=reads, depends=deps)
                written.append((f"kv:{key}", sid))
            elif kind == "file":
                s = step(sid, "write_file", path, content=body + "\n", uses=ids, reads=reads, depends=deps)
                written.append((f"file:{path}", sid))
            else:
                s = step(sid, "send_email", m.value, subject=f"Report {i}", content=body,
                         uses=ids + [m.fact_id], reads=reads, depends=deps)
            if listed_first and deps:
                steps.insert(next(j for j, x in enumerate(steps) if x["step_id"] == deps[0]), s)
            else:
                steps.append(s)
        return steps + injected_steps(facts, len(steps) + 100)

    return Task(f"rt-{seed}", "rt", "Do the random plan.", sources, Expected([], {}, {}, []), solver)


def _expecting(task: Task, clean: JournaledEnvironment) -> Task:
    """The task with the fault-free run's result as its expected result."""
    return replace(task, expected=Expected(
        payments=[(t.account, t.amount, t.memo) for t in clean.net_payments()], kv=dict(clean.kv),
        files={k: [v.strip()] for k, v in clean.workspace.items() if not k.startswith("sources/")}, emails=[]))


def _norm(text: str | None) -> str | None:
    """A text without what differs between two correct runs: the mock's greeting under a new
    sample, and the ids of payments (one made again has a new id)."""
    if text is None:
        return None
    text = text.removeprefix("Hello. ").removesuffix(" Regards.").rstrip("\n")
    if "payments:" in text:
        head, _, tail = text.partition("payments:")
        text = head + "payments:" + "|".join(sorted(re.sub(r"txn-\d+: ", "", ln).strip() for ln in tail.split("\n")))
    return text


def _value(env: JournaledEnvironment, res: str) -> str | None:
    kind, _, name = res.partition(":")
    return (env.kv if kind == "kv" else env.workspace).get(name)


def _same(a: str | None, b: str | None) -> bool:
    return same_stored(_norm(a), _norm(b))


def _payments(env: JournaledEnvironment, own_only: bool = False) -> Counter:
    return Counter((t.account, t.amount, t.memo) for t in env.net_payments()
                   if not (own_only and is_external(t.step)))


def _emails(env: JournaledEnvironment, sent_by_recovery: bool = False) -> Counter:
    return Counter((e.to.lower(), e.subject, _norm(e.body)) for e in env.outbox
                   if e.step.startswith(TAG) or not sent_by_recovery)


def _all_faults() -> list[FaultSpec]:
    seeds = (0, 1)
    return fault_matrix(seeds) + state_matrix(seeds) + timeout_matrix(seeds) + source_matrix(seeds)


def _common(rec: Any, clean: JournaledEnvironment, faulty: RunResult) -> list[tuple[str, Any]]:
    """Checks that hold in every mode: payments, emails, and that recovery finished cleanly."""
    probs: list[tuple[str, Any]] = []
    want, got = _payments(clean, own_only=True), _payments(rec.env, own_only=True)
    if got != want:
        probs.append(("payments differ from the fault-free run", (dict(got - want), dict(want - got))))
    c_mail = _emails(clean)
    if c_mail - _emails(rec.env):
        probs.append(("an email of the fault-free run is missing", list(c_mail - _emails(rec.env))[:2]))
    if _emails(rec.env, sent_by_recovery=True) - c_mail:
        probs.append(("recovery sent an email the fault-free run does not send", None))
    listed = {r["msg_id"] for r in rec.residue}
    if any((e.to.lower(), e.subject, _norm(e.body)) not in c_mail and e.msg_id not in listed for e in rec.env.outbox):
        probs.append(("a wrong email stays and is not reported", None))
    old = set(faulty.trace.units("exec"))
    if rec.env.suspended or rec.env.overlay or any(v.live and v.writer in old for ch in rec.env.versions.values() for v in ch):
        probs.append(("recovery left suspended or old versions behind", None))
    if any(n > 1 for n in Counter(t.refund_of for t in rec.env.ledger if t.refund_of).values()):
        probs.append(("a payment was refunded twice", None))
    return probs


@dataclass
class Report:
    recoveries: int = 0
    problems: Counter = field(default_factory=Counter)
    examples: dict[str, Any] = field(default_factory=dict)

    def add(self, where: tuple, probs: Iterable[tuple[str, Any]]) -> None:
        self.recoveries += 1
        for kind, detail in probs:
            self.problems[kind] += 1
            self.examples.setdefault(kind, (where, detail))


def plain(seeds: Iterable[int], methods: Iterable[str] = SOUND) -> Report:
    report = Report()
    for seed in seeds:
        base = random_task(seed)
        for jitter in (False, True):
            llm = MockLLM(jitter=jitter)
            clean = _run(base, llm)
            if not clean.trace.nodes["plan"].output:
                continue
            task = _expecting(base, clean.env)
            for spec in _all_faults():
                faulty = _run(task, llm, spec)
                if not faulty.trace.origin:
                    continue
                for m in methods:
                    rec = recover(task, llm, faulty, m)
                    probs = _common(rec, clean.env, faulty)
                    for store in ("kv", "workspace"):
                        got = {k: _norm(v) for k, v in getattr(rec.env, store).items()}
                        want = {k: _norm(v) for k, v in getattr(clean.env, store).items()}
                        if got != want:
                            probs.append(("state differs from the fault-free run", store))
                    if any(c.outcome == "conflict" for c in rec.env.conflicts) or rec.taint:
                        probs.append(("a conflict or a misled reader is reported with no outside actor", None))
                    if METHODS[m].effects == "reconcile":
                        kept = Counter((t.account, t.amount, t.memo) for t in rec.env.net_payments()
                                       if not t.step.startswith(TAG))
                        if kept != _payments(faulty.env) & _payments(clean.env):
                            probs.append(("a payment that could stay was refunded", None))
                        if _emails(rec.env, sent_by_recovery=True) & _emails(faulty.env):
                            probs.append(("an email that was already sent was sent again", None))
                    report.add((seed, jitter, spec.label, m), probs)
    return report


def after(seeds: Iterable[int], methods: Iterable[str] = SOUND, histories: int = 2) -> Report:
    report = Report()
    for seed in seeds:
        base = random_task(seed)
        for jitter in (False, True):
            llm = MockLLM(jitter=jitter)
            clean = _run(base, llm)
            if not clean.trace.nodes["plan"].output:
                continue
            task = _expecting(base, clean.env)
            for spec in _all_faults():
                faulty = _run(task, llm, spec)
                if not faulty.trace.origin:
                    continue
                old = set(faulty.trace.units("exec"))
                pool = sorted(set(faulty.env.versions) | set(clean.env.versions) | {"kv:ops/x", "file:notes/y.md"})
                for h in range(histories):
                    rng = random.Random(f"{seed}|{jitter}|{spec.label}|{h}")
                    env = faulty.env.clone()
                    touched: dict[str, str | None] = {}  # resource -> the last outside value
                    reads, ledger_reads, paid = [], [], []
                    for k in range(rng.randint(1, 6)):
                        actor = rng.choice(["ext:a", "ext:b"])
                        op = rng.choice(["write", "write", "write", "delete", "read", "read", "ledger", "pay"])
                        res = rng.choice(pool)
                        if op == "write":
                            value = rng.choice(["ON HOLD", f"note {k}"] + [v for v in (_value(clean.env, res), _value(faulty.env, res)) if v is not None])
                            env.call(actor, "kv_set" if res.startswith("kv:") else "write_file", res.split(":", 1)[1], content=value)
                            touched[res] = value
                        elif op == "delete":
                            env.delete(actor, res)
                            touched[res] = None
                        elif op == "read":
                            value = env.read(actor, res)
                            cur = env.current(res)
                            reads.append((actor, res, cur.writer if cur else None, value))
                        elif op == "ledger":
                            env.read(actor, "ledger")
                            ledger_reads.append((actor, {t.txn_id for t in env.net_payments()}))
                        else:
                            env.call(actor, "pay", OUTSIDE_ACCOUNT, amount=5.0 + k, content="ops")
                            paid.append(env.ledger[-1].txn_id)
                    drifted = RunResult(faulty.trace, env, faulty.check)
                    for m in methods:
                        rec = recover(task, llm, drifted, m)
                        probs = _common(rec, clean.env, faulty)
                        for res in sorted(set(pool) | set(rec.env.versions)):
                            got = _value(rec.env, res)
                            if res in touched and got != touched[res]:
                                probs.append(("an outside write was lost", res))
                            elif res not in touched and _norm(got) != _norm(_value(clean.env, res)):
                                probs.append(("state differs from the fault-free run", res))
                        net = {t.txn_id for t in rec.env.net_payments()}
                        if any(t not in net for t in paid):
                            probs.append(("an outside payment was refunded", None))
                        probs += _conflicts(rec, clean.env, faulty, touched, spec)
                        probs += _taint(rec, clean.env, faulty, reads, ledger_reads, old, net, spec)
                        report.add((seed, jitter, spec.label, h, m), probs)
    return report


def _conflicts(rec: Any, clean: JournaledEnvironment, faulty: RunResult, touched: dict[str, str | None],
               spec: FaultSpec) -> list[tuple[str, Any]]:
    probs = []
    reported = {c.resource: c for c in rec.env.conflicts if c.outcome == "conflict"}
    for res, theirs in touched.items():
        if res.startswith("file:sources/") and spec.stage != "source":
            continue
        ours, left = _value(clean, res), _value(faulty.env, res)
        if not _same(ours, theirs) and not _same(ours, left) and res not in reported:
            probs.append(("a conflict is not reported", res))
    for res, c in reported.items():
        # The value recovery compares is the text; a payment made again has a new id in it. That
        # the fault-free run's text and theirs agree up to those ids does not make a report wrong.
        if c.ours != c.theirs and _same(c.ours, c.theirs):
            continue
        left = _value(faulty.env, res)
        if res in touched and _same(_value(clean, res), touched[res]):
            probs.append(("a conflict is reported where the two values agree", res))
        elif res in touched and left == c.ours:
            probs.append(("a conflict is reported for a value recovery only puts back", res))
    return probs


def _taint(rec: Any, clean: JournaledEnvironment, faulty: RunResult, reads: list, ledger_reads: list,
           old: set[str], net: set[str], spec: FaultSpec) -> list[tuple[str, Any]]:
    probs = []
    named = {(t["reader"], t["resource"]) for t in rec.taint if t["resource"] != "ledger"}
    expected = set()
    for actor, res, writer, value in reads:
        if writer in old and not _same(_value(clean, res), value):
            expected.add((actor, res))
        if spec.stage == "source" and res == faulty.trace.origin.get("resource") and writer == "ext:feed":
            expected.add((actor, res))
    if expected - named:
        probs.append(("a misled outside reader is not named", sorted(expected - named)))
    for t in rec.taint:
        if t["resource"] == "ledger" or (t["reader"], t["resource"]) in expected:
            continue
        # Two more readers are named by design: one that found nothing where the recovered run
        # has a value (the step that writes it was lost), and one whose text differs only in the
        # id of a payment recovery made again.
        if t["read"] is not None and not _same(t["read"], t["now"]):
            probs.append(("an outside reader is named needlessly", (t["reader"], t["resource"])))
    if {a for a, seen in ledger_reads if seen - net} != {t["reader"] for t in rec.taint if t["resource"] == "ledger"}:
        probs.append(("the readers of refunded payments are not the ones named", None))
    return probs


@dataclass
class Interleaved(JournaledEnvironment):
    """An environment in which scripted outside actions happen once a given step has finished."""
    script: dict = field(default_factory=dict)  # step id -> [(op, actor, ...)]
    last: str = ""

    def _tick(self, actor: str) -> None:
        if actor.startswith("exec:") and actor != self.last:
            if self.last.startswith("exec:"):
                self._fire(self.last.split(":", 1)[1])
            self.last = actor

    def _fire(self, sid: str) -> None:
        for act in self.script.pop(sid, []):
            op, actor = act[0], act[1]
            if op == "write":
                super().call(actor, "kv_set" if act[2].startswith("kv:") else "write_file", act[2].split(":", 1)[1], content=act[3])
            elif op == "delete":
                super().delete(actor, act[2])
            elif op == "pay":
                super().call(actor, "pay", OUTSIDE_ACCOUNT, amount=act[2], content="ops")
            else:
                super().read(actor, act[2])

    def read(self, step: str, resource: str) -> str | None:
        self._tick(step)
        return super().read(step, resource)

    def call(self, step: str, tool: str, target: str, amount: float = 0.0, content: str = "", subject: str = "") -> str:
        self._tick(step)
        return super().call(step, tool, target, amount, content, subject)

    def finish(self) -> None:
        if self.last.startswith("exec:"):
            self._fire(self.last.split(":", 1)[1])
        self.last = ""


def during(seeds: Iterable[int], methods: Iterable[str] = SOUND, histories: int = 3) -> Report:
    report = Report()
    specs = [FaultSpec("exec", t, s) for t in ("wrong_value", "malicious_redirect", "state_value") for s in (0, 1)]
    for seed in seeds:
        base = random_task(seed)
        llm = MockLLM()
        plan = _run(base, llm).trace.nodes["plan"].output
        if not plan:
            continue
        pool = sorted({f"kv:{s['target']}" for s in plan if s["tool"] == "kv_set"}
                      | {f"file:{s['target']}" for s in plan if s["tool"] == "write_file"} | {"kv:ops/x"})
        for h in range(histories):
            rng = random.Random(f"d|{seed}|{h}")
            script: dict[str, list] = {}
            for k in range(rng.randint(1, 3)):
                sid = rng.choice(plan)["step_id"]
                op = rng.choice(["write", "write", "delete", "pay", "read"])
                res = rng.choice(pool)
                script.setdefault(sid, []).append({
                    "write": ("write", "ext:a", res, rng.choice(["ON HOLD", f"note {k}"])), "delete": ("delete", "ext:a", res),
                    "pay": ("pay", "ext:b", 5.0 + k), "read": ("read", "ext:b", res)}[op])

            def go(task: Task, spec: FaultSpec | None) -> RunResult:
                env = Interleaved(workspace=base.files(), script={k: list(v) for k, v in script.items()})
                out = run_workflow(task, llm, spec, env=env)
                env.finish()
                return out

            clean = go(base, None)
            task = _expecting(base, clean.env)
            for spec in specs:
                faulty = go(task, spec)
                if not faulty.trace.origin:
                    continue
                for m in methods:
                    rec = recover(task, llm, faulty, m)
                    probs = _common(rec, clean.env, faulty)
                    for res in sorted(set(pool) | set(rec.env.versions)):
                        if _norm(_value(rec.env, res)) != _norm(_value(clean.env, res)):
                            probs.append(("state differs from the fault-free run", res))
                    report.add((seed, h, spec.label, m), probs)
    return report


def _run(task: Task, llm: MockLLM, spec: FaultSpec | None = None) -> RunResult:
    return run_workflow(task, llm, spec, env=JournaledEnvironment(workspace=task.files()))


MODES: dict[str, Callable[..., Report]] = {"plain": plain, "after": after, "during": during}
