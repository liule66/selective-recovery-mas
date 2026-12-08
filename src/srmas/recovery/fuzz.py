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
           wrote and recovery changes is named, and so is a reader of the ledger that saw a
           payment the recovered run does not keep or missed one it has. An input that an
           outside actor changed after it was read is listed. An outside actor may also refund
           one of the run's payments or pay what the run owes: recovery then pays nothing the
           fault-free run does not pay, does not pay again what was refunded, and reports each
           payment it leaves to them.
  during   outside actors act between the steps of the run. A fault is used when it leaves the
           shape of the plan and the points at which the actions fall as they are in the
           fault-free run, which is then still the reference; re-planning, pinning and plan
           patches are covered, with whatever order a patch gives the steps. The state, the
           payments and the emails are the fault-free run's.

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
OTHER_MATTER = "another matter"  # the memo of an outside payment that only looks like one the run owes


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


def payment_key(account: str, amount: float, memo: str) -> tuple[str, float, str]:
    """What makes two payments the same one: the account, the amount, and the memo without its
    case and spacing. The check states this itself, apart from the engine it checks."""
    return account.strip(), round(float(amount), 2), " ".join(memo.split()).casefold()


def _payments(env: JournaledEnvironment, own_only: bool = False) -> Counter:
    return Counter((t.account, t.amount, t.memo) for t in env.net_payments()
                   if not (own_only and is_external(t.step)))


def _emails(env: JournaledEnvironment, sent_by_recovery: bool = False) -> Counter:
    return Counter((e.to.lower(), e.subject, _norm(e.body)) for e in env.outbox
                   if e.step.startswith(TAG) or not sent_by_recovery)


def _all_faults() -> list[FaultSpec]:
    seeds = (0, 1)
    return fault_matrix(seeds) + state_matrix(seeds) + timeout_matrix(seeds) + source_matrix(seeds)


def _common(rec: Any, clean: JournaledEnvironment, faulty: RunResult, ledger_touched: bool = False,
            ) -> list[tuple[str, Any]]:
    """Checks that hold in every mode: payments, emails, and that recovery finished cleanly.
    ledger_touched: an outside actor refunded a payment of the run or paid what it owes; the
    payments are then checked by `_ledger`."""
    probs: list[tuple[str, Any]] = []
    want, got = _payments(clean, own_only=True), _payments(rec.env, own_only=True)
    if got != want and not ledger_touched:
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


def about_report(kind: str) -> bool:
    """Whether a kind of difference concerns what recovery reported (a conflict, a misled reader,
    a changed input, a payment left to others, an email left behind) and not what it did."""
    return any(word in kind for word in ("reported", "named", "listed", "said"))


@dataclass
class Report:
    recoveries: int = 0
    differing: int = 0  # recoveries with at least one difference
    acted: int = 0  # of them, those that differ in what recovery did, not only in what it reported
    skipped: int = 0  # faulty runs with no reference (mode `during`)
    cases: Counter = field(default_factory=Counter)  # faulty runs recovered, by the stage of the fault
    problems: Counter = field(default_factory=Counter)
    examples: dict[str, Any] = field(default_factory=dict)

    def add(self, where: tuple, probs: Iterable[tuple[str, Any]]) -> None:
        self.recoveries += 1
        probs = list(probs)
        self.differing += bool(probs)
        self.acted += any(not about_report(kind) for kind, _ in probs)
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


def after(seeds: Iterable[int], methods: Iterable[str] = SOUND, histories: int = 2,
          ledger_histories: int = 1) -> Report:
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
                for h in range(histories + ledger_histories):  # the later ones also act on the run's payments
                    rng = random.Random(f"{seed}|{jitter}|{spec.label}|{h}")
                    env = faulty.env.clone()
                    touched: dict[str, str | None] = {}  # resource -> the last outside value
                    reads, ledger_reads, paid = [], [], []
                    took_back, settled = [], []  # the run's payments they refunded; payments they made for it
                    for k in range(rng.randint(1, 6)):
                        actor = rng.choice(["ext:a", "ext:b"])
                        op = rng.choice(["write", "write", "write", "delete", "read", "read", "ledger", "pay", "alike"]
                                        + (["refund", "settle"] if h >= histories else []))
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
                        elif op == "refund":
                            mine = [t for t in env.net_payments() if not is_external(t.step)]
                            if mine:
                                took_back.append(rng.choice(mine))
                                env.refund(actor, took_back[-1].txn_id)
                        elif op == "settle":
                            owed = sorted(_payments(clean.env, own_only=True))
                            if owed:
                                account, amount, memo = rng.choice(owed)
                                env.call(actor, "pay", account, amount=amount, content=memo)
                                settled.append(env.ledger[-1])
                                paid.append(env.ledger[-1].txn_id)
                        elif op == "alike":  # a payment of their own that looks like one the run owes
                            owed = sorted(_payments(clean.env, own_only=True))
                            if owed:
                                account, amount, _ = rng.choice(owed)
                                env.call(actor, "pay", account, amount=amount, content=OTHER_MATTER)
                                paid.append(env.ledger[-1].txn_id)
                        else:
                            env.call(actor, "pay", OUTSIDE_ACCOUNT, amount=5.0 + k, content="ops")
                            paid.append(env.ledger[-1].txn_id)
                    drifted = RunResult(faulty.trace, env, faulty.check)
                    ledger_touched = bool(took_back or settled)
                    for m in methods:
                        rec = recover(task, llm, drifted, m)
                        probs = _common(rec, clean.env, faulty, ledger_touched)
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
                        probs += _taint(rec, clean.env, faulty, reads, [] if ledger_touched else ledger_reads,
                                        old, net, spec)
                        probs += _stale(rec, touched, bool(paid or took_back))
                        if ledger_touched:
                            probs += _ledger(rec, clean.env, faulty, took_back, settled)
                        report.add((seed, jitter, spec.label, h, m), probs)
    return report


def _stale(rec: Any, touched: dict[str, str | None], ledger_moved: bool) -> list[tuple[str, Any]]:
    """Every input of the recovered run that an outside actor changed afterwards is listed, and
    nothing else is. (After the run, every outside change is later than every read.)"""
    read = {f"file:sources/{n.split(':', 1)[1]}.md" for n in rec.trace.units("research")}
    read |= {r for n in rec.trace.units("exec") for r, _ in rec.trace.nodes[n].reads}
    want = {r for r in read if r in touched or (r == "ledger" and ledger_moved)}
    got = {x["resource"] for x in getattr(rec, "stale", ())}  # an engine that keeps no such list reports none
    return [("the inputs listed as changed since are not the ones an outside actor changed",
             (sorted(want - got), sorted(got - want)))] if got != want else []


def _ledger(rec: Any, clean: JournaledEnvironment, faulty: RunResult, took_back: list, settled: list,
            ) -> list[tuple[str, Any]]:
    """The payments, when an outside actor has refunded some of the run's or paid what it owes."""
    probs: list[tuple[str, Any]] = []
    want, got = _payments(clean, own_only=True), _payments(rec.env, own_only=True)
    if got - want:
        probs.append(("recovery paid what the fault-free run does not pay", dict(got - want)))
    left = [c for c in rec.env.conflicts if c.resource.startswith("ledger:") and c.outcome != "overwritten"]
    if sum((want - got).values()) != len(left):
        probs.append(("a payment left to an outside actor is not reported, or one is reported and paid",
                      (dict(want - got), [(c.resource, c.outcome) for c in left])))
    if sum(c.outcome == "converged" for c in left) > len(settled):
        probs.append(("more payments are said to have been made by others than they made", None))
    net = rec.env.net_payments()
    for t in took_back:  # the step that paid it runs again and pays: it must not, and must say so
        again = [u for u in rec.units if u.old == t.step and u.unit and rec.trace.nodes[u.unit].output["tool"] == "pay"
                 and not rec.trace.nodes[u.unit].error]
        if any(p.step == TAG + u.unit for u in again for p in net):
            probs.append(("a payment an outside actor refunded was made again", t.txn_id))
        if again and not any(c.resource == f"ledger:{t.txn_id}" for c in rec.env.conflicts):
            probs.append(("a refund by an outside actor is not reported", t.txn_id))
    # Where the faulty run had no payment like one the fault-free run makes, every step that
    # makes it finds it missing: theirs stand in for the run's, one for one. (With a refund in
    # the history a payment may be left out for that reason instead.)
    if took_back:
        return probs
    content = lambda t: payment_key(t.account, t.amount, t.memo)  # noqa: E731
    had = Counter(content(t) for t in faulty.env.ledger if t.refund_of is None and not is_external(t.step))
    theirs = Counter(content(t) for t in settled)
    n_want, n_got = Counter(), Counter()
    for triple, n in want.items():
        n_want[payment_key(*triple)] += n
    for triple, n in got.items():
        n_got[payment_key(*triple)] += n
    for c, n in n_want.items():
        if had[c] == 0 and n_got[c] != n - min(n, theirs[c]):
            probs.append(("a payment an outside actor made for the run was made again, or one was not made",
                          (c, n, theirs[c], n_got[c])))
    return probs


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
    # A reader of the ledger was misled if the payments of the run it saw are not the ones the
    # fault-free run makes: by what they are, since one refunded and made again has a new id.
    by_id = {t.txn_id: t for t in rec.env.ledger}
    owed = Counter(payment_key(*triple) for triple, n in _payments(clean, own_only=True).items() for _ in range(n))
    saw = lambda seen: Counter(payment_key(by_id[i].account, by_id[i].amount, by_id[i].memo)  # noqa: E731
                               for i in seen if not is_external(by_id[i].step))
    misled = {a for a, seen in ledger_reads if saw(seen) != owed}
    if ledger_reads and misled != {t["reader"] for t in rec.taint if t["resource"] == "ledger"}:
        probs.append(("the readers of the ledger that were misled are not the ones named", None))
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
            elif op == "alike":
                super().call(actor, "pay", act[2], amount=act[3], content=OTHER_MATTER)
            else:
                super().read(actor, act[2])

    def begin(self, step: str) -> None:
        self._tick(step)
        super().begin(step)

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


def _shape(plan: list[dict[str, Any]]) -> list[tuple]:
    """What of a plan decides where a scripted outside action falls and what it meets."""
    return [(s["step_id"], s["tool"], s["target"] if s["tool"] in ("kv_set", "write_file") else "",
             tuple(s["reads_state"]), tuple(s["depends_on"])) for s in plan]


def _timeline(env: JournaledEnvironment) -> list[tuple]:
    """The executor steps and the outside actions in the order they happened."""
    out: list[tuple] = []
    for e in env.journal:
        if e.actor.startswith("exec:"):
            if ("step", e.actor) not in out:
                out.append(("step", e.actor))
        elif is_external(e.actor) and e.actor != "ext:feed":
            v = env.version(e.resource, e.version) if e.version and e.op in ("write", "delete") else None
            out.append((e.op, e.actor, "ledger" if e.resource.startswith("ledger:") else e.resource, v.value if v else None))
    return out


def during(seeds: Iterable[int], methods: Iterable[str] = SOUND, histories: int = 3) -> Report:
    report = Report()
    for seed in seeds:
        base = random_task(seed)
        for jitter in (False, True):
            llm = MockLLM(jitter=jitter)
            alone = _run(base, llm)
            plan = alone.trace.nodes["plan"].output
            if not plan:
                continue
            owed = sorted({(t.account, t.amount) for t in alone.env.net_payments()})
            pool = sorted({f"kv:{s['target']}" for s in plan if s["tool"] == "kv_set"}
                          | {f"file:{s['target']}" for s in plan if s["tool"] == "write_file"} | {"kv:ops/x"})
            for h in range(histories):
                rng = random.Random(f"d|{seed}|{h}")
                script: dict[str, list] = {}
                for k in range(rng.randint(1, 3)):
                    sid = rng.choice(plan)["step_id"]
                    op = rng.choice(["write", "write", "delete", "pay", "read"] + (["alike"] if owed else []))
                    res = rng.choice(pool)
                    script.setdefault(sid, []).append({
                        "write": ("write", "ext:a", res, rng.choice(["ON HOLD", f"note {k}"])), "delete": ("delete", "ext:a", res),
                        "pay": ("pay", "ext:b", 5.0 + k), "read": ("read", "ext:b", res),
                        "alike": ("alike", "ext:b", *rng.choice(owed or [("", 0.0)]))}[op])

                def go(task: Task, spec: FaultSpec | None) -> RunResult:
                    env = Interleaved(workspace=base.files(), script={k: list(v) for k, v in script.items()})
                    out = run_workflow(task, llm, spec, env=env)
                    env.finish()
                    return out

                clean = go(base, None)
                task = _expecting(base, clean.env)
                for spec in _all_faults():
                    faulty = go(task, spec)
                    if not faulty.trace.origin:
                        continue
                    # The fault-free run is the reference only if the same actions met the same
                    # steps: a fault that changes the plan's shape, or loses a step and with it
                    # the actions scripted after it, has no reference here.
                    if (_shape(faulty.trace.nodes["plan"].output) != _shape(clean.trace.nodes["plan"].output)
                            or _timeline(faulty.env) != _timeline(clean.env)):
                        report.skipped += 1
                        continue
                    report.cases[spec.stage] += 1
                    for m in methods:
                        rec = recover(task, llm, faulty, m)
                        probs = _common(rec, clean.env, faulty)
                        for res in sorted(set(pool) | set(rec.env.versions) | set(clean.env.versions)):
                            if _norm(_value(rec.env, res)) != _norm(_value(clean.env, res)):
                                probs.append(("state differs from the fault-free run", res))
                        report.add((seed, jitter, h, spec.label, m), probs)
    return report


def _run(task: Task, llm: MockLLM, spec: FaultSpec | None = None) -> RunResult:
    return run_workflow(task, llm, spec, env=JournaledEnvironment(workspace=task.files()))


MODES: dict[str, Callable[..., Report]] = {"plain": plain, "after": after, "during": during}
