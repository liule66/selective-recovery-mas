"""Versioned environment with a write log, for recovery that does not roll the world back.

`Environment` restores by copying dictionaries, which loses every write made after the
snapshot. Here each KV key and file keeps its chain of versions, with the writer of each
version and the actors that read it, so recovery can withdraw the writes of chosen units and
leave everything else as it is, including writes made afterwards by someone else.

Recovery never deletes history. It works in three moves:

  suspend    hide the versions and payments of the units being recovered; reads then see what
             the state would be without them.
  redo/write put a result back, either by copying a suspended version (no recomputation) or
             by writing a new value. A write that would replace a value that an outside actor
             set after the faulty run is not applied: it is recorded as *superseded*,
             *converged* or a *conflict*.
  commit     mark whatever is still suspended as undone.

Recovery re-executes a step in the past of a world that has moved on, so its reads go through a
view (`recovery_read`) rather than the current state. Every read carries a time: the sequence
number at which the step made that read in the faulty run, or, for a read the faulty run did
not have, the time its step ran. The read returns what was there at that time with the faulty
run's writes replaced by the recovered run's: the later of

  - the last value an outside writer had put there by then, and
  - the recovered run's own last write, which stands at the time of the write it replaces. It
    counts also when it was not applied because an outside actor's later value stands: the run
    stays consistent with itself, and the difference is reported, not merged silently.

So an outside write made during the run is seen by the steps that saw it the first time and by
no others, and one made after the run is seen by none.

A step keeps the time of the faulty run's step it takes over from, wherever the recovered plan
puts it. The recovered run reads its own writes in its own order: a step that the new plan moves
after another reads what that one wrote, although its time is the earlier one. Against outside
actors only the times count, so moving a step does not move its write past a value that an
outside actor set after the write it replaces.

Payments stay compensable (refund) and email stays append-only, as in the base class. A payment
has no versions, but the same rule holds for it (`recovery_pay`): what an outside actor did to
the faulty run's payment afterwards, by refunding it or by paying the amount themselves, stands
and is reported.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

from .environment import Access, Email, Environment, Transaction

EXTERNAL = "ext:"  # actors that are not part of the workflow run (other agents, people)
INIT = "init"


def is_external(actor: str) -> bool:
    return actor.startswith(EXTERNAL)


def payment_key(account: str, amount: float, memo: str) -> tuple[str, float, str]:
    """What makes a payment the payment it is: the account, the amount to the cent, and the memo
    without its case and spacing."""
    return str(account).strip(), round(float(amount or 0), 2), " ".join(str(memo or "").split()).casefold()


def same_payment(a: tuple[str, float, str], b: tuple[str, float, str]) -> bool:
    """Whether two (account, amount, memo) are the same payment."""
    (acct_a, amt_a, memo_a), (acct_b, amt_b, memo_b) = payment_key(*a), payment_key(*b)
    return acct_a == acct_b and abs(amt_a - amt_b) < 0.005 and memo_a == memo_b


def same_stored(a: str | None, b: str | None) -> bool:
    """Two stored values that say the same thing: equal text, or one number written two ways
    ('100' and '100.00'). Used to tell a value recovery only puts back, or one an outside actor
    already set, from a real difference. Digits that begin with a zero are a code, not a number:
    '007' is not '7'."""
    if a is None or b is None:
        return a is b
    a, b = a.strip(), b.strip()
    if a == b:
        return True
    number = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?")
    plain = lambda v: re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", v).replace("$", "")  # noqa: E731
    return bool(number.fullmatch(plain(a)) and number.fullmatch(plain(b))) and abs(float(plain(a)) - float(plain(b))) < 0.005


@dataclass
class Version:
    seq: int
    writer: str
    value: str | None  # None: this write deleted the resource
    live: bool = True  # False once recovery has withdrawn it
    readers: list[str] = field(default_factory=list)
    redo_of: int | None = None  # copied from this earlier version without recomputation


@dataclass
class Entry:
    seq: int
    actor: str
    op: str  # write | delete | read | pay | refund | email | suspend | undo | skip
    resource: str
    version: int | None = None
    note: str = ""


@dataclass
class Conflict:
    """A recovery write that met a later value from an outside actor."""
    resource: str
    actor: str
    base: str | None  # what the faulty run had written
    ours: str | None  # what recovery wants to write
    theirs: str | None  # what the outside actor wrote
    their_writer: str
    outcome: str  # conflict | converged | superseded | overwritten
    at: int = 0  # the time, in the faulty run, of the write this is about


@dataclass
class JournaledEnvironment(Environment):
    versions: dict[str, list[Version]] = field(default_factory=dict)
    journal: list[Entry] = field(default_factory=list)
    conflicts: list[Conflict] = field(default_factory=list)
    suspended: list[str] = field(default_factory=list)  # a list so the environment dumps as JSON
    overlay: dict[str, list] = field(default_factory=dict)  # resource -> [[writer, value, time], ...] during recovery
    seq: int = 0
    floor: int = 0  # sequence number at which the run under recovery began (set by the engine)
    paid_at: dict[str, int] = field(default_factory=dict)  # payment made in recovery -> the time it stands at
    claimed: list[str] = field(default_factory=list)  # outside payments taken as the recovered run's
    # Payments the recovered run stands for and did not make, because of what an outside actor did
    # at time `since`: [shown id, account, amount, memo, time it stands at, since].
    unpaid: list[list] = field(default_factory=list)
    # resource -> how the recovered run's last write of it met an outside value (None: it went in)
    wrote: dict[str, Conflict | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # State present before the run (the task's source documents) is the base version.
        for kind, store in (("file", self.workspace), ("kv", self.kv)):
            for name, value in store.items():
                res = f"{kind}:{name}"
                if res not in self.versions:
                    self.versions[res] = [Version(self._next(), INIT, value)]
                    self.last_writer.setdefault(res, INIT)

    # ---------------- internals ----------------
    def _next(self) -> int:
        self.seq += 1
        return self.seq

    def _log(self, actor: str, op: str, resource: str, version: int | None = None, note: str = "") -> None:
        self.journal.append(Entry(self._next(), actor, op, resource, version, note))

    def begin(self, step: str) -> None:
        """A unit starts. The entry gives every unit a time of its own in the journal, also one
        that goes on to read nothing and write nothing (its call was lost): recovery re-executes
        a step at the time it ran, and an outside write is before it or after it by that time."""
        self._log(step, "begin", "")

    def _visible(self, v: Version) -> bool:
        return v.live and v.writer not in self.suspended

    def current(self, resource: str) -> Version | None:
        """The version a reader sees now: the latest one that is live and not suspended."""
        for v in reversed(self.versions.get(resource, ())):
            if self._visible(v):
                return v
        return None

    def _materialize(self, resource: str) -> None:
        kind, _, name = resource.partition(":")
        store = self.kv if kind == "kv" else self.workspace
        cur = self.current(resource)
        if cur is None or cur.value is None:
            store.pop(name, None)
        else:
            store[name] = cur.value
        if cur is None:
            self.last_writer.pop(resource, None)
        else:
            self.last_writer[resource] = cur.writer

    def _append(self, actor: str, resource: str, value: str | None, redo_of: int | None = None) -> Version:
        v = Version(self._next(), actor, value, redo_of=redo_of)
        self.versions.setdefault(resource, []).append(v)
        self._materialize(resource)
        return v

    # ---------------- reads and writes ----------------
    def read(self, step: str, resource: str) -> str | None:
        kind, _, name = resource.partition(":")
        if kind in ("kv", "file"):
            cur = self.current(resource)
            if cur is not None:
                cur.readers.append(step)
            self._log(step, "read", resource, cur.seq if cur else None)
            self.accesses.append(Access(step, "read", resource, cur.writer if cur else None))
            return cur.value if cur else None
        if kind == "ledger":
            return self._read_ledger(step, resource, None)
        self._log(step, "read", resource)
        self.accesses.append(Access(step, "read", resource, None))
        return None

    def _read_ledger(self, step: str, resource: str, at: int | None) -> str:
        """The payments a reader sees. `at` (recovery only) is the time of the read in the faulty
        run: an outside payment counts as the ledger showed it then, so one made later is left
        out and one refunded later is still there, as with a later version of a key. The
        recovered run also sees the payments it stands for and left to an outside actor who
        acted after `at` (`recovery_pay`): it stays consistent with itself, as with a key."""
        seen = self.net_payments(visible_only=True)
        if at is not None:
            when: dict[str, list] = {}  # payment -> [paid at, refunded at]
            for e in self.journal:
                txn = e.resource.partition(":")[2]
                if e.op == "pay":
                    when[txn] = [e.seq, None]
                elif e.op == "refund" and txn in when:
                    when[txn][1] = e.seq
            own = {t.txn_id for t in seen}

            def there(t: Transaction) -> bool:
                paid, refunded = when.get(t.txn_id, (0, None))
                return paid <= at and (refunded is None or refunded > at)

            seen = [t for t in self.ledger if t.refund_of is None
                    and (there(t) if is_external(t.step) else t.txn_id in own)]
            seen += [Transaction(i, "", account, amount, memo) for i, account, amount, memo, _, since in self.unpaid
                     if since > at]
        self._log(step, "read", resource, note=",".join(t.txn_id for t in seen))
        self.accesses.append(Access(step, "read", resource, seen[-1].step if seen else None))
        return "\n".join(f"{t.txn_id}: {t.amount:.2f} -> {t.account} ({t.memo})" for t in seen)

    def _write(self, step: str, resource: str, content: str) -> str:
        v = self._append(step, resource, content)
        self._log(step, "write", resource, v.seq)
        self.accesses.append(Access(step, "write", resource))
        return f"ok: wrote {resource}"

    def delete(self, step: str, resource: str) -> str:
        v = self._append(step, resource, None)
        self._log(step, "delete", resource, v.seq)
        self.accesses.append(Access(step, "write", resource))
        return f"ok: deleted {resource}"

    def pay(self, step: str, account: str, amount: float, memo: str) -> str:
        out = super().pay(step, account, amount, memo)
        self._log(step, "pay", f"ledger:{self.ledger[-1].txn_id}")
        return out

    def refund(self, step: str, txn_id: str) -> str:
        out = super().refund(step, txn_id)
        self._log(step, "refund", f"ledger:{txn_id}", note=self.ledger[-1].txn_id)
        return out

    def send_email(self, step: str, to: str, subject: str, body: str) -> str:
        out = super().send_email(step, to, subject, body)
        self._log(step, "email", f"outbox:{self.outbox[-1].msg_id}")
        return out

    def net_payments(self, visible_only: bool = False) -> list:
        """Payments not refunded. `visible_only` leaves out those of suspended actors, which is
        what a reader sees while recovery is replaying the steps before it."""
        pays = super().net_payments()
        return [t for t in pays if t.step not in self.suspended] if visible_only else pays

    # ---------------- recovery ----------------
    def written_by(self, actor: str) -> list[tuple[str, Version]]:
        """Live versions an actor wrote, latest per resource last."""
        return [(res, v) for res, chain in self.versions.items() for v in chain if v.writer == actor and v.live]

    def suspend(self, actors: Iterable[str]) -> None:
        """Hide these actors' versions and payments from reads until they are redone or undone."""
        actors = set(actors) - set(self.suspended)
        self.suspended += sorted(actors)
        for res, chain in self.versions.items():
            if any(v.writer in actors and v.live for v in chain):
                self._materialize(res)
        self._log("recover", "suspend", "*", note=",".join(sorted(actors)))

    def redo(self, old_actor: str, new_actor: str, at: int = 0) -> dict[str, str]:
        """Put a unit's recorded writes back without recomputing them, under the unit that now owns
        the result. Returns the outcome per resource; the unit's payments become visible again."""
        outcomes = {}
        for res, v in self.written_by(old_actor):
            outcomes[res] = self.recovery_write(new_actor, res, v.value, base=v, at=at, redo=True)
        refunds = self.refunded_by()
        for t in self.ledger:  # a payment that is kept, and that an outside actor has taken back
            if t.step == old_actor and t.refund_of is None and is_external(refunds.get(t.txn_id, "")):
                line = f"{t.amount:.2f} -> {t.account} ({t.memo})"
                self.conflicts.append(Conflict(f"ledger:{t.txn_id}", new_actor, line, line, f"refund of {t.txn_id}",
                                               refunds[t.txn_id], "superseded", at))
                self.unpaid.append([t.txn_id, t.account, t.amount, t.memo, self.paid_when().get(t.txn_id, at),
                                    self._refunded_at(t.txn_id)])
                outcomes[f"ledger:{t.txn_id}"] = "superseded"
        self.retire(old_actor)
        return outcomes

    def retire(self, old_actor: str) -> list[tuple[str, Version]]:
        """Withdraw what is left of a unit's old versions once its result has been replaced."""
        gone = self.written_by(old_actor)
        for res, v in gone:
            v.live = False
            self._log("recover", "undo", res, v.seq)
        if old_actor in self.suspended:
            self.suspended.remove(old_actor)
        for res in {r for r, _ in gone}:
            self._materialize(res)
        return gone

    def version(self, resource: str, seq: int) -> Version | None:
        return next((v for v in self.versions.get(resource, ()) if v.seq == seq), None)

    def reads_of(self, actors: Iterable[str]) -> dict[str, dict[str, int]]:
        """For each actor, the version of every key and file it read (its last read of each).
        A read that found nothing is recorded as version 0: "nothing was there" is what the step
        saw, and what it must see again."""
        actors = set(actors)
        seen: dict[str, dict[str, int]] = {a: {} for a in actors}
        for e in self.journal:
            if e.op == "read" and e.actor in actors and e.resource.partition(":")[0] in ("kv", "file"):
                seen[e.actor][e.resource] = e.version or 0
        return seen

    def values_read(self, actor: str) -> dict[str, str | None]:
        """What an actor's reads returned (its last read of each resource), from the journal."""
        out: dict[str, str | None] = {}
        for e in self.journal:
            if e.op != "read" or e.actor != actor:
                continue
            if e.resource.partition(":")[0] in ("kv", "file"):
                seen = self.version(e.resource, e.version) if e.version else None
                out[e.resource] = seen.value if seen else None
            elif e.resource.partition(":")[0] == "ledger":
                ids = set(filter(None, e.note.split(",")))
                out[e.resource] = "\n".join(f"{t.txn_id}: {t.amount:.2f} -> {t.account} ({t.memo})"
                                            for t in self.ledger if t.txn_id in ids)
        return out

    def read_times(self, actors: Iterable[str]) -> dict[str, dict[str, int]]:
        """For each actor, when it last read each resource (the ledger included)."""
        actors = set(actors)
        seen: dict[str, dict[str, int]] = {a: {} for a in actors}
        for e in self.journal:
            if e.op == "read" and e.actor in actors:
                seen[e.actor][e.resource] = e.seq
        return seen

    def spans(self, actors: Iterable[str]) -> dict[str, tuple[int, int]]:
        """When each actor ran: the sequence numbers of its first and last journal entries (for
        an executor step the first is its `begin`). An actor with no entry is left out."""
        actors = set(actors)
        out: dict[str, tuple[int, int]] = {}
        for e in self.journal:
            if e.actor in actors:
                out[e.actor] = (out[e.actor][0] if e.actor in out else e.seq, e.seq)
        return out

    def view(self, resource: str, at: int, own: bool = False) -> tuple[str | None, str | None, Version | None]:
        """What the recovered run has in a key or file at time `at` of the faulty run, as
        (writer, value, version): the later of the recovered run's own last write and the last
        version an outside writer had put there by then (see the module docstring). `version` is
        None for the run's own value, which need not be the one in the state.

        own: the recovered run itself is reading. Its last write so far counts whatever time it
        stands at; otherwise only its writes that stand by `at` do."""
        mine = self.overlay.get(resource, ())
        if not own:
            mine = [w for w in mine if w[2] <= at]
        ours = mine[-1] if mine else None  # the times of one resource's writes never go back
        theirs = next((v for v in reversed(self.versions.get(resource, ()))
                       if v.seq <= at and v.live and (v.writer == INIT or is_external(v.writer))), None)
        if ours is not None and (theirs is None or ours[2] >= theirs.seq):
            return ours[0], ours[1], None
        if theirs is not None:
            return theirs.writer, theirs.value, theirs
        return None, None, None

    def recovery_read(self, actor: str, resource: str, at: int) -> str | None:
        """Read through the recovery view: the resource as it was at time `at` of the faulty run,
        with that run's writes replaced by the recovered run's."""
        kind = resource.partition(":")[0]
        if kind == "ledger":
            return self._read_ledger(actor, resource, at)
        if kind not in ("kv", "file"):
            return self.read(actor, resource)
        writer, value, seen = self.view(resource, at, own=True)
        if seen is not None:
            seen.readers.append(actor)
        self._log(actor, "read", resource, seen.seq if seen else None,
                  note="recovered value" if seen is None and writer is not None else "")
        self.accesses.append(Access(actor, "read", resource, writer))
        return value

    def recovery_write(self, actor: str, resource: str, value: str | None, base: Version | None = None,
                       at: int = 0, redo: bool = False, on_conflict: str = "keep") -> str:
        """Write during recovery without overwriting what an outside actor has set since.

        `base` is the version of this resource that the faulty run wrote and this write replaces
        (None if the run did not write it); the write stands at that version's time, or, without
        one, at `at` (not before the run began), and in either case not before an earlier write
        of the recovered run to the same resource. Returns applied | superseded | converged |
        conflict | overwritten. Only `applied` and `overwritten` change the state.
        """
        when = base.seq if base is not None else max(at, self.floor)
        mine = self.overlay.setdefault(resource, [])
        if mine:  # the recovered run wrote this before: in its own order this write is the later one
            when = max(when, mine[-1][2])
        mine.append([actor, value, when])
        theirs = self.current(resource)
        # An outside value from before this write was there for the run to overwrite; one from
        # after it was set by someone who could see what the faulty run had left.
        later = theirs is not None and is_external(theirs.writer) and theirs.seq > when
        if later:
            outcome = self._meeting(resource, when, value, theirs, on_conflict)
            self.wrote[resource] = Conflict(resource, actor, base.value if base else None, value,
                                            theirs.value, theirs.writer, outcome, when)
            self.conflicts.append(self.wrote[resource])
            if outcome != "overwritten":
                self._log(actor, "skip", resource, theirs.seq, note=outcome)
                return outcome
        else:  # the run's value is in place: what an earlier write of it met no longer matters
            self.wrote[resource] = None
            self.conflicts = [c for c in self.conflicts
                              if c.resource != resource or c.at > when or c.outcome == "overwritten"]
        v = self._append(actor, resource, value, redo_of=base.seq if (redo and base) else None)
        self._log(actor, "write" if value is not None else "delete", resource, v.seq,
                  note="redo" if redo else "")
        self.accesses.append(Access(actor, "write", resource))
        return "overwritten" if later else "applied"

    def _meeting(self, resource: str, when: int, ours: str | None, theirs: Version, on_conflict: str) -> str:
        """How the value the recovered run has for a resource from time `when` stands against a
        later outside value: superseded | converged | conflict | overwritten."""
        first = next(v for v in self.versions[resource] if v.seq > when and is_external(v.writer))
        left = next((v for v in reversed(self.versions[resource]) if v.seq < first.seq), None)
        if same_stored(left.value if left else None, ours):
            # What the faulty run had left there, when outside actors began to change it, is the
            # value recovery would only be putting back. Theirs stands whatever `on_conflict`
            # says: the value they acted on was not a wrong one.
            return "superseded"
        if same_stored(theirs.value, ours):
            return "converged"
        return "overwritten" if on_conflict == "overwrite" else "conflict"

    def paid_when(self) -> dict[str, int]:
        """When each payment was made: the time a payment of the recovered run stands at, the
        journal's sequence number for every other."""
        when = {e.resource.partition(":")[2]: e.seq for e in self.journal if e.op == "pay"}
        return when | self.paid_at

    def refunded_by(self) -> dict[str, str]:
        """Payment -> the actor that refunded it."""
        return {t.refund_of: t.step for t in self.ledger if t.refund_of}

    def _refunded_at(self, txn_id: str) -> int:
        return next((e.seq for e in self.journal if e.op == "refund" and e.resource == f"ledger:{txn_id}"), 0)

    def recovery_pay(self, actor: str, account: str, amount: float, memo: str, old_actor: str | None = None,
                     at: int = 0, on_conflict: str = "keep") -> str:
        """Make a payment during recovery, unless an outside actor has settled the matter since.

        The payment takes the place of what `old_actor` paid in the faulty run, which the caller
        has refunded if it still could, and stands at time `at`. As with a key, what an outside
        actor did afterwards stands:

          converged   they made the same payment (`same_payment`: account, amount and memo)
                      after `at`, when the faulty run did not have it in place. Theirs is the
                      payment; it is not made again.
          superseded  they refunded the faulty run's payment, and it was this one: they took
                      back a payment that was right, so it is not made again.
          conflict    they refunded the faulty run's payment, which was a different one. Whether
                      the right one is now owed is theirs to say; it is made only if
                      `on_conflict` is "overwrite" (*overwritten*).

        A payment of theirs to the same account and of the same amount under another memo is
        another payment: the ledger has no key that says which obligation a payment meets, and
        the memo is the only thing that does. The run's payment is then made. The price of the
        rule is the other error: someone who settles what the run owes under a memo of their own
        is paid twice, which the ledger shows and a refund undoes; a payment withheld because an
        unrelated one looked like it would show nowhere.

        Returns applied | converged | superseded | conflict | overwritten. Only `applied` and
        `overwritten` pay."""
        amount = round(float(amount), 2)
        same = lambda t: same_payment((t.account, t.amount, t.memo), (account, amount, memo))  # noqa: E731
        refunds = self.refunded_by()
        olds = [t for t in self.ledger if old_actor and t.step == old_actor and t.refund_of is None]
        taken = [t for t in olds if is_external(refunds.get(t.txn_id, ""))]
        had = any(same(t) for t in olds if t not in taken)
        when = self.paid_when()
        twin = None if had else next(
            (t for t in self.ledger if is_external(t.step) and t.refund_of is None and same(t)
             and t.txn_id not in refunds and t.txn_id not in self.claimed and when.get(t.txn_id, 0) > at), None)
        if twin is not None:
            outcome = "converged"
            self.claimed.append(twin.txn_id)
        elif taken:
            outcome = ("superseded" if any(same(t) for t in taken)
                       else "overwritten" if on_conflict == "overwrite" else "conflict")
        else:
            outcome = "applied"
        if outcome != "applied":
            was = taken[0] if taken else (olds[0] if olds else None)
            line = lambda t: f"{t.amount:.2f} -> {t.account} ({t.memo})"  # noqa: E731
            theirs = line(twin) if twin is not None else f"refund of {taken[0].txn_id}"
            who = twin.step if twin is not None else refunds[taken[0].txn_id]
            name = f"ledger:{(taken[0] if taken else twin).txn_id}"
            self.conflicts.append(Conflict(name, actor, line(was) if was else None,
                                           f"{amount:.2f} -> {account} ({memo})", theirs, who, outcome, at))
            if outcome != "overwritten":
                acted = when.get(twin.txn_id, 0) if twin is not None else self._refunded_at(taken[0].txn_id)
                self.unpaid.append([name.partition(":")[2], account, amount, memo, at, acted])
                self._log(actor, "skip", name, note=outcome)
                return outcome
        self.pay(actor, account, amount, memo)
        self.paid_at[self.ledger[-1].txn_id] = at
        return outcome

    def recovery_withdraw(self, actor: str, resource: str, base: Version, on_conflict: str = "keep") -> str:
        """The recovered run no longer makes a write the faulty run made. If an outside actor has
        written the resource since, their value stands (unless `on_conflict` is "overwrite"), and
        the difference from what recovery would leave there is reported: the recovered run's
        earlier write of the resource if it has one, else what was there before.
        Returns applied | superseded | converged | conflict | overwritten."""
        theirs = self.current(resource)
        if theirs is None or not is_external(theirs.writer) or theirs.seq < base.seq:
            return "applied"
        ours = self.view(resource, base.seq)[1]  # what the recovered run leaves in its place
        outcome = self._meeting(resource, base.seq, ours, theirs, on_conflict)
        self.conflicts.append(Conflict(resource, actor, base.value, ours, theirs.value, theirs.writer, outcome,
                                       base.seq))
        if outcome == "overwritten":
            v = self._append(actor, resource, ours)
            self._log(actor, "write" if ours is not None else "delete", resource, v.seq, note="withdraw")
        else:
            self._log(actor, "skip", resource, theirs.seq, note=outcome)
        return outcome

    def commit(self) -> list[tuple[str, Version]]:
        """End recovery: versions still suspended are withdrawn for good. Returns them."""
        undone = []
        for actor in list(self.suspended):
            undone += self.retire(actor)
        self.suspended.clear()
        self.overlay.clear()
        self.paid_at.clear()
        self.claimed.clear()
        self.unpaid.clear()
        # One verdict for a resource. If the recovered run writes it, the verdict is how its last
        # write of it, in its own order, stands against the outside value: an earlier write was
        # never going to be the run's final value, and a write the run no longer makes was
        # compared with what stood at that write's own time, whichever step wrote the value that
        # takes its place. If the run no longer writes the resource at all, it is the withdrawal
        # of the last value the faulty run had put there. A payment has one record, its last.
        # What recovery overwrote is reported whatever came after.
        final: dict[str, Conflict] = {}
        for c in self.conflicts:
            if c.outcome == "overwritten" or c.resource in self.wrote:
                continue
            held = final.get(c.resource)
            if held is None or c.resource.startswith("ledger:") or c.at >= held.at:
                final[c.resource] = c
        final |= {r: c for r, c in self.wrote.items() if c is not None}
        self.conflicts = [c for c in self.conflicts if c.outcome == "overwritten" or final.get(c.resource) is c]
        self.wrote.clear()
        return undone

    def undo_writes(self, actors: Iterable[str]) -> list[tuple[str, Version]]:
        """Withdraw these actors' writes in one step (suspend, then commit)."""
        self.suspend(actors)
        return self.commit()

    def restore(self, snap: dict[str, Any], keys: set[str] | None = None, actor: str = "snapshot",
                ) -> list[tuple[str, Version]]:
        """Roll resources back to a snapshot, as a VM or container checkpoint does for the whole
        state: every key and file (or only `keys`) returns to its snapshot value, whoever wrote it
        since. Returns the outside actors' versions this overwrote."""
        lost = []
        for kind, key in (("kv", "kv"), ("file", "workspace")):
            store = self.kv if kind == "kv" else self.workspace
            for name in sorted(set(store) | set(snap[key])):
                res = f"{kind}:{name}"
                if keys is not None and res not in keys:
                    continue
                cur = self.current(res)
                want = snap[key].get(name)
                if (cur.value if cur else None) == want:
                    continue
                if cur is not None and is_external(cur.writer):
                    lost.append((res, cur))
                v = self._append(actor, res, want)
                self._log(actor, "write" if want is not None else "delete", res, v.seq, note="snapshot")
        return lost

    # ---------------- reporting ----------------
    def external_readers(self, resource: str, version: Version) -> list[str]:
        return sorted({r for r in version.readers if is_external(r)})

    def writes_after(self, actor: str, seq: int) -> list[tuple[str, Version]]:
        return [(res, v) for res, chain in self.versions.items() for v in chain
                if v.writer == actor and v.seq > seq and v.live]

    def bookkeeping(self) -> dict[str, int]:
        """Size of what the journal keeps beyond the current values."""
        chains = {res: [[v.seq, v.writer, v.live, v.readers, v.redo_of] for v in chain]
                  for res, chain in self.versions.items()}
        entries = [asdict(e) for e in self.journal]
        return {"versions": sum(len(c) for c in chains.values()), "entries": len(entries),
                "bytes": len(json.dumps([chains, entries]))}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "JournaledEnvironment":
        """Rebuild an environment from its dumped form, so a stored run can be recovered later."""
        env = cls()
        env.workspace, env.kv = dict(data["workspace"]), dict(data["kv"])
        env.ledger = [Transaction(**t) for t in data["ledger"]]
        env.outbox = [Email(**e) for e in data["outbox"]]
        env.accesses = [Access(**a) for a in data["accesses"]]
        env.last_writer = dict(data["last_writer"])
        env.versions = {res: [Version(**v) for v in chain] for res, chain in data["versions"].items()}
        env.journal = [Entry(**e) for e in data["journal"]]
        env.conflicts = [Conflict(**c) for c in data.get("conflicts", [])]
        env.suspended = list(data.get("suspended", []))
        env.overlay = dict(data.get("overlay", {}))
        env.seq = data["seq"]
        env.floor = data.get("floor", 0)
        return env
