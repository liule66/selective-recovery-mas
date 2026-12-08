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
view (`recovery_read`) rather than the current state:

  - a resource the recovered run has already written reads as that value, also when the write
    was not applied because an outside actor's later value stands (the run stays consistent
    with itself, and the difference is reported, not merged silently);
  - an input the faulty run did not write reads as the version the step read the first time,
    not as whatever replaced it since;
  - anything else reads as the current state.

Payments stay compensable (refund) and email stays append-only, as in the base class.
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


def same_stored(a: str | None, b: str | None) -> bool:
    """Two stored values that say the same thing: equal text, or one number written two ways
    ('100' and '100.00'). Used to tell a value recovery only puts back, or one an outside actor
    already set, from a real difference."""
    if a is None or b is None:
        return a is b
    a, b = a.strip(), b.strip()
    if a == b:
        return True
    number = re.compile(r"-?\d+(?:\.\d+)?")
    plain = lambda v: v.replace(",", "").replace("$", "")  # noqa: E731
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


@dataclass
class JournaledEnvironment(Environment):
    versions: dict[str, list[Version]] = field(default_factory=dict)
    journal: list[Entry] = field(default_factory=list)
    conflicts: list[Conflict] = field(default_factory=list)
    suspended: list[str] = field(default_factory=list)  # a list so the environment dumps as JSON
    overlay: dict[str, list] = field(default_factory=dict)  # resource -> [writer, value] during recovery
    seq: int = 0
    floor: int = 0  # sequence number at which the run under recovery began (set by the engine)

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

    def _read_ledger(self, step: str, resource: str, first_seen: set[str] | None) -> str:
        """The payments a reader sees. `first_seen` (recovery only) is what the step's first read
        showed: an outside payment made since is left out, as a later version of a key is."""
        seen = [t for t in self.net_payments(visible_only=True)
                if first_seen is None or not is_external(t.step) or t.txn_id in first_seen]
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

    def redo(self, old_actor: str, new_actor: str) -> dict[str, str]:
        """Put a unit's recorded writes back without recomputing them, under the unit that now owns
        the result. Returns the outcome per resource; the unit's payments become visible again."""
        outcomes = {}
        for res, v in self.written_by(old_actor):
            outcomes[res] = self.recovery_write(new_actor, res, v.value, base=v, redo=True)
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

    def ledger_seen(self, actors: Iterable[str]) -> dict[str, set[str]]:
        """For each actor that read the ledger, the payments its last read showed."""
        actors = set(actors)
        return {e.actor: set(filter(None, e.note.split(","))) for e in self.journal
                if e.op == "read" and e.resource == "ledger" and e.actor in actors}

    def recovery_read(self, actor: str, resource: str, pinned: int | None = None,
                      ledger_seen: set[str] | None = None) -> str | None:
        """Read through the recovery view (see the module docstring). `pinned` is the version the
        step read when it first ran; for the ledger, `ledger_seen` is the payments it saw then."""
        if resource.partition(":")[0] == "ledger":
            return self._read_ledger(actor, resource, ledger_seen)
        if resource.partition(":")[0] not in ("kv", "file"):
            return self.read(actor, resource)
        if resource in self.overlay:
            writer, value = self.overlay[resource]
            seen = None
        else:
            if pinned is None:
                seen = self.current(resource)
            else:
                seen = self.version(resource, pinned)
                if seen is None or not self._visible(seen):
                    # The step read a value the faulty run wrote, and nothing has replaced it yet
                    # in the recovered run: it sees what was there before.
                    seen = next((v for v in reversed(self.versions.get(resource, ()))
                                 if v.seq < pinned and self._visible(v)), None)
            writer, value = (seen.writer, seen.value) if seen else (None, None)
        if seen is not None:
            seen.readers.append(actor)
        self._log(actor, "read", resource, seen.seq if seen else None,
                  note="" if seen is not None or writer is None else "recovered value")
        self.accesses.append(Access(actor, "read", resource, writer))
        return value

    def recovery_write(self, actor: str, resource: str, value: str | None, base: Version | None = None,
                       redo: bool = False, on_conflict: str = "keep") -> str:
        """Write during recovery without overwriting what an outside actor has set since.

        `base` is the version of this resource that the faulty run wrote and this write replaces
        (None if the run did not write it). Returns applied | superseded | converged | conflict |
        overwritten. Only `applied` and `overwritten` change the state.
        """
        self.overlay[resource] = [actor, value]
        theirs = self.current(resource)
        # "Since the run": after the version this write replaces, or, for a resource the faulty
        # run never wrote, after the run began. An outside value from before the run was there
        # for the run to overwrite in the first place.
        since = base.seq if base is not None else self.floor
        later = theirs is not None and is_external(theirs.writer) and theirs.seq > since
        if later:
            if redo or (base is not None and same_stored(base.value, value)):
                outcome = "superseded"  # they replaced the value we would only be putting back
            elif same_stored(theirs.value, value):
                outcome = "converged"
            else:
                outcome = "overwritten" if on_conflict == "overwrite" else "conflict"
            self.conflicts.append(Conflict(resource, actor, base.value if base else None, value,
                                           theirs.value, theirs.writer, outcome))
            if outcome != "overwritten":
                self._log(actor, "skip", resource, theirs.seq, note=outcome)
                return outcome
        v = self._append(actor, resource, value, redo_of=base.seq if (redo and base) else None)
        self._log(actor, "write" if value is not None else "delete", resource, v.seq,
                  note="redo" if redo else "")
        self.accesses.append(Access(actor, "write", resource))
        return "overwritten" if later else "applied"

    def recovery_withdraw(self, actor: str, resource: str, base: Version, on_conflict: str = "keep") -> str:
        """The recovered run no longer writes a resource the faulty run wrote. If an outside actor
        has written it since, their value stands (unless `on_conflict` is "overwrite"), and the
        difference from what recovery would leave there is reported.
        Returns applied | converged | conflict | overwritten."""
        theirs = self.current(resource)
        if theirs is None or not is_external(theirs.writer) or theirs.seq < base.seq:
            return "applied"
        before = next((v for v in reversed(self.versions.get(resource, ()))
                       if v.seq < base.seq and self._visible(v)), None)
        ours = before.value if before else None
        outcome = ("converged" if same_stored(theirs.value, ours)
                   else "overwritten" if on_conflict == "overwrite" else "conflict")
        self.conflicts.append(Conflict(resource, actor, base.value, ours, theirs.value, theirs.writer, outcome))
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
        # A resource the run wrote more than once is judged on its last write: an earlier one that
        # met an outside value was never going to be the run's final value.
        last = {c.resource: c for c in self.conflicts}
        self.conflicts = [c for c in self.conflicts if last[c.resource] is c]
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
