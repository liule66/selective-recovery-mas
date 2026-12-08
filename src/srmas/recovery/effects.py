"""Whether a re-executed call needs to change what is already in the world.

Re-executing a step does not have to repeat its effect. If the new call would pay the same
account the same amount, store the same value or tell the recipient the same things, the
effect already applied can stay: no refund and second payment, no second email. Only a call
that differs is applied, after the old effect is withdrawn (or, for email, reported as
irreversible).

Emails are compared on the data they carry, not on their wording: the recipient, and in the
order they come, every number, every account, address and code, and every task value named.
Task values are the entities and values of the facts of both runs and the state values either
executor read (`read_values`). A greeting may differ, and so may "Purchase order confirmed"
and "Order confirmed"; "on hold" where the other says a total may not.

Wording is left out because a model does not repeat it: two plans word the same message
differently, and so do two executors of one plan. Counting the words of the step as data
called nearly nine in ten of the development set's re-executed emails whose data agree
"different".

Within the data the comparison errs towards "different". Treating two emails that say the same
as different costs a second email, which is reported; treating two that differ as the same
would leave a wrong email standing unreported. So every number counts, also one written against
a unit ("7x", "100USD"), and the order counts, because the same amounts against other names is
another message. What it cannot see is a change carried by prose alone, in words that are in no
fact and no state value: "approved" against "declined" between two emails whose data agree.
"""

from __future__ import annotations

import re
from decimal import Decimal
from functools import lru_cache
from typing import Any, Iterable

from ..env.journal import same_stored
from ..tasks.base import Fact, norm_num

# A number: digits with an optional decimal part, wherever they stand, signed when the minus is
# not a hyphen inside a word. Longer dotted runs (dates, versions) are kept as written.
NUMBER = r"(?:(?<![\w.])-)?(?:\d+(?:\.\d+)*|(?<![\w.])\.\d+)"
IDENTIFIER = (r"ACCT-[A-Z]+-\d+"  # account ids
              r"|[\w.+-]+@[\w-]+(?:\.[\w-]+)+"  # email addresses
              r"|\b[A-Z]{2}\d{3}\b")  # flight codes


def vocabulary(*fact_lists: Iterable[Fact]) -> set[str]:
    """The entity names and values of the task's facts, as they would appear in text. A value
    that is a number is left out: numbers are found as numbers."""
    words = set()
    for facts in fact_lists:
        for f in facts:
            for w in (f.entity, f.value):
                w = norm_num(str(w)).strip().lower()
                if 2 <= len(w) <= 80 and not re.fullmatch(NUMBER, w):
                    words.add(w)
    return words


def read_values(state: dict[str, str | None]) -> set[str]:
    """The state values an executor read, as they would appear in text: each short value whole,
    and its words. A longer value is a document; its numbers and task values are found anyway."""
    words = set()
    for v in state.values():
        v = norm_num(str(v or "")).strip().lower()
        if 2 <= len(v) <= 80 and not re.fullmatch(NUMBER, v):
            words.add(v)
            words.update(re.findall(r"[a-z][a-z']{2,}", v))
    return words


@lru_cache(maxsize=256)
def _scanner(vocab: frozenset[str]) -> re.Pattern:
    words = [rf"(?<![\w.])(?i:{re.escape(w)})(?!\w)" for w in sorted(vocab, key=lambda w: (-len(w), w))]
    return re.compile("|".join(words + [IDENTIFIER, NUMBER]))


def mentions(text: str, vocab: set[str]) -> tuple[str, ...]:
    """What a text tells its reader: the task entities and values it names and every number in
    it, in order. A number is the same however it is written ('10' and '10.00')."""
    out = []
    for m in _scanner(frozenset(vocab)).finditer(norm_num(text)):
        word = m.group()
        if re.fullmatch(r"-?\d*\.?\d+", word):
            word = format(Decimal(word).normalize(), "f")
        out.append(word.lower())
    return tuple(out)


def same_effect(old: dict[str, Any], new: dict[str, Any], vocab: set[str]) -> bool:
    """True when applying `new` would leave the world as `old` already left it."""
    if old.get("tool") != new.get("tool"):
        return False
    tool = new["tool"]
    target_old, target_new = str(old.get("target", "")).strip(), str(new.get("target", "")).strip()
    if tool == "send_email":
        if target_old.lower() != target_new.lower():
            return False
        text = lambda c: f"{c.get('subject', '')}\n{c.get('content', '')}"  # noqa: E731
        return mentions(text(old), vocab) == mentions(text(new), vocab)
    if target_old != target_new:
        return False
    if tool == "pay":
        return (abs(float(old.get("amount") or 0) - float(new.get("amount") or 0)) < 0.005
                and str(old.get("content", "")).strip().lower() == str(new.get("content", "")).strip().lower())
    if tool == "kv_set":
        return same_stored(str(old.get("content", "")), str(new.get("content", "")))
    if tool == "write_file":
        return str(old.get("content", "")) == str(new.get("content", ""))
    return False
