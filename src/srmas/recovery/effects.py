"""Whether a re-executed call needs to change what is already in the world.

Re-executing a step does not have to repeat its effect. If the new call would pay the same
account the same amount, store the same value or tell the recipient the same things, the
effect already applied can stay: no refund and second payment, no second email. Only a call
that differs is applied, after the old effect is withdrawn (or, for email, reported as
irreversible).

Emails are compared on what they tell the recipient, not on their wording: the recipient, and
the words that carry the message, in the order they come. Those are every number, the task's
entities, values, accounts and addresses, and the words of what the two executors were shown
(`shown`): the step and the state values it read. A greeting may differ; "on hold" where the
other says a total may not.

The comparison errs towards "different". Treating two emails that say the same as different
costs a second email, which is reported; treating two that differ as the same would leave a
wrong email standing unreported. So every number counts, also one written against a unit
("7x", "100USD"), and the order counts, because the same amounts against other names is
another message.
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


def shown(step: dict[str, Any], state: dict[str, str | None]) -> set[str]:
    """The words of what an executor was shown besides its facts: its step and the state values
    it read. They join the vocabulary two emails are compared on."""
    text = "\n".join([str(step.get(k, "")) for k in ("subject", "content", "instruction")]
                     + [str(v) for v in state.values() if v is not None])
    return {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z']+", text)}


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
