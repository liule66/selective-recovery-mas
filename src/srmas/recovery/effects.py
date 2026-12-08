"""Whether a re-executed call needs to change what is already in the world.

Re-executing a step does not have to repeat its effect. If the new call would make the same
payment (account, amount and memo), store the same value or tell the recipient the same things,
the effect already applied can stay: no refund and second payment, no second email. Only a call
that differs is applied, after the old effect is withdrawn (or, for email, reported as
irreversible).

Emails are compared on the data they carry, not on their wording. Two emails say the same things
when they have the same recipient and the same sequence of:

  numbers       every one, wherever it stands ("7x", "100USD"), a percentage apart from the
                bare number; '10' and '10.00' are one number, '007' is a code;
  codes         email addresses, and tokens of capitals, digits and hyphens that hold a digit
                ("ACCT-VAX-1111", "UA123", "PO-77A");
  task values   the entities and values of the facts of both runs; each state value of up to
                80 characters that either executor read, whole and by its words; and, of a
                resource both executors read, the words that are in one reading and not in the
                other, whatever its length (`vocabulary`, `read_values`, `changed_words`);

when they deny and put off as often, each item of that data standing in a sentence that does
so as often (`DENIAL`, the checker's list of words that deny, take back or put off: "not
placed", "declined", "refunded", "on hold", "pending"); and when, if both name a currency, they
name the same ones. A greeting may differ, and so may "Purchase order confirmed" and "Order
confirmed"; "Order with Apex Components is on hold" where the other says "Order placed with
Apex Components" may not.

Wording is left out because a model does not repeat it: two plans word the same message
differently, and so do two executors of one plan. Counting the words of the step as data
called nearly nine in ten of the development set's re-executed emails whose data agree
"different".

Within the data the comparison errs towards "different". Treating two emails that say the same
as different costs a second email, which is reported; treating two that differ as the same
would leave a wrong email standing unreported. So the order counts, because the same amounts
against other names is another message, and so does the sentence a denial is in: "paid A, did
not pay B" is not "did not pay A, paid B".

What the comparison cannot see is a change carried by words that are in no fact, in no short
state value, in no difference between two readings and not in the list: "approved" against
"under review", "two units" against "three units", "Monday" against "Friday", a city, or a
currency that only one of the two emails names. The checker uses the same list, so such a change
escapes it too.
"""

from __future__ import annotations

import re
from collections import Counter
from decimal import Decimal
from functools import lru_cache
from typing import Any, Iterable

from ..env.journal import same_payment, same_stored
from ..tasks.base import HOLD_BACK, SENTENCE_END, Fact, norm_num

# A number: digits with an optional decimal part, wherever they stand, signed when the minus is
# not a hyphen inside a word, with its percent sign if it has one. Longer dotted runs (dates,
# versions) are kept as written.
NUMBER = r"(?:(?<![\w.])-)?(?:\d+(?:\.\d+)*|(?<![\w.])\.\d+)(?:\s?%)?"
IDENTIFIER = (r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"  # email addresses
              # codes: capitals, digits and hyphens, beginning with a capital and holding a digit
              r"|\b(?=[A-Z0-9-]*\d)[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*\b")
WORD = r"[a-z][a-z']{2,}"


# Words that deny, refuse, take back or put off what the rest of a sentence says: the checker's list.
DENIAL = HOLD_BACK
CURRENCY = r"\b(?:USD|EUR|GBP|JPY|CNY|CAD|AUD|CHF)\b|[$€£¥]"
SYMBOL = {"$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY"}


def _stem(word: str) -> str:
    """One name for the forms of a denial: "declined" and "declines", "no" and "never", "on hold"
    and "held"."""
    word = word.lower()
    if word in ("no", "n't", "never", "none", "nor", "neither", "cannot"):
        return "not"
    for stem in ("hold", "held", "paus", "halt", "freez", "froze"):
        if word.startswith(stem):
            return {"held": "hold", "froze": "freez"}.get(stem, stem)
    return word[:5]


def tone(text: str) -> tuple[Counter, frozenset[str]]:
    """What turns the same data into another message: the denials in a text, by how often each
    kind occurs, and the currencies it names."""
    denials = Counter(_stem(w) for w in re.findall(DENIAL, text, flags=re.IGNORECASE))
    money = frozenset(SYMBOL.get(w, w.upper()) for w in re.findall(CURRENCY, text, flags=re.IGNORECASE))
    return denials, money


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
            words.update(re.findall(WORD, v))
    return words


def changed_words(before: dict[str, str | None], after: dict[str, str | None]) -> set[str]:
    """The words that tell two readings of the same resources apart: for each resource both
    executors read, the words in one value and not in the other. A value of any length counts,
    so a line that changed in a file the step read is data in the email written from it."""
    words: set[str] = set()
    for res in before.keys() & after.keys():
        a, b = (set(re.findall(WORD, norm_num(str(v or "")).lower())) for v in (before[res], after[res]))
        words |= a ^ b
    return words


@lru_cache(maxsize=256)
def _scanner(vocab: frozenset[str]) -> re.Pattern:
    words = [rf"(?<![\w.])(?i:{re.escape(w)})(?!\w)" for w in sorted(vocab, key=lambda w: (-len(w), w))]
    return re.compile("|".join(words + [IDENTIFIER, NUMBER]))


def _scan(text: str, vocab: set[str]) -> list[tuple[str, int]]:
    """The data in a text, in order, each item with where it begins."""
    out = []
    for m in _scanner(frozenset(vocab)).finditer(text):
        word = m.group()
        digits, percent = (word.rstrip("% \t"), "%") if word.endswith("%") else (word, "")
        if re.fullmatch(r"-?(?:(?:0|[1-9]\d*)(?:\.\d+)?|\.\d+)", digits):  # '007' is a code: kept as written
            word = format(Decimal(digits).normalize(), "f") + percent
        out.append((word.lower(), m.start()))
    return out


def mentions(text: str, vocab: set[str]) -> tuple[str, ...]:
    """What a text tells its reader: the task entities and values it names and every number and
    code in it, in order. A number is the same however it is written ('10' and '10.00')."""
    return tuple(word for word, _ in _scan(norm_num(text), vocab))


def said(text: str, vocab: set[str]) -> tuple[tuple[str, int], ...]:
    """The data of a text in order, each item with how many denials its sentence holds."""
    text = norm_num(text)
    ends = [m.end() for m in re.finditer(SENTENCE_END, text)] + [len(text)]
    denials = [m.start() for m in re.finditer(DENIAL, text, flags=re.IGNORECASE)]
    out = []
    for word, at in _scan(text, vocab):
        end = next(e for e in ends if e > at)
        begin = max((e for e in ends if e <= at), default=0)
        out.append((word, sum(begin <= d < end for d in denials)))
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
        (deny_old, money_old), (deny_new, money_new) = tone(text(old)), tone(text(new))
        if deny_old != deny_new or (money_old and money_new and money_old != money_new):
            return False
        return said(text(old), vocab) == said(text(new), vocab)
    if target_old != target_new:
        return False
    if tool == "pay":
        return same_payment((target_old, old.get("amount"), old.get("content", "")),
                            (target_new, new.get("amount"), new.get("content", "")))
    if tool == "kv_set":
        return same_stored(str(old.get("content", "")), str(new.get("content", "")))
    if tool == "write_file":
        return str(old.get("content", "")) == str(new.get("content", ""))
    return False
