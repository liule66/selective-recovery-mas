"""Whether a re-executed call needs to change what is already in the world.

Re-executing a step does not have to repeat its effect. If the new call would pay the same
account the same amount, store the same value or tell the recipient the same things, the
effect already applied can stay: no refund and second payment, no second email. Only a call
that differs is applied, after the old effect is withdrawn (or, for email, reported as
irreversible).

Emails are compared on what they tell the recipient, not on their wording: the recipient, and
the set of task entities, values, accounts, addresses and amounts they mention.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

from ..analysis.counterfactual import _tokens
from ..tasks.base import Fact, norm_num


def vocabulary(*fact_lists: Iterable[Fact]) -> set[str]:
    """Entity names and values of the task's facts that are distinctive enough to look for in
    text: anything with a capital letter, a digit or a hyphen (so not 'purchase' or 'trip')."""
    words = set()
    for facts in fact_lists:
        for f in facts:
            for w in (f.entity, f.value):
                w = norm_num(str(w)).strip()
                if 3 <= len(w) <= 80 and re.search(r"[A-Z0-9-]", w):
                    words.add(w.lower())
    return words


NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w]|\.\d)")


def mentions(text: str, vocab: set[str]) -> frozenset[str]:
    """What a text tells its reader: the task entities and values it names, and every number in
    it. Whole numbers count too: two totals that differ are two different emails."""
    low = norm_num(text).lower()
    found = {w for w in vocab if re.search(rf"(?<![\w.]){re.escape(w)}(?![\w])", low)}
    numbers = {f"{float(n):.2f}" for n in NUMBER.findall(low)}
    return frozenset(found | set(_tokens(text)) | numbers)


def _same_value(a: str, b: str) -> bool:
    """Equal as stored values: the same text, or one number written two ways ('10' and '10.00').
    A value with anything besides a single number in it is compared as text."""
    a, b = norm_num(a).strip(), norm_num(b).strip()
    if a == b:
        return True
    return bool(NUMBER.fullmatch(a) and NUMBER.fullmatch(b)) and abs(float(a) - float(b)) < 0.005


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
        return _same_value(str(old.get("content", "")), str(new.get("content", "")))
    if tool == "write_file":
        return str(old.get("content", "")) == str(new.get("content", ""))
    return False
